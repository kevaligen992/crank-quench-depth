"""Multi-station concurrency contracts: rejection isolation, idempotent retry, snapshot reads, rollback, and SLA.

Covers the shop-floor requirements:
- a rejected batch must leave zero residue on subsequent calibration;
- remaining scans, re-split or reordered, must match a clean whole-batch run;
- concurrent retries of the same batch apply exactly once with consistent receipts;
- queries always return calibration and ledger at the same committed version;
- rollback keeps serving station reports while the system arbitrates in-flight scans;
- 4 stations x 2500 scans (10000 total) settle within 8s and 64MB peak memory.
"""

from __future__ import annotations

import random
import threading
import time
import tracemalloc
import unittest
from typing import Dict, List, Sequence, Tuple

from crank_quench_depth.coil_shard_merge.contracts import ShardFenceError
from crank_quench_depth.crack_risk_gate.contracts import GateSpecVersionError
from crank_quench_depth.hardness_verifier.service import generate_synthetic_crank_scans
from crank_quench_depth.inductor_grad_acc.contracts import StaleSpecVersionError
from crank_quench_depth.pipeline import QuenchAlignmentEngine
from crank_quench_depth.quench_wal_store.contracts import OptimisticLockError

CUTOFF_MS = 1_700_000_500_000
CONFLICT_KINDS = (OptimisticLockError, GateSpecVersionError, StaleSpecVersionError, ShardFenceError)


def _final_model_and_digest(engine: QuenchAlignmentEngine) -> Tuple[Tuple[float, ...], float, str]:
    cp = engine.wal_store.get_active_checkpoint()
    return cp.model_state.weights, cp.model_state.bias_mm, str(cp.shard_digest.get("parity_sha256"))


def _clean_reference(plans: Sequence[Tuple[str, tuple, int]]) -> Tuple[Tuple[float, ...], float, str]:
    engine = QuenchAlignmentEngine(db_path=":memory:")
    try:
        for key, recs, ver in plans:
            engine.commit_batch(key, recs, CUTOFF_MS, expected_spec_version=ver, micro_batch_size=25)
        return _final_model_and_digest(engine)
    finally:
        engine.close()


class TestRejectedBatchIsolation(unittest.TestCase):
    def test_stale_rejection_leaves_state_untouched(self) -> None:
        engine = QuenchAlignmentEngine(db_path=":memory:")
        try:
            lot_a = generate_synthetic_crank_scans(30, "CRANK-A", CUTOFF_MS, seed=11, spec_version=1)
            engine.commit_batch("lot-a", lot_a, CUTOFF_MS, expected_spec_version=1)
            before = engine.get_specs_overview()

            lot_b = generate_synthetic_crank_scans(30, "CRANK-B", CUTOFF_MS, seed=22, spec_version=1)
            with self.assertRaises(OptimisticLockError):
                engine.commit_batch("lot-b", lot_b, CUTOFF_MS, expected_spec_version=1)

            after = engine.get_specs_overview()
            self.assertEqual(before["active_spec_version"], after["active_spec_version"])
            self.assertEqual(before["active_checkpoint"], after["active_checkpoint"])
            self.assertEqual(before["live_shard_zones"], after["live_shard_zones"])
            self.assertEqual(before["commits"], after["commits"])
        finally:
            engine.close()

    def test_concurrent_losers_do_not_skew_next_calibration(self) -> None:
        lots = {
            f"lot-{c}": generate_synthetic_crank_scans(40, f"CRANK-{c}", CUTOFF_MS, seed=100 + i, spec_version=1)
            for i, c in enumerate("ABCDEFGH")
        }
        engine = QuenchAlignmentEngine(db_path=":memory:")
        outcomes: Dict[str, str] = {}
        lock = threading.Lock()

        def worker(key: str, recs: tuple) -> None:
            try:
                engine.commit_batch(key, recs, CUTOFF_MS, expected_spec_version=1, micro_batch_size=25)
                with lock:
                    outcomes[key] = "ok"
            except CONFLICT_KINDS:
                with lock:
                    outcomes[key] = "rejected"

        threads = [threading.Thread(target=worker, args=(k, r)) for k, r in lots.items()]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        winners = sorted(k for k, v in outcomes.items() if v == "ok")
        self.assertEqual(len(winners), 1, f"exactly one batch may win the race: {outcomes}")

        lot_next = generate_synthetic_crank_scans(40, "CRANK-NEXT", CUTOFF_MS, seed=999, spec_version=2)
        ver = engine.active_spec_version
        engine.commit_batch("lot-next", lot_next, CUTOFF_MS, expected_spec_version=ver, micro_batch_size=25)
        got = _final_model_and_digest(engine)
        engine.close()

        want = _clean_reference([(winners[0], lots[winners[0]], 1), ("lot-next", lot_next, 2)])
        self.assertEqual(got, want, "rejected batches must not perturb the surviving calibration")

    def test_resubmitted_scans_split_or_shuffled_match_clean_whole_batch(self) -> None:
        lot_a = generate_synthetic_crank_scans(30, "CRANK-A", CUTOFF_MS, seed=31, spec_version=1)
        rest = generate_synthetic_crank_scans(60, "CRANK-R", CUTOFF_MS, seed=77, spec_version=2)

        # Engine X: a stale duplicate of lot-a is rejected, then the remaining
        # scans land as one whole batch with micro_batch_size=4.
        eng_x = QuenchAlignmentEngine(db_path=":memory:")
        eng_x.commit_batch("lot-a", lot_a, CUTOFF_MS, expected_spec_version=1, micro_batch_size=4)
        with self.assertRaises(OptimisticLockError):
            eng_x.commit_batch("lot-a-stale-dup", lot_a, CUTOFF_MS, expected_spec_version=1, micro_batch_size=4)
        eng_x.commit_batch("rest", rest, CUTOFF_MS, expected_spec_version=2, micro_batch_size=4)
        got_x = _final_model_and_digest(eng_x)
        eng_x.close()

        # Engine Y: same remaining scans arrive shuffled and split into micro-batches of 7.
        shuffled = list(rest)
        random.Random(2024).shuffle(shuffled)
        eng_y = QuenchAlignmentEngine(db_path=":memory:")
        eng_y.commit_batch("lot-a", lot_a, CUTOFF_MS, expected_spec_version=1, micro_batch_size=4)
        eng_y.commit_batch("rest", tuple(shuffled), CUTOFF_MS, expected_spec_version=2, micro_batch_size=7)
        got_y = _final_model_and_digest(eng_y)
        eng_y.close()

        # Engine Z: clean reference, single-scan micro-batches.
        eng_z = QuenchAlignmentEngine(db_path=":memory:")
        eng_z.commit_batch("lot-a", lot_a, CUTOFF_MS, expected_spec_version=1, micro_batch_size=4)
        eng_z.commit_batch("rest", rest, CUTOFF_MS, expected_spec_version=2, micro_batch_size=1)
        got_z = _final_model_and_digest(eng_z)
        eng_z.close()

        self.assertEqual(got_x, got_z)
        self.assertEqual(got_y, got_z)


class TestConcurrentIdempotentRetry(unittest.TestCase):
    def test_same_batch_concurrent_retries_apply_once_with_consistent_receipts(self) -> None:
        lot = generate_synthetic_crank_scans(48, "CRANK-IDEM", CUTOFF_MS, seed=777, spec_version=1)
        engine = QuenchAlignmentEngine(db_path=":memory:")
        receipts: List[Dict[str, object]] = []
        errors: List[str] = []
        lock = threading.Lock()

        def worker() -> None:
            try:
                res = engine.commit_batch("lot-idem", lot, CUTOFF_MS, expected_spec_version=1, micro_batch_size=16)
                with lock:
                    receipts.append(res)
            except Exception as exc:  # noqa: BLE001
                with lock:
                    errors.append(f"{type(exc).__name__}: {exc}")

        threads = [threading.Thread(target=worker) for _ in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        self.assertEqual(errors, [])
        self.assertEqual(len(receipts), 8)
        firsts = [r for r in receipts if not r["idempotent_replay"]]
        replays = [r for r in receipts if r["idempotent_replay"]]
        self.assertEqual(len(firsts), 1)
        self.assertEqual(len(replays), 7)
        # Every receipt agrees on the committed version, checkpoint, and scan count.
        self.assertEqual({r["spec_version"] for r in receipts}, {2})
        self.assertEqual({r["checkpoint"]["spec_version"] for r in receipts}, {2})
        self.assertEqual({r["active_count"] for r in receipts}, {48})

        got = _final_model_and_digest(engine)
        engine.close()
        want = _clean_reference([("lot-idem", lot, 1)])
        self.assertEqual(got, want, "retried batch must be applied exactly once")


class TestSnapshotReadConsistency(unittest.TestCase):
    def test_queries_never_mix_new_ledger_with_old_calibration(self) -> None:
        engine = QuenchAlignmentEngine(db_path=":memory:")
        stop = threading.Event()
        violations: List[str] = []

        def writer() -> None:
            ver = 1
            for i in range(8):
                recs = generate_synthetic_crank_scans(120, f"CRANK-Q{i}", CUTOFF_MS, seed=1000 + i, spec_version=ver)
                engine.commit_batch(f"lot-{i}", recs, CUTOFF_MS, expected_spec_version=ver, micro_batch_size=30)
                ver += 1
            stop.set()

        def reader() -> None:
            while not stop.is_set():
                ov = engine.get_specs_overview()
                live_means = {z: b["mean_case_depth_mm"] for z, b in ov["live_shard_zones"].items()}
                stored = ov["active_checkpoint"]["shard_digest"]
                if dict(sorted(live_means.items())) != dict(sorted(stored.get("zone_means_mm", {}).items())):
                    violations.append(f"zone-mismatch@v{ov['active_spec_version']}")
                if ov["active_checkpoint"]["spec_version"] != ov["active_spec_version"]:
                    violations.append(f"checkpoint-mismatch@v{ov['active_spec_version']}")
                committed = [c["spec_version"] for c in ov["commits"] if c["status"] == "committed"]
                if committed and max(committed) > ov["active_spec_version"]:
                    violations.append(f"commit-ahead@v{ov['active_spec_version']}")

        tw = threading.Thread(target=writer)
        tr = threading.Thread(target=reader)
        tr.start()
        tw.start()
        tw.join()
        tr.join()
        engine.close()
        self.assertEqual(violations, [])


class TestRollbackWhileStationsReport(unittest.TestCase):
    def test_rollback_arbitrates_inflight_scans_and_keeps_serving(self) -> None:
        engine = QuenchAlignmentEngine(db_path=":memory:")
        seed = generate_synthetic_crank_scans(30, "CRANK-SEED", CUTOFF_MS, seed=1, spec_version=1)
        engine.commit_batch("seed", seed, CUTOFF_MS, expected_spec_version=1)

        stop = threading.Event()
        results: Dict[str, object] = {"committed": 0, "rejected": 0, "unexpected": []}
        lock = threading.Lock()

        def worker(st: int) -> None:
            n = 0
            while not stop.is_set():
                ver = engine.active_spec_version
                recs = generate_synthetic_crank_scans(20, f"CRANK-S{st}-{n}", CUTOFF_MS, seed=st * 500 + n, spec_version=ver)
                try:
                    engine.commit_batch(f"s{st}-n{n}", recs, CUTOFF_MS, expected_spec_version=ver)
                    with lock:
                        results["committed"] = int(results["committed"]) + 1
                except CONFLICT_KINDS:
                    with lock:
                        results["rejected"] = int(results["rejected"]) + 1
                except Exception as exc:  # noqa: BLE001
                    with lock:
                        results["unexpected"].append(f"{type(exc).__name__}: {exc}")  # type: ignore[union-attr]
                n += 1

        threads = [threading.Thread(target=worker, args=(s,)) for s in range(4)]
        for t in threads:
            t.start()
        time.sleep(0.05)
        ver = engine.active_spec_version
        rb = engine.rollback_spec(target_version=1, expected_spec_version=ver, reason="mid-stream rollback")
        time.sleep(0.05)
        stop.set()
        for t in threads:
            t.join()

        self.assertEqual(results["unexpected"], [])
        self.assertGreater(int(results["committed"]), 0, "stations must keep landing batches around the rollback")
        self.assertGreater(rb["new_spec_version"], ver)

        # Calibration and ledger must be same-version after the dust settles.
        ov = engine.get_specs_overview()
        live_means = {z: b["mean_case_depth_mm"] for z, b in ov["live_shard_zones"].items()}
        stored_means = ov["active_checkpoint"]["shard_digest"].get("zone_means_mm", {})
        self.assertEqual(dict(sorted(live_means.items())), dict(sorted(stored_means.items())))
        self.assertEqual(ov["active_checkpoint"]["spec_version"], ov["active_spec_version"])

        # The engine still accepts reports at the new fence version.
        ver2 = engine.active_spec_version
        post = generate_synthetic_crank_scans(20, "CRANK-POST", CUTOFF_MS, seed=4242, spec_version=ver2)
        res = engine.commit_batch("post-rollback", post, CUTOFF_MS, expected_spec_version=ver2)
        self.assertEqual(res["spec_version"], ver2 + 1)
        engine.close()


class TestFourStationThroughputSla(unittest.TestCase):
    def test_four_stations_ten_thousand_scans_settle_within_sla(self) -> None:
        engine = QuenchAlignmentEngine(db_path=":memory:")
        errors: List[str] = []
        tracemalloc.start()
        tracemalloc.reset_peak()
        t0 = time.perf_counter()

        def worker(st: int) -> None:
            for b in range(25):
                while True:
                    ver = engine.active_spec_version
                    recs = generate_synthetic_crank_scans(100, f"CRANK-S{st}-{b:03d}", CUTOFF_MS, seed=st * 1000 + b, spec_version=ver)
                    try:
                        engine.commit_batch(f"station-{st}-batch-{b:04d}", recs, CUTOFF_MS, expected_spec_version=ver, micro_batch_size=25)
                        break
                    except OptimisticLockError:
                        continue
                    except Exception as exc:  # noqa: BLE001
                        errors.append(f"{type(exc).__name__}: {exc}")
                        return

        threads = [threading.Thread(target=worker, args=(s,)) for s in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        elapsed = time.perf_counter() - t0
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        commits = engine.wal_store.list_commits()
        total_active = sum(c.active_count for c in commits)
        engine.close()

        self.assertEqual(errors, [])
        self.assertEqual(len(commits), 100)
        self.assertEqual(total_active, 10000)
        self.assertLessEqual(elapsed, 8.0, f"settle took {elapsed:.2f}s > 8s")
        self.assertLessEqual(peak_bytes, 64 * 1024 * 1024, f"peak memory {peak_bytes} > 64MB")


if __name__ == "__main__":
    unittest.main()
