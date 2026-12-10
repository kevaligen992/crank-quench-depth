"""End-to-end orchestration engine coordinating intake, normalization, gating, merge, gradients, and WAL."""

from __future__ import annotations

import hashlib
import json
import threading
from typing import Dict, Mapping, Sequence

from crank_quench_depth.case_depth_norm.contracts import NormConfig
from crank_quench_depth.case_depth_norm.service import CaseDepthNormalizerService
from crank_quench_depth.coil_shard_merge.service import CoilShardMergeService
from crank_quench_depth.crack_risk_gate.contracts import CrackGateConfig
from crank_quench_depth.crack_risk_gate.service import CrackRiskGateService
from crank_quench_depth.inductor_grad_acc.contracts import AccumulatorConfig, InductorModelState
from crank_quench_depth.inductor_grad_acc.service import InductorGradAccumulatorService
from crank_quench_depth.journal_scan_in.contracts import JournalScanRecord, ScanWindowPolicy
from crank_quench_depth.journal_scan_in.service import JournalScanIntakeService, parse_scan_records
from crank_quench_depth.quench_wal_store.contracts import OptimisticLockError
from crank_quench_depth.quench_wal_store.service import QuenchWalStoreService


def _canonical_payload_digest(batch_key: str, cycle_cutoff_ms: int, records: Sequence[JournalScanRecord]) -> str:
    payload = {"batch_key": batch_key, "cycle_cutoff_ms": cycle_cutoff_ms, "records": [r.to_dict() for r in records]}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


class QuenchAlignmentEngine:
    """Stateful marine crankshaft quench alignment service backed by SQLite WAL."""

    def __init__(
        self,
        db_path: str = ":memory:",
        norm_config: NormConfig | None = None,
        acc_config: AccumulatorConfig | None = None,
        gate_config: CrackGateConfig | None = None,
    ) -> None:
        # Single-writer engine mutex: serializes ledger writes, in-memory accumulator
        # updates, and snapshot reads so multi-station threads never interleave
        # half-applied state. SQLite WAL still guards cross-process writers.
        self._lock = threading.RLock()
        self._store = QuenchWalStoreService(db_path=db_path)
        active_cp = self._store.get_active_checkpoint()
        self._normalizer = CaseDepthNormalizerService(norm_config or NormConfig())
        self._gate = CrackRiskGateService(gate_config or CrackGateConfig(), active_spec_version=active_cp.spec_version)
        self._merger = CoilShardMergeService(active_spec_version=active_cp.spec_version)
        self._accumulator = InductorGradAccumulatorService(acc_config or AccumulatorConfig(), active_cp.model_state)
        self._rebuild_merger_from_ledger()

    def close(self) -> None:
        with self._lock:
            self._store.close()

    @property
    def active_spec_version(self) -> int:
        with self._lock:
            return self._store.get_active_checkpoint().spec_version

    @property
    def gate_service(self) -> CrackRiskGateService:
        return self._gate

    @property
    def merger_service(self) -> CoilShardMergeService:
        return self._merger

    @property
    def accumulator_service(self) -> InductorGradAccumulatorService:
        return self._accumulator

    @property
    def wal_store(self) -> QuenchWalStoreService:
        return self._store

    def _sync_all_downstream(self, new_ver: int, restored_model: InductorModelState | None = None, reset_merger: bool = False) -> None:
        self._gate.sync_spec_version(new_ver)
        self._merger.advance_spec_version(new_ver, reset_state=reset_merger)
        self._accumulator.sync_spec_version(new_ver, restored_model=restored_model, reset_buffer=True)

    def _populate_merger(self, merger: CoilShardMergeService, spec_ver: int) -> None:
        for commit in self._store.list_commits(include_retracted=False):
            raw_rows = commit.fragment_payload.get("active_records", [])
            overrides = commit.fragment_payload.get("weight_overrides", {})
            if isinstance(raw_rows, list) and raw_rows:
                frag = merger.build_fragment_from_records(
                    commit.batch_key, parse_scan_records(raw_rows), spec_ver,
                    overrides if isinstance(overrides, Mapping) else None,
                )
                merger.merge_fragment(frag)

    def _rebuild_merger_from_ledger(self) -> None:
        active_ver = self.active_spec_version
        self._merger.advance_spec_version(active_ver, reset_state=True)
        self._populate_merger(self._merger, active_ver)

    def commit_raw_batch(
        self,
        batch_key: str,
        raw_records: Sequence[Mapping[str, object]],
        cycle_cutoff_ms: int,
        expected_spec_version: int | None = None,
        micro_batch_size: int | None = None,
        note: str = "",
    ) -> Dict[str, object]:
        """Parse raw telemetry dicts and execute full commit pipeline."""
        return self.commit_batch(batch_key, parse_scan_records(raw_records), cycle_cutoff_ms, expected_spec_version, micro_batch_size, note)

    def commit_batch(
        self,
        batch_key: str,
        records: Sequence[JournalScanRecord],
        cycle_cutoff_ms: int,
        expected_spec_version: int | None = None,
        micro_batch_size: int | None = None,
        note: str = "",
    ) -> Dict[str, object]:
        """Run causal intake, normalization, crack gating, shard merge, grad step, and WAL commit.

        The whole critical section runs under the engine lock. Gradient steps and
        shard merges are computed on staged throwaway replicas; shared in-memory
        state is updated only after the WAL ledger commit succeeds, so a rejected
        batch (stale version, idempotency conflict) leaves zero residue behind.
        """
        with self._lock:
            current_cp = self._store.get_active_checkpoint()
            expected_ver = current_cp.spec_version if expected_spec_version is None else expected_spec_version
            payload_digest = _canonical_payload_digest(batch_key, cycle_cutoff_ms, records)

            existing = self._store.get_commit(batch_key)
            if existing is not None:
                # Idempotent replay: the store re-validates the payload digest and
                # returns the historical receipt without touching any state.
                receipt = self._store.commit_batch(
                    batch_key, payload_digest, expected_ver, existing.crankshaft_id,
                    existing.active_count, current_cp.model_state, current_cp.shard_digest, existing.fragment_payload,
                )
                return {
                    "batch_key": receipt.batch_key, "spec_version": receipt.spec_version,
                    "idempotent_replay": receipt.idempotent_replay, "active_count": receipt.active_count,
                    "holds_recorded": receipt.holds_recorded, "checkpoint": receipt.checkpoint.to_dict(),
                }

            if expected_ver != current_cp.spec_version:
                raise OptimisticLockError(f"expected spec_version {expected_ver} != active {current_cp.spec_version}")

            scan_batch = JournalScanIntakeService(ScanWindowPolicy(cycle_cutoff_ms=cycle_cutoff_ms)).ingest(records)
            norm_bundle = self._normalizer.transform(scan_batch.active_records)
            gate_out = self._gate.evaluate(norm_bundle.samples, batch_spec_version=expected_ver)

            # Stage the shard merge on a clone of the live merger (O(zones) copy).
            staged_merger = self._merger.clone()
            fragment = staged_merger.build_fragment_from_samples(
                batch_key, norm_bundle.samples, expected_ver, gate_out.weight_overrides
            )
            merged_state = staged_merger.merge_fragment(fragment)

            # Stage the gradient step on a throwaway accumulator seeded from the
            # committed model; the live accumulator keeps its weights on failure.
            staged_acc = InductorGradAccumulatorService(self._accumulator.config, self._accumulator.model_state)
            step_size = micro_batch_size if (micro_batch_size and micro_batch_size > 0) else max(1, len(norm_bundle.samples))
            for start in range(0, len(norm_bundle.samples), step_size):
                staged_acc.accumulate_samples(norm_bundle.samples[start : start + step_size], expected_ver, gate_out.weight_overrides)
            grad_res = staged_acc.apply_step(expected_spec_version=expected_ver)

            frag_payload = {
                "active_records": [r.to_dict() for r in scan_batch.active_records],
                "weight_overrides": gate_out.weight_overrides,
                "cycle_cutoff_ms": cycle_cutoff_ms,
            }
            receipt = self._store.commit_batch(
                batch_key, payload_digest, expected_ver, scan_batch.crankshaft_id, scan_batch.active_count,
                grad_res.updated_model, merged_state.digest, frag_payload, gate_out.holds, note,
            )
            # Ledger accepted: fold the fragment into the live merger (O(zones))
            # and fence all downstream state to the freshly committed version.
            self._merger.merge_fragment(fragment)
            self._sync_all_downstream(receipt.spec_version, restored_model=receipt.checkpoint.model_state, reset_merger=False)

            return {
                "batch_key": receipt.batch_key, "spec_version": receipt.spec_version,
                "idempotent_replay": receipt.idempotent_replay, "active_count": scan_batch.active_count,
                "dropped": scan_batch.dropped.as_dict(), "stats": norm_bundle.stats.summary_dict(),
                "crack_gate": gate_out.summary_dict(),
                "grad_step": {
                    "step_count": grad_res.step_count, "mean_loss": round(grad_res.mean_loss, 12),
                    "raw_grad_norm": round(grad_res.raw_grad_norm, 12), "clipped_grad_norm": round(grad_res.clipped_grad_norm, 12),
                    "was_clipped": grad_res.was_clipped, "applied_lr": round(grad_res.applied_lr, 12),
                },
                "checkpoint": receipt.checkpoint.to_dict(),
            }

    def retract_batch(self, batch_key: str, expected_spec_version: int | None = None, note: str = "") -> Dict[str, object]:
        """Retract a committed late journal batch and cancel its shard contribution exactly."""
        with self._lock:
            current_cp = self._store.get_active_checkpoint()
            expected_ver = current_cp.spec_version if expected_spec_version is None else expected_spec_version
            if expected_ver != current_cp.spec_version:
                raise OptimisticLockError(f"expected spec_version {expected_ver} != active {current_cp.spec_version}")

            # Stage the cancellation on a clone; the live merger keeps its state
            # unless the ledger retraction commits.
            retracted_state = self._merger.clone().retract_fragment(batch_key)
            receipt = self._store.retract_commit(batch_key, expected_ver, current_cp.model_state, retracted_state.digest, note)
            self._merger.retract_fragment(batch_key)
            self._sync_all_downstream(receipt.new_spec_version, restored_model=receipt.checkpoint.model_state, reset_merger=False)
            return {
                "batch_key": receipt.batch_key, "previous_spec_version": receipt.previous_spec_version,
                "new_spec_version": receipt.new_spec_version, "already_retracted": receipt.already_retracted,
                "checkpoint": receipt.checkpoint.to_dict(),
            }

    def rollback_spec(self, target_version: int, expected_spec_version: int | None = None, reason: str = "operator spec rollback") -> Dict[str, object]:
        """Roll back to a prior checkpoint and fence out stale downstream accumulators."""
        with self._lock:
            current_cp = self._store.get_active_checkpoint()
            expected_ver = current_cp.spec_version if expected_spec_version is None else expected_spec_version
            receipt = self._store.rollback_to_version(target_version, expected_ver, reason)
            restored_model = receipt.checkpoint.model_state if receipt.checkpoint else current_cp.model_state
            self._sync_all_downstream(receipt.new_spec_version, restored_model=restored_model, reset_merger=True)
            self._rebuild_merger_from_ledger()
            return {
                "rolled_back_from": receipt.rolled_back_from, "restored_from_version": receipt.restored_from_version,
                "new_spec_version": receipt.new_spec_version, "invalidated_batch_keys": list(receipt.invalidated_batch_keys),
                "checkpoint": receipt.checkpoint.to_dict() if receipt.checkpoint else None,
            }

    def get_specs_overview(self) -> Dict[str, object]:
        """Return active spec checkpoint, version history, commit log, and active crack holds.

        Served under the engine lock so the calibration view (live shard zones)
        and the ledger view (checkpoints, commits) always come from the same
        committed version — never a torn read of a half-applied commit.
        """
        with self._lock:
            active = self._store.get_active_checkpoint()
            merged = self._merger.snapshot()
            return {
                "active_spec_version": active.spec_version, "journal_mode": self._store.journal_mode,
                "active_checkpoint": active.to_dict(),
                "live_shard_zones": {z: b.to_dict() for z, b in sorted(merged.zones.items())},
                "checkpoints": [cp.to_dict() for cp in self._store.list_checkpoints()],
                "commits": [c.to_dict() for c in self._store.list_commits(include_retracted=True)],
                "active_crack_holds": list(self._store.list_crack_holds(active_only=True)),
            }
