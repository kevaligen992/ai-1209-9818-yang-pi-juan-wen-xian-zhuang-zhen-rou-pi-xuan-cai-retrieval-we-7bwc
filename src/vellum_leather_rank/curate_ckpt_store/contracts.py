"""Contracts for SQLite WAL curation checkpoint storage and rollback."""

from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction

from ..acid_skin_guard.contracts import ShardGuardDecision
from ..archive_shard_sum.contracts import ReducedPoolSummary
from ..binding_rank_acc.contracts import RankerState


class CurateStoreError(ValueError):
    """Raised when checkpoint queries, commits, or retractions are invalid."""


class OptimisticConcurrencyError(RuntimeError):
    """Raised when expected checkpoint version/generation conflicts with live state."""


class StagedBatchFencedError(OptimisticConcurrencyError):
    """Raised when an incomplete batch started before a rollback attempts to promote.

    A generation bump (rollback or retraction) isolates the branch a staged
    batch was opened on; even if the batch's remaining depot deliveries arrive
    afterwards it must never become the official leaderboard or training step.
    """


@dataclass(frozen=True)
class CheckpointRecord:
    """Persisted ranker and reduced-pool snapshot stored in curate_versions."""

    version_id: int
    generation: int
    epoch: int
    weights: tuple[float, float, float, float]
    bias: float
    score_sum: Fraction
    active_count: int
    digest_hex: str
    is_active: bool
    note: str = ""

    def to_dict(self) -> dict[str, object]:
        return {
            "version_id": self.version_id, "generation": self.generation, "epoch": self.epoch,
            "weights": list(self.weights), "bias": self.bias,
            "score_sum": float(self.score_sum),
            "score_sum_exact": f"{self.score_sum.numerator}/{self.score_sum.denominator}",
            "active_count": self.active_count, "digest_hex": self.digest_hex,
            "is_active": self.is_active, "note": self.note,
        }


@dataclass(frozen=True)
class AcidHoldRecord:
    """Persisted quarantine or attenuation record in acid_holds."""

    hold_id: int
    batch_key: str
    depot_id: str
    status: str
    attenuation_factor: float
    min_ph: float
    reason: str
    ranker_version: int
    generation: int

    def to_dict(self) -> dict[str, object]:
        return {
            "hold_id": self.hold_id, "batch_key": self.batch_key, "depot_id": self.depot_id,
            "status": self.status, "attenuation_factor": self.attenuation_factor,
            "min_ph": self.min_ph, "reason": self.reason,
            "ranker_version": self.ranker_version, "generation": self.generation,
        }


@dataclass(frozen=True)
class CommitRequest:
    """Atomic commit envelope tying a batch key, ranker state, summary, and holds."""

    batch_key: str
    query_id: str
    expected_version: int
    expected_generation: int
    next_state: RankerState
    summary: ReducedPoolSummary
    guard_decisions: tuple[ShardGuardDecision, ...] = field(default_factory=tuple)
    note: str = "commit"


@dataclass(frozen=True)
class CommitResult:
    """Outcome of a transactional commit or idempotent replay."""

    batch_key: str
    checkpoint: CheckpointRecord
    idempotent_replay: bool
    holds_recorded: int

    def to_dict(self) -> dict[str, object]:
        return {
            "batch_key": self.batch_key, "checkpoint": self.checkpoint.to_dict(),
            "idempotent_replay": self.idempotent_replay, "holds_recorded": self.holds_recorded,
        }


@dataclass(frozen=True)
class RetractionResult:
    """Outcome of retracting a late or quarantined depot shard from a committed batch."""

    batch_key: str
    retracted_shard_id: str
    previous_version: int
    new_checkpoint: CheckpointRecord

    def to_dict(self) -> dict[str, object]:
        return {
            "batch_key": self.batch_key, "retracted_shard_id": self.retracted_shard_id,
            "previous_version": self.previous_version,
            "new_checkpoint": self.new_checkpoint.to_dict(),
        }


@dataclass(frozen=True)
class RollbackResult:
    """Outcome of rolling back to a historical version with a bumped generation."""

    from_version: int
    to_version: int
    previous_generation: int
    new_generation: int
    restored_checkpoint: CheckpointRecord

    def to_dict(self) -> dict[str, object]:
        return {
            "from_version": self.from_version, "to_version": self.to_version,
            "previous_generation": self.previous_generation, "new_generation": self.new_generation,
            "restored_checkpoint": self.restored_checkpoint.to_dict(),
        }


@dataclass(frozen=True)
class StagedBatchState:
    """In-flight multi-delivery batch accumulated before all depots report in.

    ``opened_version`` / ``opened_generation`` record the checkpoint fence the
    batch was opened on. Preview is always allowed, but the official leaderboard
    and ranker/training update only take effect once every expected depot has
    delivered and the fence is still live.
    """

    batch_key: str
    query_id: str
    window_cutoff_ts: int
    expected_depots: tuple[str, ...]
    opened_version: int
    opened_generation: int
    micro_batch_size: int
    target_profile: dict[str, float]
    candidate_count: int
    received_depots: tuple[str, ...]
    deliveries: int

    @property
    def missing_depots(self) -> tuple[str, ...]:
        return tuple(d for d in self.expected_depots if d not in self.received_depots)

    @property
    def is_complete(self) -> bool:
        return not self.missing_depots

    def to_dict(self) -> dict[str, object]:
        return {
            "batch_key": self.batch_key,
            "query_id": self.query_id,
            "window_cutoff_ts": self.window_cutoff_ts,
            "expected_depots": list(self.expected_depots),
            "received_depots": list(self.received_depots),
            "missing_depots": list(self.missing_depots),
            "is_complete": self.is_complete,
            "deliveries": self.deliveries,
            "candidate_count": self.candidate_count,
            "opened_version": self.opened_version,
            "opened_generation": self.opened_generation,
        }


@dataclass(frozen=True)
class DeliveryResult:
    """Outcome of one depot delivery against a staged batch.

    ``stage`` is ``"preview"`` while material is missing: the board is computed
    for inspection only and nothing is committed. It flips to ``"official"``
    when the final depot arrives, committing the leaderboard and training step
    in one transactional step.
    """

    batch_key: str
    stage: str
    staged: StagedBatchState
    committed: bool
    commit: CommitResult | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "batch_key": self.batch_key,
            "stage": self.stage,
            "staged": self.staged.to_dict(),
            "committed": self.committed,
            "commit": self.commit.to_dict() if self.commit is not None else None,
        }
