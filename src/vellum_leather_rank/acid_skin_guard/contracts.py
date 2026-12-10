"""Contracts for red-rot acidity shard guarding and extreme logit normalization."""

from __future__ import annotations

from dataclasses import dataclass


class AcidSkinGuardError(ValueError):
    """Raised when guard configuration or shard inputs are malformed."""


class StaleShardVersionError(RuntimeError):
    """Raised when an incoming shard evaluation carries a stale ranker version."""


@dataclass(frozen=True)
class AcidGuardConfig:
    """Conservation thresholds for red-rot detection and shard attenuation."""

    quarantine_ph_below: float = 3.5
    attenuate_ph_below: float = 4.3
    min_shrinkage_c: float = 58.0
    # Hides within this margin above min_shrinkage_c are treated as edge-acid
    # material: still rankable, but scored and trained at reduced confidence.
    edge_shrinkage_margin_c: float = 6.0
    # Hides whose pH sits within this margin above attenuate_ph_below are on the
    # acid edge of the accepted band and carry reduced credibility.
    edge_ph_margin: float = 0.35
    edge_credibility: float = 0.5
    mad_outlier_sigma: float = 3.5
    soft_attenuation: float = 0.35
    temperature: float = 1.0


@dataclass(frozen=True)
class ShardGuardDecision:
    """Quarantine or attenuation verdict for a single archival depot shard."""

    depot_id: str
    status: str
    attenuation_factor: float
    reason: str
    sample_count: int
    min_ph: float
    mean_ph: float
    min_shrinkage_c: float
    red_rot_ratio: float
    ranker_version: int
    generation: int

    def to_dict(self) -> dict[str, object]:
        return {
            "depot_id": self.depot_id,
            "status": self.status,
            "attenuation_factor": self.attenuation_factor,
            "reason": self.reason,
            "sample_count": self.sample_count,
            "min_ph": self.min_ph,
            "mean_ph": self.mean_ph,
            "min_shrinkage_c": self.min_shrinkage_c,
            "red_rot_ratio": self.red_rot_ratio,
            "ranker_version": self.ranker_version,
            "generation": self.generation,
        }


@dataclass(frozen=True)
class NormalizedRankDistribution:
    """Overflow-safe probability distribution over ranked archival hide candidates."""

    lot_ids: tuple[str, ...]
    probabilities: tuple[float, ...]
    log_probabilities: tuple[float, ...]
    log_partition: float
    entropy: float
    top_lot_id: str | None

    def to_dict(self) -> dict[str, object]:
        return {
            "lot_ids": list(self.lot_ids),
            "probabilities": list(self.probabilities),
            "log_partition": self.log_partition,
            "entropy": self.entropy,
            "top_lot_id": self.top_lot_id,
        }
