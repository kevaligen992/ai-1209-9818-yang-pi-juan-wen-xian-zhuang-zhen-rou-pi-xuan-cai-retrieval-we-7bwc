"""Tests for per-hide conservation credibility on edge-acid leather."""

from __future__ import annotations

import unittest
from fractions import Fraction

from vellum_leather_rank.acid_skin_guard import AcidGuardConfig, AcidSkinGuardService
from vellum_leather_rank.archive_shard_sum import ArchiveShardSumService
from vellum_leather_rank.binding_rank_acc import BindingRankAccService
from vellum_leather_rank.folio_query_batch.contracts import HideCandidate, TargetProfile
from vellum_leather_rank.tannage_feat_norm import TannageFeatNormService
from vellum_leather_rank.tannage_feat_norm.contracts import NormalizedHideFeature


def _hide(lot: str, depot: str, ph: float, shrink: float, rel: float = 0.9) -> HideCandidate:
    return HideCandidate(
        lot_id=lot, depot_id=depot, tannage="vegetable-calf", ph=ph,
        shrinkage_c=shrink, thickness_mm=1.15, humidity_compat=0.85,
        relevance_label=rel, acquisition_ts=1735000000,
    )


def _feat(lot: str, z: tuple[float, float, float, float], rel: float, cred: float) -> NormalizedHideFeature:
    return NormalizedHideFeature(
        lot_id=lot, depot_id="depot-a", tannage="mixed", active=True,
        z_ph=z[0], z_shrinkage_c=z[1], z_thickness_mm=z[2], z_humidity_compat=z[3],
        target_affinity=0.5, mismatch_confidence=0.75, relevance_label=rel,
        confidence_weight=cred,
    )


class TestEdgeAcidCredibility(unittest.TestCase):
    def setUp(self) -> None:
        self.guard = AcidSkinGuardService(active_version=1, active_generation=1)

    def test_edge_hides_remain_rankable_with_lower_credibility(self) -> None:
        shards = {
            "depot-a": [_hide("NORMAL", "depot-a", 5.4, 74.0), _hide("EDGE", "depot-a", 4.8, 62.0)],
            "depot-b": [_hide("TRUST", "depot-b", 5.4, 74.5)],
        }
        decisions = self.guard.evaluate_depot_shards(shards, ranker_version=1, generation=1)
        # Edge material with a borderline pH at depot level keeps the depot accepted.
        self.assertEqual(decisions["depot-a"].status, "accept")
        cred = self.guard.candidate_credibilities(shards, decisions=decisions)
        self.assertEqual(cred["EDGE"], 0.5)
        self.assertEqual(cred["NORMAL"], 1.0)
        self.assertEqual(cred["TRUST"], 1.0)

    def test_quarantined_depot_hides_get_zero_credibility(self) -> None:
        shards = {
            "depot-basel": [_hide("OK", "depot-basel", 5.4, 74.0)],
            "depot-acid": [_hide("ROT", "depot-acid", 2.4, 51.0)],
        }
        decisions = self.guard.evaluate_depot_shards(shards, ranker_version=1, generation=1)
        cred = self.guard.candidate_credibilities(shards, decisions=decisions)
        self.assertEqual(decisions["depot-acid"].status, "quarantine")
        self.assertEqual(cred["ROT"], 0.0)
        self.assertEqual(cred["OK"], 1.0)

    def test_edge_credibility_composes_into_quantized_score(self) -> None:
        target = TargetProfile(ph=5.4, shrinkage_c=74.0, thickness_mm=1.15, humidity_compat=0.85)
        cands = [
            _hide("NORMAL", "depot-a", 5.4, 74.0), _hide("EDGE", "depot-a", 4.8, 62.0),
            _hide("TRUST", "depot-b", 5.4, 74.5),
        ]
        shards = {"depot-a": cands[:2], "depot-b": cands[2:]}
        decisions = self.guard.evaluate_depot_shards(shards, 1, 1)
        cred = self.guard.candidate_credibilities(shards, decisions=decisions)
        _, feats = TannageFeatNormService().normalize_cohort(cands, target, confidences=cred)
        reducer = ArchiveShardSumService()
        atten = {d: dec.attenuation_factor for d, dec in decisions.items()}
        # Build the scored partial twice: once with credibility, once with all-trusted
        # features, to prove the edge hide's score is scaled but stays in the board.
        scored = reducer.build_shard_partial("s", "depot-a", feats[:2], shard_attenuation=1.0)
        trusted = reducer.build_shard_partial(
            "s", "depot-a",
            [NormalizedHideFeature(**{**f.__dict__, "confidence_weight": 1.0}) if f.lot_id == "EDGE" else f
             for f in feats[:2]],
            shard_attenuation=1.0,
        )
        edge_scored = next(c for c in scored.candidate_scores if c.lot_id == "EDGE")
        edge_trusted = next(c for c in trusted.candidate_scores if c.lot_id == "EDGE")
        self.assertEqual(edge_scored.credibility_q, Fraction(1, 2))
        self.assertEqual(edge_scored.raw_score, edge_trusted.raw_score * Fraction(1, 2))
        self.assertIn("EDGE", {c.lot_id for c in scored.candidate_scores})
        # Score sum reflects the reduced confidence: NORMAL plus half of EDGE.
        normal_scored = next(c for c in scored.candidate_scores if c.lot_id == "NORMAL")
        self.assertEqual(
            scored.score_sum, normal_scored.raw_score + edge_trusted.raw_score * Fraction(1, 2)
        )
        self.assertEqual(scored.active_count, 2)
        # Targeted at the depot-level attenuation path being unchanged.
        self.assertEqual(atten["depot-a"], 1.0)
        self.assertEqual(atten["depot-b"], 1.0)

    def test_ranker_gradient_weights_edge_hide_by_credibility(self) -> None:
        good = _feat("GOOD", (0.8, -0.4, 0.3, 0.2), 0.95, 1.0)
        edge_z = (-0.9, -0.3, -0.5, 0.8)
        full = BindingRankAccService().compute_micro_grad(
            "f", [good, _feat("EDGE", edge_z, 0.40, 1.0)]
        )
        half = BindingRankAccService().compute_micro_grad(
            "h", [good, _feat("EDGE", edge_z, 0.40, 0.5)]
        )
        # A 0.0-credibility edge hide contributes nothing but stays active.
        zero = BindingRankAccService().compute_micro_grad(
            "z", [good, _feat("EDGE", edge_z, 0.40, 0.0)]
        )
        only_good = BindingRankAccService().compute_micro_grad("g", [good])
        self.assertEqual(zero.grad_sums, only_good.grad_sums)
        self.assertEqual(zero.loss_sum, only_good.loss_sum)
        self.assertEqual(zero.active_count, 2)
        # Reduced credibility lowers, but does not zero, the edge contribution.
        self.assertNotEqual(half.grad_sums, only_good.grad_sums)
        self.assertNotEqual(half.grad_sums, full.grad_sums)
        self.assertLess(half.loss_sum, full.loss_sum)
        self.assertEqual(only_good.grad_sums[0] - half.grad_sums[0], -(full.grad_sums[0] - half.grad_sums[0]))

    def test_invalid_credibility_rejected_downstream(self) -> None:
        with self.assertRaises(ValueError):
            TannageFeatNormService().normalize_cohort(
                [_hide("X", "depot-a", 5.4, 74.0)],
                TargetProfile(5.4, 74.0, 1.15, 0.85),
                confidences={"X": 1.5},
            )

    def test_guard_config_edge_thresholds_validate(self) -> None:
        with self.assertRaises(ValueError):
            AcidSkinGuardService(AcidGuardConfig(edge_credibility=0.0))
        with self.assertRaises(ValueError):
            AcidSkinGuardService(AcidGuardConfig(edge_shrinkage_margin_c=-1.0))


if __name__ == "__main__":
    unittest.main()
