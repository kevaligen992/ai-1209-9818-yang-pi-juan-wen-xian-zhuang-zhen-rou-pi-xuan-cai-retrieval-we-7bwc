"""Tests for staged multi-delivery batches, preview, promotion, and rollback fencing."""

from __future__ import annotations

import unittest

from vellum_leather_rank.curate_ckpt_store import (
    CurateStoreError,
    StagedBatchFencedError,
)
from vellum_leather_rank.folio_parity_bench import generate_synthetic_pool
from vellum_leather_rank.pipeline import VellumLeatherRankPipeline

DEPOTS = ("depot-basel", "depot-florence", "depot-milan", "depot-vienna")


def _payload(batch_key: str, candidates, expected_depots=None, **extra):
    target, _ = generate_synthetic_pool(4, seed=9818)
    payload = {
        "batch_key": batch_key,
        "query_id": "staged-q-01",
        "window_cutoff_ts": 1735689600,
        "target_profile": target.to_dict(),
        "candidates": [c.to_dict() for c in candidates],
    }
    if expected_depots is not None:
        payload["expected_depots"] = list(expected_depots)
    payload.update(extra)
    return payload


class TestStagedDelivery(unittest.TestCase):
    def setUp(self) -> None:
        self.target, self.pool = generate_synthetic_pool(16, seed=9818)
        self.by_depot = {
            depot: [c for c in self.pool if c.depot_id == depot] for depot in DEPOTS
        }
        self.pipeline = VellumLeatherRankPipeline(":memory:")

    def tearDown(self) -> None:
        self.pipeline.close()

    def test_incomplete_batch_previews_without_touching_commit(self) -> None:
        first = self.by_depot["depot-basel"] + self.by_depot["depot-vienna"]
        preview = self.pipeline.submit_rank_commit(
            _payload("staged-01", first, expected_depots=DEPOTS)
        )
        self.assertEqual(preview["stage"], "preview")
        self.assertIsNone(preview["commit"])
        self.assertIsNone(preview["ranker_update"])
        self.assertTrue(preview["staged"]["missing_depots"])
        # Preview is available on demand for the partial material.
        preview_board = self.pipeline.preview_staged_batch("staged-01")
        self.assertIn("ranked_lot_ids", preview_board["preview"]["summary"])
        # Nothing is committed while material is missing.
        active = self.pipeline.store.get_active_checkpoint()
        self.assertEqual(active.version_id, 1)
        self.assertEqual(self.pipeline.get_staged_batches()[0]["batch_key"], "staged-01")

    def test_complete_batch_commits_leaderboard_and_training_together(self) -> None:
        expected = DEPOTS
        self.pipeline.submit_rank_commit(
            _payload("staged-02", self.by_depot["depot-basel"], expected_depots=expected)
        )
        self.pipeline.submit_rank_commit(
            _payload("staged-02", self.by_depot["depot-vienna"], expected_depots=expected)
        )
        official = self.pipeline.submit_rank_commit(
            _payload(
                "staged-02",
                self.by_depot["depot-florence"] + self.by_depot["depot-milan"],
                expected_depots=expected,
            )
        )
        self.assertEqual(official["stage"], "official")
        self.assertIsNotNone(official["commit"])
        self.assertIsNotNone(official["ranker_update"])
        # Leaderboard and training land in one step: one new checkpoint version.
        self.assertEqual(official["commit"]["checkpoint"]["version_id"], 2)
        self.assertEqual(self.pipeline.ranker.state.ranker_version, 2)
        self.assertEqual(self.pipeline.get_staged_batches(), [])

    def test_out_of_order_delivery_matches_single_shot_batch(self) -> None:
        single = VellumLeatherRankPipeline(":memory:")
        try:
            single_res = single.submit_rank_commit(_payload("whole", self.pool))
        finally:
            single.close()

        order = ("depot-milan", "depot-basel", "depot-vienna", "depot-florence")
        for depot in order[:-1]:
            self.pipeline.submit_rank_commit(
                _payload("split", self.by_depot[depot], expected_depots=order)
            )
        last = self.pipeline.submit_rank_commit(
            _payload("split", self.by_depot[order[-1]], expected_depots=order)
        )
        # Batches with explicit delivery manifests use the same fenced fence as a
        # whole batch, so results must be identical regardless of arrival order.
        self.assertEqual(last["summary"]["digest_hex"], single_res["summary"]["digest_hex"])
        self.assertEqual(last["summary"]["ranked_lot_ids"], single_res["summary"]["ranked_lot_ids"])
        self.assertEqual(
            last["ranker_update"]["state"]["weights"],
            single_res["ranker_update"]["state"]["weights"],
        )

    def test_preview_endpoint_recomputes_without_fence_effect(self) -> None:
        self.pipeline.submit_rank_commit(
            _payload("staged-03", self.by_depot["depot-basel"], expected_depots=DEPOTS)
        )
        preview = self.pipeline.preview_staged_batch("staged-03")
        self.assertEqual(preview["stage"], "preview")
        self.assertEqual(preview["staged"]["received_depots"], ["depot-basel"])
        self.assertEqual(self.pipeline.store.get_active_checkpoint().version_id, 1)
        with self.assertRaises(CurateStoreError):
            self.pipeline.preview_staged_batch("unknown-batch")

    def test_incomplete_old_batch_cannot_be_promoted_after_rollback(self) -> None:
        # Commit one complete batch so v2 exists, then open an incomplete batch on v2.
        self.pipeline.submit_rank_commit(_payload("fence-base", self.by_depot["depot-basel"]))
        self.pipeline.submit_rank_commit(
            _payload("fence-01", self.by_depot["depot-vienna"], expected_depots=DEPOTS)
        )
        rb = self.pipeline.rollback_version(target_version_id=1)
        self.assertEqual(rb["fenced_staged_batches"], ["fence-01"])

        # The remaining depots arrive afterwards, still targeting the old fence.
        with self.assertRaises(StagedBatchFencedError):
            self.pipeline.submit_rank_commit(
                _payload("fence-01", self.by_depot["depot-milan"], expected_depots=DEPOTS)
            )
        # Even a delivery that omits the stale fence cannot revive the dead batch.
        with self.assertRaises(StagedBatchFencedError):
            self.pipeline.submit_rank_commit(
                _payload("fence-01", self.by_depot["depot-basel"], expected_depots=DEPOTS)
            )
        self.assertEqual(self.pipeline.store.get_active_checkpoint().version_id, 1)

    def test_retraction_bumps_generation_and_fences_incomplete_batch(self) -> None:
        self.pipeline.submit_rank_commit(_payload("ret-base", self.pool))
        self.pipeline.submit_rank_commit(
            _payload("ret-stage", self.by_depot["depot-basel"], expected_depots=DEPOTS)
        )
        self.pipeline.retract_late_depot("ret-base", "depot-milan")
        self.assertEqual(
            [s["batch_key"] for s in self.pipeline.get_staged_batches()], []
        )
        with self.assertRaises(StagedBatchFencedError):
            self.pipeline.submit_rank_commit(
                _payload("ret-stage", self.by_depot["depot-vienna"], expected_depots=DEPOTS)
            )

    def test_expected_depots_validation_rejects_bad_manifests(self) -> None:
        with self.assertRaises(CurateStoreError):
            self.pipeline.submit_rank_commit(
                _payload("bad", self.by_depot["depot-basel"], expected_depots=["depot-basel", "depot-basel"])
            )
        with self.assertRaises(CurateStoreError):
            self.pipeline.submit_rank_commit(
                _payload("bad2", self.by_depot["depot-basel"], expected_depots=[])
            )


if __name__ == "__main__":
    unittest.main()
