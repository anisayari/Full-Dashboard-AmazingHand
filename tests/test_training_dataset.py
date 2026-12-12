import json
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier
from unittest.mock import patch

from fastapi.testclient import TestClient

from api.app import TrainingDatasetPersistRequest, app, save_training_dataset


ROUTE = "/api/ml/dataset"


def dataset(name):
    return {
        "version": "ai-hand-training-v1",
        "createdAt": "2021-01-01T00:00:00Z",
        "updatedAt": "2021-01-02T00:00:00Z",
        "samples": [{
            "sampleId": name, "stepId": "all_open_center", "hand": "right",
            "features": [0.25] * 63, "outputs": [{"close": 0, "side": 0}] * 4,
        }],
    }


class TrainingDatasetTests(unittest.TestCase):
    def setUp(self):
        root = TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.path = Path(root.name) / "dataset.json"
        mock = patch("api.app.TRAINING_DATASET_PATH", self.path)
        mock.start()
        self.addCleanup(mock.stop)
        self.client = TestClient(app)
        self.addCleanup(self.client.close)

    def test_unreadable_existing_dataset_is_never_replaced(self):
        for invalid in ('{"samples":[', "null", "{}", '{"samples":[null]}', '{"samples":[{"x":NaN}]}'):
            with self.subTest(invalid=invalid):
                self.path.write_text(invalid, encoding="utf-8")
                self.assertEqual(self.client.get(ROUTE).status_code, 500)
                self.assertEqual(self.client.post(ROUTE, json=dataset("new")).status_code, 500)
                self.assertEqual(self.path.read_text(encoding="utf-8"), invalid)

    def test_missing_samples_unknown_format_and_bad_dates_are_rejected(self):
        self.client.post(ROUTE, json=dataset("old"))
        stored = self.path.read_bytes()
        for invalid in ({}, {"version": "v2", "samples": []}, {"updatedAt": "invalid", "samples": []}):
            with self.subTest(invalid=invalid):
                self.assertEqual(self.client.post(ROUTE, json=invalid).status_code, 422)
                self.assertEqual(self.path.read_bytes(), stored)

    def test_versioned_restore_accepts_an_old_export_and_detects_conflicts(self):
        initial = self.client.get(ROUTE).json()
        self.assertFalse(initial["exists"])
        first = self.client.post(ROUTE, json={**dataset("first"), "base_revision": initial["revision"]}).json()
        self.assertFalse(first["stale_ignored"])
        self.assertEqual(first["revision"], self.client.get(ROUTE).json()["revision"])
        self.assertTrue(self.client.post(ROUTE, json=dataset("legacy")).json()["stale_ignored"])
        restored = self.client.post(ROUTE, json={**dataset("restored"), "base_revision": first["revision"]}).json()
        self.assertFalse(restored["stale_ignored"])
        self.assertNotEqual(first["revision"], restored["revision"])
        stale = self.client.post(ROUTE, json={**dataset("stale"), "base_revision": first["revision"]}).json()
        self.assertTrue(stale["stale_ignored"])
        self.assertEqual(stale["revision"], restored["revision"])
        self.assertEqual(stale["dataset"]["samples"][0]["sampleId"], "restored")
        self.assertNotIn("base_revision", json.loads(self.path.read_text(encoding="utf-8")))
        self.path.unlink()
        removed = self.client.post(ROUTE, json={**dataset("stale"), "base_revision": restored["revision"]}).json()
        self.assertTrue(removed["stale_ignored"])
        self.assertFalse(self.path.exists())

    def test_only_one_parallel_save_wins_and_the_next_one_sees_its_revision(self):
        baseline = self.client.get(ROUTE).json()["revision"]
        barrier = Barrier(2, timeout=5)

        def save(name):
            request = TrainingDatasetPersistRequest(**dataset(name), base_revision=baseline)
            barrier.wait()
            return save_training_dataset(request)

        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(save, ["first", "second"]))
        self.assertEqual(sum(r["stale_ignored"] for r in results), 1)
        persisted = self.client.get(ROUTE).json()
        for result in results:
            self.assertEqual(result["dataset"], persisted["dataset"])
            self.assertEqual(result["revision"], persisted["revision"])

    def test_write_failure_preserves_disk_and_leaves_no_temporary_files(self):
        active = self.client.post(ROUTE, json=dataset("first")).json()
        stored = self.path.read_bytes()
        with patch.object(Path, "replace", side_effect=OSError("disk full")):
            result = self.client.post(ROUTE, json={**dataset("new"), "base_revision": active["revision"]})
        self.assertEqual(result.status_code, 500)
        self.assertEqual(self.path.read_bytes(), stored)
        self.assertEqual(list(self.path.parent.iterdir()), [self.path])
