import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image

import app as app_module
import profiles


class AppTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        patcher = mock.patch.object(profiles, "PROFILES_DIR", Path(self.tmp.name))
        patcher.start()
        self.addCleanup(patcher.stop)
        self.addCleanup(self.tmp.cleanup)
        self.client = app_module.app.test_client()

    def save(self, **overrides):
        body = {"profile_name": "alex", "primary_deficiency": "protanomaly", "severity": 0.4}
        body.update(overrides)
        return self.client.post("/api/profiles/save", json=body)

    def test_save_validates_fields(self):
        self.assertEqual(self.save(severity=3).status_code, 400)
        self.assertEqual(self.save(primary_deficiency="purple").status_code, 400)
        self.assertEqual(self.save(thresholds={"x": 1}).status_code, 400)
        self.assertEqual(self.save(profile_name="preset_normal").status_code, 400)

    def test_save_refuses_silent_overwrite(self):
        self.assertEqual(self.save().status_code, 200)
        r = self.save(severity=0.9)
        self.assertEqual(r.status_code, 409)
        self.assertTrue(r.get_json()["exists"])
        self.assertEqual(self.save(severity=0.9, overwrite=True).status_code, 200)
        saved = json.loads((Path(self.tmp.name) / "alex.json").read_text())
        self.assertEqual(saved["severity"], 0.9)
        self.assertNotIn("custom_matrix", saved)

    def test_params_endpoint_matches_profile_and_type(self):
        self.save()
        by_profile = self.client.get("/api/simulation_params?profile=alex").get_json()
        by_type = self.client.get("/api/simulation_params?type=protanomaly&severity=40").get_json()
        self.assertEqual(by_profile, by_type)
        self.assertEqual(self.client.get("/api/simulation_params?profile=nobody").status_code, 404)
        self.assertEqual(self.client.get("/api/simulation_params?type=x").status_code, 400)

    def test_simulate_keeps_alpha_and_orientation(self):
        img = Image.new("RGBA", (6, 3), (255, 0, 0, 100))
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        buf.seek(0)
        r = self.client.post("/simulate", data={"image": (buf, "a.png"), "type": "deuteranopia", "severity": "100"},
                             content_type="multipart/form-data")
        self.assertEqual(r.status_code, 200)
        out = np.array(Image.open(io.BytesIO(r.data)))
        self.assertEqual(out.shape, (3, 6, 4))
        self.assertTrue((out[..., 3] == 100).all())

    def test_upload_size_limit(self):
        self.assertEqual(app_module.app.config["MAX_CONTENT_LENGTH"], 25 * 1024 * 1024)

    def test_tuning_flow_completes(self):
        start = self.client.post("/api/tune/start", json={"user_name": "t", "axes": ["protan"]}).get_json()
        sid = start["session_id"]
        self.assertNotIn("_axis", start["trial"])
        for _ in range(200):
            r = self.client.post("/api/tune/answer", json={"session_id": sid, "chosen_index": -1}).get_json()
            if r["is_complete"]:
                break
        self.assertTrue(r["is_complete"])
        self.assertEqual(r["summary"]["primary_deficiency"], "protanopia")


class SessionStoreTests(unittest.TestCase):
    def test_idle_sessions_expire(self):
        store = app_module.SessionStore(idle_seconds=10)
        with mock.patch.object(app_module.time, "monotonic", return_value=100.0):
            sid = store.add(object())
        with mock.patch.object(app_module.time, "monotonic", return_value=105.0):
            self.assertIsNotNone(store.get(sid))
        with mock.patch.object(app_module.time, "monotonic", return_value=200.0):
            self.assertIsNone(store.get(sid))

    def test_store_is_bounded(self):
        store = app_module.SessionStore(max_sessions=3)
        ids = [store.add(object()) for _ in range(5)]
        self.assertEqual(len(store), 3)
        self.assertIsNone(store.get(ids[0]))
        self.assertIsNotNone(store.get(ids[-1]))


if __name__ == "__main__":
    unittest.main()
