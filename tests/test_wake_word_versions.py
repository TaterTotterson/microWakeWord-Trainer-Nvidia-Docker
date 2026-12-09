import hashlib
import inspect
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from urllib.parse import urljoin, urlsplit

from fastapi.testclient import TestClient

import trainer_server as trainer
from training_summary import build_training_summary
from wake_bundle import (
    publish_micro_wake_word, publish_nano_wake_word, publish_open_wake_word, publish_wake_boundary,
    publish_wake_verifier,
)
from wake_word_library import record_run
from wake_word_versions import artifact_path, publish_version, published_run_id, validate_version


class TrainingPublicationTests(unittest.TestCase):
    def test_completed_output_updates_model_metadata_and_profile_together(self):
        with tempfile.TemporaryDirectory() as temporary:
            data = Path(temporary)
            published = data / "trained_wake_words"
            latest = data / "output/new"
            old = data / "output/old"
            for folder in (latest, old, published):
                folder.mkdir(parents=True)
            for folder, raw, window in ((old, b"old-detector", 5), (latest, b"new-detector", 3)):
                (folder / "hey_tater.tflite").write_bytes(raw)
                (folder / "hey_tater.boundary.tflite").write_bytes(b"boundary " + raw)
                (folder / "hey_tater.json").write_text(json.dumps({
                    "type": "micro", "wake_word": "Hey Tater", "model": "hey_tater.tflite",
                    "micro": {"probability_cutoff": .98, "sliding_window_size": window},
                    "calibration": {"recall": .953, "false_accepts_per_hour": .1 if window == 3 else 1.45},
                }))
                (folder / "hey_tater.verifier.json").write_text(json.dumps({
                    "type": "phone_path_verifier", "version": 1, "wake_word": "Hey Tater",
                    "detector_sha256": hashlib.sha256(raw).hexdigest(),
                    "acoustic_sha256": "a" * 64, "recommended_mode": "observe",
                    "detector_policy": {"threshold": .98, "sliding_window": window},
                }))
            with (patch.object(trainer, "DATA_DIR", data),
                  patch.object(trainer, "ROOT_DIR", data),
                  patch.object(trainer, "TRAINED_WAKE_WORDS_DIR", published)):
                trainer._sync_trained_wake_word_artifacts(completed_metadata=old / "hey_tater.json")
                # A fresh boundary/companion write can make the live manifest
                # newer than the completed detector and its JSON.
                manifest = published / "hey_tater.wake-bundle.json"
                future = (latest / "hey_tater.json").stat().st_mtime + 60
                os.utime(manifest, (future, future))
                trainer._sync_trained_wake_word_artifacts(completed_metadata=latest / "hey_tater.json")
                bundle = json.loads(manifest.read_text())
                detector = bundle["micro_wake_word"]
                self.assertEqual(detector["calibration"]["false_accepts_per_hour"], .1)
                self.assertEqual(detector["micro"]["sliding_window_size"], 3)
                self.assertEqual(detector["model_sha256"], bundle["wake_verifier"]["detector_sha256"])
                self.assertEqual((published / "hey_tater.tflite").read_bytes(), b"new-detector")
                self.assertEqual((published / "hey_tater.boundary.tflite").read_bytes(), b"boundary new-detector")


class WakeWordVersionTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.data = Path(self.temporary.name)
        self.trained = self.data / "trained_wake_words"
        self.trained.mkdir()
        self.patches = [
            patch.object(trainer, "DATA_DIR", self.data),
            patch.object(trainer, "TRAINED_WAKE_WORDS_DIR", self.trained),
            patch.object(trainer, "_advertised_base_url", lambda request=None: "http://testserver"),
            patch.object(trainer, "_sync_trained_wake_word_artifacts", lambda: None),
            patch.dict(trainer.STATE, {"training": {"running": False}}),
        ]
        if hasattr(trainer, "TRAINING_LOCK_FILE"):
            self.patches.append(patch.object(trainer, "TRAINING_LOCK_FILE", self.data / "training.lock"))
        for item in self.patches:
            item.start()
        self.client = TestClient(trainer.app)
        self.first = self.make_version(b"first-model", "2026-11-10T10:00:00+00:00")
        self.second = self.make_version(b"second-model", "2026-11-11T10:00:00+00:00")

    def tearDown(self):
        self.client.close()
        for item in reversed(self.patches):
            item.stop()
        self.temporary.cleanup()

    def make_version(self, binary, completed_at, code=0, boundary=None, verifier=None):
        if code == 0:
            model = self.trained / "hey_tater.tflite"
            model.write_bytes(binary)
            publish_micro_wake_word(
                trained_dir=self.trained,
                safe_word="hey_tater",
                phrase="hey tater",
                metadata={"type": "micro", "wake_word": "hey tater", "model": model.name, "micro": {"probability_cutoff": .9}},
                model_path=model,
            )
            if boundary is not None:
                endpoint = self.trained / "hey_tater.boundary.tflite"
                endpoint.write_bytes(boundary)
                publish_wake_boundary(
                    trained_dir=self.trained, safe_word="hey_tater", phrase="hey tater",
                    model_path=endpoint, metadata={"threshold": .93},
                )
            if verifier is not None:
                profile = self.trained / "hey_tater.verifier.json"
                profile.write_text(json.dumps({
                    "type": "phone_path_verifier",
                    "version": 1,
                    "wake_word": "hey tater",
                    "detector_sha256": hashlib.sha256(binary).hexdigest(),
                    "acoustic_sha256": "a" * 64,
                    "threshold": -1.6291,
                    **verifier,
                }))
                publish_wake_verifier(trained_dir=self.trained, safe_word="hey_tater", model_path=profile)
        return record_run(
            self.data,
            trained_dir=self.trained,
            summary={"safe_word": "hey_tater", "wake_word": "hey tater", "completed_at": completed_at, "overall": "Good" if code == 0 else "Needs attention", "models": []},
            selected_models=["micro"], outcomes={"micro": code},
        )

    def history(self):
        response = self.client.get("/api/wake_word_library/hey_tater/history")
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()["runs"]

    def test_history_exposes_immutable_bundle_and_esphome_urls(self):
        rows = self.history()
        self.assertEqual([row["version"] for row in rows], [2, 1])
        self.assertTrue(rows[0]["is_current"])
        self.assertFalse(rows[1]["is_current"])
        for field in ("json_url", "esphome_json_url"):
            response = self.client.get(rows[1][field])
            self.assertEqual(response.status_code, 200, response.text)
            document = response.json()
            micro = document["micro_wake_word"] if field == "json_url" else document
            self.assertEqual(micro["model"], "hey_tater.tflite")
            model_url = urljoin(str(response.url), micro["model"])
            self.assertIn(self.first["run_id"], model_url)
            self.assertEqual(self.client.get(model_url).content, b"first-model")
            self.assertIn("immutable", response.headers["cache-control"])

    def test_history_reports_held_out_verifier_results_from_each_version(self):
        legacy = self.make_version(b"third-model", "2026-11-12T10:00:00+00:00", verifier={
            "recommended_mode": "observe",
            "validation": {"held_out": {
                "genuine_wakes_kept": 145, "genuine_wakes": 151,
                "false_wakes_blocked": 15, "false_wakes": 63,
            }},
        })
        current = self.make_version(b"fourth-model", "2026-11-13T10:00:00+00:00", verifier={
            "recommended_mode": "enforce",
            "validation": {"room_noise": {
                "held_out": {
                    "genuine_wakes_kept": 97, "genuine_wakes": 100,
                    "false_wakes_blocked": 25, "false_wakes": 40,
                },
                "false_block_target": .7,
                "enforce_false_block_minimum": .3,
                "genuine_recall_target": .90,
                "calibration_status": "tradeoff",
                "sound_alikes": {"held_out": {"balanced_block_rate": .625}},
                "young_child_loud": {"held_out": {"genuine_wakes_kept": 0, "genuine_wakes": 0}},
            }},
        })
        failed = self.make_version(b"unused-model", "2026-11-14T10:00:00+00:00", code=1)
        rows = {row["run_id"]: row for row in self.history()}
        older_report = rows[legacy["run_id"]]["wake_verifier"]
        newer_report = rows[current["run_id"]]["wake_verifier"]
        self.assertEqual(older_report["rating"], "Needs more evidence")
        self.assertEqual(newer_report["rating"], "Good")
        self.assertEqual({m["label"]: m["value"] for m in older_report["metrics"]}, {
            "Genuine wakes kept": "145 of 151 (96.0%)",
            "False wakes blocked": "15 of 63 (23.8%)",
            "Verifier cutoff": "-1.629",
        })
        self.assertEqual({m["label"]: m["value"] for m in newer_report["metrics"]}, {
            "Genuine wakes kept in room mixes": "97 of 100 (97.0%)",
            "False wakes blocked in room mixes": "25 of 40 (62.5%)",
            "Young-child wakes kept in loud room mixes": "No eligible clips",
            "Sound-alike blocking across voices and rooms": "62.5%",
            "Genuine-wake retention target": "90.0%",
            "Room false-wake blocking goal": "70.0%",
            "Verifier cutoff": "-1.629",
        })
        self.assertNotIn("enforce", json.dumps(newer_report).lower())
        for run in (self.first, self.second, failed):
            self.assertIsNone(rows[run["run_id"]]["wake_verifier"])

        summary = build_training_summary(
            data_dir=self.data, trained_dir=self.trained, safe_word="hey_tater", phrase="hey tater",
            selected_models=["micro"], outcomes={"micro": 0},
        )
        self.assertEqual(summary["wake_verifier"], newer_report)
        self.assertEqual([model["id"] for model in summary["models"]], ["micro"])

        profile = artifact_path(self.data, "hey_tater", legacy["run_id"], "hey_tater.verifier.json")
        profile.write_bytes(profile.read_bytes().replace(b"145", b"149"))
        rows = {row["run_id"]: row for row in self.history()}
        self.assertIsNone(rows[legacy["run_id"]]["wake_verifier"])
        self.assertEqual(rows[current["run_id"]]["wake_verifier"], newer_report)

    def test_verifier_results_show_quality_and_counts_without_operating_mode(self):
        for number, (kept, blocked, expected) in enumerate(((106, 33, "Good"),
                                                          (106, 32, "Needs attention"),
                                                          (103, 33, "Needs attention")), start=1):
            version = self.make_version(f"near-floor-{number}".encode(), f"2026-11-15T10:0{number}:00+00:00",
                                        verifier={
                "recommended_mode": "observe",
                "validation": {
                    "held_out": {"genuine_wakes": 213, "genuine_wakes_kept": 201,
                                 "false_wakes": 219, "false_wakes_blocked": 73},
                    "room_noise": {
                        "held_out": {"genuine_wakes": 115, "genuine_wakes_kept": kept,
                                     "false_wakes": 112, "false_wakes_blocked": blocked},
                        "genuine_recall_target": .90,
                        "enforce_false_block_minimum": .30,
                        "enforcement_checks": {"independent_rooms": True, "calibration": True,
                                               "held_out": False, "young_children": True},
                    },
                },
            })
            row = next(row for row in self.history() if row["run_id"] == version["run_id"])
            report = row["wake_verifier"]
            self.assertEqual(report["rating"], expected)
            self.assertIn({"label": "False wakes blocked in room mixes",
                           "value": f"{blocked} of 112 ({blocked / 112:.1%})"}, report["metrics"])
            for name in ("observe", "enforce", "operating mode"):
                self.assertNotIn(name, json.dumps(report).lower())
            profile = artifact_path(self.data, "hey_tater", version["run_id"], "hey_tater.verifier.json")
            self.assertEqual(json.loads(profile.read_text())["recommended_mode"], "observe")

    def test_selecting_an_older_version_preserves_datasets_and_other_snapshots(self):
        recordings = self.data / "personal_samples"
        recordings.mkdir()
        sentinel = recordings / "sample.wav"
        sentinel.write_bytes(b"personal-recording")
        response = self.client.post(f'/api/wake_word_library/hey_tater/runs/{self.first["run_id"]}/publish')
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual((self.trained / "hey_tater.tflite").read_bytes(), b"first-model")
        self.assertEqual(sentinel.read_bytes(), b"personal-recording")
        self.assertEqual(artifact_path(self.data, "hey_tater", self.second["run_id"], "hey_tater.tflite").read_bytes(), b"second-model")
        self.assertEqual(published_run_id(self.data, self.trained, "hey_tater"), self.first["run_id"])
        self.assertEqual(len(self.history()), 2)
        stable = self.client.get("/api/trained_wake_words/hey_tater.esphome.json")
        self.assertEqual(self.client.get(urljoin(str(stable.url), stable.json()["model"])).content, b"first-model")

    def test_current_json_stays_on_committed_version_during_a_new_run(self):
        model = self.trained / "hey_tater.tflite"
        model.write_bytes(b"not-yet-committed")
        publish_micro_wake_word(trained_dir=self.trained, safe_word="hey_tater", phrase="hey tater", metadata={"type": "micro", "model": model.name}, model_path=model)
        trainer.STATE["training"]["running"] = True
        stable = self.client.get("/api/trained_wake_words/hey_tater.wake-bundle.json")
        self.assertEqual(stable.status_code, 200)
        url = urljoin(str(stable.url), stable.json()["micro_wake_word"]["model"])
        self.assertIn(self.second["run_id"], url)
        self.assertEqual(self.client.get(url).content, b"second-model")
        rows = self.history()
        self.assertTrue(rows[0]["is_current"])
        library = self.client.get("/api/wake_word_library")
        self.assertEqual(library.status_code, 200, library.text)
        self.assertEqual(library.json()["words"][0]["published_run_id"], self.second["run_id"])
        catalog = self.client.get("/api/trained_wake_words/catalog").json()["wake_words"][0]
        self.assertIn(self.second["run_id"], catalog["model_url"])

    def test_schema_four_boundary_bundle_keeps_bare_filenames_on_both_routes(self):
        version = self.make_version(b"detector", "2026-11-12T10:00:00+00:00", boundary=b"boundary")
        saved = f'/api/wake_word_library/hey_tater/runs/{version["run_id"]}/artifacts/hey_tater.wake-bundle.json'
        expected = json.loads(artifact_path(self.data, "hey_tater", version["run_id"], "hey_tater.wake-bundle.json").read_text())
        for route in ("/api/trained_wake_words/hey_tater.wake-bundle.json", saved):
            with self.subTest(route=route):
                response = self.client.get(route)
                self.assertEqual(response.status_code, 200, response.text)
                bundle = response.json()
                self.assertEqual(bundle, expected)
                self.assertEqual(bundle["schema_version"], 4)
                for section, name, binary in (
                    ("micro_wake_word", "hey_tater.tflite", b"detector"),
                    ("wake_boundary", "hey_tater.boundary.tflite", b"boundary"),
                ):
                    metadata = bundle[section]
                    self.assertEqual(metadata["model"], name)
                    self.assertEqual(metadata["model_sha256"], hashlib.sha256(binary).hexdigest())
                    self.assertEqual(metadata["model_size_bytes"], len(binary))
                    self.assertEqual(self.client.get(urljoin(str(response.url), name)).content, binary)

    def test_published_bundle_serves_exact_detector_boundary_and_verifier_bytes(self):
        version = self.make_version(
            b"detector", "2026-11-14T12:00:00+00:00", boundary=b"boundary",
            verifier={"recommended_mode": "enforce"},
        )
        response = self.client.get("/api/trained_wake_words/hey_tater.wake-bundle.json")
        self.assertEqual(response.status_code, 200, response.text)
        bundle = response.json()
        for key in ("micro_wake_word", "wake_boundary", "wake_verifier"):
            with self.subTest(key=key):
                metadata = bundle[key]
                name = metadata["model"]
                model = self.client.get(urljoin(str(response.url), name))
                self.assertEqual(model.status_code, 200, model.text)
                self.assertEqual(model.content, artifact_path(
                    self.data, "hey_tater", version["run_id"], name,
                ).read_bytes())
                self.assertEqual(len(model.content), metadata["model_size_bytes"])
                self.assertEqual(hashlib.sha256(model.content).hexdigest(), metadata["model_sha256"])
                if key == "wake_verifier":
                    self.assertEqual(model.headers["content-type"], "application/json")
                    self.assertEqual(model.json()["detector_sha256"], bundle["micro_wake_word"]["model_sha256"])

    def test_redirect_pins_detector_and_boundary_during_a_new_publication(self):
        first = self.make_version(b"old-detector", "2026-11-12T10:00:00+00:00", boundary=b"old-boundary")
        responses = []
        for suffix in ("wake-bundle.json", "esphome.json"):
            route = f"/api/trained_wake_words/hey_tater.{suffix}"
            redirect = self.client.get(route, follow_redirects=False)
            self.assertEqual(redirect.status_code, 307)
            self.assertEqual(redirect.headers["cache-control"], "no-store, max-age=0")
            self.assertIn(first["run_id"], redirect.headers["location"])
            responses.append(self.client.get(route))
        self.make_version(b"new-detector", "2026-11-13T10:00:00+00:00", boundary=b"new-boundary")
        for response in responses:
            document = response.json()
            detector = document.get("micro_wake_word", document)
            self.assertEqual(self.client.get(urljoin(str(response.url), detector["model"])).content, b"old-detector")
            if "wake_boundary" in document:
                self.assertEqual(self.client.get(urljoin(str(response.url), document["wake_boundary"]["model"])).content, b"old-boundary")
        latest = self.client.get("/api/trained_wake_words/hey_tater.wake-bundle.json")
        self.assertEqual(self.client.get(urljoin(str(latest.url), latest.json()["wake_boundary"]["model"])).content, b"new-boundary")

    def test_companion_models_also_keep_bare_filenames_in_saved_bundles(self):
        model = self.trained / "hey_tater.oww.onnx"
        model.write_bytes(b"oww")
        publish_open_wake_word(
            trained_dir=self.trained, safe_word="hey_tater", phrase="hey tater", metadata={},
            artifacts={"onnx": {"file": model.name, "sha256": hashlib.sha256(b"oww").hexdigest(), "size_bytes": 3}},
            recommended_threshold=.9, recommended_patience=2,
            recommended_confirmation_threshold=.95, recommended_confirmation_patience=2,
        )
        for architecture in ("cnn", "gru"):
            model = self.trained / f"hey_tater.nww.{architecture}.onnx"
            model.write_bytes(architecture.encode())
            publish_nano_wake_word(
                trained_dir=self.trained, safe_word="hey_tater", phrase="hey tater",
                architecture=architecture, model_path=model, metadata={},
            )
        version = self.make_version(b"detector", "2026-11-12T10:00:00+00:00", boundary=b"boundary")
        response = self.client.get(f'/api/wake_word_library/hey_tater/runs/{version["run_id"]}/artifacts/hey_tater.wake-bundle.json')
        self.assertEqual(response.status_code, 200, response.text)
        bundle = response.json()
        oww = bundle["open_wake_word"]["artifacts"]["onnx"]
        self.assertEqual(oww["file"], "hey_tater.oww.onnx")
        self.assertEqual(self.client.get(urljoin(str(response.url), oww["file"])).content, b"oww")
        for architecture in ("cnn", "gru"):
            model = bundle["nano_wake_word"]["variants"][architecture]["model"]
            self.assertEqual(model, f"hey_tater.nww.{architecture}.onnx")
            self.assertEqual(self.client.get(urljoin(str(response.url), model)).content, architecture.encode())

    def test_direct_cli_publication_still_updates_current_links(self):
        model = self.trained / "hey_tater.tflite"
        model.write_bytes(b"direct-cli-publication")
        publish_micro_wake_word(trained_dir=self.trained, safe_word="hey_tater", phrase="hey tater", metadata={"type": "micro", "model": model.name}, model_path=model)
        self.assertEqual(published_run_id(self.data, self.trained, "hey_tater"), "")
        self.assertFalse(any(row["is_current"] for row in self.history()))
        catalog = self.client.get("/api/trained_wake_words/catalog").json()["wake_words"][0]
        self.assertEqual(self.client.get(catalog["model_url"]).content, b"direct-cli-publication")
        manifest = self.client.get("/api/trained_wake_words/hey_tater.esphome.json").json()
        self.assertEqual(manifest["model"], "hey_tater.tflite")

    def test_auto_training_commits_snapshot_before_notifying_tater(self):
        class CompletedProcess:
            pid = 6543
            returncode = 0
            stdout = io.StringIO("training complete\n")
            def wait(self, timeout=None):
                return 0
        notified = []
        def notify(safe_word):
            rows = self.history()
            self.assertEqual(len(rows), 3)
            self.assertTrue(rows[0]["is_current"])
            self.assertNotEqual(rows[0]["run_id"], self.second["run_id"])
            notified.append(safe_word)
            return {"ok": True, "count": 0}
        options = {"auto_run": True, "train_microwakeword": False, "train_boundary_only": True}
        if "allow_no_personal" in inspect.signature(trainer._run_training_background).parameters:
            options["allow_no_personal"] = True
        with (
            patch.object(trainer.subprocess, "Popen", return_value=CompletedProcess()),
            patch.object(trainer, "_ensure_training_venv", return_value=None, create=True),
            patch.object(trainer, "_ensure_training_datasets", return_value=None, create=True),
            patch.object(trainer, "_notify_tater_satellites", side_effect=notify),
            patch.object(trainer, "_save_auto_train_state_locked"),
            patch.object(trainer, "TRAINING_PROCESS", None),
            patch.object(trainer, "TRAINING_THREAD", None),
            patch.dict(trainer.STATE, {"raw_phrase": "hey tater"}),
            patch.dict(trainer.AUTO_TRAIN_STATE),
            patch.dict(trainer.AUTO_TRAIN_RUNTIME),
        ):
            trainer._run_training_background("hey_tater", "en", **options)
        self.assertEqual(notified, ["hey_tater"])

    def test_failed_run_does_not_replace_current_or_offer_a_publish_action(self):
        failed = self.make_version(b"unused", "2026-11-12T10:00:00+00:00", code=1)
        rows = self.history()
        self.assertEqual(rows[0]["run_id"], failed["run_id"])
        self.assertFalse(rows[0]["restorable"])
        self.assertEqual(rows[0]["json_url"], "")
        self.assertTrue(rows[1]["is_current"])
        response = self.client.post(f'/api/wake_word_library/hey_tater/runs/{failed["run_id"]}/publish')
        self.assertEqual(response.status_code, 400)
        self.assertEqual((self.trained / "hey_tater.tflite").read_bytes(), b"second-model")

    def test_delete_word_requires_confirmation_and_clears_active_session_and_schedule(self):
        route = "/api/wake_word_library/hey_tater"
        archive = self.data / "wake_word_library" / "words" / "hey_tater"
        active_marker = self.data / "wake_word_library" / "active_word.json"
        active_marker.write_text('{"safe_word":"hey_tater"}', encoding="utf-8")
        workspace = self.data / "personal_samples"
        workspace.mkdir()
        (workspace / "test.wav").write_bytes(b"recording")
        other = self.trained / "hey_tater_other.tflite"
        other.write_bytes(b"other")
        with patch.object(trainer, "COMMUNITY_TRAINING_LOCK", self.data / "training.lock"), \
                patch.object(trainer, "AUTO_TRAIN_CONFIG_FILE", self.data / "auto-config.json"), \
                patch.object(trainer, "AUTO_TRAIN_STATE_FILE", self.data / "auto-state.json"), \
                patch.dict(trainer.AUTO_TRAIN_CONFIG, {"enabled": True, "wake_phrase": "hey tater"}), \
                patch.dict(trainer.AUTO_TRAIN_STATE), patch.dict(trainer.AUTO_TRAIN_RUNTIME), \
                patch.dict(trainer.STATE, {"safe_word": "hey_tater", "raw_phrase": "hey tater",
                                           "training": {"running": False, "safe_word": "hey_tater"}}):
            response = self.client.request("DELETE", route, json={"confirmation": "wrong"})
            self.assertEqual(response.status_code, 400, response.text)
            self.assertTrue(archive.exists())
            trainer.STATE["training"]["running"] = True
            response = self.client.request("DELETE", route, json={"confirmation": "hey tater"})
            self.assertEqual(response.status_code, 409, response.text)
            self.assertTrue(archive.exists())
            trainer.STATE["training"]["running"] = False
            response = self.client.request("DELETE", route, json={"confirmation": "hey tater"})
            self.assertEqual(response.status_code, 200, response.text)
            self.assertIsNone(trainer.STATE["safe_word"])
            self.assertFalse(trainer.AUTO_TRAIN_CONFIG["enabled"])
            self.assertEqual(trainer.AUTO_TRAIN_CONFIG["wake_phrase"], "")
        self.assertFalse(workspace.exists())
        self.assertFalse(active_marker.exists())
        self.assertFalse(archive.exists())
        self.assertTrue(other.exists())
        self.assertEqual(self.client.get("/api/wake_word_library").json()["words"], [])
        self.assertEqual(self.client.get(f"{route}/runs/{self.first['run_id']}/artifacts/hey_tater.tflite").status_code, 404)

    def test_delete_stopped_run_preserves_recordings_and_current_publication(self):
        stopped = self.make_version(b"unused", "2026-11-12T10:00:00+00:00", code=-15)
        recordings = self.data / "personal_samples"
        recordings.mkdir()
        sample = recordings / "sample.wav"
        sample.write_bytes(b"personal-recording")
        route = f'/api/wake_word_library/hey_tater/runs/{stopped["run_id"]}'
        snapshot = self.data / "wake_word_library" / "words" / "hey_tater" / "runs" / stopped["run_id"]
        self.assertTrue(snapshot.is_dir())

        response = self.client.delete(route)
        self.assertEqual(response.status_code, 200, response.text)
        self.assertTrue(response.json()["files_removed"])
        self.assertFalse(snapshot.exists())
        self.assertEqual(self.client.get(f"{route}/artifacts/hey_tater.tflite").status_code, 404)
        self.assertEqual(sample.read_bytes(), b"personal-recording")
        self.assertEqual([row["run_id"] for row in self.history()], [self.second["run_id"], self.first["run_id"]])
        stable = self.client.get("/api/trained_wake_words/hey_tater.esphome.json")
        self.assertEqual(self.client.get(urljoin(str(stable.url), stable.json()["model"])).content, b"second-model")

    def test_delete_old_successful_version_preserves_version_numbers_and_ids(self):
        self.assertEqual(self.client.delete(f'/api/wake_word_library/hey_tater/runs/{self.first["run_id"]}').status_code, 200)
        self.assertEqual([row["version"] for row in self.history()], [2])
        future = self.make_version(b"next-model", "2026-11-12T10:00:00+00:00")
        self.assertEqual([row["version"] for row in self.history()], [3, 2])
        self.assertEqual(self.history()[0]["run_id"], future["run_id"])
        reused_stamp = self.make_version(b"unused", self.first["completed_at"], code=-15)
        self.assertNotEqual(reused_stamp["run_id"], self.first["run_id"])
        self.assertEqual(self.client.get(f'/api/wake_word_library/hey_tater/runs/{self.first["run_id"]}/artifacts/hey_tater.tflite').status_code, 404)

    def test_delete_rejects_current_running_and_missing_versions(self):
        base = "/api/wake_word_library/hey_tater/runs"
        response = self.client.delete(f'{base}/{self.second["run_id"]}')
        self.assertEqual(response.status_code, 409)
        self.assertIn("current", response.json()["error"])
        self.assertEqual(self.client.delete(f"{base}/missing").status_code, 404)
        trainer.STATE["training"]["running"] = True
        response = self.client.delete(f'{base}/{self.first["run_id"]}')
        self.assertEqual(response.status_code, 409)
        self.assertIn("training", response.json()["error"])
        self.assertEqual([row["version"] for row in self.history()], [2, 1])

    def test_delete_will_not_follow_a_run_directory_symlink(self):
        root = self.data / "wake_word_library" / "words" / "hey_tater" / "runs"
        alias = root / "alias"
        alias.symlink_to(root / self.second["run_id"], target_is_directory=True)
        response = self.client.delete("/api/wake_word_library/hey_tater/runs/alias")
        self.assertEqual(response.status_code, 400, response.text)
        self.assertEqual(artifact_path(self.data, "hey_tater", self.second["run_id"], "hey_tater.tflite").read_bytes(), b"second-model")

    def test_missing_or_corrupted_models_are_rejected_before_any_file_changes(self):
        snapshot = artifact_path(self.data, "hey_tater", self.first["run_id"], "hey_tater.tflite")
        snapshot.write_bytes(b"corrupted")
        response = self.client.post(f'/api/wake_word_library/hey_tater/runs/{self.first["run_id"]}/publish')
        self.assertEqual(response.status_code, 400, response.text)
        self.assertIn("checksum", response.json()["error"])
        self.assertEqual((self.trained / "hey_tater.tflite").read_bytes(), b"second-model")
        snapshot.unlink()
        with self.assertRaises(FileNotFoundError):
            validate_version(self.data, "hey_tater", self.first["run_id"])

    def test_failed_publication_rolls_back_every_replaced_file(self):
        original_replace = os.replace
        failed = False
        def fail_manifest_once(source, target):
            nonlocal failed
            if not failed and Path(source).parent.name == "stage" and str(target).endswith(".wake-bundle.json"):
                failed = True
                raise OSError("simulated disk failure")
            return original_replace(source, target)
        before = {path.name: path.read_bytes() for path in self.trained.iterdir() if path.is_file()}
        with patch("wake_word_versions.os.replace", side_effect=fail_manifest_once):
            with self.assertRaises(OSError):
                publish_version(self.data, self.trained, "hey_tater", self.first["run_id"])
        self.assertEqual(before, {path.name: path.read_bytes() for path in self.trained.iterdir() if path.is_file()})
        self.assertEqual(published_run_id(self.data, self.trained, "hey_tater"), self.second["run_id"])

    def test_publish_is_blocked_during_training(self):
        trainer.STATE["training"]["running"] = True
        response = self.client.post(f'/api/wake_word_library/hey_tater/runs/{self.first["run_id"]}/publish')
        self.assertEqual(response.status_code, 409)
        self.assertEqual((self.trained / "hey_tater.tflite").read_bytes(), b"second-model")

    def test_path_traversal_and_symlink_escapes_are_rejected(self):
        for word, run_id, filename in (("../hey_tater", self.first["run_id"], "hey_tater.tflite"), ("hey_tater", "..", "hey_tater.tflite"), ("hey_tater", self.first["run_id"], "../private.json")):
            with self.assertRaises(ValueError):
                artifact_path(self.data, word, run_id, filename)
        snapshot = artifact_path(self.data, "hey_tater", self.first["run_id"], "hey_tater.tflite")
        snapshot.unlink()
        snapshot.symlink_to(self.trained / "hey_tater.tflite")
        with self.assertRaises(ValueError):
            artifact_path(self.data, "hey_tater", self.first["run_id"], "hey_tater.tflite")


if __name__ == "__main__":
    unittest.main()
