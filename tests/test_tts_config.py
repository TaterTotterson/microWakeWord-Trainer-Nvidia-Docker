from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from tts_config import (
    ENGINE_MOSS,
    ENGINE_POCKET,
    ENGINE_OMNIVOICE,
    ENGINE_PIPER,
    ENGINE_QWEN3,
    distribute_samples,
    engines_for_language,
    language_for_engine,
    normalize_english_accent,
    normalize_reject_phrases,
    watcher_reject_phrases,
    normalize_tts_mode,
    quality_for_engines,
)


class TtsConfigTests(unittest.TestCase):
    def test_reject_phrase_limit_excludes_target_and_duplicates(self):
        saved = ["Hey Later", "hey  later", "hey tater", "day tater", "Ray Tater", "okay tater"]
        self.assertEqual(normalize_reject_phrases(saved, target_phrase="Hey Tater"),
                         ["Hey Later", "day tater", "Ray Tater"])

    def test_watcher_caps_legacy_saved_rejects_for_companion_models(self):
        with tempfile.TemporaryDirectory() as directory:
            data_dir = Path(directory)
            root = data_dir / "work" / "generated_negative_samples"
            root.mkdir(parents=True)
            (root / ".generation_manifest.json").write_text(json.dumps({
                "signature": {
                    "target_phrase": "hey tater",
                    "phrases": ["hey later", "hey gator", "day tater", "hey waiter", "ray tater"],
                }
            }))
            self.assertEqual(watcher_reject_phrases(data_dir, "Hey Tater", {"MWW_AUTO_REJECT_PHRASES": "1"}),
                             ["hey later", "hey gator", "day tater"])

    def test_recommended_languages_use_all_modern_engines(self) -> None:
        self.assertEqual(
            engines_for_language("en", "hybrid"),
            [ENGINE_QWEN3, ENGINE_POCKET],
        )
        self.assertEqual(
            quality_for_engines(engines_for_language("fr", "hybrid")),
            "recommended",
        )

    def test_retired_provider_languages_have_no_modern_route(self) -> None:
        self.assertEqual(engines_for_language("zu", "hybrid"), [])
        self.assertEqual(quality_for_engines([ENGINE_OMNIVOICE]), "experimental")

    def test_hybrid_and_legacy_modes_require_available_piper(self) -> None:
        self.assertEqual(
            engines_for_language("en", "hybrid", piper_available=True),
            [ENGINE_QWEN3, ENGINE_POCKET, ENGINE_PIPER],
        )
        self.assertEqual(engines_for_language("en", "piper"), [])
        self.assertEqual(
            engines_for_language("en", "piper", piper_available=True),
            [ENGINE_PIPER],
        )

    def test_sample_distribution_is_exact_and_deterministic(self) -> None:
        self.assertEqual(
            distribute_samples(10, [ENGINE_OMNIVOICE, ENGINE_QWEN3, ENGINE_MOSS]),
            {ENGINE_OMNIVOICE: 4, ENGINE_QWEN3: 3, ENGINE_MOSS: 3},
        )
        self.assertEqual(sum(distribute_samples(50000, ["a", "b", "c"]).values()), 50000)

    def test_invalid_mode_falls_back_to_hybrid_route(self) -> None:
        self.assertEqual(normalize_tts_mode("unknown"), "hybrid")

    def test_english_accent_aliases_and_non_english_fallback(self) -> None:
        self.assertEqual(normalize_english_accent("Australia", "en"), "australian")
        self.assertEqual(normalize_english_accent("new-zealand", "en_US"), "new_zealand")
        self.assertEqual(normalize_english_accent("unknown", "en"), "mixed")
        self.assertEqual(normalize_english_accent("australian", "fr"), "mixed")

    def test_common_language_aliases_use_model_catalog_ids(self) -> None:
        self.assertEqual(language_for_engine(ENGINE_OMNIVOICE, "ar"), "arb")
        self.assertEqual(language_for_engine(ENGINE_OMNIVOICE, "ne"), "npi")
        self.assertEqual(language_for_engine(ENGINE_MOSS, "ar"), "ar")


if __name__ == "__main__":
    unittest.main()
