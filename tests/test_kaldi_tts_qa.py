import importlib.util
from pathlib import Path
from types import SimpleNamespace
import unittest

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = "scripts_macos" if (ROOT / "scripts_macos").is_dir() else "cli"
spec = importlib.util.spec_from_file_location("kaldi_tts_qa", ROOT / PACKAGE / "kaldi_tts_qa.py")
qa = importlib.util.module_from_spec(spec)
spec.loader.exec_module(qa)


class KaldiTTSQATests(unittest.TestCase):
    def test_uses_the_supplied_english_wake_phrase(self):
        self.assertEqual(qa.target_words("Orbit", "en"), ("orbit",))
        self.assertEqual(qa.target_words("Okay, Jarvis!", "en-US"), ("okay", "jarvis"))
        self.assertEqual(qa.target_words("Hola Nube", "es"), ())
        self.assertEqual(qa.target_words("42", "en"), ())

    def test_rejects_two_instances_of_the_configured_phrase(self):
        target = ("okay", "orbit")
        alignment = [("okay", 0.0, .15), ("orbit", .15, .42)]
        self.assertEqual(
            qa.verdict(target, target * 2, (40, 47, 38), alignment, alignment),
            (False, "repeated_phrase", "okay orbit okay orbit"),
        )
        self.assertEqual(
            qa.verdict(target, target, (40, 47, 40), alignment, alignment),
            (True, "accepted", "okay orbit"),
        )

    def test_uncertain_or_incomplete_alignments_do_not_recover_clips(self):
        target = ("orbit",)
        alignment = [("orbit", .03, .45)]
        self.assertIsNone(qa.verdict(target, target, (40, 40, 40), alignment, alignment))
        self.assertIsNone(qa.verdict(target, ("order",), (40, 47, 39), alignment, alignment))
        self.assertIsNone(qa.verdict(target, target, (40, 47, 40), [], alignment))
        extra_speech = [*alignment, ("f_t", .45, .60)]
        self.assertIsNone(qa.verdict(target, target, (40, 47, 40), alignment, extra_speech))

    def test_only_trailing_speech_triggers_the_additional_repeat_check(self):
        target = ("okay", "orbit")
        phrase = [("okay", .15, .30), ("orbit", .30, .60)]
        self.assertIsNone(qa.trailing_speech_start(target, phrase))
        self.assertIsNone(qa.trailing_speech_start(target, [("f_oʊ", 0, .15), *phrase]))
        self.assertIsNone(qa.trailing_speech_start(target, [*phrase, ("f_t", .6, .66)]))
        self.assertEqual(qa.trailing_speech_start(target, [*phrase, ("f_oʊ", .72, 1.14)]), .60)

    def test_spelling_recovery_preserves_onset_and_ending(self):
        pronunciations = {"nio": ("n", "i", "oʊ"), "nioh": ("n", "ɪ", "oʊ"),
                          "neil": ("n", "i", "l"), "leo": ("l", "i", "oʊ")}
        checker = qa.PhraseQA.__new__(qa.PhraseQA)
        checker.target = ("neo",)
        checker.words = {"neo": ("n ˈi oʊ",)}
        checker.phonemizer = SimpleNamespace(tokens=pronunciations.__getitem__)
        checker.phoneme_cache = {}
        self.assertTrue(checker.confirms_spelling("Nio"))
        self.assertTrue(checker.confirms_spelling("Nioh!"))
        self.assertFalse(checker.confirms_spelling("Neil"))
        self.assertFalse(checker.confirms_spelling("Leo"))
        self.assertFalse(checker.confirms_spelling("Neo Neo"))


if __name__ == "__main__":
    unittest.main()
