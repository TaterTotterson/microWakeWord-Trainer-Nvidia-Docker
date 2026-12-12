# Generated-speech quality checks

The Trainer uses the full Rhasspy U.S. English Kaldi model for a pronunciation check on generated English recordings. It checks for repeated openings and full phrases with separate grammars. The acoustic filters handle static and silence and also cover languages outside the English Kaldi profile.

The first English generation run downloads and caches a CPU Kaldi runtime and the original Rhasspy acoustic model. Local, watcher and community jobs share these files through the Trainer's model cache. The check runs on the Trainer and adds no requirements to satellites.

- The [Rhasspy English acoustic model](https://github.com/rhasspy/en-us_kaldi-rhasspy) is MIT licensed. See [LICENSE-Rhasspy.txt](LICENSE-Rhasspy.txt) and [PRONUNCIATION-SOURCE.md](PRONUNCIATION-SOURCE.md).
- The target, competing and filler graph recipe in `kaldi_tts_qa.py` is adapted from [Voice Incubator's Kaldi verifier](https://github.com/OHF-Voice/voice-incubator/tree/d5be69dd2ae0339c64adb59a955f3ba9b3537c01/wyoming_wake_kaldi) under the [Apache 2.0 license](LICENSE-Kaldi-QA.txt). The Trainer adds paths for repeated phrases and openings, along with batch decoding.
