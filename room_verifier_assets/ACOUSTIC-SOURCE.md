# Acoustic model provenance

The shared wake-verifier acoustic model derives from Michael Hansen and Rhasspy's
MIT-licensed U.S. English Kaldi nnet3 model, distributed as the
`en_US-rhasspy` model for Voice Incubator. The Tater verifier development
compressed its acoustic network and converted it to signed int8 TensorFlow
Lite. [Rhasspy U.S. English Kaldi profile](https://github.com/rhasspy/en-us_kaldi-rhasspy) · [Retained Rhasspy MIT license](LICENSE-Rhasspy.txt)

- `acoustic.tflite` contains the compressed Rhasspy acoustic network.
- `adapter.bin` contains the speaker-adaptation coefficients fitted and
  quantized for the Tater verifier.
- `frontend.npz` contains the Trainer's audio feature tables, normalization
  values, adapter scales and offsets, and phoneme mappings.

The SHA-256 of the acoustic model bytes followed by the adapter bytes is
`0a0073b52e073fc6791cea572c73fe6bf7e84c450153682ce800fddf277660cc`.

The Trainer reuses these assets for each supported English wake phrase and
fits a separate verifier profile for the wake bundle. See the
[pronunciation dictionary provenance and upstream notices](PRONUNCIATION-SOURCE.md).
