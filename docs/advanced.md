# Advanced trainer guide

[Back to the README](../README.md)

Detailed recording, training, model-file, and development reference. Run shell
commands from the repository root unless a section says otherwise.

## Balanced English voices on NVIDIA

English Piper + Pocket / hybrid generation targets **25% younger children, 25% older
children, 10% teenagers, and 40% adults**, counted after quality checks. The first
run downloads pinned JIBO Kids and SpeechOcean762 releases (about 3 GB) and curates
complete, transcript-paired voice references. Both audio releases list CC BY 4.0;
checksums, transcripts, attribution, and selected clips stay in `/data/child-voices/`.
This shared cache is reused across wake phrases and excluded from Docker builds.
Use **Data & storage → Child voice reference datasets** to remove it when needed.

JIBO supplies younger children using released child-utterance timestamps in the
explanation tasks; its 4–7 band is approximate and grade based. SpeechOcean uses
released speaker ages and supplies English recordings from Mandarin speakers.
Up to three usable references per speaker are retained. These recordings condition
voice cloning; original recordings are never labelled as positives for a custom
wake phrase. Sources: [JIBO Kids](https://zenodo.org/records/19604408) and
[SpeechOcean762](https://openslr.org/101/).

Qwen Base uses CUDA and Pocket TTS uses CPU to clone references.
Qwen VoiceDesign adds requested child/teen voices, targeting about 20% of those
age groups. Multiple references, seeds, engines, speed changes of 0.94–1.06, and
occasional pitch changes of +/-0.6 semitones add variation. Each final candidate
gets acoustic and phrase checks after the transformations. Whisper uses CUDA when
available, with CPU fallback; voice-activity and waveform checks also do CPU work.
The log identifies the Whisper device and reports checking progress.

Rejected clips are replaced within the same age group, with at most 18 refill
rounds per group. Adult clips cannot fill a missing child quota. An unsuccessful
generation leaves the previous accepted corpus in place. Age labels describe
reference metadata or requested synthetic ages; generated age is not independently
verified, and performance still needs testing with real child recordings.

Generated positives, near-miss negatives, and boundary examples retain speaker
metadata. MicroWakeWord keeps each source speaker in one training, validation,
or test split, including clones by different engines. Boundary tails use the same
split, and Piper's unlabelled catalog stays in training. The OWW/NWW companion
trainers retain their existing split behavior; their scores do not establish a
speaker-disjoint child evaluation.

Inspect or prepare references without loading TTS models:

```bash
python3 /root/mww-scripts/cli/child_voice_data.py --data-dir /data --status
python3 /root/mww-scripts/cli/child_voice_data.py --data-dir /data
```

Preview the mix without downloading datasets or models:

```bash
python3 /root/mww-scripts/cli/tts_generate_samples.py "hey tater" \
  --data-dir /data --output-dir /data/work/child-voice-smoke --samples 40 --dry-run
```

Remove `--dry-run` to generate a pilot on NVIDIA hardware. Set
`MWW_CHILD_VOICE_MIX=off` before starting the server or use
`train_wake_word --child-voice-mix=off "hey tater"` to disable age quotas.
Non-English generation uses the available Qwen/Pocket/Piper route; Piper-only remains unchanged.
Cache signatures include the age policy, and existing MicroWakeWord feature
caches rebuild once to apply the speaker splits.

## Captured Audio Workflow

To collect samples from a sat, point its trainer feedback setting at this app. Tater Native satellites use their settings in Tater or the Home Assistant bridge. Audio uploads do not require the optional auto-training link. Older ESPHome satellites can still use their device entities.

For Tater Native satellites, enable trainer feedback in Tater:

- `Send Good Wakes To Trainer` toggles upload of confirmed wake-word triggers.
- `Send Close Misses To Trainer` toggles upload of near misses.
- `Trainer App URL` sets the trainer address, for example `http://trainer.local:8789` or `http://<trainer-ip>:8789`.

For older ESPHome firmware, the equivalent capture setup is exposed as device entities:

- `Capture Wake Audio` toggles upload of wake-word triggers.
- `Capture Close Misses` toggles upload of near misses.
- `Trainer App URL` sets the trainer address, for example `http://<trainer-ip>:8789`.

Satellites send raw captured audio to:

```text
/api/upload_captured_audio_raw
```

Keep the training app running and reachable at the `Trainer App URL` while capture is enabled. The sats upload clips live; if the app is stopped or the URL is wrong, captured audio will not be saved.

In **Captures**:

- play each clip from the inbox
- choose **Add positive** for good wake-word clips
- choose **Mark negative** for false triggers
- discard clips that should not be used

Approved clips move into:

```text
/data/personal_samples/
```

False wakes move into:

```text
/data/negative_samples/
```

Captured audio is boosted for easier playback in the UI, then kept in the correct training format.

## Samples

The `Samples` tab is the sample library.

- `Personal` samples are positive examples of the wake word.
- `Negative` samples are reviewed false wakes or hard negatives.
- Both can be played back and removed one at a time.
- Manual upload is available here as an optional seed path.

Accepted manual upload formats include:

- WAV
- MP3
- M4A
- FLAC
- OGG
- AAC
- OPUS
- WEBM

Uploads are validated or converted with `ffmpeg` into:

```text
16 kHz / mono / 16-bit PCM WAV
```

Starting a new session does not clear samples. Use the clear buttons in `Samples` if you want to remove saved personal or negative clips.

## Training Flow

1. On `Start`, choose `Create a wake word`, or open a saved word to review results and JSON links without starting a session.
2. For a new word, enter the phrase, language, English accent, and voice-generation source. `System preview` checks pronunciation with the system voice.
3. Add or review personal recordings and negatives. Upload, playback, trimming, VAD, restore, and bulk import remain available in the sample manager.
4. Select any combination of `MicroWakeWord`, `openWakeWord`, `NanoWakeWord · CNN`, and `NanoWakeWord · GRU`, plus optional phrases to reject. Recovery actions are under `Additional training actions`.
5. Review the configuration and click `Start training`. The `Training` page shows the current stage and logs; training continues while you browse.
6. Open the completed word for its measured validation results and JSON links. For an existing phrase, `Train a new version` reuses its saved data.

Personal samples are optional. Training can run with zero personal samples after confirmation, using generated TTS samples and the stock negative datasets.

### Saved words, cached datasets, and model history

Every phrase started in the Trainer is added to the **Saved wake words** library. Switching to another saved word moves that word's personal samples, reviewed negatives, generated TTS corpus, augmented features, boundary examples, and retained training workspace back into the active paths. The previous word is archived under `/data/wake_word_library/words/<safe_word>/assets/`, so selecting a different phrase no longer discards or overwrites its expensive data.

Each completed run also creates an immutable snapshot under `/data/wake_word_library/words/<safe_word>/runs/`. The **Wake Words** tab shows the run history, selected engines, recall/false-trigger metrics, thresholds, and quality rating so multiple attempts can be compared and open any saved version for its own bundle JSON and ESPHome JSON URLs. These version-specific links keep referencing that version’s model bytes. `Use v… as current` validates the saved artifacts and changes the current publication without deleting recordings, caches, or other versions. The stable published JSON URL follows the selected current version and remains on the committed snapshot while another run trains. Failed attempts remain in history and cannot replace the current publication. Publish through Tater separately when satellites should switch to the selected version.

After a word has at least one detector bundle, **Retrain boundary only** rebuilds and calibrates only the wake-end model. It preserves MWW, OWW, and NWW detector weights and reuses the saved word's cached corpus and features. From the CLI, use:

```bash
train_wake_word --data-dir /data --boundary-only "hey tater"
```

Published bundles and ESPHome manifests retain bare sibling artifact filenames,
including the boundary model. Stable JSON links issue a non-cacheable HTTP 307
redirect to the selected immutable run, so consumers resolve every model against
that same run. This preserves the Home Assistant and Echo filename contract
without mixing model versions during a download. Existing saved models do not
need retraining for this publishing fix.

Boundary-only mode requires the retained detector training config from an earlier full MicroWakeWord run.

Reviewed negative samples are converted into `/data/work/reviewed_negative_features/` and inserted into the training YAML as a hard-negative feature set when present.

The first OWW or NWW run downloads its separate trainer stack and caches it for later runs. NanoWakeWord reuses the direct-generated positive TTS corpus under `/data/work/wake_word_samples`, then adds personal positives, reviewed negatives, and its own adversarial negatives and held-out validation clips. CNN is the lightweight default architecture; GRU can be selected alone or alongside CNN. The streaming gate automatically calibrates threshold and consecutive-hit patience, and the validated policy is stored with each model in the bundle. Each successful stage updates only its section of the canonical Tater bundle while removing obsolete NWW architectures.

On RTX 50-series / Blackwell GPUs, the Blackwell Docker image keeps sample generation and augmentation in the normal Python 3.12 trainer environment, then runs only the TensorFlow training/export stage in `/data/.venv-blackwell` with Python 3.13 and the Blackwell-native TensorFlow wheel.

Immediately before TensorFlow starts, the trainer adds every pip-installed NVIDIA runtime library from the selected training environment—including cuSolver, cuSPARSE, cuFFT, and nvJitLink—to the child process library path. A GPU preflight prints the number of TensorFlow devices it registered, so a visible NVIDIA GPU cannot fall back to CPU without an explicit warning in the training log.

## Auto Training

`Auto Training` is an opt-in sample-review and retraining loop. It is disabled until you enter the exact wake phrase and enable it.

For each new wake-trigger clip sent to the trainer:

1. The selected local STT engine transcribes the audio.
2. If the transcript contains the configured wake phrase, the clip stays in `Captured Audio` for manual review by default.
3. If speech was transcribed but the wake phrase is absent, the clip moves to `/data/negative_samples/` as an auto-reviewed hard negative.
4. Empty transcripts, VAD-blocked captures, and captures for another wake word stay out of the automatic negative path.

Two optional cleanup rules are available:

- `Delete confirmed good wakes` removes normal wake-trigger clips after STT confirms the configured phrase.
- `Promote confirmed close misses` checks close misses that passed VAD and moves them to the personal positive samples only when STT confirms the configured phrase.

A close miss with an empty transcript or without the configured phrase stays in `Captured Audio`; it is never turned into a negative automatically. Saving Auto Training settings also scans existing eligible captures. Enabling close-miss promotion reviews previous unreviewed close misses, while enabling cleanup removes previously confirmed good wakes without transcribing them a second time.

Auto Training exposes only an engine selector. Faster Whisper is the recommended default and uses CUDA with `float16` when CTranslate2 can see an NVIDIA GPU, with a CPU `int8` fallback. The trainer manages `small.en` for English and `small` for other languages. Parakeet ONNX uses the managed INT8 `nemo-parakeet-tdt-0.6b-v3` model with CUDA and CPU fallback. Downloaded STT models are cached in `/data/auto_train_models/`.

Scheduled training runs only after the configured number of new automatic negatives has accumulated. A successful run securely publishes the trained wake-word name and JSON URL to the linked Tater instance. Tater saves it as the global satellite wake word and pushes the updated setting to every connected satellite, so no satellite firmware change is required.

The `Trainer public URL` must be reachable from the satellites. With the documented `--network host` command, the trainer can normally use the LAN address from the browser request or host network. If you open the UI as `http://localhost:8789`, enter a value such as `http://192.168.1.50:8789`, or start the container with `REC_PUBLIC_BASE_URL` set to that value. When using Docker bridge networking, always set this URL to the published host address; a container bridge address is not satellite-reachable.

The default Tater URL, `http://127.0.0.1:8501`, assumes the documented host networking. Change it to a container-reachable Tater address if you use another Docker network. Click `Link Tater` and enter the short-lived code shown in Tater Voice Settings; the resulting trainer-specific link credential is stored in `/data/auto_train_config.json` with owner-only permissions.

The auto-training link is optional. Local review and training can be used without pairing; disable automatic activation if you are not linking a controller. For Home Assistant pairing and shared wake-profile behavior, see the [bridge guide](https://github.com/TaterTotterson/Tater-Home-Assistant-Satellites/blob/main/docs/user-guide.md#link-the-wake-word-trainer).

## Language Support

The language picker lists Qwen3-TTS, Pocket TTS, and available Piper voices.

- Qwen3-TTS supports Chinese, English, Japanese, Korean, German, French, Russian, Portuguese, Spanish, and Italian.
- Pocket TTS 4.0.1 clones references for English, French, German, Italian, Portuguese, and Spanish. The English balanced mix uses the JIBO/SpeechOcean pool; other languages use accepted Qwen/Piper carriers.
- OmniVoice and MOSS are retired from generation, including refill and recovery attempts. Their cached environments remain visible under data cleanup.
- Qwen VoiceDesign creates fresh voice conditions; Qwen Base and Pocket clone reference speakers. Variations retain the source speaker identity and split. Pocket caches reference states by audio content and language.
- Final balanced clips still pass acoustic, VAD, and Whisper phrase checks after pitch/tempo changes. Missing child quotas are refilled within the same age group.

Pocket runs on CPU with two threads by default (`MWW_POCKET_THREADS` overrides this); Qwen uses CUDA. Separate environments keep Pocket's NumPy/PyTorch packages away from TensorFlow training. Models download into the selected data folder on first use.

Pocket cloning requires access to [kyutai/pocket-tts](https://huggingface.co/kyutai/pocket-tts). Accept the model conditions and provide `HF_TOKEN` or an existing Hugging Face login. The trainer preserves an existing login path while keeping model downloads in its own cache. A model without cloning support fails explicitly; it cannot silently replace a child reference with an adult preset.

Pocket setup runs inside the container. On **Start**, choose **Open Pocket agreement** (or **More → Pocket setup**), accept the agreement with your Hugging Face account, then choose **Connect Hugging Face**. Open the displayed sign-in URL on any device and approve its pairing code. The container saves the login and verified model in the mounted `/data` folder, so both survive container replacements. Explicit `HF_TOKEN` or `HF_TOKEN_PATH` settings remain supported. The top card disappears after setup is ready; **More → Pocket setup** remains available from every page.

For command-line pairing inside an existing container:

```bash
docker exec -it wakeword-trainer /root/mww-scripts/cli/setup_pocket
```

Add `--check` to reuse a connected account and download/verify the model, or `--language=fr` (also `en`, `de`, `it`, `pt`, `es`) for another Pocket language. The container runs the pairing worker; only the Hugging Face approval page opens in your browser. No browser is installed in the container.

`Qwen + Pocket + Piper` retains all three providers. `Piper + Pocket · lightweight cloning` replaces `Modern only`: Pocket handles child/teen reference cloning, while Piper and Pocket contribute adult voices. It never installs, loads, or falls back to Qwen. Pocket cloning access is checked before generating a new corpus, and matching completed corpora are reused without loading the model. `Piper only` preserves the legacy adult-voice route. Legacy `modern` settings migrate to `piper_pocket`; their old Qwen/Pocket corpus is regenerated once for the changed provider mix. Languages formerly supplied only by OmniVoice/MOSS now require Piper; the picker reflects the available route. The provider-policy change invalidates old modern corpora and derived features while retaining reusable reference datasets and model downloads.

Reference-audio QA uses eight CPU workers on Apple Silicon Macs with at least
24 CPU cores, capped at 24 compute threads in total. Other CPUs use up to four
workers as their core count allows; CUDA keeps one worker by default. Each worker
has a separate VAD instance, with the same Whisper model, decoding options, and safety limits.
`MWW_TTS_QA_WORKERS=1` restores serial checking. A running check keeps its original
settings; later batches pick up an updated checker without restarting training.

## Automatic false-wake refinement

Full MicroWakeWord runs enable one bounded hard-negative mining pass. The first
pass scans existing prepared AudioSet, FMA, and CHiME WAVs, using the trained
candidate to locate false-trigger excerpts. Only confidently transcribed speech
that does not contain the wake phrase or a close transcription is accepted.
Uncertain/empty transcriptions are discarded, and raw source paths, timestamps,
scores, transcripts, and checksums are kept for auditing. This is conservative
label checking, not a guarantee that speech recognition is infallible.

The default limits are two hours of scanned audio, ten minutes of scanning wall
time, 256 candidates, 128 accepted clips (at most two per source file), and one
4,000-step refinement at a lower learning rate. Verification and refinement also
have timeouts. Fewer than 16 accepted clips skips the extra training pass. A baseline with
at least 90% validation recall and no observed validation false wakes also skips
extra training; verified examples remain cached for the next ordinary run.
Only the additional negative features are built; positive TTS and augmented
feature caches remain reusable. This pass applies to MWW, not OWW/NWW. When existing low-recall recovery is
needed, mining only collects the cache; the existing corrective pass runs instead
of an additional mining refinement, so two extra training rounds are not stacked.

Mined clips are training-only. Both models are compared on the same validation
positives, ambient recordings, and explicit hard negatives. A refined model is
selected only if a measured false-wake metric improves, none of those false-wake
metrics worsen, and aggregate recall falls by no more than 0.5 percentage points.
When speaker metadata is available, up to 50 clean validation clips per age group
are checked too; a decline exceeding one percentage point retains the baseline.
Testing data cannot authorize candidate replacement. Failure retains the base model.

Threshold calibration now includes held-out generated near-miss and reviewed
negative features (up to 256 from each source). Per-clip false accepts on these
selected examples are reported separately from ambient false accepts per hour.
Calibration preserves recall before choosing false-accept tiers, so a threshold
that disables wake detection cannot win merely by producing zero false accepts.
Boundary-only training does not run mining.

Calibration, mining, and age-group checks start each independent recording with
a fresh TFLite interpreter, including its internal resource state. Streaming
chunks within one recording retain state. The reset-policy change invalidates
older calibration and mining caches; generated TTS and positive features are reused.

Verified negatives and features are cached per wake word under
`mined_hard_negatives` in its training workspace. Unchanged source inventory,
phrase, language, and mining policy reuse them in ordinary training; no repeated
scan/refinement is performed. A changed base model alone does not invalidate
this data cache. Use **Data & storage → Automatically mined hard negatives** to
clear the cache for a fresh scan. Available overrides:

- `MWW_HARD_NEGATIVE_MINING=0` disables mining and its cached feature provider.
- `MWW_MINING_MAX_HOURS` defaults to `2`.
- `MWW_MINING_MAX_SCAN_SECONDS` defaults to `600`.
- `MWW_MINING_STEPS` defaults to `4000`.

The existing background library also supports augmentation; it is not a new,
independent final benchmark. Improvement on this validation data does not promise
a particular reduction in live false wakes. An untouched replay set remains a
useful separate follow-up.

## Dataset Behavior

The first training run downloads and prepares missing training assets into `/data`, including:

- isolated Python environments for each selected modern TTS engine
- selected TTS model weights and the direct generated corpus
- additional language-specific Piper voices when Piper + Pocket, hybrid, or legacy Piper mode is selected
- negative datasets and background data
- the Python training environment
- generated samples and augmented feature caches

The two modern engines use separate environments under `/data/tts-envs/`; their required PyTorch and Transformers versions conflict with one another and with the trainer environment. Model weights can require many gigabytes, so allow extra disk space and time on the first run. After the assets are prepared, later runs reuse the local copies unless the mounted `/data` contents are deleted.

## Output Files

Successful runs produce timestamped training output folders such as:

```text
/data/output/<timestamp>-<wake_word>-<samples>-<steps>/<wake_word>.tflite
/data/output/<timestamp>-<wake_word>-<samples>-<steps>/<wake_word>.json
```

The trainer also syncs Tater-ready wake-word artifacts into:

```text
/data/trained_wake_words/<wake_word>.tflite
/data/trained_wake_words/<wake_word>.oww.onnx         # openWakeWord classifier
/data/trained_wake_words/<wake_word>.oww.verifier.pkl # when positive + negative clips exist
/data/trained_wake_words/<wake_word>.nww.cnn.onnx     # NanoWakeWord CNN classifier
/data/trained_wake_words/<wake_word>.nww.gru.onnx     # NanoWakeWord GRU classifier
/data/trained_wake_words/<wake_word>.boundary.tflite  # detector-independent wake-end model
/data/trained_wake_words/<wake_word>.wake-bundle.json
/data/trained_wake_words/<wake_word>.esphome.json     # MWW-only ESPHome manifest
```

Tater always receives `<wake_word>.wake-bundle.json`. Schema v4 embeds the complete metadata for every model that has been built, including hashes, thresholds, validation results, available NWW architectures, and one detector-independent `wake_boundary` TFLite artifact used to locate the acoustic end of the phrase. It does not point at a second MWW metadata JSON. ESPHome remains deliberately separate and MWW-only through `<wake_word>.esphome.json`.

The boundary artifact is trained and threshold-calibrated separately for each wake word. Wake-only clips remain positive while deterministic wake-plus-immediate-speech clips are hard negatives, forcing a causal score peak at the phrase endpoint. Packaging fails if that dedicated model was not exported; the normal wake detector is never substituted as boundary weights.

When MWW is selected, the bundle's `micro_wake_word` section keeps the standard microWakeWord fields:

```json
{
  "micro_wake_word": {
    "micro": {
      "probability_cutoff": 0.97,
      "sliding_window_size": 6
    }
  }
}
```

That same embedded section includes Tater Native metadata used by newer satellites and the Tater settings UI:

```json
{
  "micro_wake_word": {
    "model_format": "tflite_stream_state_internal_quant",
    "quantization": "int8",
    "sample_rate": 16000,
    "tater_native": {
      "format_version": 1,
      "wake_threshold": 0.97,
      "wake_sliding_window": 6,
      "close_miss_threshold": 0.80,
      "frontend": {
        "name": "tflm_microfrontend",
        "sample_rate": 16000,
        "feature_duration_ms": 30,
        "feature_step_ms": 10,
        "feature_size": 40
      }
    }
  }
}
```

Calibration metrics are included under `calibration` so false accepts/hour and recall can be surfaced in the UI.
Calibration evaluates thresholds from `0.95` through `1.00` with sliding windows of `5`, `6`, and `7`. Among candidates within 0.5 percentage points of the best recall, it prefers the lowest measured ambient false-accept rate. If calibration cannot complete, packaging uses the conservative `0.97` threshold and a window of `6`.

## Resetting Everything

Use **Data & storage** to remove individual rebuildable categories first. Back up recordings, saved versions, and settings before a complete reset.

If you want a clean slate, stop the container and remove the contents of the mounted `/data` directory.

That removes:

- personal samples
- negative samples
- captured inbox clips
- downloaded Piper voices
- modern TTS environments, model weights, and completed direct-generated corpora
- cached datasets
- training environments
- trained models
- Auto Training settings, state, transcripts, and cached Faster Whisper models

## UI development

The production bundle is committed under `static/ui`, so users do not need Node.js. Edit `frontend/src`, then build from the repository root:

```bash
cd frontend
npm install
npm run build
npm test
```

The build type-checks the Vue components and writes the offline bundle used by `trainer_server.py`. Tests require Node.js 22.6 or newer.

The UI uses `/api/events` (server-sent events), reconnects automatically, and falls back to polling. Returning to a browser tab catches up without resetting unsaved edits. Background library updates avoid recursive storage scans. If using a reverse proxy, allow unbuffered streaming responses on `/api/events`.

The UI server is `trainer_server.py`; its launcher is `run.sh`. Both launchers bound the shutdown wait for open live connections.

Before tagging a Docker release, update `VERSION`, rebuild the UI, and update `WHATS_NEW.md`. The tag must match `VERSION`; `.github/workflows/docker-publish.yml` publishes standard CUDA and Blackwell images plus the release notes.

## Credits

Built on top of:

- [microWakeWord](https://github.com/kahrendt/microWakeWord)
- [piper-sample-generator](https://github.com/rhasspy/piper-sample-generator)
- [Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS)
- [Pocket TTS](https://github.com/kyutai-labs/pocket-tts)
- [tensorflow-blackwell-python313](https://github.com/chivitiH/tensorflow-blackwell-python313) for the optional RTX 50-series / Blackwell image
- The on-device verifier uses an int8 adaptation of Rhasspy's U.S. English
  Kaldi acoustic model.
  [Upstream model](https://github.com/rhasspy/en-us_kaldi-rhasspy) ·
  [Acoustic asset provenance and MIT license](../room_verifier_assets/ACOUSTIC-SOURCE.md)
- Rhasspy's pronunciation dictionary is based on Reece Dunn's American English
  Pronunciation Dictionary (AmEPD).
  [Dictionary credits and notices](../room_verifier_assets/PRONUNCIATION-SOURCE.md)
- Generated-speech QA uses the full Rhasspy Kaldi model and Voice Incubator's
  grammar scoring. [Trainer QA credits and runtime](../room_verifier_assets/KALDI-TRAINER-QA.md)
