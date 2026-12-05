<div align="center">
  <a href="https://taterassistant.com">
    <img src="images/tater-repo-logo.png" alt="Tater Wake Word Trainer" width="460"/>
  </a>
</div>
<p align="center">
  <a href="https://taterassistant.com">taterassistant.com</a>
</p>

<p align="center">
  <a href="https://taterwakewords.com/">
    <img alt="Tater Wake Words: browse or request a wake word" src="https://img.shields.io/badge/Tater%20Wake%20Words-Browse%20and%20Request-F28C28?style=for-the-badge&amp;logo=googlechrome&amp;logoColor=white" />
  </a>
</p>

# Wake Word Trainer for NVIDIA

Train custom **MicroWakeWord**, **openWakeWord**, and **NanoWakeWord CNN/GRU**
models with an NVIDIA GPU in Docker, with a per-word **wake-boundary model**
for compatible satellites. Use the guided UI to add recordings, train, compare
versions, and copy the JSON links for your devices.

## Release 49

English microWakeWord training now produces an on-device wake verifier for compatible satellites. The Trainer also suggests phrases to reject, shows verifier results for saved versions, and adds tools to remove saved words and versions. See [what changed](WHATS_NEW.md) for all updates and fixes.

For personal wake-word training, choose **Piper + Pocket · lightweight cloning** for reference cloning without Qwen, **Qwen + Pocket + Piper** for all three providers, or **Piper only** for the legacy route. Both cloning modes preserve the balanced English child/teen/adult voice mix.

See [TTS worker recovery](docs/tts-recovery.md) for retry behavior and limits. Existing completed sample caches remain valid. V11 community training continues to use the fixed Qwen + Pocket + Piper setup.

### On-device wake verifier

Training an English microWakeWord model also fits a room verifier profile. The Trainer builds sound-alikes for the phrase and reuses approved wake and false-wake recordings when available. It replays matched wake and rival clips through the new detector under the same room and background conditions. The verifier learns which competing pronunciations to score from detector triggers in the training split. It checks that cutoff on separate voices and rooms, including extra loud-room tests for voices labeled as young children. Generated recordings can be used on their own.

The wake bundle contains an optional `wake_verifier` entry for a compact `.verifier.json` profile tied to the microWakeWord model checksum. The Trainer chooses the strongest cutoff that keeps at least 90% of genuine wakes in calibration. The results show a quality rating and the number of genuine wakes kept and false wakes blocked on held-out clips. Using the verifier requires a Tater or Home Assistant bridge version that supports this bundle entry and satellite firmware that supports the shared acoustic model.

## Use your models with Tater or Home Assistant

Choose the satellite firmware for your hardware, then manage its wake words in
[Tater](https://github.com/TaterTotterson/Tater) or the
[Home Assistant Satellites bridge](https://github.com/TaterTotterson/Tater-Home-Assistant-Satellites).
The bridge connects compatible satellites directly to Home Assistant Assist;
the Tater app is optional for that setup.

| Satellite repo | Hardware | Wake detectors |
| --- | --- | --- |
| [Tater Native Firmware](https://github.com/TaterTotterson/Tater-Native-Firmware) | ESP32-S3: Voice PE, Satellite1, ReSpeaker XVF3800, S3 Box | MicroWakeWord |
| [Tater SAT1 RPi](https://github.com/TaterTotterson/Tater-SAT1-RPi) | Satellite1 HAT + Raspberry Pi | MWW, OWW, NWW CNN/GRU, and dual modes |
| [Tater Echo Firmware](https://github.com/TaterTotterson/Tater-Echo-Firmware) | Supported, unlocked Echo, Dot, Show, and Spot devices | MWW, OWW, NWW CNN/GRU, and dual modes |
| [Tater ThirdReality Voice Firmware](https://github.com/TaterTotterson/Tater-ThirdReality-Voice-Firmware) | ThirdReality Voice & Music Assistant (S420) | MWW, OWW, NWW CNN/GRU, and dual modes |

Check the firmware repo for supported hardware and installation instructions.
Browse ready-made models or request a word in
[Tater Wake Words](https://github.com/TaterTotterson/Tater-Wake-Words).

## Get started with NVIDIA Docker

Use a Linux host with Docker GPU access configured. Start the standard image:

```bash
mkdir -p trainer-data
docker run -d --name wakeword-trainer \
  --gpus all \
  --shm-size=8g \
  --network host \
  -e REC_PORT=8789 \
  -e HF_TOKEN \
  -v "$(pwd)/trainer-data:/data" \
  ghcr.io/tatertotterson/microwakeword:latest
```

Pocket voice cloning requires a Hugging Face token with access to
[kyutai/pocket-tts](https://huggingface.co/kyutai/pocket-tts). Accept the model
conditions, then export `HF_TOKEN` on the host before starting the container.
The `-e HF_TOKEN` option above passes it through without putting its value in the command.

Open **http://localhost:8789**, then choose **Create a wake word**.
From another device, use the trainer host's LAN address and the same port.
`--shm-size=8g` provides shared memory for training workers; `/data` keeps your
recordings, models, versions, settings, and caches across container replacements.

**RTX 50-series / Blackwell:** use
`ghcr.io/tatertotterson/microwakeword:blackwell` in the command above.
That image uses the unofficial
[Blackwell TensorFlow wheel](https://github.com/chivitiH/tensorflow-blackwell-python313),
licensed **CC BY-NC 4.0**.

To pin a release, use `:v49` or `:v49-blackwell` instead of a rolling tag.
To update, pull the chosen tag and recreate the container with the same data
mount. The first training run downloads models and datasets and needs extra
time and disk space; later runs reuse the cached files.

Dataset downloads retry automatically and replace incomplete or damaged cached
files. Completed data is kept if preparation is interrupted. If all retries
fail, check the connection and start training again; no manual file deletion
is needed.

If you use Docker bridge networking, publish port `8789` and set
**Trainer public URL** to the published host address. If you change `REC_PORT`,
use that port in the browser and satellite trainer settings too.

## Choose what to train

Select one or more models during guided setup:

| Model | Use it for |
| --- | --- |
| **MicroWakeWord (MWW)** | ESP32-S3 satellites, ESPHome, or a shared model for a mixed-device setup. |
| **openWakeWord (OWW)** | An ONNX detector for compatible Echo and ThirdReality satellites. |
| **NanoWakeWord (NWW)** | A choice of CNN, GRU, or both architectures for compatible Echo and ThirdReality satellites. |
| **Wake boundary** | A companion model that locates the end of the wake phrase; trained with a full MWW run. |

On capable satellites, **MWW + OWW** and **MWW + NWW** require both detectors
to agree before opening a voice session. Train the matching models for the
policy you want. Include MWW when the same bundle will serve ESP32 satellites;
those devices use its MWW model. See the bridge's
[wake-word guide](https://github.com/TaterTotterson/Tater-Home-Assistant-Satellites/blob/main/docs/user-guide.md#configure-wake-words)
for model selection and fallback behavior.

## Train your first word

1. On **Start**, choose **Create a wake word** and enter the phrase and language.
2. Add personal recordings if you have them, or continue with generated speech.
   Personal samples are optional; reviewed false wakes help reduce unwanted triggers.
3. Choose the models to train. You can also enter similar-sounding phrases to reject.
4. Review the setup and start training. Progress and logs update live while you browse.
5. Open the word's **Results & JSON** page to review its quality report and copy its links.

For an existing phrase, open the saved word and choose **Train a new version**.
Each run keeps its own results and model files. You can compare versions, copy
an older version's JSON links, or choose **Use v… as current** to restore it.
To switch your satellites, apply the chosen version's JSON link in Tater or
the Home Assistant bridge.

## Put the word on your satellites

The two main links are on the word's **Results & JSON** page:

| Link | Where to use it |
| --- | --- |
| **Tater bundle JSON** (`.wake-bundle.json`) | Tater or the Home Assistant bridge. One package carries the available MWW, OWW, NWW models and wake-boundary metadata. |
| **ESPHome JSON** (`.esphome.json`) | An ESPHome `micro_wake_word` configuration. This link is MWW-only. |

In Tater or the bridge, choose the wake engine or dual mode you want and use
the custom bundle URL. Select CNN or GRU when using NanoWakeWord. Only engines
included in the bundle and supported by the satellite can be used.

Use the trainer's LAN address in **Trainer public URL**, for example
`http://192.168.1.50:8789`, so satellites can download the models. Keep the
trainer reachable, or host the JSON and all referenced model files at URLs
your satellites can reach.
Version-specific links stay tied to that saved run; the current publication
follows whichever version you select as current.

## What the wake-boundary model does

The wake detector recognizes the phrase. The **wake-boundary model** locates
where that phrase ends in the audio. For “hey tater turn on the lights,” it
helps keep “turn on the lights” intact when removing “hey tater” before speech
recognition. All Tater satellite firmware uses this model to preserve commands
spoken immediately after the wake phrase.

- A full **MicroWakeWord** run trains and calibrates a separate boundary model
  for that word, with its own threshold separate from wake-detection sensitivity.
- The `.boundary.tflite` file and its settings travel in **Tater bundle JSON**;
  there is no separate download step for users of the bundle.
- Compatible firmware can use the same boundary model with MWW, OWW, NWW,
  **MWW + OWW**, or **MWW + NWW** detection.
- To update only the boundary later, use **Additional training actions →
  Retrain boundary only**. This requires the retained data/config from a full
  MWW run and keeps the detector models intact.

The separate ESPHome JSON link remains an MWW detector manifest.

## Improve the word with real recordings

In Tater or the Home Assistant bridge, enable satellite wake/close-miss audio
capture and set **Trainer App URL** to the trainer's LAN address. Keep the
trainer running while you collect clips. **Audio uploads do not require the
optional auto-training link.**

In **Captures**, play the clips and check which word they belong to:

- **Add positive** keeps a good example of the phrase.
- **Mark negative** keeps a false trigger as a phrase the model should reject.
- **Discard** removes an unwanted clip.

Use **Samples** to import audio, trim clips, restore their originals, or remove
samples. **Auto training** can transcribe captures and retrain on a schedule.
Pair the optional **Auto-training link** only if you want new models published
back to Tater or the bridge automatically. The bridge's
[trainer-link guide](https://github.com/TaterTotterson/Tater-Home-Assistant-Satellites/blob/main/docs/user-guide.md#link-the-wake-word-trainer)
explains pairing and how publishing changes the shared wake profile.

## Your data and more help

Everything under `/data` lives in your mounted host folder. Keep that mount
when updating the container, and back it up to preserve recordings and versions.

Use **Data & storage** to inspect disk use and remove selected caches. Saved
versions and recordings are separate from rebuildable training data; read each
category before deleting it.

- [Advanced guide](docs/advanced.md) — sample formats, Auto Training rules, languages, model files, and development.
- [What's New](WHATS_NEW.md) and [releases](https://github.com/TaterTotterson/microWakeWord-Trainer-Nvidia-Docker/releases).
- [Home Assistant wake-word setup](https://github.com/TaterTotterson/Tater-Home-Assistant-Satellites/blob/main/docs/user-guide.md#configure-wake-words).
- [Credits](docs/advanced.md#credits).

## License and trademarks

This project is licensed under the [GNU Affero General Public License v3.0](LICENSE).
The Tater name and logo are governed by the [Tater Trademark Policy](TRADEMARKS.md).

## Community training worker

Open **More → Community training** to connect GitHub and help train requested
wake words. Includes progress, contribution history, pause/stop controls, and
cleanup of isolated community jobs while keeping shared downloads and personal
wake words. See [Community training](docs/community-training.md).
