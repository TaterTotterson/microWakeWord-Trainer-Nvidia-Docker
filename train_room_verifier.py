#!/usr/bin/env python3
"""Train a small, device-readable verifier profile after microWakeWord calibration."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from functools import lru_cache
import hashlib
from itertools import islice
import json
import math
import os
import re
from pathlib import Path
import subprocess
import sys
import tempfile
import unicodedata

import numpy as np
from scipy.signal import fftconvolve, resample_poly
import soundfile as sf

from room_verifier import (
    ACOUSTIC_ID, CLIP_SAMPLES, PROFILE_TYPE, RIVAL_LIMIT, SAMPLE_RATE,
    Acoustic, KaldiPronunciations, Pronunciations, confusables, decoder_features, distance, make_decoder,
)
from voice_mix import AGE_WEIGHTS, read_sample_metadata, speaker_split

SPLITS = ("train", "validation", "test")
REFIT_SELECTION = "refit_selection"
BACKGROUND_SCAN_HOURS = (24, 12, 12)
BACKGROUND_SCAN_CANDIDATES = (96, 48, 48)
BACKGROUND_RECORDING_LIMIT = 120
DETECTOR_COOLDOWN_SAMPLES = SAMPLE_RATE * 12 // 10
SOURCE_LIMITS = {
    "generated_wake": (240, 100, 100),
    "generated_negative": (24, 12, 12),
    "recorded_wake": (45, 20, 20),
    "recorded_negative": (65, 25, 25),
    "background": (128, 64, 64),
}
MIN_GENUINE_RECALL = 0.90
SCORER_SELECTION_RECALL = 0.95
MIN_FALSE_BLOCK_RATE = 0.30
# The reference room replay blocked 40 of 58 false triggers at its chosen
# operating point. Report the rounded goal separately from the Enforce floor.
ROOM_FALSE_BLOCK_TARGET = 0.70
MIN_VALIDATION_POSITIVE = 20
MIN_VALIDATION_NEGATIVE = 12

CONTINUATION = "turn on the kitchen lights"
ROOM_SNRS = (6, 9, 12, 16, 20)
MAX_VERIFIED_NEGATIVES = 120
HARD_ROOM_REPLAYS_PER_RIVAL = 12
MATCHED_ROOM_WINDOW_BUDGET = 960
MATCHED_ROOM_REPLAY_PASSES = 3
CALIBRATION_ROOM_REPLAY_PASSES = 2
MIN_HARD_WAKE_EXAMPLES = 20
PIPER_ROOM_VOICES = 150
REFIT_ROOM_VOICES = 24
PIPER_ROOM_RIVALS = 13
PIPER_ROOM_SNRS = (5, 7, 9, 12, 16, 20)
PIPER_ROOM_VOICE = "en_US-libritts_r-medium.onnx"
PIPER_ROOM_URL = (
    "https://huggingface.co/rhasspy/piper-voices/resolve/3ec800dafed75d43bbca3a82f2e67acddbcaf9ac/"
    "en/en_US/libritts_r/medium"
)
PIPER_ROOM_MODEL_SHA256 = "10bb85e071d616fcf4071f369f1799d0491492ab3c5d552ec19fb548fac13195"
PIPER_ROOM_CONFIG_SHA256 = "b471dc60d2d8335e819c393d196d6fbf792817f40051257b269878505bc9afb3"
ROOM_COMMANDS = ("turn on the lights", "set a timer for seven minutes", "what is the weather")
YOUNG_CHILD = "young_child"
LOUD_ROOM_SNR = min(ROOM_SNRS)


@dataclass(frozen=True)
class Source:
    path: Path
    label: bool
    split: str
    kind: str
    identity: str
    known_group: bool
    phrase: str = ""
    age_group: str = ""


@dataclass(frozen=True)
class Window:
    source: Source
    triggered: bool
    condition: str
    pcm: np.ndarray
    snr_db: int | None = None
    background_group: str = ""
    impulse_group: str = ""
    extra_hard_room: bool = False
    room_scene: str = ""


@dataclass(frozen=True)
class Room:
    track: np.ndarray
    impulse: np.ndarray
    onset: int
    continuation: np.ndarray
    background_group: str
    impulse_group: str


def read_json(path: Path) -> dict:
    try:
        row = json.loads(path.read_text(encoding="utf-8"))
        return row if isinstance(row, dict) else {}
    except (OSError, ValueError):
        return {}


def generated_phrases(path: Path) -> dict[str, str]:
    # Older generated banks identify the phrase by a digest in the combined
    # filename. Their generation manifest provides the original spelling.
    manifest = read_json(path.parent / ".generation_manifest.json")
    signature = manifest.get("signature") or {}
    phrases = signature.get("phrases", [])
    return {hashlib.sha256(phrase.casefold().encode()).hexdigest()[:8]: phrase
            for phrase in phrases if isinstance(phrase, str)}


def recording_group(path: Path) -> str:
    # CHiME often has many chunks from one recording. Keep them in one split.
    return re.sub(r"(?:\.s\d+)?[._-]chunk\d+.*$", "", path.stem, flags=re.I)


def verified_negatives(directory: Path | None, phrase: str) -> list[Source]:
    """Reuse confirmed negatives from detector refinement for fitting only."""
    if directory is None:
        return []
    manifest = read_json(directory / "manifest.json")
    normalized = " ".join(re.findall(r"\w+", unicodedata.normalize("NFKC", phrase).casefold().replace("_", " ")))
    if (manifest.get("status") != "complete" or manifest.get("training_only") is not True
            or manifest.get("phrase") != normalized or not isinstance(manifest.get("clips"), list)):
        return []

    clips = (directory / "clips").resolve()
    selected = []
    for row in manifest["clips"]:
        if len(selected) >= MAX_VERIFIED_NEGATIVES:
            break
        if not isinstance(row, dict):
            continue
        decision, origin, filename = row.get("verification"), row.get("source"), row.get("path")
        identifier = row.get("id")
        if (not isinstance(decision, dict) or decision.get("accepted") is not True
                or not isinstance(origin, str) or not origin
                or not isinstance(identifier, str) or not re.fullmatch(r"[0-9a-f]{64}", identifier)
                or filename != f"clips/{identifier}.wav"):
            continue
        path = clips / f"{identifier}.wav"
        if path.is_symlink() or not path.is_file():
            continue
        selected.append(Source(path, False, "train", "mined_negative",
                               f"background:{recording_group(Path(origin))}", True,
                               str(decision.get("transcript") or "")))
    return selected


def sources(path: Path, kind: str, label: bool, *, limit: tuple[int, int, int] | None = None,
            preferred: set[str] | frozenset[str] = frozenset()) -> list[Source]:
    if not path.is_dir():
        return []
    metadata = read_sample_metadata(path)
    phrases = generated_phrases(path) if kind == "generated_negative" else {}
    signature = read_json(path / ".generation_manifest.json").get("signature") or {}
    folder_phrase = signature.get("phrase", "")
    limits = limit or SOURCE_LIMITS[kind]
    grouped = defaultdict(list)
    for wav in path.rglob("*.wav"):
        row = metadata.get(wav.name, {})
        if kind.startswith("recorded"):
            row = read_json(wav.with_suffix(".json"))
        group = str(row.get("speaker_id") or row.get("session_id") or row.get("capture_session_id") or "")
        if kind in {"background", "impulse"}:
            group = f"{kind}:{recording_group(wav)}"
        identity = group or f"{kind}:{wav.name}"
        split = speaker_split(identity)
        if kind.startswith("generated") and row.get("split") in SPLITS:
            split = row["split"]
        phrase = ""
        if kind == "generated_negative":
            stem = wav.stem.rsplit("_", 2)
            phrase = str(row.get("phrase") or (phrases.get(stem[-2], "") if len(stem) == 3 else "") or folder_phrase)
        elif kind == "recorded_negative":
            phrase = str(row.get("transcript") or "")
        age = str(row.get("age_group") or "")
        grouped[split, phrase if kind == "generated_negative" else ""].append(
            Source(wav, label, split, kind, identity, bool(group), phrase, age if age in AGE_WEIGHTS else ""))
    output = []
    for (split, _), clips in sorted(grouped.items()):
        ordered = sorted(clips, key=lambda s: hashlib.sha256(s.path.name.encode()).digest())
        identities = set()
        chosen, repeats = [], []
        for clip in ordered:
            if clip.identity not in identities:
                chosen.append(clip)
                identities.add(clip.identity)
            else:
                repeats.append(clip)
        chosen.sort(key=lambda clip: clip.identity not in preferred)
        if kind not in {"background", "impulse"}:
            chosen.extend(repeats)
        output.extend(chosen[:limits[SPLITS.index(split)]])
    return output


def split_sources(items: list[Source]) -> dict[str, list[Source]]:
    return {split: [item for item in items if item.split == split] for split in SPLITS}



def read_pcm(path: Path, seconds: int = 6) -> np.ndarray:
    with sf.SoundFile(path) as stream:
        rate = stream.samplerate
        samples = stream.read(frames=rate * seconds, dtype="float32", always_2d=True).mean(axis=1)
    if rate != SAMPLE_RATE:
        divisor = math.gcd(rate, SAMPLE_RATE)
        samples = resample_poly(samples, SAMPLE_RATE // divisor, rate // divisor).astype(np.float32)
    return samples[:SAMPLE_RATE * seconds]


def loud_section(samples: np.ndarray) -> np.ndarray:
    if not len(samples):
        return samples
    active = np.flatnonzero(np.abs(samples) >= max(0.005, float(np.max(np.abs(samples))) * 0.025))
    if not len(active):
        return samples[:0]
    return samples[max(0, active[0] - 400):min(len(samples), active[-1] + 600)]


def pcm16(samples: np.ndarray) -> np.ndarray:
    peak = max(1.0, float(np.max(np.abs(samples), initial=0)) / 0.98)
    return np.rint(np.clip(samples / peak, -1.0, 1.0) * 32767).astype(np.int16)


def clean_track(samples: np.ndarray) -> np.ndarray:
    speech = loud_section(samples)
    if len(speech) < 1280:
        return speech[:0]
    return np.pad(speech, (SAMPLE_RATE // 2, SAMPLE_RATE // 2))


def room_track(samples: np.ndarray, room: Room, *, active_snr: int | None = None) -> np.ndarray:
    speech = loud_section(samples)[:2 * SAMPLE_RATE]
    if len(speech) < 1280:
        return speech[:0]
    if len(room.continuation):
        speech = np.concatenate((speech, np.zeros(640, dtype=np.float32), room.continuation))
    speech = fftconvolve(speech, room.impulse).astype(np.float32)
    if active_snr is None:
        speech *= 0.07 / max(float(np.sqrt(np.mean(speech ** 2))), 1e-5)
    padded = room.track.copy()
    length = min(len(speech), len(padded) - room.onset)
    speech = speech[:length]
    bed = padded[room.onset:room.onset + length]
    if active_snr is not None:
        active = np.abs(speech) >= max(0.0025, float(np.max(np.abs(speech), initial=0)) * 0.035)
        if not active.any():
            return np.empty(0, dtype=np.float32)
        speech_rms = float(np.sqrt(np.mean(speech[active] ** 2)))
        bed_rms = float(np.sqrt(np.mean(bed[active] ** 2)))
        if bed_rms < 1e-5:
            return np.empty(0, dtype=np.float32)
        speech *= bed_rms * 10 ** (active_snr / 20) / max(speech_rms, 1e-5)
    bed += speech
    return padded



def detector_windows(scores: np.ndarray, window: int, cutoff: float) -> tuple[np.ndarray, np.ndarray]:
    if len(scores) < window:
        return np.empty(0), np.empty(0, dtype=bool)
    averages = np.convolve(scores, np.ones(window) / window, mode="valid")
    active = np.convolve(scores >= cutoff, np.ones(window), mode="valid")
    # Normal/Balanced native detection requires both a mean and majority.
    return averages, (averages >= cutoff) & (active >= (window + 1) // 2)


def detector_sample(position: int, window: int, stride: int, slices: int) -> int:
    # The 30 ms frontend window ends 20 ms after the last 10 ms frame step.
    return (slices + (position + window - 1) * stride + 2) * 160


def anchor(scores: np.ndarray, window: int, cutoff: float, stride: int, slices: int) -> tuple[int, bool, float] | None:
    averages, eligible = detector_windows(scores, window, cutoff)
    if not len(averages):
        return None
    hits = np.flatnonzero(eligible)
    position = int(hits[0]) if len(hits) else int(averages.argmax())
    return detector_sample(position, window, stride, slices), bool(len(hits)), float(averages[position])


def background_crossings(scores: np.ndarray, window: int, cutoff: float, stride: int, slices: int):
    _, eligible = detector_windows(scores, window, cutoff)
    if not len(eligible):
        return
    crossings = np.flatnonzero(eligible & ~np.r_[False, eligible[:-1]])
    previous = -DETECTOR_COOLDOWN_SAMPLES
    for position in crossings:
        sample = detector_sample(int(position), window, stride, slices)
        if sample - previous >= DETECTOR_COOLDOWN_SAMPLES:
            yield sample
            previous = sample


def background_scan_sources(folders, fitting_groups):
    unique = {}
    for folder in folders:
        for wav in folder.rglob("*.wav"):
            path = wav.resolve()
            identity = f"background:{recording_group(path)}"
            split = "train" if identity in fitting_groups else speaker_split(identity)
            unique[path] = Source(path, False, split, "background", identity, True)
    # Mix corpora and chunks in stable order, independent of directory traversal.
    return split_sources(sorted(unique.values(), key=lambda source: (
        hashlib.sha256(f"{source.path.parent.name}/{source.path.name}".encode()).digest(), source.path)))


def scan_background_recording(path, detector, cutoff, window):
    from microwakeword.audio.audio_utils import generate_features_for_clip
    from microwakeword.inference import Model

    signal = pcm16(read_pcm(path, BACKGROUND_RECORDING_LIMIT))
    if len(signal) < 1280:
        return len(signal), []
    # The interpreter and microphone frontend keep state within this recording.
    model = Model(str(detector))
    pcm = np.pad(signal, (CLIP_SAMPLES, 320))
    features = generate_features_for_clip(pcm, step_ms=10)
    if model.is_quantized_model:
        # Mirror the saturating ESP32 frontend conversion. The host frontend
        # may return raw uint16 values or those values already scaled by 5/128.
        raw = features if features.dtype == np.uint16 else np.rint(features / (5 / 128))
        features = np.clip((raw.astype(np.int32) * 256 + 333) // 666 - 128, -128, 127).astype(np.int8)
    scores = np.asarray(model.predict_spectrogram(features))
    events = []
    for end in background_crossings(scores, window, cutoff, model.stride, model.input_feature_slices):
        if CLIP_SAMPLES <= end <= CLIP_SAMPLES + len(signal):
            context_start = max(CLIP_SAMPLES, end - 40000)
            context_end = min(CLIP_SAMPLES + len(signal), end + SAMPLE_RATE)
            events.append((pcm[end - CLIP_SAMPLES:end].copy(),
                           pcm[context_start:context_end].copy(), (end - context_start) / SAMPLE_RATE))
    return len(signal), events


def background_qa_python(args):
    paths = [Path(os.environ["REC_VENV_DIR"])] if os.environ.get("REC_VENV_DIR") else []
    if args.data_dir:
        paths.append(args.data_dir / ".recorder-venv")
    paths.append(Path.home() / ".taterwakewordtrainer/recorder-venv")
    return next((path / "bin/python" for path in paths if (path / "bin/python").is_file()), Path(sys.executable))


def background_qa_cache(args):
    if args.background_qa_cache:
        return args.background_qa_cache
    cache = (args.data_dir or args.background[0].parent) / "auto_train_models"
    shared_data = os.environ.get("TATER_WAKE_DATA_DIR")
    model_directory = "models--Systran--faster-whisper-small.en"
    if shared_data and not (cache / model_directory / "refs/main").is_file():
        shared_cache = Path(shared_data) / "auto_train_models"
        if (shared_cache / model_directory / "refs/main").is_file():
            return shared_cache
    return cache


def mine_background_windows(args, cutoff, window, fitting_groups):
    from mww_hard_negatives import qa_environment, write_wav

    if not args.background:
        return [], {}
    sources_by_split = background_scan_sources(args.background, fitting_groups)
    cache = background_qa_cache(args)
    python = background_qa_python(args)
    counts = {split: Counter() for split in SPLITS}
    candidates = {}
    seen = set()
    per_group = Counter()

    def scan(source):
        try:
            return scan_background_recording(source.path, args.detector, cutoff, window)
        except (OSError, sf.LibsndfileError):
            return None

    with tempfile.TemporaryDirectory(prefix="verifier-background-") as directory, ThreadPoolExecutor(max_workers=4) as pool:
        root = Path(directory)
        rows = []
        for split, hours, limit in zip(SPLITS, BACKGROUND_SCAN_HOURS, BACKGROUND_SCAN_CANDIDATES, strict=True):
            scanned = 0
            items = iter(sources_by_split[split])
            while scanned < hours * 3600 * SAMPLE_RATE and counts[split]["qa_candidates"] < limit:
                batch = list(islice(items, 48))
                if not batch:
                    break
                for source, result in zip(batch, pool.map(scan, batch), strict=True):
                    if result is None:
                        counts[split]["unreadable_recordings"] += 1
                        continue
                    samples, events = result
                    scanned += samples
                    counts[split]["scanned_recordings"] += 1
                    counts[split]["detector_triggers"] += len(events)
                    for clip, context, elapsed in events:
                        if counts[split]["qa_candidates"] >= limit or per_group[source.identity] >= 3:
                            break
                        digest = hashlib.sha256(clip.tobytes()).hexdigest()
                        if digest in seen:
                            continue
                        seen.add(digest)
                        per_group[source.identity] += 1
                        path = root / f"{digest}.wav"
                        write_wav(path, context)
                        rows.append({"id": digest, "path": str(path), "anchor_seconds": elapsed})
                        candidates[digest] = (source, clip)
                        counts[split]["qa_candidates"] += 1
            counts[split]["scanned_seconds"] = round(scanned / SAMPLE_RATE, 2)
            counts[split]["qa_reviewed"] = 0
            counts[split]["verified_false_triggers"] = 0
            print(f"Room verifier background {split}: {scanned / SAMPLE_RATE / 3600:.2f} h scanned, "
                  f"{counts[split]['detector_triggers']} detector triggers.", flush=True)
        windows = []
        if rows:
            inputs, outputs = root / "candidates.jsonl", root / "verified.jsonl"
            inputs.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
            try:
                subprocess.run([str(python), str(Path(__file__).with_name("mww_hard_negatives.py").resolve()), "verify",
                                "--input-jsonl", str(inputs), "--output-jsonl", str(outputs),
                                "--language", "en", "--phrase", args.phrase, "--download-root", str(cache),
                                "--local-files-only"], env=qa_environment(python), check=True, timeout=600)
                decisions = [json.loads(line) for line in outputs.read_text(encoding="utf-8").splitlines()]
            except (OSError, ValueError, subprocess.SubprocessError) as error:
                print(f"Room verifier background review unavailable ({error}).", flush=True)
                decisions = []
            for decision in decisions:
                source, clip = candidates[decision["id"]]
                counts[source.split]["qa_reviewed"] += 1
                if not decision["accepted"]:
                    continue
                source = replace(source, phrase=decision["transcript"])
                windows.append(Window(source, True, "verified_background", clip, background_group=source.identity))
                counts[source.split]["verified_false_triggers"] += 1
        return windows, {split: dict(row) for split, row in counts.items()}


def detector_settings(path: Path) -> tuple[float, int]:
    row = read_json(path)
    metadata = row.get("micro") if isinstance(row.get("micro"), dict) else row
    try:
        cutoff = float(metadata.get("probability_cutoff", 0.97))
        window = int(metadata.get("sliding_window_size", 6))
    except (ValueError, TypeError, OverflowError):
        cutoff, window = 0.97, 6
    return (cutoff if 0 < cutoff <= 1 else 0.97, window if 1 <= window <= 10 else 6)


@lru_cache(maxsize=48)
def cached_pcm(path: Path) -> np.ndarray:
    try:
        return read_pcm(path)
    except (OSError, ValueError, RuntimeError):
        return np.empty(0, dtype=np.float32)


def read_mix(items: list[Source], seed: int) -> tuple[np.ndarray, str]:
    for offset in range(min(4, len(items))):
        item = items[(seed + offset) % len(items)]
        values = cached_pcm(item.path)
        if len(values):
            return values, item.identity
    return np.empty(0, dtype=np.float32), ""


def make_room(noises: list[Source], impulses: list[Source], continuations: list[Source],
              seed: int, snr: int) -> Room | None:
    noise, background_group = read_mix(noises, seed)
    impulse, impulse_group = read_mix(impulses, seed // 7)
    if not len(noise) or not len(impulse):
        return None
    peak = int(np.argmax(np.abs(impulse)))
    impulse = impulse[max(0, peak - 40):peak + 3160]
    impulse = impulse / max(float(np.linalg.norm(impulse)), 1e-5)
    frames = 4 * SAMPLE_RATE
    if len(noise) < frames:
        noise = np.tile(noise, math.ceil(frames / len(noise)))
    rng = np.random.default_rng(seed)
    start = int(rng.integers(0, len(noise) - frames + 1))
    track = noise[start:start + frames].copy()
    track -= track.mean()
    rms = float(np.sqrt(np.mean(track ** 2)))
    if rms < 1e-5:
        return None
    track *= 0.07 / (rms * 10 ** (snr / 20))
    continuation, _ = read_mix(continuations, seed // 13) if seed % 3 else (np.empty(0), "")
    tail = loud_section(continuation)[:SAMPLE_RATE]
    return Room(track, impulse, int(rng.integers(11000, 18001)), tail, background_group, impulse_group)


def merge_negatives(folders: list[Path]) -> list[Source]:
    pools = defaultdict(list)
    for folder in folders:
        for source in sources(folder, "generated_negative", False):
            pools[source.split, source.phrase.casefold()].append(source)
    result = []
    for (split, _), pool in sorted(pools.items()):
        used_voices = set()
        unique, repeats = [], []
        for source in pool:
            if source.identity in used_voices:
                repeats.append(source)
            else:
                unique.append(source)
                used_voices.add(source.identity)
        result.extend((unique + repeats)[:SOURCE_LIMITS["generated_negative"][SPLITS.index(split)]])
    return result


def contains_wake(text: str, phrase: str) -> bool:
    words = " ".join(re.findall(r"\w+", text.casefold()))
    wake = " ".join(re.findall(r"\w+", phrase.casefold()))
    return not wake or f" {wake} " in f" {words} "


def training_speech(path: Path | None, phrase: str) -> list[Source]:
    """Accept transcript-labelled background beds for weighting the fit."""
    if path is None or not path.is_file():
        return []
    result = []
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if not isinstance(row, dict) or row.get("split") != "train":
                continue
            text = row.get("text") or row.get("transcript")
            audio = row.get("path")
            group = row.get("source_group") or row.get("speaker_id")
            if (not isinstance(text, str) or not text.strip() or contains_wake(text, phrase)
                    or not isinstance(audio, str) or not isinstance(group, str) or not group):
                continue
            wav = Path(audio)
            wav = wav if wav.is_absolute() else path.parent / wav
            if wav.suffix.lower() == ".wav" and wav.is_file():
                result.append(Source(wav, False, "train", "background", f"speech:{group}", True))
            if len(result) >= 180:
                break
    return result


def room_piper_data_dir(args) -> Path | None:
    shared = os.environ.get("TATER_WAKE_DATA_DIR") if os.environ.get("MW_APP_WORKER") == "1" else None
    return Path(shared) if shared else args.data_dir


def room_piper_model(args) -> Path | None:
    paths = [args.room_piper_model, *map(Path, args.piper_model)]
    for data in dict.fromkeys((args.data_dir, room_piper_data_dir(args))):
        if data is None:
            continue
        paths.extend(data / folder / PIPER_ROOM_VOICE for folder in (
            "piper-sample-generator/voices",
            ".cache/verifier_piper",
            "tools/piper-sample-generator/voices",
            "tools/nanowakeword-trainer/NwwResourcesModel/tts_models",
        ))
    for path in paths:
        if path is None or path.suffix.lower() != ".onnx" or not path.is_file():
            continue
        config = read_json(Path(str(path) + ".json"))
        speakers = config.get("num_speakers")
        language = config.get("language")
        if (type(speakers) is int and speakers >= 24 and isinstance(language, dict)
                and language.get("family") == "en"):
            return path
    return None


def ensure_room_piper_model(args) -> Path | None:
    existing = room_piper_model(args)
    data = room_piper_data_dir(args)
    if existing is not None or data is None or args.room_piper_model is not None:
        return existing

    from dataset_download import ensure_download

    model = data / ".cache" / "verifier_piper" / PIPER_ROOM_VOICE
    config = model.with_suffix(".onnx.json")
    try:
        ensure_download(f"{PIPER_ROOM_URL}/{config.name}", config, label="Piper room voice settings",
                        sha256=PIPER_ROOM_CONFIG_SHA256, attempts=2, timeout=20)
        return ensure_download(f"{PIPER_ROOM_URL}/{model.name}", model, label="Piper room voice",
                               sha256=PIPER_ROOM_MODEL_SHA256, attempts=2, timeout=30)
    except (OSError, RuntimeError, ValueError) as error:
        print(f"Room verifier: continuing with matched rooms because the extra Piper voice was unavailable ({error}).",
              flush=True)
        return None


def piper_room_bank(args, rivals, backgrounds, impulses, known_voices, replay, counts, *, selection_rooms):
    if not backgrounds or not impulses:
        return
    try:
        import onnxruntime as ort
        from piper import PiperVoice, SynthesisConfig
        from piper.config import PiperConfig
    except ImportError:
        print("Room verifier: local Piper synthesis is unavailable for the extra voice bank.", flush=True)
        return
    model = ensure_room_piper_model(args)
    if model is None:
        return

    config = read_json(Path(str(model) + ".json"))
    mapping = config.get("speaker_id_map") or {}
    names = {index: name for name, index in mapping.items()}
    identities = [(index, f"libritts-r:{index}") for index in range(config["num_speakers"])]
    available = [(i, identity) for i, identity in identities
                 if speaker_split(identity) == "train" and identity not in known_voices
                 and f"libritts-r:{names.get(i, i)}" not in known_voices]
    seed = int.from_bytes(hashlib.sha256(args.phrase.casefold().encode()).digest()[:4], "little")
    ort.set_seed(seed % (2**31 - 1))
    rng = np.random.default_rng(seed)
    rng.shuffle(available)
    session_options = ort.SessionOptions()
    session_options.intra_op_num_threads = 2
    session_options.inter_op_num_threads = 1
    try:
        voice = PiperVoice(ort.InferenceSession(str(model), session_options, providers=["CPUExecutionProvider"]),
                           PiperConfig.from_dict(config))
    except Exception as error:
        print(f"Room verifier: extra Piper voice bank could not start ({error}).", flush=True)
        return

    def render(text, settings):
        chunks = list(voice.synthesize(text, syn_config=settings))
        if not chunks:
            return np.empty(0, dtype=np.float32)
        audio = np.concatenate([chunk.audio_float_array for chunk in chunks])
        rate = chunks[0].sample_rate
        divisor = math.gcd(rate, SAMPLE_RATE)
        return resample_poly(audio, SAMPLE_RATE // divisor, rate // divisor).astype(np.float32)

    speech = [args.phrase, *[rival for rival in rivals
                             if not contains_wake(rival, args.phrase)][:PIPER_ROOM_RIVALS]]
    command_choices = [text for text in ROOM_COMMANDS if not contains_wake(text, args.phrase)]
    # Preserve variety across background collections even when one has a much
    # larger inventory. Use a shuffled group once before cycling.
    by_kind = defaultdict(list)
    for background in backgrounds:
        kind = "speech" if background.identity.startswith("speech:") else background.path.parent.name
        by_kind[kind].append(background)
    for pool in by_kind.values():
        rng.shuffle(pool)
    pools = list(by_kind.values())

    limit = min(len(available), PIPER_ROOM_VOICES)
    print(f"Room verifier: replaying {limit} additional Piper voices in noisy rooms.", flush=True)
    for index, (speaker, identity) in enumerate(available[:limit]):
        bucket = pools[index % len(pools)]
        bed = bucket[(index // len(pools)) % len(bucket)]
        room_seed = int(rng.integers(0, 2**32))
        snr = PIPER_ROOM_SNRS[index % len(PIPER_ROOM_SNRS)]
        room = make_room([bed], impulses, [], room_seed, snr)
        if room is None:
            continue
        settings = SynthesisConfig(speaker_id=speaker, length_scale=float(rng.uniform(0.85, 1.16)),
                                   noise_scale=float(rng.uniform(0.50, 0.87)),
                                   noise_w_scale=float(rng.uniform(0.60, 0.97)))
        try:
            tail = render(command_choices[index % len(command_choices)], settings) if command_choices else np.empty(0)
            room = replace(room, onset=24000, continuation=loud_section(tail)[:SAMPLE_RATE])
            counts["piper_room_voices_rendered"] += 1
            for word in speech:
                audio = render(word, settings)
                source = Source(model, word == args.phrase, "train", "piper_room", identity, True, word)
                replay(source, room_track(audio, room, active_snr=snr), "room", snr, room,
                       extra_hard_room=True, require_foreground=True, room_scene=f"piper:{identity}:{room_seed}")
                counts["piper_room_renders"] += 1
        except (OSError, RuntimeError, ValueError) as error:
            print(f"Room verifier: extra Piper rendering stopped ({error}).", flush=True)
            break
        if (index + 1) % 25 == 0:
            print(f"Room verifier replay: {index + 1}/{limit} extra Piper voices", flush=True)

    selection_beds, selection_impulses = selection_rooms
    if not selection_beds or not selection_impulses:
        return
    reserved = [(i, identity) for i, identity in identities
                if speaker_split(identity) == "test" and identity not in known_voices
                and f"libritts-r:{names.get(i, i)}" not in known_voices]
    rng.shuffle(reserved)
    print(f"Room verifier: replaying {min(len(reserved), REFIT_ROOM_VOICES)} separate voices for refit selection.",
          flush=True)
    # Render two room levels per reserved voice. Keep both the spoken phrases
    # and the room sources independent of fitting, calibration and final test.
    for index, (speaker, identity) in enumerate(reserved[:REFIT_ROOM_VOICES]):
        settings = SynthesisConfig(speaker_id=speaker, length_scale=float(rng.uniform(0.85, 1.16)))
        try:
            spoken = [(word, render(word, settings)) for word in speech]
            tail = render(command_choices[index % len(command_choices)], settings) if command_choices else np.empty(0)
            for trial, snr in enumerate((5 + index % 3, 11 + index % 8)):
                seed = int(rng.integers(0, 2**32))
                bed = selection_beds[(2 * index + trial) % len(selection_beds)]
                room = make_room([bed], selection_impulses, [], seed, snr)
                if room is None:
                    continue
                room = replace(room, onset=24000, continuation=loud_section(tail)[:SAMPLE_RATE])
                for word, audio in spoken:
                    source = Source(model, word == args.phrase, REFIT_SELECTION, "piper_room", identity, True, word)
                    replay(source, room_track(audio, room, active_snr=snr), "room", snr, room,
                           require_foreground=True)
        except (OSError, RuntimeError, ValueError) as error:
            print(f"Room verifier: refit selection replay stopped ({error}).", flush=True)
            break


def reserve_refit_rooms(backgrounds, impulses, used_backgrounds):
    def reserve(sources, limit, excluded):
        distinct = {source.identity: source for source in sources if source.identity not in excluded}
        ordered = sorted(distinct, key=lambda name: hashlib.sha256(name.encode()).digest())
        return [distinct[name] for name in ordered[:min(limit, len(ordered)//3)]]

    beds = reserve(backgrounds, 24, used_backgrounds)
    echoes = reserve(impulses, 12, set())
    return (beds, echoes) if min(len(beds), len(echoes)) >= 3 else ([], [])


def capture_windows(args, generated: list[Path], cutoff: float, window: int,
                    continuation: Path | None = None, *, rival_names=()):
    from microwakeword.inference import Model

    negatives = merge_negatives(generated)
    recorded = (sources(args.personal, "recorded_wake", True)
                + sources(args.negatives, "recorded_negative", False))
    preferred = {source.identity for source in negatives if source.known_group}
    positive = sources(args.generated, "generated_wake", True, preferred=preferred)
    mined = verified_negatives(args.mined_negatives, args.phrase)
    mined_groups = {source.identity for source in mined}
    backgrounds = [item for folder in args.background for item in sources(folder, "background", False)]
    noise = split_sources([item for item in backgrounds
                           if item.split == "train" or item.identity not in mined_groups])
    impulses = split_sources(sources(args.room_ir, "impulse", False, limit=(96, 60, 60))) if args.room_ir else split_sources([])
    commands = split_sources(sources(continuation, "generated_command", False, limit=(24, 12, 12))) if continuation else split_sources([])
    clean_sources = positive + recorded + negatives
    identity_splits = defaultdict(set)
    for source in clean_sources + [item for split in SPLITS for item in commands[split]]:
        if source.known_group:
            identity_splits[source.identity].add(source.split)
    conflicts = {identity for identity, splits in identity_splits.items() if len(splits) > 1}
    clean_sources = [source for source in clean_sources if source.identity not in conflicts]
    for split in SPLITS:
        commands[split] = [source for source in commands[split] if source.identity not in conflicts]

    items = defaultdict(list)
    seen = set()
    counts = Counter()
    windows = []

    def replay(source, trial, condition, snr_db=None, room=None, *, extra_hard_room=False,
               require_foreground=False, room_scene=""):
        if len(trial) < 1280:
            return
        signal = pcm16(trial)
        digest = hashlib.sha256(signal.tobytes()).digest()
        if digest in seen:
            return
        seen.add(digest)
        if source.split == "test" and condition == "room":
            variant = "extra" if extra_hard_room else "base"
            outcome = "genuine" if source.label else "negative"
            counts[f"test_room_{variant}_{outcome}_clips"] += 1
        if len(signal) < 4800:
            signal = np.pad(signal, (0, 4800 - len(signal)))
        model = Model(str(args.detector))
        scores = np.asarray(model.predict_clip(signal, step_ms=10))
        marker = anchor(scores, window, cutoff, model.stride, model.input_feature_slices)
        if marker is None:
            return
        end, triggered, _ = marker
        if require_foreground and room is not None and end <= room.onset:
            return
        if not triggered and (source.split != "train" or condition not in {"clean", "recorded"}):
            return
        end = min(end, len(signal))
        clip = signal[max(0, end - CLIP_SAMPLES):end]
        clip = np.pad(clip, (CLIP_SAMPLES - len(clip), 0))
        windows.append(Window(source, triggered, condition, clip, snr_db,
                              room.background_group if room else "", room.impulse_group if room else "",
                              extra_hard_room, room_scene))
        counts[f"{source.kind}_{condition}_{'triggered' if triggered else 'extra'}"] += 1

    speech_manifest = args.room_training_speech
    if speech_manifest is None and args.data_dir is not None:
        speech_manifest = args.data_dir / "verifier_room_speech.jsonl"
    speech = training_speech(speech_manifest, args.phrase)
    fitting_background_groups = mined_groups | {f"background:{recording_group(item.path)}" for item in speech}
    for split in ("validation", "test"):
        noise[split] = [source for source in noise[split] if source.identity not in fitting_background_groups]
    ambient, background_scan = mine_background_windows(args, cutoff, window, fitting_background_groups)
    windows.extend(ambient)
    selection_rooms = reserve_refit_rooms(noise["test"], impulses["test"],
                                          {event.background_group for event in ambient})
    for pool, reserved in zip((noise["test"], impulses["test"]), selection_rooms, strict=True):
        groups = {source.identity for source in reserved}
        pool[:] = [source for source in pool if source.identity not in groups]

    for index, source in enumerate(clean_sources + mined, start=1):
        signal = cached_pcm(source.path)
        if source.kind == "mined_negative" or source.kind.startswith("recorded"):
            replay(source, signal, "recorded")
        else:
            replay(source, clean_track(signal), "clean")
        if source.kind == "generated_wake":
            items[source.split, source.identity].append(source)
        if index % 75 == 0:
            print(f"Room verifier replay: {index}/{len(clean_sources) + len(mined)} sources", flush=True)

    positives = split_sources([source for source in clean_sources if source.kind == "generated_wake"])
    completed = set()
    room_negatives = [source for source in clean_sources if source.kind == "generated_negative"]
    def replay_pair(target, rival, snr, variant="matched"):
        split = target.split
        key = target.path, snr, variant
        tag = f"{target.path.name}:{snr}" if variant == "matched" else f"{target.path.name}:{snr}:{variant}"
        seed = int.from_bytes(hashlib.sha256(tag.encode()).digest()[:4], "little")
        room = make_room(noise[split], impulses[split], commands[split], seed, snr)
        if room is None:
            return
        expanded = variant.startswith("expanded-")
        extra = variant == "hard-rival" or expanded
        require_foreground = expanded or variant.startswith("calibration-")
        scene = f"{target.path}:{snr}:{variant}"
        if key not in completed:
            replay(target, room_track(cached_pcm(target.path), room), "room", snr, room,
                   extra_hard_room=extra, require_foreground=require_foreground, room_scene=scene)
            completed.add(key)
        replay(rival, room_track(cached_pcm(rival.path), room), "room", snr, room,
               extra_hard_room=extra, require_foreground=require_foreground, room_scene=scene)
        counts["same_voice_room_pairs" if rival.identity == target.identity else "other_room_pairs"] += 1
        counts[f"{split}_room_renders"] += 1
        if variant == "young-child":
            counts[f"{split}_young_child_loud_renders"] += 1

    training_pairs = {}
    calibration_pairs = []
    for index, source in enumerate(room_negatives, start=1):
        split = source.split
        if not positives[split]:
            continue
        seed = int.from_bytes(hashlib.sha256(source.path.name.encode()).digest()[:4], "little")
        matched = items[split, source.identity]
        choices = matched or positives[split]
        target = choices[seed % len(choices)]
        # Equalise the listening conditions for the genuine wake and the rival.
        # Reuse a wake's render when more than one rival uses that condition.
        replay_pair(target, source, ROOM_SNRS[seed % len(ROOM_SNRS)])
        if split == "train":
            training_pairs[source.path] = (target, source, seed)
        elif split == "validation":
            calibration_pairs.append((target, source, seed))
        if index % 75 == 0:
            print(f"Room verifier replay: {index}/{len(room_negatives)} matched room pairs", flush=True)

    # Select cutoffs with more examples of each rival in independent room
    # mixes. Their existing validation speaker and recording groups are used.
    for index in range(CALIBRATION_ROOM_REPLAY_PASSES):
        for target, rival, seed in calibration_pairs:
            snr = ROOM_SNRS[(seed + index + 1) % len(ROOM_SNRS)]
            replay_pair(target, rival, snr, f"calibration-{index}")
            counts["extra_calibration_room_renders"] += 1

    # Give confirmed sound-alike triggers a second room and a different
    # noise level. Keep this extra exposure in fitting and cap it per rival.
    hard_pairs = defaultdict(dict)
    for event in windows:
        source = event.source
        if (source.path not in training_pairs or source.split != "train" or source.label
                or not source.phrase or not event.triggered or event.condition != "room"):
            continue
        hard_pairs[source.phrase.casefold()].setdefault(source.identity, training_pairs[source.path])
    for pairs in hard_pairs.values():
        for target, rival, seed in sorted(pairs.values(), key=lambda pair: pair[2])[:HARD_ROOM_REPLAYS_PER_RIVAL]:
            snr = 12 if ROOM_SNRS[seed % len(ROOM_SNRS)] == 6 else 6
            replay_pair(target, rival, snr, "hard-rival")
            counts["extra_hard_rival_room_renders"] += 1

    # Keep the existing evaluation splits materialized before adding any
    # expanded rooms. The extra mixes are training inputs only.
    # Give validation and holdout a broad set of voices even when the stock
    # sound-alike voices cover only part of the generated wake corpus.
    rivals_by_split = split_sources(room_negatives)
    for split in ("validation", "test"):
        rivals = rivals_by_split[split]
        if not rivals:
            continue
        by_voice = defaultdict(list)
        by_age = defaultdict(list)
        for rival in rivals:
            by_voice[rival.identity].append(rival)
            by_age[rival.age_group].append(rival)
        covered = {event.source.identity for event in windows if event.source.split == split
                   and event.source.label and event.condition == "room"}
        probed = set()
        for index, target in enumerate(positives[split]):
            if target.identity in probed:
                continue
            probed.add(target.identity)
            choices = by_voice[target.identity] or by_age[target.age_group] or rivals
            rival = choices[index % len(choices)]
            if target.age_group == YOUNG_CHILD:
                replay_pair(target, rival, LOUD_ROOM_SNR, "young-child")
            elif target.identity not in covered:
                replay_pair(target, rival, ROOM_SNRS[index % len(ROOM_SNRS)], "voice-coverage")
    # Replay the known same-speaker pairs in more independent room
    # conditions, even when the first render did not trigger.
    matched_pairs = [pair for pair in training_pairs.values() if pair[0].identity == pair[1].identity
                  and pair[0].known_group and "unlabelled" not in pair[0].identity]
    matched_pairs.sort(key=lambda pair: pair[2])
    start = len(windows)
    for index in range(MATCHED_ROOM_REPLAY_PASSES):
        for target, rival, seed in matched_pairs:
            if len(windows) - start >= MATCHED_ROOM_WINDOW_BUDGET:
                break
            snr = PIPER_ROOM_SNRS[(seed + index * 2) % len(PIPER_ROOM_SNRS)]
            replay_pair(target, rival, snr, f"expanded-{index}")
            counts["expanded_matched_room_renders"] += 1
        if len(windows) - start >= MATCHED_ROOM_WINDOW_BUDGET:
            break
    counts["expanded_matched_room_windows"] = len(windows) - start
    if matched_pairs:
        print(f"Room verifier: kept {counts['expanded_matched_room_windows']} extra matched-room wake windows.", flush=True)

    known_voices = set(identity_splits)
    piper_room_bank(args, rival_names, noise["train"] + speech, impulses["train"], known_voices, replay, counts,
                    selection_rooms=selection_rooms)
    return windows, dict(counts), background_scan


def transcript_rival(transcript: str, phrase: str, pronunciation: Pronunciations) -> str:
    words = re.findall(r"[a-z]+(?:'[a-z]+)?", transcript.casefold())[:24]
    target = pronunciation.tokens(phrase)
    size = len(phrase.split())
    choices = []
    for width in range(max(1, size - 1), size + 2):
        for start in range(len(words) - width + 1):
            item = " ".join(words[start:start + width])
            try:
                tokens = pronunciation.tokens(item)
            except ValueError:
                continue
            if tokens != target:
                difference = distance(tokens, target)
                if difference <= max(2, len(target) / 3):
                    choices.append((difference, item))
    return min(choices)[1] if choices else ""


def select_rivals(windows: list[Window], candidates: list[str], phrase: str,
                  pronunciation: Pronunciations, *, prefer_recordings=False,
                  candidates_only=False) -> list[str]:
    target = pronunciation.tokens(phrase)
    names = {}
    evidence = defaultdict(lambda: defaultdict(set))

    def name_path(name):
        try:
            path = pronunciation.tokens(name)
        except ValueError:
            return None
        if path == target:
            return None
        names.setdefault(path, name)
        return path

    for name in candidates:
        name_path(name)
    candidate_paths = tuple(names) if candidates_only else None
    for window in windows:
        source = window.source
        if source.split != "train" or source.label or not window.triggered or not source.phrase:
            continue
        if window.condition == "verified_background" or source.kind in {"recorded_negative", "mined_negative"}:
            name = transcript_rival(source.phrase, phrase, pronunciation)
            condition = "recorded"
        else:
            name, condition = source.phrase.casefold(), window.condition
        path = name_path(name) if name else None
        if path is not None:
            evidence[path][condition].add(source.identity)

    # One speaker's repeated renders count once, and spelling variants share
    # evidence when they represent the same pronunciation.
    priorities = ("recorded", "room", "clean") if prefer_recordings else ("room", "recorded", "clean")

    def severity(path):
        return tuple(len(evidence[path][condition]) for condition in priorities)

    paths = names if candidate_paths is None else candidate_paths
    return [names[path] for path in sorted(paths, key=severity, reverse=True)[:RIVAL_LIMIT]]


def decoder_options(phrase, candidates, windows, pronunciation, *, user_rivals=()):
    """Fit room-mined rivals and consider the user's reject phrases separately."""
    mined = select_rivals(windows, candidates, phrase, pronunciation)
    decoder = make_decoder(phrase, mined, pronunciation)
    options = [("room_mined", mined, decoder)]
    if user_rivals:
        supplied = select_rivals(windows, user_rivals, phrase, pronunciation, candidates_only=True)
        if supplied:
            try:
                supplied_decoder = make_decoder(phrase, supplied, pronunciation)
            except ValueError:
                # The recordings can still train the verifier if the phrases do
                # not fit its phonetic comparison window.
                pass
            else:
                if supplied_decoder != decoder:
                    options.append(("user_rivals", supplied, supplied_decoder))

    if any(event.source.split == "train" and event.triggered and not event.source.label
           and event.source.phrase and event.condition in {"recorded", "verified_background"} for event in windows):
        recorded = select_rivals(windows, candidates, phrase, pronunciation, prefer_recordings=True)
        if set(recorded) != set(mined):
            options.append(("recording_mined", recorded, make_decoder(phrase, recorded, pronunciation)))
    return options


def hard_room_rival_mask(rows, rivals, pronunciation):
    paths = {pronunciation.tokens(name) for name in rivals}
    matches = []
    for event, _ in rows:
        source = event.source
        match = (event.condition == "room" and event.triggered and not source.label
                 and source.kind == "generated_negative" and bool(source.phrase))
        if match:
            try:
                match = pronunciation.tokens(source.phrase) in paths
            except ValueError:
                match = False
        matches.append(match)
    return np.asarray(matches, dtype=bool)



def sound_alike_groups(items):
    """Group labeled room negatives by phrase, then by voice and room."""
    grouped = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for index, (event, _) in enumerate(items):
        source = event.source
        phrase = " ".join(source.phrase.casefold().split())
        if (event.condition != "room" or not event.triggered or source.label
                or not source.known_group or not phrase or not event.background_group or not event.impulse_group):
            continue
        room = event.background_group, event.impulse_group, event.snr_db
        grouped[phrase][source.identity][room].append(index)
    return {phrase: voices for phrase, voices in grouped.items()
            if len(voices) >= 3 and len({room for rooms in voices.values() for room in rooms}) >= 2}


def sound_alike_quality(groups, scores, cutoff):
    blocked = np.asarray(scores) < cutoff
    per_phrase = {}
    for phrase, voices in sorted(groups.items()):
        rates = [np.mean([blocked[indices].mean() for indices in rooms.values()])
                 for rooms in voices.values()]
        indices = [index for rooms in voices.values() for group in rooms.values() for index in group]
        per_phrase[phrase] = {
            "blocked": int(blocked[indices].sum()), "triggers": len(indices), "voices": len(voices),
            "rooms": len({room for rooms in voices.values() for room in rooms}),
            "balanced_block_rate": float(np.mean(rates)),
        }
    return {
        "balanced_block_rate": float(np.mean([row["balanced_block_rate"] for row in per_phrase.values()]))
        if per_phrase else None,
        "phrases": per_phrase,
    }


def profile_selection_rank(room, extra_rooms):
    aggregate = room["calibration_fit_rank"]
    balanced = room["sound_alikes"]["selection_block_rate"]
    # Keep the existing quality gate first. Each supported sound-alike, voice
    # and room has equal influence within its group at the recall ceiling.
    return aggregate[0], balanced if balanced is not None else -1.0, *aggregate[1:], not extra_rooms


def shared_room_quality(selection, result):
    weights, bias, cutoff = result[:3]
    scores = np.asarray([feature @ weights + bias for _, feature in selection])
    labels = np.asarray([window.source.label for window, _ in selection], dtype=bool)
    return quality(scores, labels, cutoff)


def shared_room_rank(stats):
    recall = stats["genuine_wakes_kept"] / stats["genuine_wakes"]
    eligible = recall >= MIN_GENUINE_RECALL
    return eligible, stats["false_wakes_blocked"] if eligible else recall, recall


def detector_and_verifier_room_quality(counts, held_out, *, extra_rooms):
    def total(label):
        base = counts.get(f"test_room_base_{label}_clips", 0)
        return base + (counts.get(f"test_room_extra_{label}_clips", 0) if extra_rooms else 0)

    return {
        "genuine_clips": total("genuine"),
        "negative_clips": total("negative"),
        "detector_genuine_wakes": held_out["genuine_wakes"],
        "detector_false_wakes": held_out["false_wakes"],
        "genuine_wakes_passed": held_out["genuine_wakes_kept"],
        "false_wakes_passed": held_out["false_wakes"] - held_out["false_wakes_blocked"],
    }


def quality(scores: np.ndarray, labels: np.ndarray, threshold: float) -> dict:
    decisions = scores >= threshold
    return {
        "genuine_wakes": int(labels.sum()),
        "genuine_wakes_kept": int((decisions & labels).sum()),
        "false_wakes": int((~labels).sum()),
        "false_wakes_blocked": int((~decisions & ~labels).sum()),
    }


def meets_quality(stats: dict, *, false_block_target: float = MIN_FALSE_BLOCK_RATE) -> bool:
    positives, negatives = stats["genuine_wakes"], stats["false_wakes"]
    return (positives >= MIN_VALIDATION_POSITIVE and negatives >= MIN_VALIDATION_NEGATIVE
            and stats["genuine_wakes_kept"] / positives >= MIN_GENUINE_RECALL
            and stats["false_wakes_blocked"] / negatives >= false_block_target)


def recall_cutoff(positive_scores: np.ndarray, target: float = MIN_GENUINE_RECALL) -> float:
    # The highest cutoff that still retains the target fraction of wakes.
    misses = len(positive_scores) - math.ceil(target * len(positive_scores))
    return float(np.partition(positive_scores, misses)[misses]) - 1e-5


def room_recall_cutoff(positive_scores: np.ndarray, identities: list[str | None],
                       target: float = MIN_GENUINE_RECALL) -> float | None:
    if not len(positive_scores):
        return None
    # Repeated renders share one voice's calibration weight. Unknown voices
    # each get one clip's weight without counting toward speaker coverage.
    counts = Counter(identity for identity in identities if identity is not None)
    weights = np.asarray([1 / counts[identity] if identity is not None else 1.0 for identity in identities])
    order = np.argsort(positive_scores)
    miss_budget = weights.sum() * (1 - target)
    index = np.searchsorted(np.cumsum(weights[order]), miss_budget, side="right")
    return min(recall_cutoff(positive_scores, target), float(positive_scores[order[index]]) - 1e-5)


def false_rejection_cutoff(scores: np.ndarray, labels: np.ndarray, target: float) -> float | None:
    """Pick the lowest cutoff meeting the rejection target on calibration."""
    negatives = scores[~labels]
    if len(negatives) < MIN_VALIDATION_NEGATIVE:
        return None
    blocked = math.ceil(len(negatives) * target)
    return float(np.nextafter(np.partition(negatives, blocked - 1)[blocked - 1], np.inf))


def is_young_child_loud(event: Window) -> bool:
    return (event.condition == "room" and event.snr_db is not None
            and event.snr_db <= LOUD_ROOM_SNR and event.source.age_group == YOUNG_CHILD)


def calibration_point(cal_scores, cal_labels, room_scores, room_labels, room_voices, young_scores,
                      *, recall_target=MIN_GENUINE_RECALL):
    floors = [point for point in (
        false_rejection_cutoff(cal_scores, cal_labels, MIN_FALSE_BLOCK_RATE),
        false_rejection_cutoff(room_scores, room_labels, ROOM_FALSE_BLOCK_TARGET),
    ) if point is not None]
    ceilings = [recall_cutoff(cal_scores[cal_labels], recall_target)] if cal_labels.any() else []
    room_ceiling = room_recall_cutoff(room_scores[room_labels], room_voices, recall_target)
    if room_ceiling is not None:
        ceilings.append(room_ceiling)
    if len(young_scores):
        ceilings.append(recall_cutoff(young_scores, recall_target))
    lower = max(floors) if floors else None
    upper = min(ceilings) if ceilings else None
    if upper is None:
        return 0.0 if lower is None else lower, None, "insufficient_evidence"
    if (cal_labels.sum() < MIN_VALIDATION_POSITIVE or room_labels.sum() < MIN_VALIDATION_POSITIVE
            or (~cal_labels).sum() < MIN_VALIDATION_NEGATIVE or (~room_labels).sum() < MIN_VALIDATION_NEGATIVE):
        status = "insufficient_evidence"
    else:
        status = "tradeoff" if lower > upper else "met"
    # Use the strongest rejection permitted by the genuine-wake recall target.
    return upper, upper, status


def hard_room_wake_weights(items, scores, weights):
    """Prioritize genuine room wakes with the weakest fitting scores."""
    genuine = np.asarray([event.source.split == "train" and event.source.label
                          and event.condition == "room" and event.triggered for event, _ in items])
    if genuine.sum() < MIN_HARD_WAKE_EXAMPLES:
        return None
    lower_quartile = np.quantile(scores[genuine], 0.25)
    return weights * np.where(genuine & (scores <= lower_quartile), 2.0, 1.0)


@dataclass(frozen=True)
class LinearScorer:
    recipe: str
    weights: np.ndarray
    bias: float
    cutoff: float

    def score(self, features):
        return features @ self.weights + self.bias


def refit_selection_rooms(rows):
    selected = [event for event, _ in rows if event.source.split == REFIT_SELECTION]
    if (any(not event.triggered or event.condition != "room" for event in selected)
            or sum(event.source.label for event in selected) < MIN_VALIDATION_POSITIVE
            or sum(not event.source.label for event in selected) < MIN_VALIDATION_NEGATIVE):
        return False
    other = [event for event, _ in rows if event.source.split != REFIT_SELECTION]
    for identity in (lambda event: event.source.identity, lambda event: event.background_group,
                     lambda event: event.impulse_group):
        groups = {identity(event) for event in selected}
        if "" in groups or len(groups) < 3 or groups & {identity(event) for event in other}:
            return False
    return all(len({event.source.identity for event in selected if event.source.label == label
                    and event.source.known_group}) >= 3 for label in (True, False))


def matched_room_differences(rows, design):
    scenes = defaultdict(lambda: ([], []))
    for index, (event, _) in enumerate(rows):
        source = event.source
        if (event.condition == "room" and event.triggered and event.room_scene and source.known_group
                and event.background_group and event.impulse_group):
            key = source.identity, event.room_scene, event.background_group, event.impulse_group
            scenes[key][int(source.label)].append(index)
    differences, weights = [], []
    for negatives, positives in scenes.values():
        for positive in positives:
            for negative in negatives:
                differences.append(design[positive] - design[negative])
                weights.append(1 / (len(positives) * len(negatives)))
    weights = np.asarray(weights)
    return np.asarray(differences), (weights / weights.sum() if weights.size else weights)


def select_refit(baseline, conservative, paired, features, labels, loud):
    def counts(scorer):
        scores = scorer.score(features)
        row = quality(scores, labels, scorer.cutoff)
        for name, mask in (("noisier", loud), ("less_noisy", ~loud)):
            row[name] = quality(scores[mask], labels[mask], scorer.cutoff)
        return row

    def improves(new, old):
        return (new["false_wakes_blocked"] > old["false_wakes_blocked"]
                and new["genuine_wakes_kept"] >= old["genuine_wakes_kept"]
                and all(new[band]["genuine_wakes_kept"] >= old[band]["genuine_wakes_kept"]
                        for band in ("noisier", "less_noisy")))

    evidence = {"baseline": counts(baseline), "conservative": counts(conservative)}
    if paired is not None:
        evidence["paired"] = counts(paired)
        if all(improves(evidence["paired"], evidence[name]) for name in ("baseline", "conservative")):
            return paired, evidence
    winner = conservative if improves(evidence["conservative"], evidence["baseline"]) else baseline
    return winner, evidence


def refit_scorer(train, calibration, selection, weights, baseline, operating_point):
    from scipy.optimize import minimize
    from scipy.special import expit
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    def arrays(items):
        return (np.stack([feature for _, feature in items]).astype(np.float64),
                np.array([event.source.label for event, _ in items], dtype=bool),
                np.array([event.snr_db is not None and event.snr_db <= 8 for event, _ in items]))

    x, y, loud = arrays(train)
    xc, yc, loud_cal = arrays(calibration)
    xs, ys, loud_select = arrays(selection)
    scaler = StandardScaler().fit(x)
    scaled = scaler.transform(x)
    design = np.column_stack((scaled, np.ones(len(x))))
    pos = design[y]
    room_cal = np.array([event.condition == "room" for event, _ in calibration])
    base_kept = yc & (baseline.score(xc) >= baseline.cutoff)
    protection = (yc, yc & room_cal & loud_cal, yc & room_cal & ~loud_cal)
    pairs, pair_weights = matched_room_differences(train, design)
    sample_weights = np.asarray(weights, dtype=np.float64)
    sample_weights = sample_weights / sample_weights.mean()
    balanced = sample_weights.copy()
    for label in (y, ~y):
        balanced[label] *= .5 / balanced[label].sum()

    def candidate(recipe, coefficients, bias, previous=None):
        scores = xc @ coefficients + bias
        cutoff = operating_point(scores)[0]
        required_kept = [(mask, int((base_kept & mask).sum())) for mask in protection]
        required_kept.append((base_kept, int(base_kept.sum()) - 1))
        for relevant, required in required_kept:
            if required > 0:
                cutoff = min(cutoff, float(np.sort(scores[relevant])[-required]) - 1e-8)
        if previous is not None:
            kept = yc & (previous.score(xc) >= previous.cutoff)
            if kept.sum() > 1:
                cutoff = min(cutoff, float(np.sort(scores[kept])[1]) - 1e-8)
        fit = LinearScorer(recipe, coefficients, bias, cutoff)
        blocked = scores < cutoff
        rank = (int((blocked & ~yc & room_cal).sum()), int((blocked & ~yc).sum()),
                -int((blocked & base_kept).sum()), int((~blocked & yc).sum()))
        return rank, fit

    def anchored(origin, ridge, protection_weight=1.0, pair_strength=0.0):
        anchor = np.r_[origin.weights * scaler.scale_, origin.bias + origin.weights @ scaler.mean_ - origin.cutoff]
        reference = design @ anchor
        weight = balanced.copy()
        hard = y & ((reference < .7) | loud)
        weight[hard] *= protection_weight
        weight[y] *= .5 / weight[y].sum()
        floor = np.minimum(reference[y], 1.2 if pair_strength else 2.0)
        margin_penalty = .07 if pair_strength else .055

        def objective(params):
            scores = design @ params
            change = params - anchor
            retreat = np.minimum(0., pos @ params - floor)
            loss = weight @ (np.logaddexp(0, scores) - y * scores) + .5 * ridge * (change @ change)
            loss += margin_penalty * np.mean(retreat**2)
            grad = design.T @ (weight * (expit(scores) - y)) + ridge * change
            grad += (2 * margin_penalty / len(pos)) * (pos.T @ retreat)
            if pair_strength:
                gaps = pairs @ params
                loss += pair_strength * (pair_weights @ np.logaddexp(0, -gaps))
                grad -= pair_strength * (pairs.T @ (pair_weights * expit(-gaps)))
            return loss, grad

        result = minimize(objective, anchor, jac=True, method="L-BFGS-B",
                          options={"maxiter": 800, "ftol": 1e-11, "gtol": 1e-7})
        if not result.success or not np.isfinite(result.x).all():
            return None
        coefficients = result.x[:-1] / scaler.scale_
        return coefficients, float(result.x[-1] - coefficients @ scaler.mean_ + origin.cutoff)

    model = LogisticRegression(C=.2, class_weight="balanced", max_iter=1000, random_state=128)
    model.fit(scaled, y.astype(int), sample_weight=sample_weights)
    raw_weights = model.coef_[0] / scaler.scale_
    raw_bias = float(model.intercept_[0] - raw_weights @ scaler.mean_)
    baseline_scores, refit_scores = baseline.score(x), x @ raw_weights + raw_bias
    span = np.ptp(np.percentile(refit_scores, (15, 85)))
    candidates = []
    if span > 0:
        scale = np.ptp(np.percentile(baseline_scores, (15, 85))) / span
        scaled_bias = raw_bias * scale + float(np.median(baseline_scores) - np.median(refit_scores) * scale)
        for alpha in (.15, .30, .50, .70):
            candidates.append(candidate(
                "conservative_refit", (1-alpha)*baseline.weights + alpha*raw_weights*scale,
                (1-alpha)*baseline.bias + alpha*scaled_bias,
            ))
    for protect in (1., 2.5):
        for ridge in (.003, .012, .04, .13, .45):
            params = anchored(baseline, ridge, protect)
            if params is not None:
                candidates.append(candidate("conservative_refit", *params))
    if not candidates:
        return baseline, {}
    conservative = max(candidates, key=lambda row: row[0])[1]

    paired = []
    if pair_weights.size:
        for ridge in (.035, .12, .4, 1.2):
            for strength in (.25, .7, 1.4):
                params = anchored(conservative, ridge, pair_strength=strength)
                if params is not None:
                    paired.append(candidate("same_room_refit", *params, previous=conservative))

    # Calibration fixes each cutoff before the independent room comparison.
    same_room = max(paired, key=lambda row: row[0])[1] if paired else None
    return select_refit(baseline, conservative, same_room, xs, ys, loud_select)


def fit(rows, *, hard_rivals=(), pronunciation=None, firmware_recipe=False, enable_refit=True):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    buckets = {split: [item for item in rows if item[0].source.split == split] for split in SPLITS}
    train = buckets["train"]
    labels = np.asarray([event.source.label for event, _ in train])
    if labels.size < 16 or min(int(labels.sum()), int((~labels).sum())) < 5:
        raise ValueError("Too few positive and negative audio windows to fit a verifier profile")
    X = np.stack([feature for _, feature in train])
    scaler = StandardScaler().fit(X)
    features = scaler.transform(X)
    weights = np.asarray([0.5 if not event.triggered and event.condition == "recorded" else
                          0.25 if not event.triggered else
                          2.0 if event.condition in {"recorded", "verified_background"} else
                          0.75 if event.condition == "background" else
                          1.5 if event.condition == "room" else 1.0 for event, _ in train])
    # Compare the earlier matched-room weighting with a fit that reduces the
    # influence of repeated renders from one voice or recording.
    groups = [(event.source.identity, event.source.label, event.condition) for event, _ in train]
    repeats = Counter(groups)
    balanced_weights = weights / np.sqrt([repeats[group] for group in groups])
    if firmware_recipe:
        recipes = [("kaldi_class_balanced", np.ones(len(train)))]
    else:
        recipes = [("matched_room", weights), ("balanced_voices", balanced_weights)]
    if not firmware_recipe and hard_rivals and pronunciation is not None:
        hard = hard_room_rival_mask(train, hard_rivals, pronunciation)
        if hard.any():
            recipes.extend((("hard_room_rivals", weights * np.where(hard, 1.75, 1.0)),
                            ("balanced_hard_room_rivals", balanced_weights * np.where(hard, 1.75, 1.0))))

    def fit_classifier(sample_weights):
        return LogisticRegression(C=0.08, max_iter=400, class_weight="balanced").fit(
            features, labels.astype(int), sample_weight=sample_weights,
        )

    matched = None
    if not firmware_recipe:
        matched = fit_classifier(weights)
        wake_weights = hard_room_wake_weights(train, matched.decision_function(features), weights)
        if wake_weights is not None:
            recipes.append(("hard_room_wakes", wake_weights))

    def voices(items):
        return [event.source.identity if event.source.known_group else None
                for event, _ in items if event.source.label]

    def enough_young_wakes(items):
        identities = voices(items)
        return len(identities) >= MIN_VALIDATION_POSITIVE and len(set(identities) - {None}) >= 3

    def measure(items, coefficients, bias):
        return (np.asarray([float(feature @ coefficients + bias) for _, feature in items]),
                np.asarray([event.source.label for event, _ in items], dtype=bool))

    calibration = [item for item in buckets["validation"] if item[0].condition != "background"]
    test = [item for item in buckets["test"] if item[0].condition != "background"]
    room_cal = [item for item in calibration if item[0].condition == "room"]
    room_test = [item for item in test if item[0].condition == "room"]
    young_cal = [item for item in room_cal if is_young_child_loud(item[0])]
    young_test = [item for item in room_test if is_young_child_loud(item[0])]
    room_voices = voices(room_cal)
    young_cal_enough = enough_young_wakes(young_cal)
    cal_labels = np.array([event.source.label for event, _ in calibration], dtype=bool)
    room_mask = np.array([event.condition == "room" for event, _ in calibration], dtype=bool)
    room_labels = cal_labels[room_mask]
    young_mask = np.array([is_young_child_loud(event) and event.source.label for event, _ in calibration],
                          dtype=bool)

    def operating_point(scores, *, recall_target=MIN_GENUINE_RECALL):
        return calibration_point(scores, cal_labels, scores[room_mask], room_labels, room_voices,
                                 scores[young_mask] if young_cal_enough else np.empty(0),
                                 recall_target=recall_target)

    candidates = []
    for recipe, sample_weights in recipes:
        classifier = matched if matched is not None and recipe == "matched_room" else fit_classifier(sample_weights)
        coefficients = classifier.coef_[0] / scaler.scale_
        bias = float(classifier.intercept_[0] - coefficients @ scaler.mean_)
        cal_scores, _ = measure(calibration, coefficients, bias)
        room_scores = cal_scores[room_mask]
        threshold, _, status = operating_point(cal_scores)
        # Compare scorers at a fixed high-recall reference so moving the
        # operating cutoff does not change which scorer is selected.
        comparison_cutoff, _, comparison_status = operating_point(cal_scores, recall_target=SCORER_SELECTION_RECALL)
        rank = (comparison_status == "met",
                int((room_scores[~room_labels] < comparison_cutoff).sum()),
                int((cal_scores[~cal_labels] < comparison_cutoff).sum()),
                int((room_scores[room_labels] >= comparison_cutoff).sum()))
        candidates.append((rank, recipe, coefficients, bias, threshold, status, comparison_cutoff))
    rank, recipe, coefficients, bias, threshold, status, comparison_cutoff = max(
        candidates, key=lambda candidate: candidate[0])
    refit_evidence = {}
    if (enable_refit and room_labels.sum() >= MIN_VALIDATION_POSITIVE
            and (~room_labels).sum() >= MIN_VALIDATION_NEGATIVE and refit_selection_rooms(rows)):
        selection = [item for item in rows if item[0].source.split == REFIT_SELECTION]
        baseline = LinearScorer(recipe, coefficients, bias, threshold)
        scorer, refit_evidence = refit_scorer(train, calibration, selection, weights, baseline, operating_point)
        if scorer is not baseline:
            recipe, coefficients, bias, threshold = scorer.recipe, scorer.weights, scorer.bias, scorer.cutoff
            cal_scores, _ = measure(calibration, coefficients, bias)
            room_scores = cal_scores[room_mask]
            _, _, status = operating_point(cal_scores)
            if status == "met" and not (
                meets_quality(quality(cal_scores, cal_labels, threshold))
                and meets_quality(quality(room_scores, room_labels, threshold), false_block_target=ROOM_FALSE_BLOCK_TARGET)
            ):
                status = "tradeoff"
            comparison_cutoff, _, _ = operating_point(cal_scores, recall_target=SCORER_SELECTION_RECALL)

    def stats(items):
        return quality(*measure(items, coefficients, bias), threshold)

    def room_groups(items, field):
        return {getattr(event, field) for event, _ in items} - {""}

    def independent(items):
        return all(len({event.source.identity for event, _ in items
                        if event.source.known_group and event.source.label == label}) >= 3
                   for label in (True, False))

    cal_backgrounds = room_groups(room_cal, "background_group")
    test_backgrounds = room_groups(room_test, "background_group")
    cal_impulses = room_groups(room_cal, "impulse_group")
    test_impulses = room_groups(room_test, "impulse_group")
    disjoint_rooms = (min(map(len, (cal_backgrounds, test_backgrounds, cal_impulses, test_impulses))) >= 3
                      and not (cal_backgrounds & test_backgrounds or cal_impulses & test_impulses))
    room_stats = {"threshold_calibration": stats(room_cal), "held_out": stats(room_test)}
    cal_groups, test_groups = sound_alike_groups(room_cal), sound_alike_groups(room_test)
    cal_scores, _ = measure(room_cal, coefficients, bias)
    test_scores, _ = measure(room_test, coefficients, bias)
    sound_alikes = {
        "selection_genuine_recall_target": SCORER_SELECTION_RECALL,
        "selection_block_rate": sound_alike_quality(cal_groups, cal_scores, comparison_cutoff)["balanced_block_rate"],
        "threshold_calibration": sound_alike_quality(cal_groups, cal_scores, threshold),
        "held_out": sound_alike_quality(test_groups, test_scores, threshold),
    }
    val, held_out = stats(calibration), stats(test)
    young_test_stats = stats(young_test)
    young_enough = enough_young_wakes(young_test)
    young_pass = (not young_enough or
                  young_test_stats["genuine_wakes_kept"] / young_test_stats["genuine_wakes"] >= MIN_GENUINE_RECALL)
    enforcement_checks = {
        "independent_rooms": disjoint_rooms and independent(room_cal) and independent(room_test),
        "calibration": meets_quality(val) and meets_quality(room_stats["threshold_calibration"]),
        "held_out": meets_quality(held_out) and meets_quality(room_stats["held_out"]),
        "young_children": young_pass,
    }
    mode = "enforce" if all(enforcement_checks.values()) else "observe"
    fitting_rooms = [event for event, _ in train if event.condition == "room"]
    room_stats.update(
        fitting_genuine_wakes=sum(event.source.label for event in fitting_rooms),
        fitting_false_wakes=sum(not event.source.label for event in fitting_rooms),
        calibration_voices=len(set(room_voices) - {None}),
        held_out_voices=len(set(voices(room_test)) - {None}),
        calibration_backgrounds=len(cal_backgrounds),
        held_out_backgrounds=len(test_backgrounds),
        independent_rooms=disjoint_rooms,
        genuine_recall_target=MIN_GENUINE_RECALL,
        false_block_target=ROOM_FALSE_BLOCK_TARGET,
        enforce_false_block_minimum=MIN_FALSE_BLOCK_RATE,
        enforcement_checks=enforcement_checks,
        calibration_status=status,
        fit_recipe=recipe,
        calibration_fit_rank=rank,
        sound_alikes=sound_alikes,
    )
    if refit_evidence:
        room_stats["refit_selection"] = refit_evidence
    room_stats["young_child_loud"] = {
        "snr_db": LOUD_ROOM_SNR,
        "threshold_calibration": stats(young_cal),
        "held_out": young_test_stats,
        "calibration_voices": len(set(voices(young_cal)) - {None}),
        "held_out_voices": len(set(voices(young_test)) - {None}),
        "holdout_evidence_sufficient": young_enough,
    }
    room_stats["background_only"] = {
        split: stats([item for item in buckets[split] if item[0].condition == "background"])
        for split in ("validation", "test")
    }
    background = {split: [item for item in buckets[split] if item[0].condition == "verified_background"]
                  for split in SPLITS}
    room_stats["verified_background"] = {
        split: dict(stats(items), recording_groups=len({event.source.identity for event, _ in items}))
        for split, items in background.items()
    }
    return coefficients.tolist(), bias, threshold, mode, val, held_out, room_stats


def atomic_json(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    name = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
            name = stream.name
            json.dump(row, stream, ensure_ascii=False, allow_nan=False, indent=2)
            stream.write("\n")
        os.replace(name, path)
    finally:
        if name:
            Path(name).unlink(missing_ok=True)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phrase", required=True)
    parser.add_argument("--language", default="en")
    for field in ("detector", "detector-metadata", "generated", "personal", "negatives", "output"):
        parser.add_argument("--" + field, type=Path, required=True)
    parser.add_argument("--generated-negatives", action="append", type=Path, default=[])
    parser.add_argument("--background", action="append", type=Path, default=[])
    parser.add_argument("--mined-negatives", type=Path)
    parser.add_argument("--room-ir", type=Path)
    parser.add_argument("--bundle-dir", type=Path)
    parser.add_argument("--safe-word")
    parser.add_argument("--negative-generator", type=Path)
    parser.add_argument("--tts-generator", type=Path)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--tts-mode", default="hybrid")
    parser.add_argument("--accent", default="mixed")
    parser.add_argument("--piper-model", action="append", default=[])
    parser.add_argument("--room-piper-model", type=Path)
    parser.add_argument("--room-training-speech", type=Path)
    parser.add_argument("--background-qa-cache", type=Path)
    return parser.parse_args(argv)


def synthesize_negatives(args, names: list[str]) -> list[Path]:
    if not args.negative_generator or not args.tts_generator or not args.data_dir:
        return []
    key = hashlib.sha256(json.dumps([args.phrase.casefold(), names]).encode()).hexdigest()[:16]
    root = args.data_dir / "verifier_generated_negatives" / key
    command = [
        sys.executable, str(args.negative_generator), "--phrases-json", json.dumps(names),
        "--target-phrase", args.phrase, "--root-dir", str(root),
        "--generator-script", str(args.tts_generator), "--data-dir", str(args.data_dir),
        "--language", "en", "--english-accent", args.accent, "--tts-mode", args.tts_mode,
        "--samples-per-phrase", "64",
    ]
    for voice in args.piper_model:
        command.extend(("--piper-model", voice))
    completed = subprocess.run(command, check=False)
    if completed.returncode != 0:
        completed = [path for path in sorted((root / "by_phrase").glob("*"))
                     if (path / ".generation_manifest.json").is_file()]
        print(f"Room verifier: sound-alike synthesis stopped with {len(completed)} completed phrases.", flush=True)
        return completed
    return [root / "combined"]


def synthesize_continuation(args) -> Path | None:
    if not args.tts_generator or not args.data_dir:
        return None
    root = args.data_dir / "verifier_generated_negatives" / "english_continuations"
    command = [
        sys.executable, str(args.tts_generator), CONTINUATION,
        "--output-dir", str(root), "--data-dir", str(args.data_dir), "--samples", "32",
        "--language", "en", "--english-accent", args.accent, "--tts-mode", "piper",
        "--child-voice-mix", "off",
    ]
    for voice in args.piper_model:
        command.extend(("--piper-model", voice))
    if subprocess.run(command, check=False).returncode:
        print("Room verifier: continuing without command tails because local speech generation was unavailable.", flush=True)
        return None
    return root


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.language.casefold().replace("_", "-").split("-")[0] != "en":
        print("Room verifier skipped: the current acoustic model supports English.", flush=True)
        return 0
    if bool(args.bundle_dir) != bool(args.safe_word):
        raise ValueError("Publishing requires both a bundle directory and wake-word slug")
    print("Training on-device wake verifier", flush=True)
    pronunciations = Pronunciations()
    folders = list(args.generated_negatives)
    # The detector has already synthesized Phrases to reject. Reuse its
    # manifest and recordings, and generate missing automatic sound-alikes.
    available = {name.casefold(): name for folder in folders for name in generated_phrases(folder).values()
                 if not contains_wake(name, args.phrase)}
    user_rivals = list(available.values())
    automatic_rivals = confusables(args.phrase, pronunciations)
    missing = [name for name in automatic_rivals if name.casefold() not in available]
    names = [*user_rivals, *missing]
    if missing:
        folders.extend(synthesize_negatives(args, missing))
    continuation = synthesize_continuation(args)
    detector_cutoff, detector_window = detector_settings(args.detector_metadata)
    windows, counts, background_scan = capture_windows(args, folders, detector_cutoff, detector_window, continuation,
                                      rival_names=names)
    base_windows = [window for window in windows if not window.extra_hard_room]
    default_options = decoder_options(args.phrase, names, base_windows, pronunciations, user_rivals=user_rivals)
    options = [(strategy, rivals, decoder, pronunciations, False)
               for strategy, rivals, decoder in default_options]
    try:
        fitting_phrases = {window.source.phrase for window in base_windows if window.source.split == "train"}
        kaldi = KaldiPronunciations({args.phrase, *names, *fitting_phrases})
        kaldi_options = decoder_options(args.phrase, names, base_windows, kaldi, user_rivals=user_rivals)
        options.extend((strategy, rivals, decoder, kaldi, True) for strategy, rivals, decoder in kaldi_options)
    except (OSError, ValueError) as error:
        print(f"Room verifier: the Kaldi pronunciation fit was unavailable ({error}).", flush=True)
    acoustic = Acoustic()
    costs = []
    for index, window in enumerate(windows, start=1):
        costs.append(acoustic.phone_costs(window.pcm))
        if index % 150 == 0:
            print(f"Room verifier replay: {index}/{len(windows)} acoustic windows", flush=True)
    fits = []
    features = {}
    selection_indices = [index for index, window in enumerate(windows) if window.source.split == REFIT_SELECTION]
    common_rooms = refit_selection_rooms(list(zip(windows, costs, strict=True)))

    def selection_for(decoder):
        key = json.dumps(decoder, separators=(",", ":"))
        return [(windows[index], features[key][index]) for index in selection_indices]

    def candidate_rank(row):
        _, decoder, extra_rooms, _, result, _, _ = row
        fallback = profile_selection_rank(result[-1], extra_rooms)
        if not common_rooms:
            return fallback
        return (*shared_room_rank(shared_room_quality(selection_for(decoder), result)), *fallback)

    for strategy, rivals, decoder, pronunciation, firmware_recipe in options:
        key = json.dumps(decoder, separators=(",", ":"))
        if key not in features:
            features[key] = [decoder_features(score, decoder) for score in costs]
        examples = list(zip(windows, features[key], strict=True))
        base = [item for item in examples if not item[0].extra_hard_room]
        variants = [(False, base)]
        if len(examples) > len(base):
            variants.append((True, examples))
        for extra_rooms, variant in variants:
            result = fit(variant, hard_rivals=rivals, pronunciation=pronunciation, firmware_recipe=firmware_recipe,
                         enable_refit=False)
            fits.append((strategy, decoder, extra_rooms, firmware_recipe, result, rivals, pronunciation))

    if common_rooms:
        # Try refits for the strongest measured candidates. They all use the
        # exact same held-out rooms, with final test rooms kept independent.
        finalists = sorted(fits, key=candidate_rank, reverse=True)[:3]
        for strategy, decoder, extra_rooms, firmware_recipe, _, rivals, pronunciation in finalists:
            key = json.dumps(decoder, separators=(",", ":"))
            chosen = [(window, feature) for window, feature in zip(windows, features[key], strict=True)
                      if extra_rooms or not window.extra_hard_room]
            result = fit(chosen, hard_rivals=rivals, pronunciation=pronunciation, firmware_recipe=firmware_recipe)
            fits.append((strategy, decoder, extra_rooms, firmware_recipe, result, rivals, pronunciation))

    strategy, decoder, extra_rooms, firmware_recipe, result, _, _ = max(fits, key=candidate_rank)
    coefficients, bias, cutoff, mode, cal, test, room = result
    room.pop("calibration_fit_rank")
    if common_rooms:
        room["shared_room_selection"] = shared_room_quality(selection_for(decoder), result)
    room["detector_and_verifier"] = detector_and_verifier_room_quality(counts, room["held_out"], extra_rooms=extra_rooms)
    # The satellite profile has a fixed size limit. Keep the aggregate over
    # every eligible phrase and include details for the largest misses.
    for phase in ("threshold_calibration", "held_out"):
        report = room["sound_alikes"][phase]
        phrases = report["phrases"]
        report["evaluated_phrases"] = len(phrases)
        hardest = sorted(phrases.items(), key=lambda item: item[1]["balanced_block_rate"])
        report["phrases"] = dict(hardest[:RIVAL_LIMIT])
    room["rival_strategy"] = strategy
    room["used_extra_hard_rooms"] = extra_rooms
    for split, scanned in background_scan.items():
        room["verified_background"][split].update(scanned)
    if background_scan:
        for split in SPLITS:
            result = room["verified_background"][split]
            print(f"Room verifier background {split}: {result['false_wakes_blocked']}/{result['false_wakes']} "
                  f"verified false triggers blocked from {result['recording_groups']} recording groups.", flush=True)
    room["pronunciation_source"] = "rhasspy_kaldi" if firmware_recipe else "espeak"
    room["cutoff_policy"] = "genuine_recall_limit"
    with args.detector.open("rb") as stream:
        digest = hashlib.sha256(stream.read()).hexdigest()
    profile = {
        "version": 1, "type": PROFILE_TYPE, "wake_word": args.phrase, "language": "en",
        "detector_sha256": digest, "acoustic_sha256": ACOUSTIC_ID,
        "sample_rate": SAMPLE_RATE, "window_samples": CLIP_SAMPLES,
        "detector_policy": {"threshold": detector_cutoff,
                            "sliding_window": detector_window,
                            "environment": "balanced"},
        "decoder": decoder, "score_weights": coefficients, "score_bias": bias,
        "threshold": cutoff, "recommended_mode": mode,
        "validation": {"threshold_calibration": cal, "held_out": test, "room_noise": room,
                       "scored_windows": counts},
    }
    atomic_json(args.output, profile)
    if args.bundle_dir:
        from wake_bundle import publish_wake_verifier
        publish_wake_verifier(trained_dir=args.bundle_dir, safe_word=args.safe_word, model_path=args.output)
    noisy = room["held_out"]
    print(f"Room verifier fitted with {room['fit_recipe'].replace('_', ' ')} "
          f"and {room['rival_strategy'].replace('_', ' ')}"
          f"{' with extra hard-rival rooms' if extra_rooms else ''}. Calibration used {room['calibration_voices']} voices and "
          f"{room['calibration_backgrounds']} room backgrounds.", flush=True)
    if (balanced := room["sound_alikes"]["selection_block_rate"]) is not None:
        rivals = room["sound_alikes"]["threshold_calibration"]["evaluated_phrases"]
        print(f"Room verifier sound-alike calibration: {balanced:.1%} balanced blocking at the "
              f"{SCORER_SELECTION_RECALL:.0%} scorer-selection recall target across {rivals} phrases.", flush=True)
    if room["calibration_status"] == "tradeoff":
        print(f"Room verifier calibration stayed below the room false-wake blocking goal. "
              f"The cutoff prioritizes keeping {MIN_GENUINE_RECALL:.0%} of genuine wakes.", flush=True)
    elif room["calibration_status"] == "insufficient_evidence":
        print("Room verifier calibration has too few eligible wakes to assess both targets.", flush=True)
    print(f"Room verifier room fitting used {room['fitting_genuine_wakes']} genuine wakes and "
          f"{room['fitting_false_wakes']} false triggers.", flush=True)
    print(f"Room verifier room-noise holdout: {noisy['genuine_wakes_kept']}/{noisy['genuine_wakes']} genuine wakes "
          f"kept, {noisy['false_wakes_blocked']}/{noisy['false_wakes']} false wakes blocked.", flush=True)
    child = room["young_child_loud"]["held_out"]
    if child["genuine_wakes"]:
        print(f"Room verifier young-child loud-room holdout (+{LOUD_ROOM_SNR} dB): "
              f"{child['genuine_wakes_kept']}/{child['genuine_wakes']} genuine wakes kept.", flush=True)
    print(f"Room verifier ready with {test['genuine_wakes_kept']}/{test['genuine_wakes']} "
          f"held-out wakes kept and {test['false_wakes_blocked']}/{test['false_wakes']} false wakes blocked.", flush=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, OSError, RuntimeError) as error:
        print(f"Room verifier unavailable: {error}", file=sys.stderr, flush=True)
        raise SystemExit(1) from error
