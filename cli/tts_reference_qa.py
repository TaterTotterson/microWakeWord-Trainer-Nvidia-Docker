#!/usr/bin/env python3
"""Acoustic and Kaldi repeat checks for generated wake-word audio."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
import platform
import re
import sys
import threading
import wave
from pathlib import Path


MIN_SPEECH_RATIO = 0.20

ACOUSTIC_LIMITS = {
    "omnivoice": {
        "minimum_speech_ratio": 0.25,
        "maximum_spectral_flatness": 0.18,
        "maximum_high_frequency_ratio": 0.30,
        "maximum_zero_crossing_rate": 0.28,
    },
    "qwen3": {
        "minimum_speech_ratio": 0.15,
        "maximum_spectral_flatness": 0.25,
        "maximum_high_frequency_ratio": 0.35,
        "maximum_zero_crossing_rate": 0.32,
        # Clean Qwen voices occasionally miss Silero VAD while retaining a
        # strongly harmonic speech spectrum.  This avoids rejecting those
        # clips while still rejecting broadband static.
        "vad_bypass_flatness": 0.11,
    },
    "moss": {
        "minimum_speech_ratio": 0.20,
        "maximum_spectral_flatness": 0.22,
        "maximum_high_frequency_ratio": 0.32,
        "maximum_zero_crossing_rate": 0.30,
        "vad_bypass_flatness": 0.10,
    },
    "piper": {
        "minimum_speech_ratio": 0.18,
        "maximum_spectral_flatness": 0.22,
        "maximum_high_frequency_ratio": 0.32,
        "maximum_zero_crossing_rate": 0.30,
        "vad_bypass_flatness": 0.10,
    },
    "pocket": {
        "minimum_speech_ratio": 0.20,
        "maximum_spectral_flatness": 0.22,
        "maximum_high_frequency_ratio": 0.32,
        "maximum_zero_crossing_rate": 0.30,
        "vad_bypass_flatness": 0.10,
    },
}


def read_resampled_audio(path: Path):
    import numpy as np

    with wave.open(str(path), "rb") as stream:
        channels = stream.getnchannels()
        sample_width = stream.getsampwidth()
        sample_rate = stream.getframerate()
        frames = stream.getnframes()
        raw = stream.readframes(frames)
    if channels < 1 or sample_width != 2 or sample_rate <= 0 or not raw:
        raise ValueError("expected PCM16 WAV audio")
    audio = np.frombuffer(raw, dtype="<i2").astype(np.float32)
    if channels > 1:
        audio = audio.reshape(-1, channels).mean(axis=1)
    audio /= 32768.0
    if sample_rate != 16000:
        output_length = max(1, round(len(audio) * 16000 / sample_rate))
        source_positions = np.arange(len(audio), dtype=np.float64)
        target_positions = np.arange(output_length, dtype=np.float64) * (sample_rate / 16000)
        audio = np.interp(target_positions, source_positions, audio).astype(np.float32)
    return audio


def speech_ratio(path: Path, vad_model) -> float:
    import torch
    from silero_vad import get_speech_timestamps

    audio = read_resampled_audio(path)
    timestamps = get_speech_timestamps(
        torch.from_numpy(audio),
        vad_model,
        sampling_rate=16000,
        threshold=0.5,
    )
    speech_samples = sum(item["end"] - item["start"] for item in timestamps)
    return speech_samples / max(1, len(audio))


def acoustic_metrics(path: Path) -> dict[str, float]:
    """Return inexpensive measurements that separate speech from static."""

    import numpy as np

    audio = read_resampled_audio(path)
    if not len(audio):
        raise ValueError("empty audio")
    centered = audio - float(np.mean(audio))
    peak = float(np.max(np.abs(centered)))
    rms = float(np.sqrt(np.mean(np.square(centered))))
    clipped_ratio = float(np.mean(np.abs(audio) >= 0.999))
    zero_crossing_rate = float(np.mean(centered[:-1] * centered[1:] < 0)) if len(centered) > 1 else 1.0

    frame_size = 512
    hop = 256
    spectra = []
    window = np.hanning(frame_size).astype(np.float32)
    padded = np.pad(centered, (0, max(0, frame_size - len(centered))))
    for start in range(0, max(1, len(padded) - frame_size + 1), hop):
        frame = padded[start : start + frame_size]
        if len(frame) < frame_size:
            frame = np.pad(frame, (0, frame_size - len(frame)))
        if float(np.sqrt(np.mean(np.square(frame)))) < 0.001:
            continue
        spectra.append(np.square(np.abs(np.fft.rfft(frame * window))))
    if spectra:
        power = np.mean(np.stack(spectra), axis=0) + 1e-12
        useful = power[3:]
        spectral_flatness = float(np.exp(np.mean(np.log(useful))) / np.mean(useful))
        frequencies = np.fft.rfftfreq(frame_size, 1.0 / 16000.0)
        high_frequency_ratio = float(
            np.sum(power[frequencies >= 4000.0]) / max(1e-12, np.sum(power[frequencies >= 80.0]))
        )
    else:
        spectral_flatness = 1.0
        high_frequency_ratio = 1.0
    return {
        "duration": len(audio) / 16000.0,
        "rms": rms,
        "peak": peak,
        "clipped_ratio": clipped_ratio,
        "dc_offset": abs(float(np.mean(audio))),
        "spectral_flatness": spectral_flatness,
        "high_frequency_ratio": high_frequency_ratio,
        "zero_crossing_rate": zero_crossing_rate,
    }


def acoustic_rejection_reason(
    metrics: dict[str, float],
    detected_speech_ratio: float,
    profile: str,
    minimum_duration: float,
    maximum_duration: float,
) -> str:
    limits = ACOUSTIC_LIMITS[profile]
    if metrics["duration"] < minimum_duration:
        return "too_short"
    if metrics["duration"] > maximum_duration:
        return "too_long_or_rambling"
    if metrics["rms"] < 0.004:
        return "too_quiet"
    if metrics["rms"] > 0.55 or metrics["clipped_ratio"] > 0.01:
        return "clipped_or_overdriven"
    if metrics["dc_offset"] > 0.05:
        return "dc_offset"
    if metrics["spectral_flatness"] > limits["maximum_spectral_flatness"]:
        return "static_or_broadband_noise"
    if metrics["high_frequency_ratio"] > limits["maximum_high_frequency_ratio"]:
        return "high_frequency_noise"
    if metrics["zero_crossing_rate"] > limits["maximum_zero_crossing_rate"]:
        return "noise_like_waveform"
    vad_bypass = limits.get("vad_bypass_flatness", -1.0)
    if detected_speech_ratio < limits["minimum_speech_ratio"] and metrics["spectral_flatness"] > vad_bypass:
        return "no_speech_detected"
    return "accepted"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-jsonl", type=Path, required=True)
    parser.add_argument("--output-jsonl", type=Path, required=True)
    parser.add_argument("--phrase", required=True)
    parser.add_argument("--language", required=True)
    parser.add_argument("--download-root", type=Path, required=True)
    parser.add_argument(
        "--profile",
        choices=tuple(ACOUSTIC_LIMITS),
        help="Apply strict provider-specific corpus safety limits.",
    )
    return parser.parse_args()


def _large_apple_cpu() -> bool:
    return sys.platform == "darwin" and platform.machine() == "arm64" and (os.cpu_count() or 1) >= 24


def qa_workers() -> int:
    default = 8 if _large_apple_cpu() else min(4, max(1, (os.cpu_count() or 1) // 4))
    value = int(os.environ.get("MWW_TTS_QA_WORKERS", str(default)))
    if value < 1:
        raise ValueError("MWW_TTS_QA_WORKERS must be positive")
    return value


def check_entry(entry, vad_model, args):
    path = Path(entry["path"])
    try:
        detected_speech_ratio = speech_ratio(path, vad_model)
        metrics = acoustic_metrics(path)
    except Exception as error:
        return {"id": entry["id"], "accepted": False,
                "reason": f"speech_detection_failed: {error}", "transcript": "",
                "speech_ratio": 0.0}
    if args.profile:
        reason = acoustic_rejection_reason(
            metrics, detected_speech_ratio, args.profile,
            float(entry.get("minimum_duration", 0.25)), float(entry.get("maximum_duration", 5.0)),
        )
    else:
        reason = "accepted" if detected_speech_ratio >= MIN_SPEECH_RATIO else "no_speech_detected"
    return {"id": entry["id"], "accepted": reason == "accepted", "reason": reason, "transcript": "",
            "speech_ratio": round(detected_speech_ratio, 4),
            "acoustic_metrics": {key: round(value, 6) for key, value in metrics.items()}}


def check_entries(entries, vad_factory, args, workers):
    local = threading.local()

    def check(entry):
        if not hasattr(local, "vad"):
            local.vad = vad_factory()
        return check_entry(entry, local.vad, args)

    if workers == 1:
        return list(map(check, entries))
    results = []
    with ThreadPoolExecutor(max_workers=workers) as executor:
        for index, result in enumerate(executor.map(check, entries), 1):
            results.append(result)
            if index % 25 == 0 or index == len(entries):
                print(f"Checking speech: {index}/{len(entries)} clip(s)", flush=True)
    return results


def speech_qa(entries, args, language, vad_factory):
    results = check_entries(entries, vad_factory, args, qa_workers())
    by_id = {result["id"]: result for result in results if result["accepted"]}
    candidates = [entry for entry in entries if entry["id"] in by_id]
    if not candidates:
        return results

    from kaldi_tts_qa import PhraseQA

    cache = Path(os.environ.get("HF_HOME") or args.download_root) / "trainer-speech-qa"
    kaldi = PhraseQA.create(args.phrase, language, cache)
    if kaldi is None:
        print("Speech QA: using acoustic checks for this phrase and platform.", flush=True)
        return results
    decisions = kaldi.check(candidates, read_resampled_audio)
    rejected = 0
    for identifier, (accepted, reason, transcript) in decisions.items():
        if not accepted:
            by_id[identifier].update(accepted=False, reason=reason, transcript=transcript)
            rejected += 1
    print(f"Speech QA: Kaldi checked {len(candidates)} clip(s), rejected {rejected} repeat(s)", flush=True)
    return results


def main() -> int:
    args = parse_args()
    entries = [
        json.loads(line)
        for line in args.input_jsonl.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    from silero_vad import load_silero_vad

    language = re.split(r"[-_]", args.language.strip().lower(), maxsplit=1)[0]
    results = speech_qa(entries, args, language, lambda: load_silero_vad(onnx=True))

    args.output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with args.output_jsonl.open("w", encoding="utf-8") as stream:
        for result in results:
            stream.write(json.dumps(result, ensure_ascii=False) + "\n")
    accepted_count = sum(bool(result["accepted"]) for result in results)
    print(f"Reference QA accepted {accepted_count}/{len(results)} clip(s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
