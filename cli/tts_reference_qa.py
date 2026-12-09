#!/usr/bin/env python3
"""Batch semantic and speech-presence QA for synthetic voice references."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
import platform
import re
import sys
import threading
import unicodedata
import wave
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any


MIN_PHRASE_SIMILARITY = 0.68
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


def normalize_text(value: Any) -> str:
    text = unicodedata.normalize("NFKC", str(value or "")).casefold().replace("_", " ")
    text = re.sub(r"[^\w]+", " ", text, flags=re.UNICODE)
    return re.sub(r"\s+", " ", text).strip()


def phrase_similarity(transcript: Any, expected_phrase: Any) -> float:
    transcript_words = normalize_text(transcript).split()
    phrase_words = normalize_text(expected_phrase).split()
    if not transcript_words or not phrase_words:
        return 0.0
    phrase_token = "".join(phrase_words)
    best_score = 0.0
    minimum_words = max(1, len(phrase_words) - 1)
    maximum_words = min(len(transcript_words), len(phrase_words) + 1)
    for word_count in range(minimum_words, maximum_words + 1):
        for start in range(0, len(transcript_words) - word_count + 1):
            candidate = "".join(transcript_words[start : start + word_count])
            best_score = max(best_score, SequenceMatcher(None, candidate, phrase_token).ratio())
    return best_score


def transcript_matches_phrase(transcript: Any, expected_phrase: Any) -> bool:
    transcript_words = normalize_text(transcript).split()
    phrase_words = normalize_text(expected_phrase).split()
    if not transcript_words or not phrase_words:
        return False
    transcript_token = "".join(transcript_words)
    phrase_token = "".join(phrase_words)
    complete_phrase = transcript_token.count(phrase_token) == 1
    has_full_word_shape = len(transcript_words) >= len(phrase_words)
    has_single_utterance_shape = len(transcript_words) <= len(phrase_words) + 1
    repeats_expected_word = any(
        transcript_words.count(word) > phrase_words.count(word)
        for word in set(phrase_words)
    )
    return has_single_utterance_shape and not repeats_expected_word and (
        complete_phrase
        or (
            has_full_word_shape
            and phrase_similarity(transcript, expected_phrase) >= MIN_PHRASE_SIMILARITY
        )
    )


def semantic_rejection_reason(
    transcript: Any,
    expected_phrase: Any,
    detected_speech_ratio: float,
) -> str:
    """Distinguish obvious decoder collapse from an uncertain ASR mismatch."""

    transcript_words = normalize_text(transcript).split()
    phrase_words = normalize_text(expected_phrase).split()
    transcript_token = "".join(transcript_words)
    phrase_token = "".join(phrase_words)
    if phrase_token and transcript_token.count(phrase_token) > 1:
        return "repeated_phrase"
    if any(
        transcript_words.count(word) > phrase_words.count(word)
        for word in set(phrase_words)
    ):
        return "repeated_phrase"
    if not transcript_token:
        return "no_speech_detected" if detected_speech_ratio < MIN_SPEECH_RATIO else "decoder_collapse"
    # OmniVoice's failed diffusion samples commonly become one sustained
    # vowel/hum (Whisper renders these as "ehhhh", "aaaa", or "hmm").
    if len(transcript_token) >= 3 and set(transcript_token) <= set("aeiouhmy"):
        return "decoder_collapse"
    return "phrase_mismatch"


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
        "--speech-only",
        action="store_true",
        help="Use VAD only; intended for fast corpus-wide decoder-collapse filtering.",
    )
    parser.add_argument(
        "--detect-repeats",
        action="store_true",
        help="Run the Kaldi repeat check during an otherwise acoustic-only generated-sample pass.",
    )
    parser.add_argument(
        "--profile",
        choices=tuple(ACOUSTIC_LIMITS),
        help="Apply strict provider-specific corpus safety limits.",
    )
    return parser.parse_args()


def _large_apple_cpu() -> bool:
    return sys.platform == "darwin" and platform.machine() == "arm64" and (os.cpu_count() or 1) >= 24


def qa_workers(device: str) -> int:
    default = (8 if _large_apple_cpu() else min(4, max(1, (os.cpu_count() or 1) // 4))) if device == "cpu" else 1
    value = int(os.environ.get("MWW_TTS_QA_WORKERS", str(default)))
    if value < 1:
        raise ValueError("MWW_TTS_QA_WORKERS must be positive")
    return value


def qa_cpu_threads(device: str, workers: int) -> int:
    budget = min(24, os.cpu_count() or 1) if device == "cpu" and _large_apple_cpu() else (os.cpu_count() or 1)
    return min(4, max(1, budget // workers))


def check_entry(entry, vad_model, whisper_model, args, language, semantic_checked, acoustic=None):
    path = Path(entry["path"])
    acoustic_reason = "accepted"
    if acoustic is None:
        try:
            detected_speech_ratio = speech_ratio(path, vad_model)
            metrics = acoustic_metrics(path)
        except Exception as error:
            return {"id": entry["id"], "accepted": False,
                    "reason": f"speech_detection_failed: {error}", "transcript": "",
                    "similarity": 0.0, "speech_ratio": 0.0, "semantic_checked": semantic_checked}
        if args.profile:
            acoustic_reason = acoustic_rejection_reason(
                metrics, detected_speech_ratio, args.profile,
                float(entry.get("minimum_duration", 0.25)), float(entry.get("maximum_duration", 5.0)))
    else:
        detected_speech_ratio = acoustic["speech_ratio"]
        metrics = acoustic["acoustic_metrics"]
    transcript, similarity = "", 0.0
    if acoustic_reason != "accepted":
        accepted, reason = False, acoustic_reason
    elif whisper_model is not None:
        segments, _info = whisper_model.transcribe(
            str(path), language=language, beam_size=1, condition_on_previous_text=False)
        transcript = re.sub(r"\s+", " ", " ".join(str(segment.text or "").strip() for segment in segments)).strip()
        similarity = phrase_similarity(transcript, args.phrase)
        if getattr(args, "speech_only", False):
            accepted = semantic_rejection_reason(transcript, args.phrase, detected_speech_ratio) != "repeated_phrase"
            reason = "accepted" if accepted else "repeated_phrase"
        else:
            accepted = transcript_matches_phrase(transcript, args.phrase)
            reason = "accepted" if accepted else semantic_rejection_reason(transcript, args.phrase, detected_speech_ratio)
    else:
        accepted = True if args.profile else detected_speech_ratio >= MIN_SPEECH_RATIO
        reason = "accepted" if accepted else "no_speech_detected"
    return {"id": entry["id"], "accepted": accepted, "reason": reason, "transcript": transcript,
            "similarity": round(similarity, 4), "speech_ratio": round(detected_speech_ratio, 4),
            "acoustic_metrics": {key: round(value, 6) for key, value in metrics.items()},
            "semantic_checked": semantic_checked}


def check_entries(entries, vad_factory, whisper_model, args, language, semantic_checked, workers, acoustics=None):
    # VAD carries recurrent state. Each thread owns its own VAD instance;
    # CTranslate2's inter-worker pool safely shares the Whisper weights.
    local = threading.local()
    def check(entry):
        acoustic = acoustics[entry["id"]] if acoustics is not None else None
        if acoustic is None and not hasattr(local, "vad"):
            local.vad = vad_factory()
        return check_entry(entry, getattr(local, "vad", None), whisper_model, args, language,
                           semantic_checked, acoustic)
    results = []
    if workers == 1:
        iterator, executor = map(check, entries), None
    else:
        executor = ThreadPoolExecutor(max_workers=workers)
        iterator = executor.map(check, entries)
    try:
        for index, result in enumerate(iterator, 1):
            results.append(result)
            if index % 25 == 0 or index == len(entries):
                print(f"Checking speech: {index}/{len(entries)} clip(s)", flush=True)
    finally:
        if executor is not None:
            executor.shutdown(wait=True)
    return results


def speech_qa(entries, args, language, vad_factory):
    workers = qa_workers("cpu")
    kaldi = None
    decisions = {}
    acoustic_rows = None
    if args.profile and (not args.speech_only or args.detect_repeats):
        try:
            from kaldi_tts_qa import PhraseQA

            # The same model cache backs local and isolated community jobs.
            cache = Path(os.environ.get("HF_HOME") or args.download_root) / "trainer-speech-qa"
            kaldi = PhraseQA.create(args.phrase, language, cache)
            if kaldi is not None:
                acoustic = check_entries(entries, vad_factory, None, args, language, False, workers)
                acoustic_rows = {result["id"]: result for result in acoustic}
                candidates = [entry for entry in entries if acoustic_rows[entry["id"]]["accepted"]]
                decisions = kaldi.check(candidates, read_resampled_audio) if candidates else {}
                repeats = sum(reason == "repeated_phrase" for _, reason, _ in decisions.values())
                print(f"Speech QA: Kaldi checked {len(candidates)} clip(s), rejected {repeats} repeat(s)", flush=True)
        except Exception as error:
            print(f"Speech QA: Kaldi unavailable, using the regular QA check ({error})", flush=True)
            kaldi = None
            decisions = {}
            acoustic_rows = None

    try:
        from faster_whisper.tokenizer import _LANGUAGE_CODES

        whisper_supported = language in set(_LANGUAGE_CODES)
    except ImportError:
        whisper_supported = False
    semantic_checked = not args.speech_only and whisper_supported

    if acoustic_rows is None:
        pending = entries
    else:
        for identifier, (accepted, reason, transcript) in decisions.items():
            if not accepted:
                acoustic_rows[identifier].update(accepted=False, reason=reason, transcript=transcript)
        pending = [
            entry for entry in entries
            if acoustic_rows[entry["id"]]["accepted"]
            and (semantic_checked or (args.detect_repeats and entry["id"] not in decisions))
        ]

    whisper_model = None
    use_whisper = semantic_checked or (args.detect_repeats and whisper_supported)
    if use_whisper and pending:
        import ctranslate2
        from faster_whisper import WhisperModel

        device = "cuda" if int(ctranslate2.get_cuda_device_count()) > 0 else "cpu"
        compute_type = "float16" if device == "cuda" else "int8"
        model_name = "small.en" if language == "en" else "small"
        workers = qa_workers(device)
        cpu_threads = qa_cpu_threads(device, workers)
        print(f"Speech QA: {model_name} on {device} ({compute_type}); {workers} concurrent clips, {cpu_threads} CPU threads each", flush=True)
        args.download_root.mkdir(parents=True, exist_ok=True)
        whisper_model = WhisperModel(
            model_name,
            device=device,
            compute_type=compute_type,
            cpu_threads=cpu_threads,
            num_workers=workers,
            download_root=str(args.download_root),
        )

    results = []
    if pending and (use_whisper or acoustic_rows is None):
        results = check_entries(
            pending, vad_factory, whisper_model, args, language, semantic_checked, workers, acoustic_rows,
        )
    if acoustic_rows is None:
        return results

    recovered = 0
    for result in results:
        identifier = result["id"]
        if (result["reason"] == "phrase_mismatch" and decisions.get(identifier, (False,))[0]
                and kaldi.confirms_spelling(result["transcript"])):
            result.update(accepted=True, reason="kaldi_pronunciation_match")
            recovered += 1
        acoustic_rows[identifier] = result
    if semantic_checked:
        for result in acoustic_rows.values():
            result["semantic_checked"] = True
    if recovered:
        print(f"Speech QA: Kaldi recovered {recovered} clip(s) with a matching pronunciation", flush=True)
    return [acoustic_rows[entry["id"]] for entry in entries]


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
