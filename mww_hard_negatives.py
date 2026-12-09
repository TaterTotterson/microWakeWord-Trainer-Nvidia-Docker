#!/usr/bin/env python3
"""One bounded, cached hard-negative refinement pass for microWakeWord.

Only the training corpus is mined. Validation chooses the candidate; the testing
partition is never used to collect negatives or choose model weights/settings.
"""
from __future__ import annotations

import argparse
from difflib import SequenceMatcher
import hashlib
import importlib
from itertools import zip_longest
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
import unicodedata
import wave

import numpy as np
import yaml

VERSION = "mww-mining-v2-fresh-state"
FEATURE_NAME = "mined_hard_negative_features"


class ConfigLoader(yaml.SafeLoader):
    pass


ConfigLoader.add_constructor("tag:yaml.org,2002:python/tuple", lambda loader, node: loader.construct_sequence(node))


def read_config(path: Path) -> dict:
    return yaml.load(path.read_text(), Loader=ConfigLoader)


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def atomic_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp.json")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def normalized(text: str) -> str:
    return " ".join(re.findall(r"\w+", unicodedata.normalize("NFKC", text).casefold().replace("_", " ")))


def qa_environment(python: Path) -> dict:
    environment = dict(os.environ)
    libraries = [path for package in ("cublas", "cudnn") for path in sorted(python.parent.parent.glob(f"lib*/python*/site-packages/nvidia/{package}/lib"))]
    if libraries:
        environment["LD_LIBRARY_PATH"] = os.pathsep.join(dict.fromkeys([*(str(path) for path in libraries), *filter(None, environment.get("LD_LIBRARY_PATH", "").split(os.pathsep))]))
    return environment


def possibly_wake(transcript: str, phrase: str) -> bool:
    """Conservatively exclude wake words and uncertain close transcriptions."""
    words, target = normalized(transcript).split(), normalized(phrase).split()
    compact = "".join(target)
    if not compact:
        return True
    if compact in "".join(words):
        return True
    return any(SequenceMatcher(None, "".join(words[index:index + size]), compact).ratio() >= 0.8
               for size in range(max(1, len(target) - 1), len(target) + 2)
               for index in range(len(words) - size + 1))


def inventory(directories: list[Path]) -> list[dict]:
    sources_per_directory = []
    seen = set()
    for directory in directories:
        sources = []
        for path in directory.rglob("*.wav"):
            resolved = path.resolve()
            if resolved in seen or not resolved.is_file():
                continue
            seen.add(resolved)
            stat = resolved.stat()
            sources.append({"path": str(resolved), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns})
        sources.sort(key=lambda row: hashlib.sha256(row["path"].encode()).hexdigest())
        sources_per_directory.append(sources)
    # Give each corpus a turn even when one contains far more clips.
    return [row for group in zip_longest(*sources_per_directory) for row in group if row is not None]


def cache_identity(args, sources: list[dict]) -> str:
    payload = {"version": VERSION, "phrase": normalized(args.phrase), "language": args.language,
               "max_hours": args.max_hours, "max_clips": args.max_clips, "max_candidates": args.max_candidates,
               "scan_threshold": args.scan_threshold, "max_scan_seconds": args.max_scan_seconds, "sources": sources}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def cached_manifest(args, identity: str) -> dict | None:
    try:
        manifest = json.loads((args.cache_dir / "manifest.json").read_text())
        if manifest.get("identity") != identity or manifest.get("status") != "complete":
            return None
        for row in manifest.get("files", []):
            path = args.cache_dir / row["path"]
            path.resolve().relative_to(args.cache_dir.resolve())
            if not path.is_file() or digest(path) != row["sha256"]:
                return None
        return manifest
    except (OSError, ValueError, KeyError, TypeError):
        return None


def attach_features(config: dict, cache_dir: Path, manifest: dict | None) -> dict:
    config["features"] = [row for row in config["features"] if Path(row.get("features_dir", "")).name != FEATURE_NAME]
    if manifest and manifest.get("accepted_clips", 0):
        config["features"].append({"features_dir": str((cache_dir / FEATURE_NAME).resolve()),
                                   "truth": False, "type": "mmap", "sampling_weight": 4.0,
                                   "penalty_weight": 1.1, "truncation_strategy": "random"})
    return config


def prepare(args) -> None:
    sources = inventory(args.source_dir)
    manifest = cached_manifest(args, cache_identity(args, sources)) if args.enabled else None
    config = read_config(args.training_config)
    attach_features(config, args.cache_dir, manifest)
    args.training_config.write_text(yaml.safe_dump(config, sort_keys=False))
    print(f"→ Hard-negative mining cache: {manifest.get('accepted_clips', 0)} reusable clips" if manifest else "→ Hard-negative mining: one bounded pass after base training" if args.enabled else "→ Hard-negative mining disabled", flush=True)


def write_wav(path: Path, pcm: np.ndarray) -> None:
    with wave.open(str(path), "wb") as stream:
        stream.setnchannels(1)
        stream.setsampwidth(2)
        stream.setframerate(16000)
        stream.writeframes(np.asarray(pcm, dtype="<i2").tobytes())


def read_wav(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as stream:
        if (stream.getframerate(), stream.getnchannels(), stream.getsampwidth()) != (16000, 1, 2):
            raise ValueError("Expected PCM16 mono 16 kHz audio")
        return np.frombuffer(stream.readframes(stream.getnframes()), dtype="<i2")


def scan(args, sources: list[dict], staging: Path, model, reset, generate_features) -> tuple[list[dict], dict]:
    candidates, seen = [], set()
    started, scanned, failures = time.monotonic(), 0.0, 0
    budget = args.max_hours * 3600
    for source in sources:
        if scanned >= budget or time.monotonic() - started >= args.max_scan_seconds or len(candidates) >= args.max_candidates:
            break
        try:
            stream = wave.open(source["path"], "rb")
        except Exception:
            failures += 1
            continue
        with stream:
            if stream.getframerate() != 16000 or stream.getsampwidth() != 2:
                failures += 1
                continue
            source_count, offset = 0, 0
            while source_count < 2 and scanned < budget and len(candidates) < args.max_candidates and time.monotonic() - started < args.max_scan_seconds:
                # Short bounded blocks keep memory and latency independent of file length.
                try:
                    raw = stream.readframes(min(160000, int((budget - scanned) * 16000)))
                    audio = np.frombuffer(raw, dtype="<i2").reshape(-1, stream.getnchannels())
                except Exception:
                    failures += 1
                    break
                if not len(audio):
                    break
                pcm = np.mean(audio.astype(np.float32), axis=1).astype(np.int16)
                reset(model)
                features = generate_features(pcm, step_ms=10)
                scores = np.asarray(model.predict_spectrogram(features), dtype=float)
                scanned += len(pcm) / 16000
                if len(scores) >= 6:
                    averages = np.convolve(scores, np.ones(6) / 6, mode="valid")
                    for index in np.argsort(averages)[::-1]:
                        if averages[index] < args.scan_threshold or source_count >= 2 or len(candidates) >= args.max_candidates:
                            break
                        end = (int(index) * model.stride + model.input_feature_slices + 5 * model.stride) * .01
                        left, right = max(0, int((end - 2.5) * 16000)), min(len(pcm), int((end + .75) * 16000))
                        clip = pcm[left:right]
                        if len(clip) < 16000:
                            continue
                        key = hashlib.sha256(clip.tobytes()).hexdigest()
                        # Avoid many overlapping windows from the same event.
                        location = (source["path"], (offset + left) // 48000)
                        adjacent = [(source["path"], location[1] + shift) for shift in (-1, 0, 1)]
                        if key in seen or any(value in seen for value in adjacent):
                            continue
                        seen.update((key, location))
                        path = staging / "clips" / f"{key}.wav"
                        path.parent.mkdir(parents=True, exist_ok=True)
                        write_wav(path, clip)
                        candidates.append({"id": key, "path": str(path), "source": source["path"],
                                           "start_seconds": (offset + left) / 16000,
                                           "end_seconds": (offset + right) / 16000,
                                           "score": float(averages[index])})
                        source_count += 1
                offset += len(pcm)
        if candidates and len(candidates) % 25 == 0:
            print(f"Mining: {scanned / 3600:.2f} h scanned, {len(candidates)} candidates", flush=True)
    return candidates, {"scanned_hours": scanned / 3600, "scan_seconds": time.monotonic() - started, "unreadable_or_non_16khz_sources": failures}


def verify(args) -> None:
    """Runs only in the isolated recorder environment, outside TensorFlow."""
    import ctranslate2
    from faster_whisper import WhisperModel
    device = "cuda" if ctranslate2.get_cuda_device_count() else "cpu"
    model = WhisperModel("small.en" if args.language == "en" else "small", device=device,
                         compute_type="float16" if device == "cuda" else "int8", download_root=str(args.download_root),
                         local_files_only=args.local_files_only)
    results = []
    for row in map(json.loads, args.input_jsonl.read_text().splitlines()):
        anchor = row.get("anchor_seconds")
        segments, _ = model.transcribe(row["path"], language=args.language, beam_size=1,
                                       condition_on_previous_text=False, word_timestamps=anchor is not None)
        segments = list(segments)
        text = " ".join(segment.text.strip() for segment in segments).strip()
        confident = bool(segments) and all(segment.avg_logprob >= -1.0 and segment.no_speech_prob < .5 for segment in segments)
        speech_near_trigger = True
        if anchor is not None:
            nearby = [word for segment in segments for word in (segment.words or [])
                      if word.end >= max(0, anchor - 1.52) and word.start <= anchor + .10
                      and word.probability >= .60 and normalized(word.word)]
            speech_near_trigger = len(nearby) >= min(2, len(normalized(args.phrase).split()))
        accepted = bool(normalized(text)) and confident and speech_near_trigger and not possibly_wake(text, args.phrase)
        results.append({"id": row["id"], "accepted": accepted, "transcript": text,
                        "reason": "confirmed_nonwake_speech" if accepted else "wake_phrase_or_uncertain_speech"})
    args.output_jsonl.write_text("".join(json.dumps(row) + "\n" for row in results))


def mine(args, sources: list[dict], identity: str, calibration) -> dict:
    from microwakeword.audio.audio_utils import generate_features_for_clip
    from mmap_ninja.ragged import RaggedMmap
    staging = args.cache_dir.with_name(args.cache_dir.name + ".building")
    shutil.rmtree(staging, ignore_errors=True)
    staging.mkdir(parents=True)
    model = calibration.StreamingModel(args.model)
    candidates, stats = scan(args, sources, staging, model, calibration.reset_stream, generate_features_for_clip)
    verified = []
    if candidates:
        if not args.qa_python:
            directories = [Path(value) for value in (os.environ.get("REC_VENV_DIR", ""), str(args.cache_dir.parent / ".recorder-venv"), str(args.cache_dir.parent.parent / ".recorder-venv"), str(Path.home() / ".taterwakewordtrainer/recorder-venv")) if value]
            args.qa_python = next((path / "bin/python" for path in directories if (path / "bin/python").is_file()), None)
        if not args.qa_python or not args.qa_python.is_file():
            raise RuntimeError("Mining needs the recorder environment to verify non-wake speech")
        inputs, outputs = staging / "candidates.jsonl", staging / "verification.jsonl"
        inputs.write_text("".join(json.dumps(row) + "\n" for row in candidates))
        subprocess.run([str(args.qa_python), str(Path(__file__).resolve()), "verify", "--input-jsonl", str(inputs),
                        "--output-jsonl", str(outputs), "--language", args.language, "--phrase", args.phrase,
                        "--download-root", str(args.download_root)], check=True, timeout=600, env=qa_environment(args.qa_python))
        decisions = {row["id"]: row for row in map(json.loads, outputs.read_text().splitlines())}
        verified = [{**row, "verification": decisions[row["id"]]} for row in candidates if decisions.get(row["id"], {}).get("accepted")][:args.max_clips]
    if verified:
        feature_dir = staging / FEATURE_NAME / "training" / "mined_mmap"
        feature_dir.parent.mkdir(parents=True)
        RaggedMmap.from_generator(out_dir=str(feature_dir), sample_generator=(generate_features_for_clip(read_wav(Path(row["path"])), step_ms=10) for row in verified), batch_size=64, verbose=False)
    kept = {Path(row["path"]).name for row in verified}
    for path in (staging / "clips").glob("*.wav"):
        if path.name not in kept:
            path.unlink()
    for row in verified:
        row["path"] = "clips/" + Path(row["path"]).name
    manifest = {"version": VERSION, "identity": identity, "status": "complete", "phrase": normalized(args.phrase),
                "baseline_model_sha256": digest(args.model), "accepted_clips": len(verified),
                "candidate_clips": len(candidates), "clips": verified, "statistics": stats,
                "training_only": True, "files": [{"path": str(path.relative_to(staging)), "sha256": digest(path)} for path in sorted(staging.rglob("*")) if path.is_file()]}
    atomic_json(staging / "manifest.json", manifest)
    shutil.rmtree(args.cache_dir, ignore_errors=True)
    staging.replace(args.cache_dir)
    print(f"✅ Mining verified {len(verified)}/{len(candidates)} candidates; cached independently of positive TTS", flush=True)
    return manifest


def calibration_arguments(module, model: Path, config: Path, output: Path) -> list[str]:
    return ["--training-config", str(config), "--model", str(model), "--output", str(output),
            "--include-near-misses", "--reuse-matching", "--window-sizes", os.environ.get("MWW_CALIBRATION_WINDOW_SIZES", ",".join(map(str, module.DEFAULT_WINDOW_SIZES)))]


def calibrate(args, module, model: Path, config: Path, output: Path) -> dict:
    subprocess.run([sys.executable, str(Path(module.__file__).resolve()), *calibration_arguments(module, model, config, output)], check=True)
    return json.loads(output.read_text())


def improved(baseline: dict, candidate: dict, recall_margin=.005) -> bool:
    before, after = baseline["selected_metrics"], candidate["selected_metrics"]
    if baseline["evaluation"]["positive_dataset"] != "validation" or candidate["evaluation"]["positive_dataset"] != "validation":
        return False
    for key in ("positive_tracks", "ambient_tracks", "near_miss_tracks", "near_miss_sources"):
        if baseline["evaluation"].get(key) != candidate["evaluation"].get(key):
            return False
    if after["recall"] < before["recall"] - recall_margin:
        return False
    keys = ["false_accepts_per_hour"]
    if before.get("near_miss_false_accept_rate") is not None:
        if after.get("near_miss_false_accept_rate") is None:
            return False
        keys.append("near_miss_false_accept_rate")
    return all(after[key] <= before[key] + 1e-9 for key in keys) and any(after[key] < before[key] - 1e-9 for key in keys)


def grouped_recall(model_path: Path, positive_dir: Path | None, settings: dict, calibration) -> dict:
    """Check the same held-out source speakers, including each child age group."""
    if not positive_dir or not (positive_dir / ".sample_metadata.jsonl").is_file():
        return {}
    model = calibration.StreamingModel(model_path)
    groups = {}
    rows = [row for row in map(json.loads, (positive_dir / ".sample_metadata.jsonl").read_text().splitlines()) if row.get("split") == "validation"]
    # Sample across providers/reference speakers instead of taking the first
    # generation job's voices from each age group.
    for row in sorted(rows, key=lambda row: hashlib.sha256((row["speaker_id"] + row["file"]).encode()).hexdigest()):
        group = row["age_group"]
        counts = groups.setdefault(group, [0, 0])
        if counts[1] >= 50:
            continue
        path = positive_dir / row["file"]
        if path.parent.resolve() != positive_dir.resolve():
            raise ValueError("Invalid positive metadata path")
        pcm = read_wav(path)
        calibration.reset_stream(model)
        scores = model.predict_clip(pcm, step_ms=10)
        window = calibration._moving_average(scores, settings["sliding_window_size"])
        counts[0] += bool(len(window) and np.max(window) > settings["probability_cutoff"])
        counts[1] += 1
    return {group: {"recall": correct / total, "clips": total} for group, (correct, total) in groups.items() if total}


def groups_preserved(baseline: dict, candidate: dict) -> bool:
    return all(candidate.get(group, {}).get("recall", -1) >= values["recall"] - .01 for group, values in baseline.items())


def train_refinement(args) -> None:
    """Start from the exported baseline's best weights, using a fresh optimizer."""
    import tensorflow as tf
    from microwakeword import model_train_eval
    config = read_config(args.training_config)
    flags = argparse.Namespace(**config["flags"])
    flags.training_config = str(args.training_config)
    module = importlib.import_module("microwakeword." + flags.model_name)
    config = model_train_eval.load_config(flags, module)
    model = module.model(flags, shape=config["training_input_shape"], batch_size=config["batch_size"])
    model.load_weights(str(args.baseline_weights))
    restore = Path(config["train_dir"]) / "restore"
    restore.mkdir(parents=True)
    tf.train.Checkpoint(model=model).save(str(restore / "ckpt"))
    from microwakeword.data import FeatureHandler
    handler = FeatureHandler(config)
    model_train_eval.train_model(config, model, handler, True)
    del model
    model = module.model(flags, shape=config["training_input_shape"], batch_size=1)
    model.load_weights(str(Path(config["train_dir"]) / "best_weights.weights.h5"))
    model_train_eval.evaluate_model(config, model, handler, False, False, False, False, True)


def refine(args) -> None:
    if not args.enabled:
        return
    calibration = importlib.import_module("scripts_macos.calibrate_detector" if (Path(__file__).parent / "scripts_macos").is_dir() else "cli.calibrate_detector")
    sources = inventory(args.source_dir)
    identity = cache_identity(args, sources)
    if cached_manifest(args, identity):
        print("✅ Reusing mined hard negatives; skipping another scan/refinement pass", flush=True)
        return
    if not sources:
        print("→ No prepared background WAVs available for mining", flush=True)
        return
    manifest = mine(args, sources, identity, calibration)
    if args.mine_only:
        print("→ Mined examples cached; existing low-recall recovery owns the single extra training pass", flush=True)
        return
    if manifest["accepted_clips"] < args.min_clips:
        print(f"→ Fewer than {args.min_clips} verified negatives; retaining baseline model", flush=True)
        return
    config = read_config(args.training_config)
    candidate_dir = args.model.parents[2] / "wakeword_refined"
    shutil.rmtree(candidate_dir, ignore_errors=True)
    candidate_dir.mkdir(parents=True)
    candidate_config = attach_features(json.loads(json.dumps(config)), args.cache_dir, manifest)
    candidate_config.update(train_dir=str(candidate_dir), training_steps=[args.steps], learning_rates=[.0001],
                            early_stopping={"enabled": True, "min_steps": min(2000, args.steps), "patience_steps": 1000, "min_delta": .001})
    candidate_config_path = candidate_dir / "refinement.yaml"
    candidate_config_path.write_text(yaml.safe_dump(candidate_config, sort_keys=False))
    baseline_report = args.model.parent / "detection_calibration.json"
    baseline = calibrate(args, calibration, args.model, args.training_config, baseline_report)
    metrics = baseline["selected_metrics"]
    if metrics["recall"] >= .90 and metrics["false_accepts_per_hour"] == 0 and (metrics.get("near_miss_false_accept_rate") or 0) == 0:
        atomic_json(args.model.parent / "hard_negative_refinement.json", {"accepted": False, "reason": "no_observed_validation_false_wakes", "baseline": metrics, "steps": 0, "mined_clips": manifest["accepted_clips"]})
        print("→ Validation already has no observed false wakes; skipping unnecessary extra training", flush=True)
        return
    subprocess.run([sys.executable, str(Path(__file__).resolve()), "train", "--training-config", str(candidate_config_path),
                    "--baseline-weights", str(Path(config["train_dir"]) / "best_weights.weights.h5")], check=True, timeout=1800)
    candidate_model = candidate_dir / "tflite_stream_state_internal_quant/stream_state_internal_quant.tflite"
    # Calibrate both models on exactly the original held-out validation sets.
    candidate = calibrate(args, calibration, candidate_model, args.training_config, candidate_dir / "calibration.json")
    accepted = improved(baseline, candidate)
    baseline_groups = grouped_recall(args.model, args.positive_dir, baseline, calibration)
    candidate_groups = grouped_recall(candidate_model, args.positive_dir, candidate, calibration)
    accepted = accepted and groups_preserved(baseline_groups, candidate_groups)
    atomic_json(args.model.parent / "hard_negative_refinement.json", {"accepted": accepted, "baseline": baseline["selected_metrics"], "candidate": candidate["selected_metrics"], "baseline_age_groups": baseline_groups, "candidate_age_groups": candidate_groups, "steps": args.steps, "mined_clips": manifest["accepted_clips"]})
    if accepted:
        temporary = args.model.with_suffix(".selected.tflite")
        shutil.copy2(candidate_model, temporary)
        temporary.replace(args.model)
        # Reuse these exact measurements during final packaging, avoiding a
        # second streaming sweep for the same selected bytes/settings.
        selected_args = calibration.parse_args(calibration_arguments(calibration, args.model, args.training_config, baseline_report))
        candidate["cache_identity"] = calibration.calibration_identity(selected_args)
        atomic_json(baseline_report, candidate)
        print("✅ Selected refined model: fewer validation false wakes with recall preserved", flush=True)
    else:
        print("→ Refinement did not improve the validation tradeoff; baseline retained", flush=True)


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("action", choices=("prepare", "refine", "verify", "train"))
    result.add_argument("--training-config", type=Path)
    result.add_argument("--model", type=Path)
    result.add_argument("--cache-dir", type=Path)
    result.add_argument("--phrase", default="")
    result.add_argument("--language", default="en")
    result.add_argument("--source-dir", type=Path, action="append", default=[])
    result.add_argument("--qa-python", type=Path)
    result.add_argument("--download-root", type=Path)
    result.add_argument("--local-files-only", action="store_true")
    result.add_argument("--max-hours", type=float, default=float(os.environ.get("MWW_MINING_MAX_HOURS", "6")))
    result.add_argument("--max-scan-seconds", type=float, default=float(os.environ.get("MWW_MINING_MAX_SCAN_SECONDS", "600")))
    result.add_argument("--max-clips", type=int, default=128)
    result.add_argument("--max-candidates", type=int, default=256)
    result.add_argument("--min-clips", type=int, default=16)
    result.add_argument("--scan-threshold", type=float, default=.75)
    result.add_argument("--steps", type=int, default=int(os.environ.get("MWW_MINING_STEPS", "4000")))
    result.add_argument("--enabled", type=int, choices=(0, 1), default=int(os.environ.get("MWW_HARD_NEGATIVE_MINING", "1")))
    result.add_argument("--input-jsonl", type=Path)
    result.add_argument("--output-jsonl", type=Path)
    result.add_argument("--baseline-weights", type=Path)
    result.add_argument("--positive-dir", type=Path)
    result.add_argument("--mine-only", action="store_true")
    return result


def main() -> int:
    args = parser().parse_args()
    if args.max_hours <= 0 or args.max_scan_seconds <= 0 or args.steps < 1 or args.max_clips < 1 or args.max_candidates < args.max_clips:
        raise ValueError("Mining limits must be positive, with candidates >= accepted clips")
    if args.action == "verify":
        verify(args)
    elif args.action == "train":
        train_refinement(args)
    elif args.action == "prepare":
        prepare(args)
    else:
        try:
            refine(args)
        except Exception as error:
            # A failed optional improvement cannot replace the successful base model.
            print(f"⚠️ Hard-negative refinement unavailable; baseline retained: {error}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
