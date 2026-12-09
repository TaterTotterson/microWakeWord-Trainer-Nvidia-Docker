#!/usr/bin/env python3
"""Choose detector metadata that better matches the trained model."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import yaml

DEFAULT_WINDOW_SIZES = [3, 4, 5, 6, 7]
DEFAULT_TARGET_FAPH = float(os.environ.get("MWW_CALIBRATION_TARGET_FAPH", "0.25"))
DEFAULT_COOLDOWN_SLICES = int(os.environ.get("MWW_CALIBRATION_COOLDOWN_SLICES", "25"))
DEFAULT_POSITIVE_SKIP_SLICES = int(
    os.environ.get("MWW_CALIBRATION_POSITIVE_SKIP_SLICES", "25")
)
DEFAULT_CUTOFF_STEP = float(os.environ.get("MWW_CALIBRATION_CUTOFF_STEP", "0.01"))
DEFAULT_CUTOFF_MIN = float(os.environ.get("MWW_CALIBRATION_CUTOFF_MIN", "0.90"))
DEFAULT_CUTOFF_MAX = float(os.environ.get("MWW_CALIBRATION_CUTOFF_MAX", "1.00"))
DEFAULT_RECALL_MARGIN = float(os.environ.get("MWW_CALIBRATION_RECALL_MARGIN", "0.005"))
PREFERRED_WINDOW_SIZE = 6
STREAM_RESET_POLICY = "fresh-interpreter-v1"


class StreamingModel:
    """Rebuild TFLite RESOURCE state between unrelated recordings."""

    def __init__(self, model_path: str | Path, stride: int | None = None):
        self._model_path = str(model_path)
        self._stride = stride
        self.reset_stream()

    def reset_stream(self) -> None:
        from microwakeword.inference import Model

        # reset_all_variables() leaves this model's RESOURCE variables alive.
        # Keep a fresh interpreter per recording, not per streaming chunk.
        self._model = Model(self._model_path, stride=self._stride)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._model, name)


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Calibrate microWakeWord detector metadata from validation data."
    )
    parser.add_argument(
        "--training-config",
        default="trained_models/wakeword/training_config.yaml",
        help="Path to the saved microWakeWord training_config.yaml file.",
    )
    parser.add_argument(
        "--model",
        default=(
            "trained_models/wakeword/tflite_stream_state_internal_quant/"
            "stream_state_internal_quant.tflite"
        ),
        help="Path to the quantized streaming TFLite model.",
    )
    parser.add_argument(
        "--output",
        default=(
            "trained_models/wakeword/tflite_stream_state_internal_quant/"
            "detection_calibration.json"
        ),
        help="Where to write the selected detector settings as JSON.",
    )
    parser.add_argument(
        "--window-sizes",
        default=",".join(str(value) for value in DEFAULT_WINDOW_SIZES),
        help="Comma-separated sliding window sizes to evaluate.",
    )
    parser.add_argument(
        "--target-faph",
        type=float,
        default=DEFAULT_TARGET_FAPH,
        help="Target ambient false accepts per hour for the selected operating point.",
    )
    parser.add_argument(
        "--recall-margin",
        type=float,
        default=DEFAULT_RECALL_MARGIN,
        help=(
            "Maximum recall loss allowed when preferring a candidate with fewer "
            "ambient false accepts (0.005 means 0.5 percentage points)."
        ),
    )
    parser.add_argument(
        "--cooldown-slices",
        type=int,
        default=DEFAULT_COOLDOWN_SLICES,
        help="Cooldown slices to use when estimating false accepts per hour.",
    )
    parser.add_argument(
        "--positive-skip-slices",
        type=int,
        default=DEFAULT_POSITIVE_SKIP_SLICES,
        help="Initial streaming slices to ignore when scoring positive examples.",
    )
    parser.add_argument(
        "--cutoff-step",
        type=float,
        default=DEFAULT_CUTOFF_STEP,
        help="Cutoff increment to evaluate between cutoff-min and cutoff-max.",
    )
    parser.add_argument(
        "--cutoff-min",
        type=float,
        default=DEFAULT_CUTOFF_MIN,
        help="Minimum cutoff to evaluate.",
    )
    parser.add_argument(
        "--cutoff-max",
        type=float,
        default=DEFAULT_CUTOFF_MAX,
        help="Maximum cutoff to evaluate.",
    )
    parser.add_argument("--include-near-misses", action="store_true")
    parser.add_argument("--max-near-misses", type=int, default=512)
    parser.add_argument("--reuse-matching", action="store_true")
    return parser.parse_args(argv)


def _parse_window_sizes(raw: str) -> list[int]:
    values = []
    for item in (raw or "").split(","):
        item = item.strip()
        if not item:
            continue
        value = int(item)
        if value < 1:
            raise ValueError("window sizes must be >= 1")
        values.append(value)
    if not values:
        raise ValueError("at least one window size is required")
    return sorted(set(values))


def _moving_average(values: Sequence[float], window_size: int) -> np.ndarray:
    array = np.asarray(values, dtype=np.float32)
    if array.size == 0:
        return array
    if window_size <= 1:
        return array
    if array.size < window_size:
        return np.asarray([float(array.mean())], dtype=np.float32)
    cumsum = np.cumsum(np.insert(array, 0, 0.0))
    averaged = (cumsum[window_size:] - cumsum[:-window_size]) / float(window_size)
    return averaged.astype(np.float32)


def _compute_false_accepts_per_hour(
    probabilities_per_track: Iterable[np.ndarray],
    cutoffs: np.ndarray,
    cooldown_slices: int,
    stride: int,
    step_seconds: float,
) -> tuple[np.ndarray, float]:
    cutoffs = np.asarray(cutoffs, dtype=np.float32)
    false_accepts = np.zeros(cutoffs.shape[0], dtype=np.float64)
    duration_hours = 0.0

    for track_probabilities in probabilities_per_track:
        if track_probabilities.size == 0:
            continue
        duration_hours += (
            len(track_probabilities) * stride * step_seconds / 3600.0
        )
        cooldown = np.full(cutoffs.shape[0], cooldown_slices, dtype=np.int32)
        for probability in track_probabilities:
            cooldown = np.maximum(cooldown - 1, 0)
            accepted = (cooldown == 0) & (probability > cutoffs)
            false_accepts += accepted.astype(np.float64)
            cooldown = np.where(accepted, cooldown_slices, cooldown)

    if duration_hours <= 0:
        return np.full(cutoffs.shape[0], math.inf, dtype=np.float64), 0.0

    return false_accepts / duration_hours, duration_hours


def _select_best_candidate(
    candidates: list[dict[str, float]],
    target_faph: float,
    recall_margin: float = DEFAULT_RECALL_MARGIN,
    *,
    prefer_quality_tiers: bool = True,
) -> tuple[dict[str, float], float]:
    if not candidates:
        raise ValueError("at least one calibration candidate is required")
    if recall_margin < 0:
        raise ValueError("recall margin must be >= 0")

    fallback_limits = [
        target_faph,
        max(target_faph * 2.0, target_faph + 0.5),
        max(target_faph * 4.0, 2.0),
    ]

    def tier(candidate: dict[str, float]) -> int:
        for index, limit in enumerate(fallback_limits):
            if candidate["false_accepts_per_hour"] <= limit + 1e-9:
                return index
        return len(fallback_limits)

    if prefer_quality_tiers:
        # Search the rated operating points before applying the narrow recall
        # margin. An extra fraction of recall should not hide a passing point.
        for recall_min, faph_max in ((0.95, target_faph), (0.90, max(1.0, target_faph))):
            within_grade = [
                row for row in candidates
                if row["recall"] >= recall_min
                and row["false_accepts_per_hour"] <= faph_max + 1e-9
            ]
            if within_grade:
                candidates = within_grade
                break

    # Preserve recall across tiers too: a cutoff that never wakes must not win
    # simply because it has zero false accepts.
    recall_floor = max(row["recall"] for row in candidates) - recall_margin
    candidates = [row for row in candidates if row["recall"] >= recall_floor - 1e-12]
    # Stay in the strictest false-accept tier that has a viable candidate. Within
    # that tier, keep candidates close to the best recall, then spend the allowed
    # recall margin on the lowest measured false-accept rate.
    best_tier = min(tier(candidate) for candidate in candidates)
    tier_candidates = [
        candidate for candidate in candidates if tier(candidate) == best_tier
    ]
    best_recall = max(candidate["recall"] for candidate in tier_candidates)
    recall_floor = best_recall - recall_margin
    viable_candidates = [
        candidate
        for candidate in tier_candidates
        if candidate["recall"] >= recall_floor - 1e-12
    ]

    best = min(
        viable_candidates,
        key=lambda candidate: (
            candidate.get("near_miss_false_accept_rate", 0.0),
            candidate["false_accepts_per_hour"],
            -candidate["recall"],
            abs(candidate["sliding_window_size"] - PREFERRED_WINDOW_SIZE),
            -candidate["probability_cutoff"],
        ),
    )

    tier_index = tier(best)
    if tier_index < len(fallback_limits):
        return best, fallback_limits[tier_index]
    return best, float("inf")


def _load_config(config_path: Path) -> dict:
    with config_path.open("r", encoding="utf-8") as handle:
        return yaml.load(handle.read(), Loader=yaml.Loader)


def _load_eval_sets(
    handler: Any,
    config: dict,
    allow_testing: bool = True,
) -> tuple[str, str, list[np.ndarray], list[np.ndarray]]:
    for positive_mode, ambient_mode in (
        ("validation", "validation_ambient"),
        ("testing", "testing_ambient"),
    ):
        if positive_mode == "testing" and not allow_testing:
            break
        positive_tracks, labels, _ = handler.get_data(
            positive_mode,
            batch_size=config["batch_size"],
            features_length=config["spectrogram_length"],
            truncation_strategy="none",
        )
        ambient_tracks, _, _ = handler.get_data(
            ambient_mode,
            batch_size=config["batch_size"],
            features_length=config["spectrogram_length"],
            truncation_strategy="none",
        )
        positives = [
            np.asarray(track)
            for track, label in zip(positive_tracks, labels)
            if bool(label)
        ]
        ambient = [np.asarray(track) for track in ambient_tracks]
        if positives and ambient:
            return positive_mode, ambient_mode, positives, ambient
    raise RuntimeError(
        "No suitable validation/testing data was found for detector calibration."
    )


def _predict_tracks(
    model: Any,
    tracks: Sequence[np.ndarray],
    label: str,
) -> list[np.ndarray]:
    predictions: list[np.ndarray] = []
    total = len(tracks)
    print(f"→ Running streaming inference on {total} {label} track(s)")
    for index, track in enumerate(tracks, start=1):
        reset_stream(model)
        values = np.asarray(model.predict_spectrogram(track), dtype=np.float32)
        predictions.append(values)
        if index == total or index % 25 == 0:
            print(f"   {label}: {index}/{total}")
    return predictions


def reset_stream(model: Any) -> None:
    """Clear recurrent state between unrelated recordings."""
    model.reset_stream()


def load_near_misses(handler: Any, config: dict, mode: str, limit: int) -> tuple[list[np.ndarray], dict]:
    """Use held-out explicit hard negatives, never the mined training clips."""
    tracks, counts = [], {}
    for feature, provider in zip(config["features"], handler.feature_providers):
        name = Path(feature.get("features_dir", "")).name
        if feature.get("truth") or name not in {"generated_negative_features", "reviewed_negative_features"}:
            continue
        available = provider.get_mode_size(mode)
        if not available:
            continue
        # Bound every provider equally rather than letting one consume the cap.
        allowance = max(1, limit // 2)
        for index, track in enumerate(provider.get_feature_generator(mode, config["spectrogram_length"], truncation_strategy="none")):
            if index >= allowance:
                break
            tracks.append(np.asarray(track))
            counts[name] = counts.get(name, 0) + 1
    return tracks, counts


def calibration_identity(args: argparse.Namespace) -> str:
    payload = {key: value for key, value in vars(args).items() if key not in {"output", "reuse_matching"}}
    for key in ("model", "training_config"):
        payload[key] = hashlib.sha256(Path(getattr(args, key)).read_bytes()).hexdigest()
    config = _load_config(Path(args.training_config))
    payload["validation_features"] = [
        (str(path.resolve()), path.stat().st_size, path.stat().st_mtime_ns)
        for feature in config.get("features", [])
        for directory in ("validation", "validation_ambient", "testing", "testing_ambient")
        for path in sorted((Path(feature.get("features_dir", "")) / directory).rglob("*")) if path.is_file()
    ]
    payload["policy"] = "quality-tier-calibration-v2" if args.include_near_misses else "near-miss-calibration-v1"
    payload["stream_reset_policy"] = STREAM_RESET_POLICY
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def main() -> int:
    args = parse_args()
    if args.max_near_misses < 2:
        raise ValueError("max-near-misses must be at least 2")
    identity = calibration_identity(args)
    if args.reuse_matching and Path(args.output).is_file():
        try:
            previous = json.loads(Path(args.output).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            previous = {}
        if previous.get("cache_identity") == identity:
            print("✅ Reusing matching detector calibration")
            return 0
    from microwakeword.data import FeatureHandler
    window_sizes = _parse_window_sizes(args.window_sizes)
    if args.recall_margin < 0 or args.recall_margin > 1:
        raise ValueError("recall-margin must be between 0 and 1")
    if args.cutoff_step <= 0:
        raise ValueError("cutoff-step must be > 0")
    if args.cutoff_max < args.cutoff_min:
        raise ValueError("cutoff-max must be >= cutoff-min")

    config_path = Path(args.training_config)
    model_path = Path(args.model)
    output_path = Path(args.output)

    if not config_path.exists():
        raise FileNotFoundError(f"Training config not found: {config_path}")
    if not model_path.exists():
        raise FileNotFoundError(f"Streaming TFLite model not found: {model_path}")

    cutoffs = np.arange(
        args.cutoff_min,
        args.cutoff_max + (args.cutoff_step / 2.0),
        args.cutoff_step,
        dtype=np.float32,
    )
    cutoffs = np.clip(cutoffs, 0.0, 1.0)
    cutoffs = np.unique(np.round(cutoffs, 4))

    print("===== Detector Calibration =====")
    print(f"→ Model: {model_path}")
    print(f"→ Training config: {config_path}")
    print(
        f"→ Evaluating window sizes {window_sizes} with target <= "
        f"{args.target_faph:.2f} false accepts/hour"
    )
    print(
        f"→ Favoring lower false accepts within "
        f"{args.recall_margin:.2%} of the best recall"
    )

    config = _load_config(config_path)
    config["flags"] = config.get("flags", {})
    # Mmap providers shuffle their feature indexes. Keep capped hard-negative
    # subsets identical across baseline and refinement subprocesses.
    random.seed(24051984)
    np.random.seed(24051984)
    handler = FeatureHandler(config)

    positive_mode, ambient_mode, positive_tracks, ambient_tracks = _load_eval_sets(
        handler, config, allow_testing=not args.include_near_misses
    )

    print(
        f"→ Using {positive_mode} positives ({len(positive_tracks)}) and "
        f"{ambient_mode} ambient tracks ({len(ambient_tracks)})"
    )

    model = StreamingModel(model_path, stride=config["stride"])
    positive_predictions = _predict_tracks(model, positive_tracks, "positive")
    ambient_predictions = _predict_tracks(model, ambient_tracks, "ambient")
    near_misses, near_sources = load_near_misses(handler, config, positive_mode, args.max_near_misses) if args.include_near_misses else ([], {})
    near_predictions = _predict_tracks(model, near_misses, "near-miss") if near_misses else []

    candidates: list[dict[str, float]] = []
    best_by_window: list[dict[str, float]] = []
    step_seconds = config["window_step_ms"] / 1000.0

    for window_size in window_sizes:
        ambient_averages = [
            _moving_average(track, window_size) for track in ambient_predictions
        ]
        positive_maxima = []
        for track in positive_predictions:
            search = (
                track[args.positive_skip_slices :]
                if track.size > args.positive_skip_slices
                else track
            )
            averaged = _moving_average(search, window_size)
            if averaged.size == 0:
                averaged = _moving_average(track, window_size)
            positive_maxima.append(float(np.max(averaged)) if averaged.size else 0.0)

        positive_maxima_array = np.asarray(positive_maxima, dtype=np.float32)
        recall_by_cutoff = np.mean(
            positive_maxima_array[None, :] > cutoffs[:, None], axis=1
        )
        faph_by_cutoff, ambient_hours = _compute_false_accepts_per_hour(
            ambient_averages,
            cutoffs,
            args.cooldown_slices,
            stride=config["stride"],
            step_seconds=step_seconds,
        )
        near_maxima = np.asarray([float(np.max(_moving_average(track, window_size))) if len(track) else 0.0 for track in near_predictions])

        window_candidates = []
        for cutoff, recall, faph in zip(cutoffs, recall_by_cutoff, faph_by_cutoff):
            candidate = {
                "probability_cutoff": float(round(float(cutoff), 2)),
                "sliding_window_size": int(window_size),
                "recall": float(recall),
                "false_accepts_per_hour": float(faph),
                "ambient_hours": float(ambient_hours),
            }
            if len(near_maxima):
                candidate["near_miss_false_accept_rate"] = float(np.mean(near_maxima > cutoff))
            candidates.append(candidate)
            window_candidates.append(candidate)

        best_window, _ = _select_best_candidate(
            window_candidates,
            args.target_faph,
            args.recall_margin,
            prefer_quality_tiers=args.include_near_misses,
        )
        best_by_window.append(best_window)
        print(
            "   window={window}: cutoff={cutoff:.2f}; recall={recall:.2%}; "
            "ambient_faph={faph:.3f}".format(
                window=window_size,
                cutoff=best_window["probability_cutoff"],
                recall=best_window["recall"],
                faph=best_window["false_accepts_per_hour"],
            )
        )

    best, selected_limit = _select_best_candidate(
        candidates,
        args.target_faph,
        args.recall_margin,
        prefer_quality_tiers=args.include_near_misses,
    )
    if best["false_accepts_per_hour"] > args.target_faph + 1e-9:
        print(
            "⚠️  No candidate met the target false accepts/hour budget; "
            "using the best fallback operating point."
        )

    print(
        "✓ Selected cutoff={cutoff:.2f}, window={window}, recall={recall:.2%}, "
        "ambient_faph={faph:.3f}".format(
            cutoff=best["probability_cutoff"],
            window=best["sliding_window_size"],
            recall=best["recall"],
            faph=best["false_accepts_per_hour"],
        )
    )

    output = {
        "cache_identity": identity,
        "model_sha256": hashlib.sha256(model_path.read_bytes()).hexdigest(),
        "probability_cutoff": best["probability_cutoff"],
        "sliding_window_size": best["sliding_window_size"],
        "target_false_accepts_per_hour": float(args.target_faph),
        "selected_false_accepts_per_hour_limit": (
            None if math.isinf(selected_limit) else float(selected_limit)
        ),
        "selected_metrics": {
            "recall": round(best["recall"], 6),
            "false_accepts_per_hour": round(best["false_accepts_per_hour"], 6),
            "ambient_hours": round(best["ambient_hours"], 6),
            "near_miss_false_accept_rate": best.get("near_miss_false_accept_rate"),
        },
        "evaluation": {
            "stream_reset_policy": STREAM_RESET_POLICY,
            "positive_dataset": positive_mode,
            "ambient_dataset": ambient_mode,
            "positive_tracks": len(positive_tracks),
            "ambient_tracks": len(ambient_tracks),
            "cooldown_slices": int(args.cooldown_slices),
            "positive_skip_slices": int(args.positive_skip_slices),
            "window_sizes": window_sizes,
            "cutoff_min": round(float(cutoffs[0]), 4),
            "cutoff_max": round(float(cutoffs[-1]), 4),
            "cutoff_step": float(args.cutoff_step),
            "recall_margin": float(args.recall_margin),
            "preferred_window_size": PREFERRED_WINDOW_SIZE,
            "near_miss_tracks": len(near_misses),
            "near_miss_sources": near_sources,
            "near_miss_dataset": positive_mode if near_misses else None,
            "selection_seed": 24051984,
        },
        "per_window_best": best_by_window,
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(f"📝 Wrote calibration to {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
