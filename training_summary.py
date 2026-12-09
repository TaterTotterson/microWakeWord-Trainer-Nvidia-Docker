"""Create a compact, user-facing quality summary for a completed training run."""

from __future__ import annotations

import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

from wake_bundle import verifier_matches_detector


MODEL_LABELS = {
    "boundary": "Wake boundary",
    "micro": "MicroWakeWord",
    "open": "openWakeWord",
    "nano_cnn": "NanoWakeWord CNN",
    "nano_gru": "NanoWakeWord GRU",
}


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return value if isinstance(value, dict) else {}


def _number(value: Any) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def _integer(value: Any) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _rating(recall: float | None, negative_value: float | None, *, negative_kind: str) -> tuple[str, str]:
    if recall is None and negative_value is None:
        return "Completed", "neutral"
    excellent_negative = 0.25 if negative_kind == "hour" else 0.05
    good_negative = 1.0 if negative_kind == "hour" else 0.10
    if recall is not None and recall >= 0.95 and (negative_value is None or negative_value <= excellent_negative):
        return "Excellent", "success"
    if recall is not None and recall >= 0.90 and (negative_value is None or negative_value <= good_negative):
        return "Good", "success"
    return "Needs attention", "warning"


def _metric(label: str, value: str) -> dict[str, str]:
    return {"label": label, "value": value}


def _percent(value: float) -> str:
    return f"{value * 100:.1f}%"


def _verifier_count_metric(
    stats: Any, label: str, count_key: str, total_key: str,
) -> dict[str, str] | None:
    if not isinstance(stats, Mapping):
        return None
    count, total = stats.get(count_key), stats.get(total_key)
    if type(count) is not int or type(total) is not int or not 0 <= count <= total:
        return None
    value = f"{count} of {total} ({_percent(count / total)})" if total else "No eligible clips"
    return _metric(label, value)


def _verifier_holdout_counts(stats: Any) -> tuple[int, int, int, int] | None:
    if not isinstance(stats, Mapping):
        return None
    kept = stats.get("genuine_wakes_kept")
    genuine = stats.get("genuine_wakes")
    blocked = stats.get("false_wakes_blocked")
    false = stats.get("false_wakes")
    if not all(type(value) is int for value in (kept, genuine, blocked, false)):
        return None
    # Use the same sample minimums as the verifier's mode recommendation.
    if genuine < 20 or false < 12 or not (0 <= kept <= genuine and 0 <= blocked <= false):
        return None
    return kept, genuine, blocked, false


def _verifier_rating(mode: str, validation: Mapping[str, Any], room: Mapping[str, Any]) -> tuple[str, str]:
    if mode == "enforce":
        return "Good", "success"

    checks = room.get("enforcement_checks")
    recall = _number(room.get("genuine_recall_target"))
    minimum_blocking = _number(room.get("enforce_false_block_minimum"))
    overall = _verifier_holdout_counts(validation.get("held_out"))
    mixed = _verifier_holdout_counts(room.get("held_out"))
    if (not isinstance(checks, Mapping) or checks.get("independent_rooms") is not True
            or room.get("calibration_status") == "insufficient_evidence"
            or recall is None or not 0 < recall <= 1
            or minimum_blocking is None or not 0 < minimum_blocking <= 1
            or overall is None or mixed is None):
        return "Needs more evidence", "neutral"

    kept, genuine, blocked, false = overall
    room_kept, room_genuine, room_blocked, room_false = mixed
    # A one-clip miss on room blocking can still be Good when the other
    # measured quality checks pass. The bundle's mode keeps its exact floor.
    if (checks.get("calibration") is True and checks.get("young_children") is True
            and kept / genuine >= recall and blocked / false >= minimum_blocking
            and room_kept / room_genuine >= recall
            and room_blocked + 1 == math.ceil(room_false * minimum_blocking)):
        return "Good", "success"
    return "Needs attention", "warning"


def build_verifier_summary(
    artifact_dir: Path, safe_word: str, bundle: Mapping[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Read the quality report from the verifier that ships with this bundle."""
    filename = f"{safe_word}.verifier.json"
    if Path(filename).name != filename:
        return None
    if bundle is None:
        bundle = _read_json(artifact_dir / f"{safe_word}.wake-bundle.json")
    descriptor = bundle.get("wake_verifier")
    detector = bundle.get("micro_wake_word")
    if (not isinstance(descriptor, Mapping) or descriptor.get("model") != filename
            or not isinstance(detector, Mapping) or not detector.get("model_sha256")):
        return None

    model_name = str(detector.get("model") or "")
    if model_name:
        model_path = artifact_dir / model_name
        try:
            if (Path(model_name).name != model_name or model_path.is_symlink()
                    or hashlib.sha256(model_path.read_bytes()).hexdigest() != detector["model_sha256"]):
                return None
        except OSError:
            return None

    path = artifact_dir / filename
    if path.is_symlink() or not path.is_file():
        return None
    limit = 32 * 1024
    try:
        with path.open("rb") as handle:
            contents = handle.read(limit + 1)
        if (not 0 < len(contents) <= limit or len(contents) != descriptor.get("model_size_bytes")
                or hashlib.sha256(contents).hexdigest() != descriptor.get("model_sha256")):
            return None
        profile = json.loads(contents)
    except (OSError, ValueError, RecursionError):
        return None
    if (not isinstance(profile, dict) or profile.get("type") != "phone_path_verifier"
            or profile.get("version") != 1
            or profile.get("detector_sha256") != descriptor.get("detector_sha256")
            or not verifier_matches_detector(profile, detector)):
        return None

    mode = profile.get("recommended_mode")
    if mode not in ("observe", "enforce") or mode != descriptor.get("recommended_mode"):
        return None

    validation = profile.get("validation")
    validation = validation if isinstance(validation, dict) else {}
    room = validation.get("room_noise")
    room = room if isinstance(room, dict) else {}
    child = room.get("young_child_loud")
    child = child if isinstance(child, dict) else {}

    holdout_metrics = [
        _verifier_count_metric(validation.get("held_out"), "Genuine wakes kept",
                               "genuine_wakes_kept", "genuine_wakes"),
        _verifier_count_metric(validation.get("held_out"), "False wakes blocked",
                               "false_wakes_blocked", "false_wakes"),
        _verifier_count_metric(room.get("held_out"), "Genuine wakes kept in room mixes",
                               "genuine_wakes_kept", "genuine_wakes"),
        _verifier_count_metric(room.get("held_out"), "False wakes blocked in room mixes",
                               "false_wakes_blocked", "false_wakes"),
        _verifier_count_metric(child.get("held_out"), "Young-child wakes kept in loud room mixes",
                               "genuine_wakes_kept", "genuine_wakes"),
    ]
    pipeline = room.get("detector_and_verifier")
    holdout_metrics.extend((
        _verifier_count_metric(pipeline, "Genuine room wakes passed by both stages",
                               "genuine_wakes_passed", "genuine_clips"),
        _verifier_count_metric(pipeline, "False room wakes passed by both stages",
                               "false_wakes_passed", "negative_clips"),
    ))
    metrics = [metric for metric in holdout_metrics if metric is not None]
    message = "Scores from held-out audio that the Trainer used to evaluate this verifier."
    if not metrics:
        message = "This profile has no saved held-out scores."
    rating, tone = _verifier_rating(mode, validation, room)
    checks = room.get("enforcement_checks")
    if room.get("calibration_status") == "insufficient_evidence":
        message += " Calibration had too few eligible wakes to assess both targets."
    elif rating == "Needs attention" and room.get("calibration_status") == "tradeoff":
        message += " Room false-wake blocking fell short of the calibration goal."
    if isinstance(checks, Mapping) and checks.get("young_children") is False:
        message += " Young-child wake retention in loud rooms fell below the target."
    fit_wakes, fit_false = room.get("fitting_genuine_wakes"), room.get("fitting_false_wakes")
    if type(fit_wakes) is int and type(fit_false) is int and min(fit_wakes, fit_false) >= 0:
        metrics.append(_metric("Room clips used for fitting", f"{fit_wakes:,} genuine · {fit_false:,} false triggers"))
    if room.get("pronunciation_source") == "rhasspy_kaldi":
        metrics.append(_metric("Pronunciations", "Rhasspy Kaldi lexicon"))
    verified_background = room.get("verified_background")
    if isinstance(verified_background, Mapping):
        holdout = verified_background.get("test")
        if isinstance(holdout, Mapping) and (_number(holdout.get("scanned_seconds")) or 0) > 0:
            if holdout.get("qa_candidates") and holdout.get("qa_reviewed") == 0:
                metrics.append(_metric("Continuous-background holdout", "Transcript review unavailable"))
            elif holdout.get("false_wakes") == 0:
                metrics.append(_metric("Continuous-background holdout", "No verified false triggers"))
            else:
                metric = _verifier_count_metric(holdout, "Verified continuous-background false wakes blocked",
                                                "false_wakes_blocked", "false_wakes")
                if metric is not None:
                    metrics.append(metric)
    else:
        background = room.get("background_only")
        if isinstance(background, Mapping):
            metric = _verifier_count_metric(background.get("test"), "Background-only triggers blocked",
                                            "false_wakes_blocked", "false_wakes")
            if metric is not None:
                metrics.append(metric)
    sound_alikes = room.get("sound_alikes")
    if isinstance(sound_alikes, Mapping) and isinstance(sound_alikes.get("held_out"), Mapping):
        mean_block_rate = _number(sound_alikes["held_out"].get("balanced_block_rate"))
        if mean_block_rate is not None and 0 <= mean_block_rate <= 1:
            metrics.append(_metric("Sound-alike blocking across voices and rooms", _percent(mean_block_rate)))
    recall_target = _number(room.get("genuine_recall_target"))
    if recall_target is not None and 0 <= recall_target <= 1:
        metrics.append(_metric("Genuine-wake retention target", _percent(recall_target)))
    target = _number(room.get("false_block_target"))
    if target is not None and 0 <= target <= 1:
        metrics.append(_metric("Room false-wake blocking goal", _percent(target)))
    cutoff = _number(profile.get("threshold"))
    if cutoff is not None:
        metrics.append(_metric("Verifier cutoff", f"{cutoff:.3f}"))

    return {
        "id": "wake_verifier",
        "label": "On-device wake verifier",
        "status": "passed",
        "rating": rating,
        "tone": tone,
        "metrics": metrics,
        "message": message,
    }


def _successful_model(
    model_id: str,
    *,
    data_dir: Path,
    trained_dir: Path,
    safe_word: str,
) -> dict[str, Any]:
    metrics: list[dict[str, str]] = []
    recall: float | None = None
    negative_value: float | None = None
    negative_kind = "rate"
    message = "Quality validation passed."
    nano_quality_report: dict[str, Any] = {}
    nano_quality_passed: bool | None = None

    if model_id == "boundary":
        bundle = _read_json(trained_dir / f"{safe_word}.wake-bundle.json")
        boundary = bundle.get("wake_boundary") if isinstance(bundle.get("wake_boundary"), dict) else {}
        quality = boundary.get("quality_summary") if isinstance(boundary.get("quality_summary"), dict) else {}
        recall = _number(quality.get("recall"))
        negative_value = _number(quality.get("false_accepts_per_hour"))
        negative_kind = "hour"
        threshold = _number(boundary.get("threshold"))
        if recall is not None:
            metrics.append(_metric("Endpoint recall", _percent(recall)))
        if negative_value is not None:
            metrics.append(_metric("False endpoints", f"{negative_value:.2f}/hr"))
        if threshold is not None:
            metrics.append(_metric("Threshold", f"{threshold:.2f}"))
        if not boundary:
            message = "Boundary training completed, but no boundary was published."
    elif model_id == "micro":
        bundle = _read_json(trained_dir / f"{safe_word}.wake-bundle.json")
        micro = bundle.get("micro_wake_word") if isinstance(bundle.get("micro_wake_word"), dict) else {}
        calibration = micro.get("calibration") if isinstance(micro.get("calibration"), dict) else {}
        runtime = micro.get("tater_native") if isinstance(micro.get("tater_native"), dict) else {}
        micro_config = micro.get("micro") if isinstance(micro.get("micro"), dict) else {}
        recall = _number(calibration.get("recall"))
        negative_value = _number(calibration.get("false_accepts_per_hour"))
        negative_kind = "hour"
        threshold = _number(runtime.get("wake_threshold"))
        if threshold is None:
            threshold = _number(micro_config.get("probability_cutoff"))
        window = _integer(runtime.get("wake_sliding_window"))
        if window is None:
            window = _integer(micro_config.get("sliding_window_size"))
        if recall is not None:
            metrics.append(_metric("Recall", _percent(recall)))
        if negative_value is not None:
            metrics.append(_metric("False accepts", f"{negative_value:.2f}/hr"))
        if threshold is not None:
            metrics.append(_metric("Threshold", f"{threshold:.2f}"))
        if window is not None:
            metrics.append(_metric("Window", str(window)))

    elif model_id == "open":
        metadata = _read_json(data_dir / "openwakeword" / "publish-staging" / safe_word / f"{safe_word}.json")
        calibration = metadata.get("calibration") if isinstance(metadata.get("calibration"), dict) else {}
        recommended = calibration.get("recommended_metrics") if isinstance(calibration.get("recommended_metrics"), dict) else {}
        recall = _number(recommended.get("positive_recall"))
        negative_value = _number(recommended.get("generated_false_positive_rate"))
        real_false_wakes = _integer(recommended.get("real_device_false_positive_clips"))
        generated_false_wakes = _integer(recommended.get("generated_false_positive_clips"))
        generated_count = _integer(calibration.get("generated_negative_clip_count"))
        threshold = _number(calibration.get("recommended_threshold"))
        patience = _integer(calibration.get("recommended_patience"))
        if recall is not None:
            metrics.append(_metric("Recall", _percent(recall)))
        if real_false_wakes is not None:
            metrics.append(_metric("Real-device false wakes", str(real_false_wakes)))
        if negative_value is not None:
            generated_label = (
                f"{generated_false_wakes}/{generated_count} ({_percent(negative_value)})"
                if generated_false_wakes is not None and generated_count
                else _percent(negative_value)
            )
            metrics.append(_metric("Generated stress triggers", generated_label))
        if threshold is not None:
            metrics.append(_metric("Threshold", f"{threshold:.2f}"))
        if patience is not None:
            metrics.append(_metric("Patience", str(patience)))
        if not calibration:
            message = "Model published, but quality validation results were unavailable."
        elif calibration.get("deployment_ready") is not True:
            message = "Model published with quality warnings; review the test results before deployment."
        elif calibration.get("confirmation_required") is True:
            message = "Quality validation passed; MicroWakeWord confirmation is required."

    else:
        architecture = model_id.removeprefix("nano_")
        report = _read_json(
            data_dir / "nanowakeword" / "output" / architecture / safe_word / f"{safe_word}.quality.json"
        )
        nano_quality_report = report
        validation = report.get("validation") if isinstance(report.get("validation"), dict) else {}
        if isinstance(report.get("passed"), bool):
            nano_quality_passed = report["passed"]
        elif isinstance(validation.get("passed"), bool):
            nano_quality_passed = validation["passed"]
        positive = validation.get("positive") if isinstance(validation.get("positive"), dict) else {}
        negative = validation.get("negative") if isinstance(validation.get("negative"), dict) else {}
        contract = validation.get("streaming_contract") if isinstance(validation.get("streaming_contract"), dict) else {}
        recall = _number(positive.get("rate"))
        negative_value = _number(negative.get("rate"))
        threshold = _number(contract.get("threshold"))
        patience = _integer(contract.get("patience"))
        if recall is not None:
            metrics.append(_metric("Recall", _percent(recall)))
        if negative_value is not None:
            metrics.append(_metric("False-trigger test", _percent(negative_value)))
        if threshold is not None:
            metrics.append(_metric("Threshold", f"{threshold:.2f}"))
        if patience is not None:
            metrics.append(_metric("Patience", str(patience)))

    rating, tone = _rating(recall, negative_value, negative_kind=negative_kind)
    if model_id == "boundary":
        if not boundary:
            rating, tone = "Not published", "warning"
    elif model_id == "micro":
        if not calibration:
            rating, tone = "Not evaluated", "warning"
            message = "Model published, but quality validation results were unavailable."
    elif model_id == "open":
        if not calibration:
            rating, tone = "Not evaluated", "warning"
        elif calibration.get("deployment_ready") is not True:
            rating, tone = "Low quality", "warning"
    elif model_id.startswith("nano_"):
        if not nano_quality_report:
            rating, tone = "Not evaluated", "warning"
            message = "Model published, but quality validation results were unavailable."
        elif nano_quality_passed is False:
            rating, tone = "Low quality", "warning"
            message = "Model published with quality warnings; review the test results before deployment."
    return {
        "id": model_id,
        "label": MODEL_LABELS.get(model_id, model_id),
        "status": "passed",
        "rating": rating,
        "tone": tone,
        "metrics": metrics,
        "message": (
            message
            if metrics or message != "Quality validation passed."
            else "Training completed; detailed quality metrics were unavailable."
        ),
    }


def _failed_model(model_id: str, *, code: int, data_dir: Path, trained_dir: Path, safe_word: str) -> dict[str, Any]:
    failure_kind = "start_or_training_failed"
    rating = "Failed before publish"
    bundle = _read_json(trained_dir / f"{safe_word}.wake-bundle.json")
    if model_id == "boundary":
        previous_active = isinstance(bundle.get("wake_boundary"), dict)
    elif model_id == "open":
        previous_active = isinstance(bundle.get("open_wake_word"), dict)
    elif model_id.startswith("nano_"):
        variants = bundle.get("nano_wake_word", {}).get("variants", {}) if isinstance(bundle.get("nano_wake_word"), dict) else {}
        previous_active = model_id.removeprefix("nano_") in variants
    else:
        previous_active = isinstance(bundle.get("micro_wake_word"), dict)
    preserved = "The previous published model remains active." if previous_active else "No model was published."
    return {
        "id": model_id, "label": MODEL_LABELS.get(model_id, model_id), "status": "failed",
        "failure_kind": failure_kind, "rating": rating, "tone": "error",
        "metrics": [_metric("Exit code", str(code))], "message": f"{rating}. {preserved}",
        "previous_published_model_active": previous_active,
    }


def build_training_summary(
    *,
    data_dir: Path,
    trained_dir: Path,
    safe_word: str,
    phrase: str,
    selected_models: Sequence[str],
    outcomes: Mapping[str, int | None],
) -> dict[str, Any]:
    models: list[dict[str, Any]] = []
    for model_id in selected_models:
        code = outcomes.get(model_id)
        if code is None:
            models.append({
                "id": model_id,
                "label": MODEL_LABELS.get(model_id, model_id),
                "status": "skipped",
                "rating": "Not completed",
                "tone": "warning",
                "metrics": [],
                "message": "A required earlier stage did not finish.",
            })
        elif int(code) != 0:
            models.append(_failed_model(model_id, code=int(code), data_dir=Path(data_dir), trained_dir=Path(trained_dir), safe_word=safe_word))
        else:
            models.append(_successful_model(
                model_id,
                data_dir=Path(data_dir),
                trained_dir=Path(trained_dir),
                safe_word=safe_word,
            ))

    if any(model["status"] == "failed" for model in models):
        overall, tone = "Needs attention", "error"
    elif any(
        model["status"] == "skipped"
        or model["rating"] in {"Needs attention", "Low quality", "Not evaluated"}
        for model in models
    ):
        overall, tone = "Needs attention", "warning"
    elif models and all(model["rating"] == "Excellent" for model in models):
        overall, tone = "Excellent", "success"
    elif models and all(model["status"] == "passed" for model in models):
        overall, tone = "Good", "success"
    else:
        overall, tone = "No result", "neutral"

    published = sum(model["status"] == "passed" for model in models)
    if any(model["status"] == "failed" for model in models):
        message = f"{published} of {len(models)} selected model{'s' if len(models) != 1 else ''} published; one or more failed before publication."
    elif overall == "Needs attention":
        message = f"{published} of {len(models)} selected model{'s' if len(models) != 1 else ''} published; review the yellow quality results before deployment."
    elif models:
        message = f"{published} of {len(models)} selected model{'s' if len(models) != 1 else ''} published with passing quality results."
    else:
        message = "No model result was produced."
    summary = {
        "wake_word": phrase or safe_word.replace("_", " "),
        "safe_word": safe_word,
        "completed_at": datetime.now(timezone.utc).isoformat(),
        "overall": overall,
        "tone": tone,
        "message": message,
        "models": models,
    }
    if outcomes.get("micro") == 0:
        verifier = build_verifier_summary(Path(trained_dir), safe_word)
        if verifier is not None:
            summary["wake_verifier"] = verifier
    return summary


def training_summary_log_lines(summary: Mapping[str, Any]) -> list[str]:
    lines = ["", "===== Training quality summary =====", f"Wake phrase: {summary.get('wake_word', '')}"]
    for model in summary.get("models", []):
        if not isinstance(model, Mapping):
            continue
        marker = "✓" if model.get("status") == "passed" else ("✗" if model.get("status") == "failed" else "–")
        details = [str(model.get("rating") or "")]
        for metric in model.get("metrics", []):
            if isinstance(metric, Mapping):
                details.append(f"{metric.get('label')}: {metric.get('value')}")
        lines.append(f"{marker} {model.get('label', 'Model')} — " + " · ".join(filter(None, details)))
    lines.append(f"Overall: {summary.get('overall', 'No result')} — {summary.get('message', '')}")
    lines.append("====================================")
    return lines
