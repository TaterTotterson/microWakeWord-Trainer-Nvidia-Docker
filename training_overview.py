"""Read-only run overview, reconstructed from durable logs after UI refreshes."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
import re
import threading
import time


PHASES = {
    "setup": ("Prepare training data", "Set up runtimes and shared datasets"),
    "speech": ("Generate and check speech", "Create the accepted wake-word samples"),
    "features": ("Build features and hard negatives", "Prepare augmented audio and phrases to reject"),
    "detector": ("Train and refine MicroWakeWord", "Train the detector and reduce false wakes"),
    "boundary": ("Train wake boundary", "Learn where the wake phrase ends"),
    "calibration": ("Calibrate and export", "Choose detector settings and export models"),
    "verifier": ("Train on-device wake verifier", "Fit and validate the phrase verifier"),
    "open": ("Train openWakeWord", "Train and validate the companion detector"),
    "nano_cnn": ("Train NanoWakeWord CNN", "Train and validate the CNN detector"),
    "nano_gru": ("Train NanoWakeWord GRU", "Train and validate the GRU detector"),
    "results": ("Save results and JSON", "Save the report, version, and device links"),
}


def read_log(path: Path, start: int = 0) -> str:
    try:
        with path.open("rb") as stream:
            # Preserve the run header and recent stages without reading huge logs.
            size = os.fstat(stream.fileno()).st_size
            start = max(0, int(start)) if start <= size else 0
            stream.seek(start)
            head = stream.read(65536)
            if size > start + len(head):
                stream.seek(max(start + len(head), size - 1048576))
                head += b"\n" + stream.read(1048576)
        return head.decode("utf-8", errors="replace")
    except OSError:
        return ""


def selected_models(state: dict, text: str) -> list[str]:
    if state.get("selected_models"):
        return list(state["selected_models"])
    matches = re.findall(r"Selected models:\s*([^\n]+)", text)
    selected = matches[-1].casefold() if matches else ""
    if "boundary only" in selected or "boundary-only" in selected:
        return ["boundary"]
    models = []
    for key, label in (("micro", "microwakeword"), ("open", "openwakeword"),
                       ("nano_cnn", "nanowakeword cnn"), ("nano_gru", "nanowakeword gru")):
        if label in selected:
            models.append(key)
    return models or ["micro"]


def phase_for_line(line: str) -> str | None:
    value = line.casefold()
    if re.search(r"^=+.*nanowakeword cnn\b", value):
        return "nano_cnn"
    if re.search(r"^=+.*nanowakeword gru\b", value):
        return "nano_gru"
    if "openwakeword second-stage" in value or "retrying openwakeword only" in value:
        return "open"
    if "training finished (exit_code=0)" in value:
        return "results"
    if value.startswith(("training on-device wake verifier", "room verifier replay:",
                         "room verifier ready", "room verifier unavailable:")):
        return "verifier"
    if any(word in value for word in ("calibrating", "packaging final model", "packaging boundary")):
        return "calibration"
    if "training dedicated wake-end boundary" in value or "wrote endpoint training config" in value:
        return "boundary"
    if any(word in value for word in ("starting model training", "hard-negative refinement pass", "writing training config")):
        return "detector"
    if any(word in value for word in ("preparing augmentation datasets", "generating hard-negative", "building wake-end hard negatives",
                                      "building augmented feature", "reusing augmented feature", "fetching negative datasets")):
        return "features"
    if re.search(r"generating \d+ samples for", value) or any(word in value for word in (
            "reusing generated samples", "reusing the persistent tts corpus", "reusing the matching age-balanced",
            "age-balanced samples:", "direct tts corpus plan", "apple voice mix:", "refilling ")):
        return "speech"
    return None


def wav_count(folder: Path) -> int:
    try:
        with os.scandir(folder) as entries:
            return sum(entry.name.lower().endswith(".wav") and not entry.name.lower().endswith(".tmp.wav")
                       and not entry.name.startswith(".") and entry.is_file() for entry in entries)
    except OSError:
        return 0


def build_overview(data_dir: Path, state: dict, *, log_text: str | None = None) -> dict:
    saved = read_log(Path(state.get("log_path") or data_dir / "recorder_training.log"), state.get("log_offset", 0)) if log_text is None else log_text
    marker = "===== Nvidia Docker Training Run ====="
    if marker in saved:
        saved = marker + saved.rsplit(marker, 1)[1]
    # The selected-model header is also retained in the server's live log.
    # New servers persist phase banners and retain the current run's byte
    # offset. Legacy servers need their in-memory banners as a fallback.
    live_lines = [] if "log_offset" in state else state.get("log_lines") or []
    text = saved + "\n" + "\n".join(live_lines)
    if not state.get("running") and state.get("exit_code") is None and not state.get("safe_word"):
        return {"stages": [], "speech": None}
    models = selected_models(state, text)
    plan = ["setup", "speech"]
    retry_only = bool(state.get("retry_only")) or "Retrying openWakeWord only" in text or "Preparing NanoWakeWord" in str((state.get("progress") or {}).get("label", ""))
    if retry_only:
        plan = ["setup"]
    if not retry_only and ("micro" in models or "boundary" in models):
        plan += ["features"]
        if "micro" in models:
            plan += ["detector"]
        plan += ["boundary", "calibration"]
        languages = re.findall(r"(?im)^\s*(?:→\s*)?Language:\s*([^\s]+)", text)
        language = str(state.get("language") or (languages[-1] if languages else "en"))
        if "micro" in models and language.casefold().replace("_", "-").split("-")[0] == "en":
            plan.append("verifier")
    plan += [key for key in ("open", "nano_cnn", "nano_gru") if key in models]
    plan += ["results"]
    current = "setup"
    for line in text.splitlines():
        # Selection and command banners mention every requested model; they
        # describe the plan rather than the phase currently executing.
        if "Selected models:" in line or line.startswith(("CMD:", "→ Running:")):
            continue
        phase = phase_for_line(line)
        if phase in plan and plan.index(phase) >= plan.index(current):
            current = phase
    progress = state.get("progress") or {}
    explicit = {"starting": "setup", "tts": "speech", "features": "features", "model": "detector",
                "boundary": "boundary", "calibration": "calibration", "package": "calibration",
                "verifier": "verifier",
                "openwakeword": "open", "nanowakeword_cnn": "nano_cnn", "nanowakeword_gru": "nano_gru"}
    phase = explicit.get(str(progress.get("stage", "")).split(":")[0])
    if phase in plan and plan.index(phase) >= plan.index(current):
        current = phase
    # A hard-negative TTS subprocess is part of feature preparation.
    if (phase == "speech" and "negative" in str(progress.get("label", "")).casefold()
            and "features" in plan and plan.index("features") >= plan.index(current)):
        current = "features"
    succeeded = not state.get("running") and state.get("exit_code") == 0
    failed = not state.get("running") and state.get("exit_code") not in (None, 0)
    position = plan.index(current)
    verifier_unavailable = "on-device verifier was not published" in text.casefold()
    stages = []
    for index, key in enumerate(plan):
        status = "complete" if succeeded or index < position else "pending"
        if index == position and not succeeded:
            status = "failed" if failed else "running"
        title, detail = PHASES[key]
        if key == "verifier" and verifier_unavailable:
            status = "failed"
            detail = "The wake detector was saved. The verifier was unavailable."
        stages.append({"stage": key, "title": title, "label": detail, "status": status})
    match = re.search(r"Generating\s+(\d+)\s+samples for|--samples(?:=|\s+)(\d+)", text)
    target = int(next(group for group in match.groups() if group)) if match else None
    speech_done = succeeded or ("speech" in plan and position > plan.index("speech"))
    accepted = target if speech_done and target else wav_count(data_dir / ".wake_word_samples.build" / "final")
    ready = re.search(r"Generated (\d+) (?:age-balanced samples|ensemble sample\(s\))", saved)
    if ready and (target is None or int(ready.group(1)) == target):
        accepted = target = int(ready.group(1))
        speech_done = True
    reused = any(marker in saved for marker in ("Reusing generated samples", "Reusing the persistent TTS corpus", "Reusing the matching age-balanced", "Reusing the matching direct-generated"))
    if reused:
        corpus_count = wav_count(data_dir / "generated_samples")
        if corpus_count:
            accepted = target = corpus_count
            speech_done = True
    if current == "setup" and not succeeded:
        accepted = 0
        speech_done = False
    speech = ({"accepted": accepted, "target": target, "complete": speech_done,
               "percent": min(100, round(accepted * 100 / target, 1)) if target else None}
              if "speech" in plan else None)
    completed = sum(stage["status"] == "complete" for stage in stages)
    return {"run_id": state.get("run_id") or hashlib.sha256((str(state.get("safe_word")) + saved[:1024]).encode()).hexdigest()[:20],
            "safe_word": state.get("safe_word"), "running": bool(state.get("running")),
            "stages": stages, "current_stage": current, "completed": completed,
            "remaining": sum(stage["status"] == "pending" for stage in stages),
            "speech": speech}


class OverviewReader:
    """Bound filesystem work even when several browser windows are open."""
    def __init__(self):
        self.lock = threading.Lock()
        self.cache = None
        self.key = None
        self.updated = 0.0

    def snapshot(self, data_dir: Path, state: dict) -> dict:
        key = (str(data_dir), state.get("run_id"), state.get("safe_word"), state.get("running"), state.get("exit_code"))
        with self.lock:
            if self.cache is None or key != self.key or time.monotonic() - self.updated >= 10:
                self.cache = build_overview(data_dir, state)
                self.key, self.updated = key, time.monotonic()
            return self.cache
