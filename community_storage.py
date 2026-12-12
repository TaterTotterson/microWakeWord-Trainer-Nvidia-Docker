"""Community job storage: isolated scratch, durable contribution receipts, shared inputs."""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import shutil
import stat
import tempfile
from datetime import datetime, timezone

REPOSITORY = "TaterTotterson/Tater-Wake-Words"
CATALOG = "microWakeWordsV11"
COMMUNITY_TTS_MODE = "hybrid"
SUFFIXES = (".wake-bundle.json", ".esphome.json", ".tflite", ".oww.onnx",
            ".nww.cnn.onnx", ".nww.gru.onnx", ".boundary.tflite")
# Only reusable, non-personal inputs belong here. Training outputs and recordings
# are deliberately absent. Never traverse these links when measuring or cleaning.
SHARED = (".venv", ".cache", "tts-envs", "voice-bank", "child-voices", "negative_datasets",
          "audioset", "audioset_16k", "fma", "fma_16k", "chime", "chime_16k", "mit_rirs",
          "training_datasets", "shared_feature_banks", "piper-sample-generator", "micro-wake-word", "cuda", "tools")
JOB_ID = re.compile(r"issue-[1-9][0-9]*")


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def read_json(path: Path, default=None):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {} if default is None else default


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def owned_directory(path: Path) -> Path:
    """Refuse namespace links, including links in an existing ancestor."""
    for part in (path, *path.parents):
        if part.is_symlink():
            raise ValueError("Community storage must not be a symbolic link.")
    path.mkdir(parents=True, exist_ok=True)
    return path


def job_directory(root: Path, job_id: str) -> Path:
    if not JOB_ID.fullmatch(job_id):
        raise ValueError("Invalid community job id.")
    return owned_directory(owned_directory(root / "jobs") / job_id)


def prepare_workspace(data: Path, root: Path, issue: int) -> Path:
    job = job_directory(root, f"issue-{issue}")
    workspace = owned_directory(job / "data")
    links = [(name, name) for name in SHARED]
    links.append(("openwakeword/assets", "openwakeword/assets"))
    links.append(("nanowakeword/feature_banks", "nanowakeword/feature_banks"))
    for relative, source in links:
        target = data / source
        link = workspace / relative
        link.parent.mkdir(parents=True, exist_ok=True)
        if relative == "training_datasets" and not link.is_symlink() and link.is_dir():
            if target.exists() or target.is_symlink():
                if not target.is_dir():
                    raise ValueError(f"Invalid shared community cache: {relative}")
                # Keep this job's old copy available for normal job cleanup.
                backup = Path(tempfile.mkdtemp(prefix="previous-training-datasets-", dir=job))
                link.rename(backup / link.name)
            else:
                # Make an existing private download reusable on fresh installs.
                link.rename(target)
        target.mkdir(parents=True, exist_ok=True)
        if link.is_symlink():
            if link.resolve() != target.resolve():
                raise ValueError(f"Unexpected community input link: {relative}")
        elif link.exists():
            raise ValueError(f"Community input must use the shared cache: {relative}")
        else:
            link.symlink_to(os.path.relpath(target.resolve(), link.parent), target_is_directory=True)
    return workspace


def tree_bytes(path: Path) -> int:
    try:
        info = path.lstat()
        if stat.S_ISLNK(info.st_mode):
            return 0
        if stat.S_ISREG(info.st_mode):
            return info.st_size
        if stat.S_ISDIR(info.st_mode):
            return sum(tree_bytes(item) for item in path.iterdir())
    except OSError:
        pass
    return 0


def job_records(root: Path) -> list[dict]:
    jobs = root / "jobs"
    if jobs.is_symlink() or not jobs.exists():
        return []
    records = []
    for item in jobs.iterdir():
        if item.is_symlink() or not item.is_dir() or not JOB_ID.fullmatch(item.name):
            continue
        receipt_path = item / "job.json"
        if receipt_path.is_symlink():
            continue
        receipt = read_json(receipt_path)
        if isinstance(receipt, dict) and receipt.get("job_id") == item.name and receipt.get("repository") == REPOSITORY:
            records.append(receipt)
    return records


def storage_status(root: Path, active: bool = False) -> dict:
    records = job_records(root)
    complete = [r for r in records if r.get("status") == "published"]
    other = [r for r in records if r.get("status") != "published"]
    return {
        "completed_jobs": len(complete), "unfinished_jobs": len(other),
        "reclaimable_bytes": sum(tree_bytes(root / "jobs" / r["job_id"]) for r in complete),
        "unfinished_bytes": sum(tree_bytes(root / "jobs" / r["job_id"]) for r in other),
        "cleanup_allowed": not active,
    }


def remove_job(root: Path, job_id: str) -> None:
    """Remove private job files, keeping its receipt until deletion can finish."""
    job = job_directory(root, job_id)
    receipt_path = job / "job.json"
    for path in job.iterdir():
        if path == receipt_path:
            continue
        if path.is_symlink() or not path.is_dir():
            path.unlink()
        else:
            shutil.rmtree(path)
    receipt_path.unlink()
    job.rmdir()


def cleanup_jobs(root: Path, *, include_unfinished: bool = False) -> dict:
    # Caller holds the community operation lock and refuses cleanup while a
    # worker is running. rmtree unlinks input links without following them.
    owned_directory(root)
    removed, reclaimed = [], 0
    for receipt in job_records(root):
        if receipt.get("status") != "published" and not include_unfinished:
            continue
        job = job_directory(root, receipt["job_id"])
        size = tree_bytes(job)
        remove_job(root, receipt["job_id"])
        removed.append(receipt["job_id"])
        reclaimed += size
    return {"removed_jobs": len(removed), "reclaimed_bytes": reclaimed}
