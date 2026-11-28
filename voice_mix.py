"""Age quotas and speaker-disjoint splits for the Apple TTS corpus.

These helpers have no model dependencies. Reference-speaker identities are
shared across engines, phrases, takes, and audio transformations.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Mapping


VOICE_MIX_VERSION = "child-reference-mix-v2-pocket"
SAMPLE_METADATA_NAME = ".sample_metadata.jsonl"
AGE_WEIGHTS = {"young_child": 25, "older_child": 25, "teen": 10, "adult": 40}
AGE_LABELS = {
    "young_child": "Children about 4–7",
    "older_child": "Children about 8–12",
    "teen": "Teenagers 13–17",
    "adult": "Adults 18+",
}


def normalize_child_voice_mix(value: object) -> str:
    token = str(value or "balanced").strip().lower()
    if token not in {"balanced", "off"}:
        raise ValueError("child voice mix must be balanced or off")
    return token


def child_voice_mix_enabled(value: object, language: str, tts_mode: str) -> bool:
    return (
        normalize_child_voice_mix(value) == "balanced"
        and language.lower().replace("-", "_").split("_", 1)[0] == "en"
        and tts_mode != "piper"
    )


def weighted_counts(total: int, weights: Mapping[str, int]) -> dict[str, int]:
    """Allocate an exact total with deterministic largest-remainder rounding."""
    if total < 0 or not weights or any(weight < 0 for weight in weights.values()):
        raise ValueError("expected a nonnegative total and nonnegative weights")
    denominator = sum(weights.values())
    if not denominator:
        raise ValueError("at least one weight must be positive")
    counts = {key: total * weight // denominator for key, weight in weights.items()}
    order = sorted(weights, key=lambda key: -(total * weights[key] % denominator))
    for key in order[:total - sum(counts.values())]:
        counts[key] += 1
    return counts


def age_group(age: int) -> str:
    if not 4 <= age <= 120:
        raise ValueError(f"unsupported reference age: {age}")
    if age <= 7:
        return "young_child"
    if age <= 12:
        return "older_child"
    if age <= 17:
        return "teen"
    return "adult"


def speaker_split(speaker_id: str) -> str:
    if not speaker_id:
        raise ValueError("speaker identity is required for a corpus split")
    bucket = int(hashlib.sha256(("speaker-split-v1:" + speaker_id).encode()).hexdigest()[:8], 16) % 100
    return "test" if bucket < 10 else "validation" if bucket < 20 else "train"


def read_sample_metadata(directory: Path) -> dict[str, dict]:
    path = Path(directory) / SAMPLE_METADATA_NAME
    if not path.is_file():
        return {}
    rows = {}
    speakers: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        name, identity, split = row["file"], row["speaker_id"], row["split"]
        if Path(name).name != name or split not in {"train", "validation", "test"}:
            raise ValueError(f"invalid speaker metadata in {path}")
        if name in rows or speakers.get(identity, split) != split:
            raise ValueError(f"duplicate file or speaker leakage in {path}")
        rows[name] = row
        speakers[identity] = split
    return rows


def apply_speaker_splits(clips, directory: Path) -> bool:
    """Replace Clips' random file split when speaker metadata is available."""
    rows = read_sample_metadata(directory)
    if not rows:
        return False
    splits = {"train": [], "validation": [], "test": []}
    for path in clips.clips:
        name = Path(path).name
        if name not in rows:
            raise ValueError(f"missing speaker metadata for {name} in {directory}")
        splits[rows[name]["split"]].append(path)
    clips.split_clips = splits
    return True
