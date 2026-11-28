#!/usr/bin/env python3
"""Download and curate licensed, transcript-paired child voice references.

Archives stay outside the application/source tree. Only complete, timestamped
JIBO child utterances and scored SpeechOcean utterances become references. No
source recordings are labelled as positive examples of a custom wake phrase.
"""

from __future__ import annotations

import argparse
from array import array
from collections import Counter, defaultdict
import fcntl
import hashlib
import io
import json
import math
import os
from pathlib import Path
import random
import re
import shutil
import subprocess
import sys
import tarfile
import time
import urllib.request
import wave
import zipfile

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from voice_mix import age_group, speaker_split

DATA_VERSION = "jibo-speechocean-references-v2"
SPEECHOCEAN_REVISION = "613968e3b0b789fc33936fb5eba1973176ba7d11"
SOURCES = {
    "jibo": {
        "name": "JIBO Kids Corpus",
        "url": "https://zenodo.org/records/19604408",
        "license": "CC-BY-4.0",
        "citation": "Shankar et al. (2024), The JIBO Kids Corpus, doi:10.1121/10.0034195; balaji1312 (2026), doi:10.5281/zenodo.19604408",
    },
    "speechocean": {
        "name": "speechocean762",
        "url": "https://openslr.org/101/",
        "license": "CC-BY-4.0",
        "citation": "Zhang et al. (2021), speechocean762: An Open-Source Non-native English Speech Corpus For Pronunciation Assessment, Interspeech 2021",
    },
}
DOWNLOADS = {
    "jibo_release_part_aa": {
        "sha256": "d82f6bb15ce91fb9a3106ad708c6a9b4af97008b1f725c32df0ac694f318f887",
        "size": 1887436800,
        "urls": [
            "https://github.com/balaji1312/Jibo_Kids/releases/download/v1.0.0/jibo_release_part_aa",
            "https://zenodo.org/records/19604408/files/jibo_release_part_aa?download=1",
        ],
    },
    "jibo_release_part_ab": {
        "sha256": "c57f1b2762495e6f0c8f72bc730ed1a745623560b7b8dc0ff50a67f337ab87b5",
        "size": 851629720,
        "urls": [
            "https://github.com/balaji1312/Jibo_Kids/releases/download/v1.0.0/jibo_release_part_ab",
            "https://zenodo.org/records/19604408/files/jibo_release_part_ab?download=1",
        ],
    },
    "speechocean762.tar.gz": {
        "sha256": "823e9aa526347cf6af1ba4d6dea52fed45a497e954d008c902d312c75e16d1b5",
        "urls": [f"https://codeload.github.com/jimbozhang/speechocean762/tar.gz/{SPEECHOCEAN_REVISION}"],
    },
}
MAX_REFERENCES_PER_SPEAKER = 3
MIN_REFERENCE_SECONDS = 1.8
MAX_REFERENCE_SECONDS = 9.0


def digest_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download(name: str, destination: Path, log=print) -> Path:
    spec = DOWNLOADS[name]
    if destination.is_file() and digest_file(destination) == spec["sha256"]:
        destination.with_name(destination.name + ".partial").unlink(missing_ok=True)
        return destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_name(destination.name + ".partial")
    errors = []
    for url in spec["urls"]:
        for attempt in range(3):
            try:
                log(f"→ Downloading child voice dataset: {name} (first preparation only)")
                request = urllib.request.Request(url, headers={"User-Agent": "TaterWakeWordTrainer/child-voices-v1"})
                # Restart rather than append: a mirror may not honor Range.
                with urllib.request.urlopen(request, timeout=60) as response, partial.open("wb") as target:
                    last_report = time.monotonic()
                    count = 0
                    while chunk := response.read(1024 * 1024):
                        target.write(chunk)
                        count += len(chunk)
                        if time.monotonic() - last_report >= 20:
                            log(f"   {name}: {count // (1024 * 1024)} MiB downloaded")
                            last_report = time.monotonic()
                if spec.get("size") and partial.stat().st_size != spec["size"]:
                    raise ValueError(f"incomplete download of {name}")
                if digest_file(partial) != spec["sha256"]:
                    raise ValueError(f"SHA-256 mismatch for {name}")
                partial.replace(destination)
                return destination
            except (OSError, ValueError) as error:
                errors.append(str(error))
                if attempt < 2:
                    time.sleep(1 + attempt)
    raise RuntimeError(f"Could not download {name}: {'; '.join(errors)}")


class JoinedFiles(io.RawIOBase):
    """Seek over the two release parts without making another 2.7 GB copy."""

    def __init__(self, paths: list[Path]):
        super().__init__()
        self.files = [path.open("rb") for path in paths]
        self.sizes = [path.stat().st_size for path in paths]
        self.position = 0

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        position = offset if whence == 0 else self.position + offset if whence == 1 else sum(self.sizes) + offset
        if position < 0:
            raise ValueError("negative archive offset")
        self.position = position
        return position

    def read(self, size=-1):
        if size < 0:
            size = sum(self.sizes) - self.position
        offset, chunks = self.position, []
        for stream, length in zip(self.files, self.sizes):
            if offset >= length:
                offset -= length
                continue
            stream.seek(offset)
            block = stream.read(min(size, length - offset))
            chunks.append(block)
            self.position += len(block)
            size -= len(block)
            offset = 0
            if size <= 0:
                break
        return b"".join(chunks)

    def close(self):
        for stream in self.files:
            stream.close()
        super().close()


def clean_transcript(value: str) -> str:
    text = " ".join(value.strip().split())
    if any(marker in text.lower() for marker in ("<", ">", "[", "]", "xxx", "unintelligible", "inaudible")):
        return ""
    if not re.fullmatch(r"[A-Za-z0-9 ',.!?;:\-]+", text):
        return ""
    return text


def jibo_segments(text: str) -> list[dict]:
    """Read the released child-utterance boundaries, never arbitrary windows."""
    segments = []
    for line in text.splitlines():
        fields = line.split("\t", 2)
        if len(fields) != 3:
            continue
        try:
            start, end = float(fields[0]), float(fields[1])
        except ValueError:
            continue
        words = clean_transcript(fields[2])
        duration = end - start
        if (
            not math.isfinite(start) or not math.isfinite(end) or start < 0
            or not MIN_REFERENCE_SECONDS <= duration <= MAX_REFERENCE_SECONDS
            or len(words.split()) < 4
        ):
            continue
        segments.append({"start": start, "end": end, "text": words})
    return sorted(segments, key=lambda row: (abs(row["end"] - row["start"] - 4.5), row["start"]))


def write_reference(audio: bytes, path: Path, start: float = 0, end: float | None = None) -> dict | None:
    """Crop whole utterances from the released mono PCM16/16 kHz recordings."""
    pcm = None
    try:
        with wave.open(io.BytesIO(audio), "rb") as source:
            if (source.getnchannels(), source.getsampwidth(), source.getframerate()) != (1, 2, 16000):
                raise wave.Error("reference needs conversion")
            else:
                first = round(start * 16000)
                last = source.getnframes() if end is None else round(end * 16000)
                if first < 0 or last > source.getnframes() or last <= first:
                    return None
                source.setpos(first)
                pcm = source.readframes(last - first)
    except (OSError, EOFError, wave.Error):
        # Most JIBO files are IEEE-float WAVs, unsupported by Python 3.11's
        # wave reader. Decode the timestamped utterance with bundled FFmpeg.
        ffmpeg = os.environ.get("MWW_FFMPEG_BIN") or shutil.which("ffmpeg")
        if not ffmpeg:
            raise RuntimeError("FFmpeg is required to decode JIBO reference recordings")
        command = [ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error", "-i", "pipe:0", "-ss", str(start)]
        if end is not None:
            command += ["-t", str(end - start)]
        command += ["-ac", "1", "-ar", "16000", "-f", "s16le", "pipe:1"]
        try:
            result = subprocess.run(command, input=audio, capture_output=True, timeout=30, check=True)
            pcm = result.stdout
        except (subprocess.SubprocessError, OSError):
            return None
    if end is not None and abs(len(pcm) / 32000 - (end - start)) > 0.08:
        return None
    values = array("h", pcm)
    if sys.byteorder != "little":
        values.byteswap()
    duration = len(values) / 16000
    if not MIN_REFERENCE_SECONDS <= duration <= MAX_REFERENCE_SECONDS:
        return None
    rms = math.sqrt(sum(value * value for value in values) / len(values)) / 32768
    clipped = sum(abs(value) >= 32760 for value in values) / len(values)
    if rms < 0.004 or clipped > 0.005:
        return None
    # Preserve timbre and timing; change only level, capped at +12 dB.
    gain = min(4.0, 0.07 / rms, 30000 / max(1, max(abs(value) for value in values)))
    normalized = array("h", (round(value * gain) for value in values))
    if sys.byteorder != "little":
        normalized.byteswap()
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as target:
        target.setnchannels(1)
        target.setsampwidth(2)
        target.setframerate(16000)
        target.writeframes(normalized.tobytes())
    return {"duration": round(duration, 4), "sha256": digest_file(path)}


def curate_jibo(download_dir: Path, destination: Path, log=print) -> list[dict]:
    rows = []
    counts = Counter()
    candidates = defaultdict(list)
    parts = [download_dir / name for name in ("jibo_release_part_aa", "jibo_release_part_ab")]
    with JoinedFiles(parts) as joined, zipfile.ZipFile(joined) as archive:
        members = set(archive.namelist())
        for name in sorted(members):
            # Explanation tasks contain sentences; isolated letter/digit tasks
            # are deliberately excluded from the reference collection.
            if not name.endswith(".txt") or "/letters_digits/" in name:
                continue
            code = Path(name).stem
            if not re.fullmatch(r"T[12]0[123]7\d{3}", code):
                continue
            wav_name = name[:-4] + ".wav"
            if wav_name not in members:
                continue
            # ZZZ is the anonymized child ID, stable across years/grade levels.
            speaker = "jibo:" + code[-3:]
            for segment in jibo_segments(archive.read(name).decode("utf-8-sig", errors="replace")):
                candidates[speaker].append({**segment, "source_file": wav_name, "code": code})
        for speaker_index, speaker in enumerate(sorted(candidates), 1):
            ranked = sorted(candidates[speaker], key=lambda row: (abs(row["end"] - row["start"] - 4.5), row["source_file"], row["start"]))
            audio_cache = {}
            for candidate in ranked:
                if counts[speaker] >= MAX_REFERENCES_PER_SPEAKER:
                    break
                name = candidate["source_file"]
                if name not in audio_cache:
                    audio_cache[name] = archive.read(name)
                number = counts[speaker]
                relative = f"references/jibo/{speaker.split(':')[1]}-{number}.wav"
                metrics = write_reference(audio_cache[name], destination / relative, candidate["start"], candidate["end"])
                if not metrics:
                    continue
                rows.append({
                    "id": f"jibo-{speaker.split(':')[1]}-{number}",
                    "dataset": "jibo", "speaker_id": speaker,
                    "age_group": "young_child", "age": None, "age_range": [4, 7],
                    "age_basis": "pre-kindergarten through grade 1; approximate age range",
                    "gender": "male" if int(candidate["code"][-3:]) % 2 else "female",
                    "accent": "English; classroom corpus", "path": relative,
                    "text": candidate["text"], "source_file": name,
                    "source_start": candidate["start"], "source_end": candidate["end"],
                    "split": speaker_split(speaker), **metrics,
                })
                counts[speaker] += 1
            if speaker_index % 20 == 0:
                log(f"   JIBO: checked {speaker_index}/{len(candidates)} child speakers")
    return rows


def curate_speechocean(path: Path, destination: Path, log=print) -> list[dict]:
    rows = []
    with tarfile.open(path, "r:gz") as archive:
        members = {member.name: member for member in archive.getmembers() if member.isfile()}
        prefix = next(iter(members)).split("/", 1)[0] + "/"

        def read(relative):
            stream = archive.extractfile(members[prefix + relative])
            assert stream is not None
            return stream.read()

        def table(relative):
            return dict(line.split(maxsplit=1) for line in read(relative).decode().splitlines() if line.strip())

        ages, genders, utterance_speakers = {}, {}, {}
        for split in ("train", "test"):
            ages.update(table(f"{split}/spk2age"))
            genders.update(table(f"{split}/spk2gender"))
            utterance_speakers.update(table(f"{split}/utt2spk"))
        scores = json.loads(read("resource/scores.json"))
        waves = {Path(name).stem: member for name, member in members.items() if name.lower().endswith(".wav")}
        candidates = defaultdict(list)
        for utterance, speaker in utterance_speakers.items():
            score = scores.get(utterance, {})
            text = clean_transcript(score.get("text", ""))
            if (
                utterance not in waves or speaker not in ages or len(text.split()) < 4
                or float(score.get("accuracy", 0)) < 7 or float(score.get("fluency", 0)) < 6
                or float(score.get("completeness", 0)) < 9
            ):
                continue
            member = waves[utterance]
            estimated_duration = max(0, member.size - 44) / 32000
            if not MIN_REFERENCE_SECONDS <= estimated_duration <= MAX_REFERENCE_SECONDS:
                continue
            candidates[speaker].append((float(score.get("accuracy", 0)), -abs(estimated_duration - 4.5), utterance, text, member))
        # Read selected members in archive order to avoid repeatedly seeking
        # backwards through a 500 MB gzip stream.
        selected = []
        for speaker, values in candidates.items():
            for candidate in sorted(values, key=lambda item: (-item[0], -item[1], item[2]))[:12]:
                selected.append((speaker, candidate))
        selected.sort(key=lambda item: item[1][4].offset_data)
        counts = Counter()
        for speaker, (accuracy, _, utterance, text, member) in selected:
            if counts[speaker] >= MAX_REFERENCES_PER_SPEAKER:
                continue
            age = int(ages[speaker])
            if not 4 <= age <= 100:
                continue
            stream = archive.extractfile(member)
            assert stream is not None
            relative = f"references/speechocean/{utterance}.wav"
            metrics = write_reference(stream.read(), destination / relative)
            if not metrics:
                continue
            identity = "speechocean:" + speaker
            rows.append({
                "id": "speechocean-" + utterance, "dataset": "speechocean",
                "speaker_id": identity, "age": age, "age_group": age_group(age),
                "age_basis": "released speaker age metadata",
                "gender": {"m": "male", "f": "female"}.get(genders.get(speaker), "unknown"),
                "accent": "English; Mandarin first language", "path": relative,
                "text": text, "source_file": member.name[len(prefix):],
                "pronunciation_accuracy": accuracy, "split": speaker_split(identity), **metrics,
            })
            counts[speaker] += 1
        log(f"   SpeechOcean: prepared references for {len(counts)} speakers")
    return rows


def load_pool(root: Path) -> dict | None:
    try:
        manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
        if manifest.get("version") != DATA_VERSION or not manifest.get("references"):
            return None
        for row in manifest["references"]:
            path = (root / row["path"]).resolve()
            if not path.is_relative_to(root.resolve()) or not path.is_file():
                return None
            if path.stat().st_size != row["size"]:
                return None
        return manifest
    except (OSError, ValueError, KeyError, TypeError):
        return None


def prepare_pool(data_dir: Path, log=print) -> dict:
    root = data_dir.resolve() / "child-voices"
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".prepare.lock").open("w") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        existing = load_pool(root)
        if existing:
            log(f"✅ Reusing child reference datasets ({existing['speaker_counts']})")
            return existing
        downloads = root / "downloads"
        for name in DOWNLOADS:
            download(name, downloads / name, log)
        building = root / ".building"
        shutil.rmtree(building, ignore_errors=True)
        building.mkdir()
        log("→ Selecting complete, clean child utterances and retaining source transcripts")
        rows = curate_jibo(downloads, building, log) + curate_speechocean(downloads / "speechocean762.tar.gz", building, log)
        for source in SOURCES:
            if not any(row["dataset"] == source and row["age_group"] != "adult" for row in rows):
                raise RuntimeError(f"{source} did not produce usable child references")
        for group in ("young_child", "older_child", "teen"):
            if not any(row["age_group"] == group for row in rows):
                raise RuntimeError(f"No usable references for {group}; refusing to substitute adult voices")
        rows.sort(key=lambda row: row["id"])
        for row in rows:
            row["size"] = (building / row["path"]).stat().st_size
        identity = hashlib.sha256(json.dumps({"version": DATA_VERSION, "references": rows}, sort_keys=True).encode()).hexdigest()
        manifest = {
            "version": DATA_VERSION, "identity": identity,
            "sources": SOURCES,
            "archive_sha256": {name: spec["sha256"] for name, spec in DOWNLOADS.items()},
            "references": rows,
            "speaker_counts": {source: len({row["speaker_id"] for row in rows if row["dataset"] == source and row["age_group"] != "adult"}) for source in SOURCES},
            "age_group_speakers": {group: len({row["speaker_id"] for row in rows if row["age_group"] == group}) for group in ("young_child", "older_child", "teen", "adult")},
            "preparation": {"references_per_speaker_max": MAX_REFERENCES_PER_SPEAKER, "duration_seconds": [MIN_REFERENCE_SECONDS, MAX_REFERENCE_SECONDS], "level_normalized": True, "originals_are_wake_positives": False},
        }
        credits = ["Child voice reference datasets", "", "Audio licenses: CC BY 4.0 — https://creativecommons.org/licenses/by/4.0/", ""]
        for source in SOURCES.values():
            credits += [source["name"], source["url"], source["citation"], ""]
        credits += ["Modifications: selected complete utterances, cropped JIBO using released child-utterance timestamps, converted/retained mono PCM16 16 kHz, normalized audio level. JIBO ages are approximate grade-based bands; SpeechOcean uses released ages. No individual speaker names are included."]
        (building / "ATTRIBUTION.txt").write_text("\n".join(credits) + "\n", encoding="utf-8")
        (building / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        # Publish the manifest last, so an interrupted preparation is never ready.
        shutil.rmtree(root / "references", ignore_errors=True)
        (building / "references").replace(root / "references")
        (building / "ATTRIBUTION.txt").replace(root / "ATTRIBUTION.txt")
        (building / "manifest.json").replace(root / "manifest.json")
        building.rmdir()
        log(f"✅ Child reference pool ready: {manifest['speaker_counts']}; age groups: {manifest['age_group_speakers']}")
        return manifest


class ReferencePool:
    def __init__(self, data_dir: Path, manifest: dict):
        self.root = data_dir.resolve() / "child-voices"
        self.manifest = manifest
        self.groups = defaultdict(lambda: defaultdict(list))
        for row in manifest["references"]:
            self.groups[row["age_group"]][row["speaker_id"]].append(row)
        self.speakers = {}
        for group, speakers in self.groups.items():
            identities = sorted(speakers)
            random.Random("child-speakers-v1:" + group).shuffle(identities)
            self.speakers[group] = identities

    def select(self, group: str, index: int) -> dict:
        identities = self.speakers.get(group, [])
        if not identities:
            raise RuntimeError(f"No usable {group} reference voices")
        # Cycle speakers before repeating one. Each speaker contributes equally,
        # regardless of how many recordings they have in the source corpus.
        identity = identities[index % len(identities)]
        references = self.groups[group][identity]
        row = references[(index // len(identities)) % len(references)]
        return {**row, "path": str(self.root / row["path"])}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True, type=Path)
    parser.add_argument("--status", action="store_true", help="Inspect the cache without downloading")
    args = parser.parse_args()
    pool = load_pool(args.data_dir / "child-voices") if args.status else prepare_pool(args.data_dir)
    if pool:
        print(json.dumps({key: pool[key] for key in ("version", "identity", "speaker_counts", "age_group_speakers")}, indent=2))
        return 0
    print("Child reference datasets have not been prepared.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
