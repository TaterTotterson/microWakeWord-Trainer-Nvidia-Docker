"""Age-balanced reference cloning for the NVIDIA TTS orchestrator.

The existing direct-only route remains available with --child-voice-mix off.
This mixin uses the orchestrator's normalization, QA, and isolated runtimes.
"""

from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import random
import re
import shutil
import subprocess

from tts_resume import file_digest
from tts_config import ENGINE_POCKET, ENGINE_PIPER, ENGINE_QWEN3, distribute_samples
from voice_mix import AGE_LABELS, AGE_WEIGHTS, SAMPLE_METADATA_NAME, VOICE_MIX_VERSION, speaker_split, weighted_counts
from cli.child_voice_data import DATA_VERSION, ReferencePool, load_pool, prepare_pool


BALANCED_PROGRESS_NAME = ".balanced-progress.json"
DESIGNED_CHILD_SHARE = 0.20
TAKE_SPEEDS = (1.0, 0.97, 1.03, 0.94, 1.06)
TAKE_PITCHES = (0.0, 0.0, 0.0, -0.6, 0.6)


class BalancedVoiceGeneration:
    def balanced_policy(self) -> dict:
        manifest = load_pool(self.data_dir / "child-voices")
        return {
            "version": VOICE_MIX_VERSION,
            "reference_data_version": DATA_VERSION,
            "reference_identity": manifest["identity"] if manifest else "not-prepared",
            "age_weights": AGE_WEIGHTS,
            "designed_child_share": DESIGNED_CHILD_SHARE if ENGINE_QWEN3 in self.engines() else 0.0,
            "take_speeds": list(TAKE_SPEEDS),
            "take_pitch_semitones": list(TAKE_PITCHES),
            "split_strategy": "source_speaker_disjoint_v1",
            "variations_checked_before_acceptance": True,
        }

    def balanced_plan(self) -> dict[str, dict[str, int]]:
        engines = self.engines()
        clone_engines = [engine for engine in engines if engine != ENGINE_PIPER]
        if not clone_engines:
            raise RuntimeError("The balanced child mix needs Qwen or Pocket TTS")
        return {
            group: distribute_samples(count, engines if group == "adult" else clone_engines)
            for group, count in weighted_counts(self.args.samples, AGE_WEIGHTS).items()
        }

    def _balanced_entries(self, engine: str, group: str, kind: str, count: int, destination: Path, prefix: str) -> list[dict]:
        key = (engine, group, kind)
        start = self.balanced_attempts[key]
        self.balanced_attempts[key] += count
        seed_offset = int(hashlib.sha256(f"{engine}:{group}:{kind}".encode()).hexdigest()[:8], 16)
        rng = random.Random(24051984 + start + seed_offset)
        descriptions = self.balanced_descriptions(group, start + count)[start:] if kind == "design" else []
        entries = []
        for index in range(count):
            absolute_index = start + index
            seed = rng.randrange(1, 2**31 - 1)
            item_id = f"{engine}_{group}_{kind}_{prefix}{absolute_index:07d}"
            entry = {
                "id": item_id, "text": self.reference_text, "seed": seed,
                "minimum_duration": self.minimum_duration, "maximum_duration": self.maximum_duration,
                "age_group": group, "engine": engine, "generation_mode": kind,
                "speed": TAKE_SPEEDS[absolute_index % len(TAKE_SPEEDS)],
                "pitch_semitones": TAKE_PITCHES[(absolute_index // len(TAKE_SPEEDS)) % len(TAKE_PITCHES)] if group != "adult" else 0.0,
            }
            if kind == "design":
                description = descriptions[index]
                speaker = f"designed:{group}:{hashlib.sha256((description + str(seed)).encode()).hexdigest()[:20]}"
                entry.update({
                    "instruct": description, "language_name": "English",
                    "speaker_id": speaker, "dataset": "voice_design",
                    "age_basis": "requested synthetic voice; not measured age", "split": speaker_split(speaker),
                })
            else:
                # Alternate original recordings with accepted designed/carrier
                # voices when available. A carrier retains its original speaker
                # identity and split, including after cloning by another engine.
                carriers = self.balanced_carriers[group]
                # Without Qwen, all initial adult carriers are unlabelled Piper
                # voices. Reserve most Pocket takes for corpus speakers so adult
                # validation/test still has independent speaker identities.
                all_adult_carriers = group == "adult" and ENGINE_QWEN3 in self.engines()
                use_carrier = bool(carriers) and (all_adult_carriers or absolute_index % 5 == 4)
                if use_carrier:
                    carrier = carriers[(absolute_index // 5) % len(carriers)]
                    source = self.sample_metadata[carrier.name]
                    reference = {**source, "path": str(carrier), "text": self.reference_text, "id": source.get("reference_id", source["speaker_id"])}
                else:
                    reference = self.child_reference_pool.select(group, absolute_index + seed_offset)
                entry.update({
                    "ref_audio": reference["path"], "ref_text": reference["text"],
                    "language_name": "English", "language_id": self.omnivoice_language,
                    "max_tokens": 48,
                    "speaker_id": reference["speaker_id"], "dataset": reference["dataset"],
                    "reference_id": reference["id"], "reference_age": reference.get("age", reference.get("reference_age")),
                    "age_basis": reference.get("age_basis", "reference speaker metadata"),
                    "reference_accent": reference.get("accent", reference.get("reference_accent", "")),
                    "split": reference["split"],
                })
            path = (destination / f"{item_id}.wav").resolve()
            self.speed_by_path[path] = entry["speed"]
            self.pitch_by_path[path] = entry["pitch_semitones"]
            self.metadata_by_path[path] = {key: value for key, value in entry.items() if key not in {"ref_audio", "ref_text", "text", "language_id", "language_name", "minimum_duration", "maximum_duration"}}
            entries.append(entry)
        return entries

    def generate_balanced_batch(self, engine: str, group: str, kind: str, count: int, prefix: str, *, refill: bool = False):
        # Keep model invocations bounded even when filling a 50k-sample corpus.
        # Extra candidates replace QA rejections in the same age bucket.
        requested = max(count + 2, math.ceil(count * 1.2))
        if refill:
            # Shortfalls after QA need more candidates than the original allocation.
            requested = max(requested, min(max(16, 4 * count), 1024))
        destination = self.raw_dir / f"{engine}_{group}_{kind}_{prefix}"
        destination.mkdir(parents=True, exist_ok=True)
        if engine == ENGINE_PIPER:
            entries, paths = self.generate_direct_engine(engine, count, [], prefix=f"{group}_{prefix}_")
            for entry, path in zip(entries, paths):
                # Piper's sample generator does not expose speaker IDs. Keep
                # these unlabelled voices in training, never in a speaker test.
                metadata = {"engine": engine, "age_group": "adult", "speaker_id": "piper:unlabelled-catalog", "dataset": "piper", "generation_mode": "direct", "split": "train", "age_basis": "adult voice catalog", "speed": 1.0, "pitch_semitones": 0.0}
                entry.update(metadata)
                self.metadata_by_path[path.resolve()] = metadata
            return entries, paths
        entries = self._balanced_entries(engine, group, kind, requested, destination, prefix)
        input_path = destination / "input.jsonl"
        self.write_balanced_jsonl(input_path, entries)
        python = self.ensure_environment(engine)
        if engine == ENGINE_QWEN3:
            command = [
                str(python), str(self.source_root / "cli/tts_qwen_worker.py"),
                "--mode", "direct" if kind == "design" else "generate",
                "--input-jsonl", str(input_path), "--output-dir", str(destination),
                "--batch-size", str(max(1, min(self.args.batch_size, 4))),
            ]
            self.run_balanced_command(command, batch_flag="--batch-size")
        elif engine == ENGINE_POCKET:
            self.run_balanced_command(self.pocket_command(python, input_path, destination))
        else:
            raise ValueError(f"Inactive balanced TTS engine: {engine}")
        return entries, [destination / f"{entry['id']}.wav" for entry in entries if (destination / f"{entry['id']}.wav").is_file()]

    def _prepare_balanced_variations(self, paths):
        """Judge the final pitch/tempo/format, not the unmodified model output."""
        prepared = []
        for path in paths:
            temporary = path.with_suffix(".variation.wav")
            command = [
                self.args.ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
                "-i", str(path), "-vn", "-af", self.normalization_filter(path),
                "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(temporary),
            ]
            try:
                result = subprocess.run(command, capture_output=True, text=True, timeout=30)
            except subprocess.TimeoutExpired:
                temporary.unlink(missing_ok=True)
                self.normalization_rejections["ffmpeg_timeout"] += 1
                continue
            except OSError as error:
                raise self.ffmpeg_error_type(f"FFmpeg could not prepare voice variations: {error}") from error
            if result.returncode:
                temporary.unlink(missing_ok=True)
                self.normalization_rejections["ffmpeg_failed"] += 1
                continue
            temporary.replace(path)
            self.prepared_balanced_paths.add(path.resolve())
            self.speed_by_path[path.resolve()] = 1.0
            self.pitch_by_path[path.resolve()] = 0.0
            prepared.append(path)
        return prepared

    def _accept_balanced_batch(self, engine, group, kind, count, prefix, accepted, *, refill=False):
        entries, raw_paths = self.generate_balanced_batch(engine, group, kind, count, prefix, refill=refill)
        final_candidates = self._prepare_balanced_variations(raw_paths)
        qualified = self.qualify_direct_candidates(engine, entries, final_candidates, prefix=f"{group}_{kind}_{prefix}")
        normalized = self.normalize(qualified, self.next_balanced_sample, count)
        self.next_balanced_sample += len(normalized)
        accepted.extend(normalized)
        self.balanced_carriers[group].extend(normalized)
        self.actual_counts[engine] = self.actual_counts.get(engine, 0) + len(normalized)
        self.actual_age_counts[group] += len(normalized)
        return len(normalized)

    def _restore_balanced_progress(self, plan, targets):
        checkpoint = self.build_dir / BALANCED_PROGRESS_NAME
        fresh = {
            "version": 1, "signature": self.signature(), "next_job": 0, "next_refill": 0,
            "offsets": {}, "samples": {}, "normalization_rejections": {},
        }
        try:
            saved = json.loads(checkpoint.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            saved = {}
        if (not isinstance(saved, dict) or saved.get("version") != fresh["version"]
                or saved.get("signature") != fresh["signature"]
                or any(not isinstance(saved.get(key), type(fresh[key])) for key in fresh)):
            shutil.rmtree(self.build_dir, ignore_errors=True)
            saved = fresh
        else:
            # Only the final clips that passed QA are safe to carry into a new run.
            shutil.rmtree(self.raw_dir, ignore_errors=True)
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        self.final_dir.mkdir(parents=True, exist_ok=True)

        self.balanced_attempts = Counter({tuple(key.split(":")): value for key, value in saved["offsets"].items()})
        self.balanced_carriers = defaultdict(list)
        self.actual_age_counts = Counter()
        self.actual_counts = {}
        self.normalization_rejections = Counter(saved["normalization_rejections"])
        self.accepted_hashes.clear()
        self.sample_metadata.clear()
        accepted = []
        intact = {}
        for name, record in saved["samples"].items():
            if not re.fullmatch(r"[0-9]+\.wav", name) or not isinstance(record, dict):
                continue
            metadata = record.get("metadata")
            if not isinstance(metadata, dict):
                continue
            group, engine = metadata.get("age_group"), metadata.get("engine")
            if (metadata.get("file") != name or engine not in plan.get(group, {})
                    or self.actual_age_counts[group] >= targets[group]):
                continue
            path = self.final_dir / name
            try:
                digest = file_digest(path)
            except OSError:
                continue
            if digest != record.get("sha256") or digest in self.accepted_hashes:
                continue
            accepted.append(path)
            intact[name] = record
            self.sample_metadata[name] = metadata
            self.accepted_hashes.add(digest)
            self.balanced_carriers[group].append(path)
            self.actual_age_counts[group] += 1
            self.actual_counts[engine] = self.actual_counts.get(engine, 0) + 1
        saved["samples"] = intact
        self.next_balanced_sample = max((int(path.stem) for path in accepted), default=-1) + 1
        if accepted:
            self.log_balanced(f"→ Resuming with {len(accepted)} age-balanced clips that already passed QA")
        return saved, accepted

    def _save_balanced_progress(self, state, new_paths):
        for path in new_paths:
            state["samples"][path.name] = {"metadata": self.sample_metadata[path.name], "sha256": file_digest(path)}
        state["offsets"] = {":".join(key): value for key, value in self.balanced_attempts.items()}
        state["normalization_rejections"] = dict(self.normalization_rejections)
        checkpoint = self.build_dir / BALANCED_PROGRESS_NAME
        temporary = checkpoint.with_suffix(".tmp")
        temporary.write_text(json.dumps(state, ensure_ascii=False), encoding="utf-8")
        temporary.replace(checkpoint)

    def _try_balanced_batch(self, engine, group, kind, count, prefix, accepted, failures, *, refill=False):
        try:
            self._accept_balanced_batch(engine, group, kind, count, prefix, accepted, refill=refill)
        except self.ffmpeg_error_type:
            raise
        except Exception as error:
            failures.append(f"{engine}/{group}: {error}")
            self.log_balanced(f"⚠️ {engine} {group} {kind} failed; preserving its age quota: {error}")

    def generate_balanced(self) -> None:
        self.log_balanced("→ Preparing shared JIBO and SpeechOcean reference voices")
        pool = prepare_pool(self.data_dir, self.log_balanced)
        self.child_reference_pool = ReferencePool(self.data_dir, pool)
        if self.cache_hit():
            self.log_balanced("✅ Reusing the matching age-balanced TTS corpus")
            return
        self.preflight_pocket_cloning()
        plan = self.balanced_plan()
        targets = weighted_counts(self.args.samples, AGE_WEIGHTS)
        state, accepted = self._restore_balanced_progress(plan, targets)
        jobs = []
        self.log_balanced("===== NVIDIA voice mix: 50% children, 10% teenagers, 40% adults =====")
        for group, counts in plan.items():
            total = sum(counts.values())
            self.log_balanced(f"   {AGE_LABELS[group]}: {total} accepted samples")
            for engine in (ENGINE_QWEN3, ENGINE_PIPER, ENGINE_POCKET):
                count = counts.get(engine, 0)
                if not count:
                    continue
                if engine == ENGINE_QWEN3:
                    design_count = count if group == "adult" else min(count, max(1, round(total * DESIGNED_CHILD_SHARE)))
                    if design_count:
                        jobs.append((engine, group, "design", design_count))
                    if count > design_count:
                        jobs.append((engine, group, "clone", count - design_count))
                else:
                    jobs.append((engine, group, "direct" if engine == ENGINE_PIPER else "clone", count))
        failures = []
        for job_index in range(state["next_job"], len(jobs)):
            engine, group, kind, count = jobs[job_index]
            count = min(count, targets[group] - self.actual_age_counts[group])
            previous = len(accepted)
            if count > 0:
                self._try_balanced_batch(engine, group, kind, count, f"main{job_index}", accepted, failures)
            state["next_job"] = job_index + 1
            self._save_balanced_progress(state, accepted[previous:])

        for group, target in targets.items():
            strategies = []
            if ENGINE_QWEN3 in plan[group]:
                strategies.append((ENGINE_QWEN3, "design" if group == "adult" else "clone"))
            if ENGINE_POCKET in plan[group]:
                strategies.append((ENGINE_POCKET, "clone"))
            if ENGINE_QWEN3 in plan[group] and group != "adult":
                strategies.append((ENGINE_QWEN3, "design"))
            if ENGINE_PIPER in plan[group]:
                strategies.append((ENGINE_PIPER, "direct"))
            for attempt in range(18):
                missing = target - self.actual_age_counts[group]
                if missing <= 0:
                    break
                engine, kind = strategies[attempt % len(strategies)]
                previous = len(accepted)
                prefix = f"refill{state['next_refill']}"
                self.log_balanced(f"→ Refilling {missing} {group} samples with {engine} {kind}. Age quota stays fixed.")
                self._try_balanced_batch(engine, group, kind, missing, prefix, accepted, failures, refill=True)
                state["next_refill"] += 1
                self._save_balanced_progress(state, accepted[previous:])
            missing = target - self.actual_age_counts[group]
            if missing:
                raise RuntimeError(f"Missing {missing} {group} samples after QA. Accepted clips were saved for retry. "
                                   f"The child quota still applies, so adult voices cannot replace it. Last errors: {'; '.join(failures[-3:])}")

        # A process can stop between writing a WAV and recording its QA receipt.
        for path in self.final_dir.glob("*.wav"):
            if path.name not in state["samples"]:
                path.unlink()
        rows = [self.sample_metadata[path.name] for path in accepted]
        self.write_balanced_jsonl(self.final_dir / SAMPLE_METADATA_NAME, rows)
        source_credits = self.data_dir / "child-voices" / "ATTRIBUTION.txt"
        shutil.copy2(source_credits, self.final_dir / "ATTRIBUTION.txt")
        manifest = {
            "signature": self.signature(), "planned_age_counts": weighted_counts(self.args.samples, AGE_WEIGHTS),
            "actual_age_counts": dict(self.actual_age_counts), "planned_counts": plan, "actual_counts": self.actual_counts,
            "actual_source_counts": dict(Counter(row["dataset"] for row in rows)),
            "actual_generation_modes": dict(Counter(row["generation_mode"] for row in rows)),
            "actual_reference_speakers": {
                source: len({row["speaker_id"] for row in rows if row["dataset"] == source})
                for source in ("jibo", "speechocean")
            },
            "reference_pool": {key: pool[key] for key in ("version", "identity", "sources", "speaker_counts", "age_group_speakers")},
            "generation_strategy": {
                "age_balanced_reference_cloning": True, "designed_child_share_target": DESIGNED_CHILD_SHARE if ENGINE_QWEN3 in self.engines() else 0.0,
                "speaker_disjoint_splits": True, "piper_unlabelled_voices_training_only": True,
                "source_speakers_used": len({row["speaker_id"] for row in rows if row.get("dataset") in {"jibo", "speechocean"}}),
                "age_basis": "reference metadata or requested synthetic age; generated age is not independently verified",
            },
            "qa": {"provider_specific_acoustic_gate": True, "repeat_checks": "kaldi_where_supported", "variations_checked_before_acceptance": True, "exact_duplicate_gate": True, "normalization_rejections": dict(self.normalization_rejections)},
        }
        (self.final_dir / ".generation_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        shutil.rmtree(self.output_dir, ignore_errors=True)
        shutil.move(str(self.final_dir), str(self.output_dir))
        shutil.rmtree(self.build_dir, ignore_errors=True)
        self.log_balanced(f"✅ Generated {len(accepted)} age-balanced samples: {dict(self.actual_age_counts)}")
