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
import shutil
import subprocess

from tts_config import ENGINE_POCKET, ENGINE_PIPER, ENGINE_QWEN3, distribute_samples
from voice_mix import AGE_LABELS, AGE_WEIGHTS, SAMPLE_METADATA_NAME, VOICE_MIX_VERSION, speaker_split, weighted_counts
from cli.child_voice_data import DATA_VERSION, ReferencePool, load_pool, prepare_pool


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

    def generate_balanced_batch(self, engine: str, group: str, kind: str, count: int, prefix: str):
        # Keep model invocations bounded even when filling a 50k-sample corpus.
        # Extra candidates replace QA rejections in the same age bucket.
        requested = max(count + 2, math.ceil(count * 1.2))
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

    def _accept_balanced_batch(self, engine, group, kind, count, prefix, accepted):
        entries, raw_paths = self.generate_balanced_batch(engine, group, kind, count, prefix)
        final_candidates = self._prepare_balanced_variations(raw_paths)
        qualified = self.qualify_direct_candidates(engine, entries, final_candidates, prefix=f"{group}_{kind}_{prefix}", semantic=True)
        normalized = self.normalize(qualified, len(accepted), count)
        accepted.extend(normalized)
        self.balanced_carriers[group].extend(normalized)
        self.actual_counts[engine] = self.actual_counts.get(engine, 0) + len(normalized)
        self.actual_age_counts[group] += len(normalized)
        return len(normalized)

    def generate_balanced(self) -> None:
        self.log_balanced("→ Preparing shared JIBO and SpeechOcean reference voices")
        pool = prepare_pool(self.data_dir, self.log_balanced)
        self.child_reference_pool = ReferencePool(self.data_dir, pool)
        if self.cache_hit():
            self.log_balanced("✅ Reusing the matching age-balanced TTS corpus")
            return
        self.preflight_pocket_cloning()
        shutil.rmtree(self.build_dir, ignore_errors=True)
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        self.final_dir.mkdir(parents=True, exist_ok=True)
        self.balanced_attempts = Counter()
        self.balanced_carriers = defaultdict(list)
        self.actual_age_counts = Counter()
        plan = self.balanced_plan()
        accepted = []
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
        for job_index, (engine, group, kind, count) in enumerate(jobs):
            try:
                self._accept_balanced_batch(engine, group, kind, count, f"main{job_index}", accepted)
            except self.ffmpeg_error_type:
                raise
            except Exception as error:
                failures.append(f"{engine}/{group}: {error}")
                self.log_balanced(f"⚠️ {engine} {group} {kind} failed; preserving its age quota: {error}")
        for group, target in weighted_counts(self.args.samples, AGE_WEIGHTS).items():
            missing = target - self.actual_age_counts[group]
            providers = [engine for engine in (ENGINE_QWEN3, ENGINE_POCKET, ENGINE_PIPER) if engine in plan[group]]
            for attempt in range(18):
                if missing <= 0:
                    break
                engine = providers[attempt % len(providers)]
                kind = "design" if engine == ENGINE_QWEN3 and (group == "adult" or attempt % 2) else "direct" if engine == ENGINE_PIPER else "clone"
                self.log_balanced(f"→ Refilling {missing} {group} samples with {engine}; age quota stays fixed")
                try:
                    self._accept_balanced_batch(engine, group, kind, missing, f"refill{attempt}", accepted)
                except self.ffmpeg_error_type:
                    raise
                except Exception as error:
                    failures.append(f"{engine}/{group}: {error}")
                    self.log_balanced(f"⚠️ {engine} {group} refill failed: {error}")
                missing = target - self.actual_age_counts[group]
            if missing:
                raise RuntimeError(f"Missing {missing} {group} samples after QA. The previous corpus is preserved; adult voices cannot replace the child quota. Last errors: {'; '.join(failures[-3:])}")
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
            "qa": {"provider_specific_acoustic_gate": True, "final_audio_phrase_checks": True, "variations_checked_before_acceptance": True, "exact_duplicate_gate": True, "normalization_rejections": dict(self.normalization_rejections)},
        }
        (self.final_dir / ".generation_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        shutil.rmtree(self.output_dir, ignore_errors=True)
        shutil.move(str(self.final_dir), str(self.output_dir))
        shutil.rmtree(self.build_dir, ignore_errors=True)
        self.log_balanced(f"✅ Generated {len(accepted)} age-balanced samples: {dict(self.actual_age_counts)}")
