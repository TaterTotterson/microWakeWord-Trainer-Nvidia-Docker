#!/usr/bin/env python3
"""One claimed community request, using the same pipeline as personal training."""
from __future__ import annotations

import importlib.util
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys

from community_storage import (CATALOG, COMMUNITY_TTS_MODE, REPOSITORY, SUFFIXES, job_directory, now,
                               prepare_workspace, read_json, write_json)
from wake_bundle import esphome_manifest


def event(kind, **values):
    print("COMMUNITY_EVENT " + json.dumps({"type": kind, **values}), flush=True)


def command(*args, check=True, capture=False):
    return subprocess.run(list(args), check=check, text=True,
                          stdout=subprocess.PIPE if capture else None,
                          stderr=subprocess.PIPE if capture else None)


def gh_json(endpoint):
    return json.loads(command("gh", "api", endpoint, capture=True).stdout)


def catalog_validator(repo):
    spec = importlib.util.spec_from_file_location("community_catalog", repo / "scripts/generate_wake_word_manifest.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def package_suffixes(bundle, validator=None):
    suffixes = (*SUFFIXES, ".verifier.json") if "wake_verifier" in read_json(bundle) else SUFFIXES
    read_quality = getattr(validator, "read_training_quality", None)
    if read_quality and read_quality(bundle):
        suffixes = (*suffixes, ".quality.json")
    return suffixes


def prepare_publication_package(repo, trained, safe_word):
    bundle = trained / f"{safe_word}.wake-bundle.json"
    metadata = read_json(bundle)
    if metadata.get("schema_version") != 4:
        return ()
    suffixes = package_suffixes(bundle)
    if not all((trained / f"{safe_word}{suffix}").is_file()
               for suffix in suffixes if suffix != ".esphome.json"):
        return ()

    # The Docker API serves this file from the bundle on demand. GitHub
    # publication needs a physical ESPHome manifest alongside the model.
    manifest = trained / f"{safe_word}.esphome.json"
    if not manifest.is_file():
        micro = metadata.get("micro_wake_word")
        if (not isinstance(micro, dict) or micro.get("type") != "micro"
                or micro.get("model") != f"{safe_word}.tflite"):
            return ()
        write_json(manifest, esphome_manifest(micro))

    validator = catalog_validator(repo)
    validator.REPO_ROOT = trained.resolve()
    return package_suffixes(bundle, validator) if validator.bundle_model_fields(bundle.resolve()) else ()


def train(workspace, phrase, safe_word):
    # Import an isolated server instance only in this supervised subprocess.
    # All mutable directories point into the community job, never a personal word.
    source = Path(__file__).resolve().parent
    env = {
        "DATA_DIR": str(workspace), "WAKEWORD_TRAINER_DATA_DIR": str(workspace),
        "WAKEWORD_TRAINER_SUPPORT_DIR": str(workspace / "support"),
        "PERSONAL_DIR": str(workspace / "personal_samples"), "NEGATIVE_DIR": str(workspace / "negative_samples"),
        "CAPTURED_DIR": str(workspace / "captured_audio"), "UNASSIGNED_CAPTURED_DIR": str(workspace / "unassigned_captured_audio"),
        "TRIM_HISTORY_DIR": str(workspace / "trim_history"), "TRAINED_WAKE_WORDS_DIR": str(workspace / "trained_wake_words"),
        "AUTO_TRAIN_CONFIG_FILE": str(workspace / "auto_train_config.json"),
        "AUTO_TRAIN_STATE_FILE": str(workspace / "auto_train_state.json"),
        "AUTO_TRAIN_MODEL_DIR": str(workspace / "auto_train_models"),
        "MWW_ARTIFACT_SLUG": safe_word, "MWW_ALLOW_NO_PERSONAL": "true", "MWW_SAMPLES": "50000",
        "MWW_CHILD_VOICE_MIX": "balanced", "DEFAULT_SAMPLES": "50000", "MWW_TTS_MODE": COMMUNITY_TTS_MODE,
        "OWW_VENV_DIR": str(Path(os.environ["TATER_WAKE_DATA_DIR"]) / "openwakeword/.venv"),
        "OWW_VENDOR_DIR": str(Path(os.environ["TATER_WAKE_DATA_DIR"]) / "openwakeword/vendor"),
        "NWW_VENV_DIR": str(Path(os.environ["TATER_WAKE_DATA_DIR"]) / "nanowakeword/.venv"),
        "MWW_CLI_QA_VENV_DIR": str(Path(os.environ["TATER_WAKE_DATA_DIR"]) / ".cache/community-reference-qa-venv"),
    }
    if (source / "cli").is_dir():
        # Docker's QA runtime belongs to the app, outside each isolated job.
        # The generator otherwise searches for it beneath the job data folder.
        env["REC_VENV_DIR"] = sys.prefix
        env["TRAIN_CMD"] = (f"source {shlex.quote(str(workspace / '.venv/bin/activate'))} && "
                            f"{shlex.quote(str(source / 'train_wake_word'))} --samples=50000 --data-dir={shlex.quote(str(workspace))}")
    os.environ.update(env)
    import trainer_server as server
    from room_verifier import suggest_reject_phrases
    from tts_config import normalize_reject_phrases
    if (source / "cli").is_dir():
        original_ensure = server._ensure_training_venv

        def ensure_shared_venv(log_path):
            # Build/repair the shared runtime at its permanent path. Editable
            # dependencies and executable shebangs must survive job cleanup.
            previous = server.DATA_DIR
            try:
                server.DATA_DIR = Path(os.environ["TATER_WAKE_DATA_DIR"])
                original_ensure(log_path)
            finally:
                server.DATA_DIR = previous

        server._ensure_training_venv = ensure_shared_venv
    original_log = server._append_train_log

    def output(line):
        result = original_log(line)
        print(str(line).rstrip(), flush=True)
        progress = server.STATE.get("training", {}).get("progress")
        if progress:
            event("progress", progress=progress)
        return result

    server._append_train_log = output
    server.STATE["raw_phrase"] = phrase
    options = dict(tts_mode=COMMUNITY_TTS_MODE, english_accent="mixed",
                   generated_negative_phrases=normalize_reject_phrases(
                       suggest_reject_phrases(phrase, "en"), target_phrase=phrase,
                   ),
                   train_microwakeword=True, train_openwakeword=True,
                   train_nanowakeword_cnn=True, train_nanowakeword_gru=True)
    if (source / "cli").is_dir():
        options["allow_no_personal"] = True
    server._run_training_background(safe_word, "en", **options)
    if server.STATE["training"]["exit_code"] != 0:
        raise RuntimeError("One or more selected models failed. Community publication was stopped.")
    trained = workspace / "trained_wake_words"
    summary = server.STATE["training"].get("summary")
    if isinstance(summary, dict) and summary.get("models"):
        try:
            # Workers can still publish against a catalog without the optional exporter.
            export_quality = getattr(catalog_validator(Path.cwd()), "write_training_quality", None)
            if export_quality:
                from training_summary import build_training_summary

                boundary = build_training_summary(
                    data_dir=workspace, trained_dir=trained, safe_word=safe_word, phrase=phrase,
                    selected_models=["boundary"], outcomes={"boundary": 0},
                )
                public_summary = {**summary, "models": [*summary["models"], *boundary["models"]]}
                export_quality(trained / f"{safe_word}.wake-bundle.json", public_summary)
        except Exception as error:
            print(f"Community quality report unavailable: {error}", flush=True)
    return trained


def run():
    issue = int(os.environ["WAKE_WORD_ISSUE_NUMBER"])
    if issue <= 0:
        raise ValueError("Invalid issue number.")
    repo = Path.cwd()
    root = Path(os.environ["MW_COMMUNITY_ROOT"])
    data = Path(os.environ["TATER_WAKE_DATA_DIR"])
    request = gh_json(f"repos/{REPOSITORY}/issues/{issue}")
    match = re.fullmatch(r"\s*mww:\s*(.+?)\s*", str(request.get("title", "")), flags=re.I)
    if not match or request.get("state") != "open" or request.get("pull_request"):
        return 0
    phrase = match[1].strip()
    def reject_request(message):
        command("gh", "label", "create", "mww-failed", "--repo", REPOSITORY, "--color", "d73a4a", check=False)
        command("gh", "issue", "edit", str(issue), "--repo", REPOSITORY, "--add-label", "mww-failed",
                "--remove-label", "mww-processing", check=False)
        raise ValueError(message)

    if len(phrase) > 160 or any(ord(c) < 32 for c in phrase):
        reject_request("Invalid wake phrase.")
    job = job_directory(root, f"issue-{issue}")
    pending_receipt = root / "pending-publications" / f"issue-{issue}.json"
    row = read_json(job / "job.json") or read_json(pending_receipt)
    # Use precisely the catalog's request parser/slug contract.
    request_path, parsed_path = job / "request.json", job / "request.env"
    write_json(request_path, {"issue": request})
    command(sys.executable, str(repo / "scripts/parse_wake_word_request.py"), str(request_path), str(parsed_path))
    parsed = {}
    for line in parsed_path.read_text().splitlines():
        if "=" in line:
            key, value = line.split("=", 1)
            parts = shlex.split(value)
            parsed[key] = parts[0] if parts else ""
    safe_word = parsed.get("SAFE_WORD", "")
    if parsed.get("SHOULD_TRAIN") != "1" or parsed.get("REQUEST_ERROR"):
        reject_request(parsed.get("REQUEST_ERROR") or "This issue is not a wake-word request.")
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", safe_word):
        raise ValueError("Invalid wake-word filename.")
    if row and (row.get("phrase") != phrase or row.get("safe_word") != safe_word):
        reject_request("The request changed. Discard its unfinished community job before retrying.")
    if row.get("catalog", "microWakeWordsV10") != CATALOG:
        row = {}
    row = {**row, "job_id": f"issue-{issue}", "repository": REPOSITORY, "catalog": CATALOG, "issue": issue,
           "phrase": phrase, "safe_word": safe_word, "account": os.environ.get("MW_COMMUNITY_ACCOUNT", ""),
           "started_at": row.get("started_at", now())}
    event("job", issue=issue, phrase=phrase, safe_word=safe_word)
    validator = catalog_validator(repo)
    bundle = repo / CATALOG / f"{safe_word}.wake-bundle.json"

    def valid():
        return all((bundle.parent / f"{safe_word}{suffix}").is_file()
                   for suffix in package_suffixes(bundle)) and bool(validator.bundle_model_fields(bundle.resolve()))

    try:
        if not valid():
            for label, color in (("mww-processing", "fb923c"), ("mww-added", "0e8a16"), ("mww-failed", "d73a4a")):
                command("gh", "label", "create", label, "--repo", REPOSITORY, "--color", color, check=False)
            command("gh", "issue", "edit", str(issue), "--repo", REPOSITORY,
                    "--add-label", "mww-processing", "--remove-label", "mww-failed")
            trained = job / "data" / "trained_wake_words"
            suffixes = prepare_publication_package(repo, trained, safe_word)
            if not suffixes:
                row["status"] = "training"
                write_json(job / "job.json", row)
                workspace = prepare_workspace(data, root, issue)
                trained = train(workspace, phrase, safe_word)
                suffixes = prepare_publication_package(repo, trained, safe_word)
                if not suffixes:
                    raise RuntimeError("Training did not produce a complete, valid community package.")
            else:
                print(f"Reusing the validated saved package for {safe_word}.", flush=True)

            row["status"] = "publishing"
            write_json(job / "job.json", row)
            bundle.parent.mkdir(parents=True, exist_ok=True)
            # Keep the bundle last so it never points at files that are still being copied.
            for suffix in (*suffixes[1:], suffixes[0]):
                shutil.copy2(trained / f"{safe_word}{suffix}", bundle.parent / f"{safe_word}{suffix}")
            if not valid():
                raise RuntimeError("The complete community package failed validation.")
            row["trained_here"] = True
            row["trained_hashes"] = {suffix: hashlib.sha256((bundle.parent / f"{safe_word}{suffix}").read_bytes()).hexdigest()
                                     for suffix in suffixes}
        elif row.get("trained_hashes"):
            # A simultaneous duplicate-word request may have won publication.
            # Credit only the package actually produced by this installation.
            row["trained_here"] = all(hashlib.sha256((bundle.parent / f"{safe_word}{suffix}").read_bytes()).hexdigest() == digest
                                      for suffix, digest in row["trained_hashes"].items())
        row["status"] = "publishing"
        row.pop("issue_closed", None)
        write_json(job / "job.json", row)
        event("publishing")
        command(sys.executable, str(repo / "scripts/generate_wake_word_manifest.py"))
        files = [f"{CATALOG}/{safe_word}{suffix}" for suffix in package_suffixes(bundle, validator)]
        command("git", "add", "--", *files, "wake_word_manifest.json")
        if command("git", "diff", "--cached", "--quiet", check=False).returncode:
            command("git", "commit", "-m", f"Add wake word: {safe_word}")
        if command("git", "push", "origin", "HEAD:main", check=False).returncode:
            # watcher.sh merges concurrent additions and invokes us again.
            return 75
        command("git", "fetch", "--quiet", "origin", "main")
        if command("git", "diff", "--quiet", "HEAD", "origin/main", "--", *files, check=False).returncode:
            return 75
        # This durable receipt permits later offline cleanup. Record completion
        # only after remote verification, and before finalizing the issue so a
        # disconnect cannot lose the training credit or require regeneration.
        row.update(status="published", finished_at=now(),
                   commit=command("git", "rev-parse", "origin/main", capture=True).stdout.strip())
        write_json(job / "job.json", row)
        pending_receipt.unlink(missing_ok=True)
        event("published")
        base = f"https://raw.githubusercontent.com/{REPOSITORY}/main/{CATALOG}/{safe_word}"
        body = job / "comment.md"
        format_quality = getattr(validator, "training_quality_markdown", None)
        quality = format_quality(bundle) if format_quality else ""
        body.write_text(f"Wake word **{phrase}** is ready.\n\n"
                        f"- [Tater wake bundle]({base}.wake-bundle.json)\n"
                        f"- [ESPHome package]({base}.esphome.json)\n\n"
                        "Includes MWW, OWW, NanoWakeWord CNN/GRU, and wake-boundary models.\n" + quality)
        # Avoid duplicate comments after a partially completed finalization.
        if not row.get("commented"):
            command("gh", "issue", "comment", str(issue), "--repo", REPOSITORY, "--body-file", str(body))
            row["commented"] = True
            write_json(job / "job.json", row)
        command("gh", "issue", "edit", str(issue), "--repo", REPOSITORY,
                "--add-label", "mww-added", "--remove-label", "mww-processing", "--remove-label", "mww-failed")
        command("gh", "issue", "close", str(issue), "--repo", REPOSITORY)
        row["issue_closed"] = True
        write_json(job / "job.json", row)
        return 0
    except Exception:
        # Keep training failures out of the continuous queue. Network/publish
        # failures retain 'processing' and complete local files for recovery.
        if row.get("status") == "training":
            row.update(status="failed", finished_at=now())
            write_json(job / "job.json", row)
            command("gh", "issue", "edit", str(issue), "--repo", REPOSITORY,
                    "--add-label", "mww-failed", "--remove-label", "mww-processing", check=False)
        raise


if __name__ == "__main__":
    try:
        raise SystemExit(run())
    except Exception as error:
        print(f"Community job failed: {error}", flush=True)
        raise SystemExit(1)
