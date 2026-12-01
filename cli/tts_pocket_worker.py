#!/usr/bin/env python3
"""Persistent Pocket TTS voice cloning, isolated from the trainer ML stack."""

from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
import logging
import os
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tts_resume import ClipCheckpoint


POCKET_VERSION = "4.0.1"
POCKET_LANGUAGES = {
    "en": "english", "fr": "french", "de": "german", "it": "italian",
    "pt": "portuguese", "es": "spanish", "nl": "dutch",
}


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def voice_key(reference: Path, language: str) -> str:
    digest = hashlib.sha256(f"pocket-tts:{POCKET_VERSION}:{language}:".encode())
    with reference.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-jsonl", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--voice-cache-dir", type=Path)
    parser.add_argument("--language", choices=tuple(POCKET_LANGUAGES), default="en")
    parser.add_argument("--threads", type=int, default=int(os.environ.get("MWW_POCKET_THREADS", "2")))
    parser.add_argument("--check-cloning", action="store_true", help="Verify cloning access without generating audio")
    args = parser.parse_args()
    if args.threads < 1:
        raise SystemExit("--threads must be positive")
    if not args.check_cloning and not all((args.input_jsonl, args.output_dir, args.voice_cache_dir)):
        parser.error("generation requires --input-jsonl, --output-dir and --voice-cache-dir")
    entries = [] if args.check_cloning else read_jsonl(args.input_jsonl)
    if not entries and not args.check_cloning:
        return 0

    checkpoint = None
    if not args.check_cloning:
        checkpoint = ClipCheckpoint(entries, args.output_dir, {
            "engine": "pocket", "version": POCKET_VERSION, "language": args.language,
        })
        if not checkpoint.pending:
            return 0

    import soundfile as sf
    import torch
    from pocket_tts import TTSModel, export_model_state

    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    logging.getLogger("pocket_tts").setLevel(logging.WARNING)
    model = TTSModel.load_model(language=POCKET_LANGUAGES[args.language])
    if not getattr(model, "has_voice_cloning", False):
        raise RuntimeError(
            "Pocket TTS loaded weights without voice cloning. Accept access at "
            "https://huggingface.co/kyutai/pocket-tts and configure HF_TOKEN or "
            "a Hugging Face login for the trainer; reference cloning is required."
        )
    if args.check_cloning:
        print("✅ Pocket reference voice cloning is ready (CPU)", flush=True)
        return 0
    model.eval()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.voice_cache_dir.mkdir(parents=True, exist_ok=True)
    grouped = defaultdict(list)
    for item in checkpoint.pending:
        item_id = str(item["id"])
        if Path(item_id).name != item_id or item_id in {".", ".."}:
            raise ValueError("Pocket sample IDs must be bare filenames")
        grouped[str(Path(item["ref_audio"]).resolve())].append(item)

    started = time.monotonic()
    completed = len(checkpoint.completed)
    print(f"Pocket TTS {POCKET_VERSION}: {args.language}, CPU, {args.threads} threads, {len(grouped)} references", flush=True)
    for reference_name, group in grouped.items():
        reference = Path(reference_name)
        cached = args.voice_cache_dir / f"{voice_key(reference, args.language)}.safetensors"
        if cached.is_file():
            try:
                state = model.get_state_for_audio_prompt(cached)
            except Exception:
                cached.unlink(missing_ok=True)
                state = model.get_state_for_audio_prompt(reference)
        else:
            state = model.get_state_for_audio_prompt(reference)
        if not cached.is_file():
            temporary = cached.with_name(cached.stem + f".{os.getpid()}.tmp.safetensors")
            export_model_state(state, temporary)
            temporary.replace(cached)
        for item in group:
            torch.manual_seed(int(item.get("seed", completed + 1)))
            audio = model.generate_audio(state, str(item["text"]), copy_state=True)
            with checkpoint.writing(item) as temporary:
                sf.write(temporary, audio.detach().cpu().numpy(), model.sample_rate, subtype="PCM_16")
            completed = len(checkpoint.completed)
            if completed % 10 == 0 or completed == len(entries):
                print(f"Pocket generated {completed}/{len(entries)} ({time.monotonic()-started:.1f}s)", flush=True)
    checkpoint.finish()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
