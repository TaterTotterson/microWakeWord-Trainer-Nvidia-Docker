#!/usr/bin/env python3
"""Resume Piper candidates while retaining their original speaker/settings plan.

Inference and phonemization use the installed piper-sample-generator fork.
Its sampling/writing conventions are adapted here under the MIT License:

Copyright (c) 2023 Michael Hansen

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""

from __future__ import annotations

import argparse
import gc
import importlib.util
from itertools import cycle, groupby, product
import json
from pathlib import Path
import sys
import wave

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tts_resume import ClipCheckpoint, file_digest


LENGTH_SCALES = (1.0, 0.75, 1.25, 1.4)
NOISE_SCALES = (0.667, 0.75, 0.85, 0.9, 1.0, 1.4)


def sample_plan(args) -> tuple[list[dict], dict]:
    """Assign voices and speed/noise settings before filtering completed clips."""
    configs = {str(model): json.loads(Path(str(model) + ".json").read_text()) for model in args.model}
    identities = {}
    for model in args.model:
        stat = model.stat()
        identities[str(model)] = {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns,
                                  "config": configs[str(model)]}

    def speaker_count(model):
        count = int(configs[str(model)]["num_speakers"])
        count = min(count, args.max_speakers) if args.max_speakers else count
        if count <= 0:
            raise ValueError("Piper voice has no speakers")
        return count

    entries = []
    if args.model[0].suffix == ".pt":
        model = args.model[0]
        speakers = speaker_count(model)
        settings = list(product(LENGTH_SCALES, NOISE_SCALES))
        for index in range(args.max_samples):
            length, noise = settings[(index // args.sampling_batch_size) % len(settings)]
            pair = index % (speakers * speakers)
            entries.append({"id": str(index), "text": args.text, "model": str(model),
                            "speaker_1": pair // speakers, "speaker_2": pair % speakers,
                            "length_scale": length, "noise_scale": noise})
    else:
        for model, length, noise in cycle(product(args.model, LENGTH_SCALES, NOISE_SCALES)):
            for speaker in range(speaker_count(model)):
                if len(entries) >= args.max_samples:
                    break
                entries.append({"id": str(len(entries)), "text": args.text, "model": str(model),
                                "speaker_id": speaker, "length_scale": length, "noise_scale": noise})
            if len(entries) >= args.max_samples:
                break
    return entries, {"engine": "piper", "policy": "upstream-sampling-v1", "models": identities,
                     "generator_sha256": file_digest(args.generator)}


def load_generator(path: Path):
    sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location("_trainer_piper_generator", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def generate_pt(upstream, args, checkpoint):
    torch, np = upstream.torch, upstream.np
    model_path = args.model[0]
    config = json.loads(Path(str(model_path) + ".json").read_text())
    model = torch.load(model_path, weights_only=False)
    model.eval()
    if torch.cuda.is_available():
        model.cuda()
    elif torch.backends.mps.is_available():
        model.to(torch.device("mps"))
    phonemes = upstream.get_phonemes(config["espeak"]["voice"], config, args.text, False, False)
    # Group by the original settings even when a smaller batch retries holes.
    for (length, noise), iterator in groupby(checkpoint.pending, key=lambda item: (item["length_scale"], item["noise_scale"])):
        group = list(iterator)
        for start in range(0, len(group), args.batch_size):
            batch = group[start:start + args.batch_size]
            with torch.no_grad():
                audio, phoneme_samples = upstream.generate_audio(
                    model, torch.LongTensor([item["speaker_1"] for item in batch]),
                    torch.LongTensor([item["speaker_2"] for item in batch]),
                    [phonemes] * len(batch), 0.5, noise, 0.8, length, None,
                )
                for index in range(audio.shape[0]):
                    last = int(phoneme_samples[index].flatten().sum().item())
                    audio[index, 0, last + 1:] = 0
                converted = upstream.audio_float_to_int16(audio.cpu().numpy())
                for item, samples in zip(batch, converted):
                    with checkpoint.writing(item) as temporary:
                        with wave.open(str(temporary), "wb") as stream:
                            stream.setframerate(config["audio"]["sample_rate"])
                            stream.setsampwidth(2)
                            stream.setnchannels(1)
                            stream.writeframes(np.trim_zeros(samples.flatten()).tobytes())
            if torch.backends.mps.is_available():
                torch.mps.empty_cache()
                gc.collect()
            completed = len(checkpoint.completed)
            if completed % 25 == 0 or completed == len(checkpoint.entries):
                print(f"Piper generated {completed}/{len(checkpoint.entries)}", flush=True)


def generate_onnx(upstream, args, checkpoint):
    voices = {}
    for item in checkpoint.pending:
        model = item["model"]
        if model not in voices:
            voices[model] = upstream.PiperVoice.load(model, use_cuda=upstream.torch.cuda.is_available())
        voice = voices[model]
        with checkpoint.writing(item) as temporary:
            with wave.open(str(temporary), "wb") as stream:
                stream.setparams((1, 2, voice.config.sample_rate, 0, "NONE", "not compressed"))
                voice.synthesize_wav(
                    item["text"], wav_file=stream,
                    syn_config=upstream.SynthesisConfig(speaker_id=item["speaker_id"],
                        length_scale=item["length_scale"], noise_scale=item["noise_scale"], noise_w_scale=0.8),
                )
        completed = len(checkpoint.completed)
        if completed % 25 == 0 or completed == len(checkpoint.entries):
            print(f"Piper generated {completed}/{len(checkpoint.entries)}", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("text")
    parser.add_argument("--generator", type=Path, required=True)
    parser.add_argument("--model", type=Path, action="append", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-samples", type=int, required=True)
    parser.add_argument("--max-speakers", type=int)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--sampling-batch-size", type=int, required=True)
    args = parser.parse_args()
    if args.batch_size <= 0 or args.sampling_batch_size <= 0 or args.max_samples < 0:
        parser.error("batch sizes must be positive and sample count nonnegative")
    if args.max_speakers is not None and args.max_speakers <= 0:
        parser.error("speaker count must be positive")
    suffixes = {model.suffix for model in args.model}
    if suffixes not in ({".pt"}, {".onnx"}) or (".pt" in suffixes and len(args.model) != 1):
        parser.error("use one .pt model or one or more .onnx voices")
    if not args.max_samples:
        return 0
    entries, identity = sample_plan(args)
    checkpoint = ClipCheckpoint(entries, args.output_dir, identity)
    if not checkpoint.pending:
        return 0
    upstream = load_generator(args.generator)
    if ".pt" in suffixes:
        generate_pt(upstream, args, checkpoint)
    else:
        generate_onnx(upstream, args, checkpoint)
    checkpoint.finish()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
