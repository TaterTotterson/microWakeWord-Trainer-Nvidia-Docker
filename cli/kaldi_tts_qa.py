# SPDX-License-Identifier: Apache-2.0
"""Full Rhasspy Kaldi pronunciation checks for generated English wake audio.

The target/filler/competing graph recipe is adapted from Voice Incubator
(OHF-Voice/voice-incubator, Apache-2.0). This batch scorer runs in the Trainer.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import fcntl
import hashlib
import os
from pathlib import Path
import platform
import re
import shutil
import sqlite3
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.request
import wave

MODEL_ID = "en_US-rhasspy"
ASSETS = (
    "https://huggingface.co/rhasspy/voice-incubator-models/resolve/"
    "e359089e2dfe430415b24410a089fdcf36fd5bf9/kaldi"
)
MAMBA = "https://github.com/mamba-org/micromamba-releases/releases/download/2.3.3-0"
MAMBA_HASHES = {
    "osx-arm64": "aa23d0e01d6f492f43aa86720c0f4c8db91978b81f8af46a852f6c4fcf6737d5",
    "linux-64": "9496f94a8b78c536573c93d946ec9bba74bd9ff79ee55aaa4b546e30db8f511b",
    "linux-aarch64": "0289350c2c89f7410554041e25b444cce30df326b227e70ead3e4a1e0b316286",
}
MODEL_HASH = "3aeada11a4ba0d38653e933ce706089d3d83f14cf6f414adcdf6adcbf3f93ad3"
TOOLS_HASH = "e99c1656c67facc7cfc203acd222f010657ab4d2b3de9b1509f52a065c416ddc"
RECIPE = "full-kaldi-v1"
FRAME_SECONDS = 0.03
FILLER_COST = 2
BATCH_SIZE = 256
ACCEPT_MARGIN = 0.20
REPEAT_MARGIN = 0.06
OPENING_REPEAT_MARGIN = 0.075
FAILURE_RETRY_SECONDS = 600
COST = re.compile(r"For utterance (\S+), best cost [\d.eE+-]+ \+ [\d.eE+-]+ = ([\d.eE+-]+) over (\d+) frames")
WORD = re.compile(r"[a-z]+(?:'[a-z]+)?")


def target_words(phrase: str, language: str) -> tuple[str, ...]:
    if language.casefold().replace("_", "-").split("-")[0] != "en":
        return ()
    normalized = phrase.casefold().replace("’", "'").replace("_", " ")
    if re.search(r"[^a-z'\s,.!?\-]", normalized):
        return ()
    words = tuple(WORD.findall(normalized))
    return words if len(words) <= 8 else ()


def _platform() -> str:
    return {
        ("Darwin", "arm64"): "osx-arm64",
        ("Linux", "x86_64"): "linux-64",
        ("Linux", "aarch64"): "linux-aarch64",
    }.get((platform.system(), platform.machine()), "")


def _download(url: str, destination: Path, expected: str) -> None:
    digest = hashlib.sha256()
    with urllib.request.urlopen(url, timeout=45) as source, destination.open("wb") as target:
        while block := source.read(1024 * 1024):
            digest.update(block)
            target.write(block)
    if digest.hexdigest() != expected:
        raise ValueError(f"Kaldi download checksum mismatch for {destination.name}")


def _unpack(archive: Path, destination: Path, prefix: str) -> None:
    # Use only directories and regular files from the pinned tarball.
    with tarfile.open(archive, "r:gz") as source:
        for entry in source:
            relative = Path(entry.name)
            if (
                not entry.name.startswith(prefix)
                or relative.is_absolute()
                or ".." in relative.parts
                or not (entry.isfile() or entry.isdir())
            ):
                continue
            path = destination / relative
            if entry.isdir():
                path.mkdir(parents=True, exist_ok=True)
            else:
                path.parent.mkdir(parents=True, exist_ok=True)
                with source.extractfile(entry) as src, path.open("wb") as dest:
                    shutil.copyfileobj(src, dest)
                path.chmod(0o755 if entry.mode & 0o111 else 0o644)


def _run(command, *, cwd: Path, env: dict, input_data: bytes | None = None):
    process = subprocess.run(command, cwd=cwd, env=env, input=input_data, capture_output=True, timeout=600)
    if process.returncode:
        tail = process.stderr.decode(errors="replace").splitlines()
        detail = tail[-1] if tail else process.stdout.decode(errors="replace")[-400:]
        raise RuntimeError(f"{command[0]} exited {process.returncode}: {detail[:400]}")
    return process


def _install(root: Path, platform_key: str) -> None:
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".install.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        marker = root / ".ready"
        retry_after = root / ".setup-failed"
        runtime = root / "runtime"
        if marker.is_file() and (runtime / "bin/online2-wav-nnet3-latgen-faster").is_file():
            return
        if retry_after.exists() and time.time() - retry_after.stat().st_mtime < FAILURE_RETRY_SECONDS:
            raise RuntimeError("Kaldi setup will retry after its recent failure")
        retry_after.touch()
        # A conda prefix is position dependent. Install at the final path,
        # guarded by the lock until all pieces are ready.
        marker.unlink(missing_ok=True)
        shutil.rmtree(runtime, ignore_errors=True)
        with tempfile.TemporaryDirectory(prefix="kaldi-setup-", dir=root) as scratch:
            stage = Path(scratch)
            print("Setting up the shared Kaldi pronunciation checker", flush=True)
            mamba = stage / "micromamba"
            _download(f"{MAMBA}/micromamba-{platform_key}", mamba, MAMBA_HASHES[platform_key])
            mamba.chmod(0o755)
            installer_env = dict(os.environ, MAMBA_ROOT_PREFIX=str(stage / "mamba"))
            _run(
                [str(mamba), "create", "--no-rc", "--yes", "--override-channels",
                 "-c", "https://conda.anaconda.org/conda-forge", "-p", str(runtime),
                 "kaldi=5.5.1172=cpu_*"],
                cwd=stage, env=installer_env,
            )
            for filename, digest, prefix, extracted, installed in (
                (f"{MODEL_ID}.tar.gz", MODEL_HASH, f"{MODEL_ID}/", MODEL_ID, MODEL_ID),
                ("tools-aarch64.tar.gz", TOOLS_HASH, "wake-kaldi-tools/kaldi/utils/",
                 "wake-kaldi-tools/kaldi/utils", "utils"),
            ):
                archive = stage / filename
                _download(f"{ASSETS}/{filename}", archive, digest)
                _unpack(archive, stage, prefix)
                existing = root / installed
                shutil.rmtree(existing, ignore_errors=True)
                (stage / extracted).rename(existing)
            marker.touch()
            retry_after.unlink(missing_ok=True)


def _pronunciations(lexicon, words, inventory, phonemizer):
    pronunciations = {}
    for word in words:
        found = lexicon.execute(
            "SELECT phonemes FROM word_phonemes WHERE word = ? ORDER BY pron_order",
            (word,),
        ).fetchall()
        options = tuple(row[0] for row in found)
        if not options:
            try:
                options = (" ".join(phonemizer.tokens(word)),)
            except ValueError:
                continue
        valid = tuple(option for option in options if set(option.split()) <= inventory)
        if valid:
            pronunciations[word] = valid
    return pronunciations


def _grammar(chains, fillers, *, background=False):
    if background:
        return "".join(f"0 0 {word} {FILLER_COST}\n" for word in fillers) + "0\n"
    lines = []
    state_number = 2
    for phrase, cost in chains:
        state = 0
        for index, word in enumerate(phrase):
            end = 1 if index == len(phrase) - 1 else state_number
            if end != 1:
                state_number += 1
            lines.append(f"{state} {end} {word} {cost if index == 0 else 0}\n")
            state = end
    lines.extend(f"1 1 {word} {FILLER_COST}\n" for word in fillers)
    return "".join(lines) + "1\n"


def opening_repeat_chains(target):
    """Build alternatives only when repeating the first word would change the phrase."""
    if len(target) < 2 or target[0] == target[1]:
        return ()
    opening = target[:1]
    return opening, opening * 2, opening * 3, opening + target, opening * 2 + target


def opening_repeat_verdict(target, background_cost, opening_cost, alignment):
    if background_cost is None or opening_cost is None:
        return None
    words = [(word, start, end) for word, start, end in alignment if not word.startswith(("f_", "<"))]
    opening = target[0]
    if len(words) < 2 or words[0][0] != opening or words[1][0] != opening:
        return None
    _, first_start, first_end = words[0]
    _, second_start, second_end = words[1]
    if (first_start > 0.40 or second_start - first_start < 0.12
            or min(first_end - first_start, second_end - second_start) < 0.06 - 1e-8):
        return None
    frames = max(1.0, (second_end - first_start) / FRAME_SECONDS)
    if (background_cost - opening_cost) / frames >= OPENING_REPEAT_MARGIN:
        return False, "repeated_opening", " ".join(word for word, _, _ in words)
    return None


def verdict(target, rival, costs, target_alignment, rival_alignment):
    """Return a decision only for clear single or repeated wake phrases."""
    if len(costs) != 3 or any(cost is None for cost in costs):
        return None
    keyword, background, competitor = costs
    target_spans = [row for row in target_alignment if row[0] in target]
    if tuple(word for word, _, _ in target_spans) != target:
        return None
    start = target_spans[0][1]
    end = target_spans[-1][2]
    frames = max(1.0, (end - start) / FRAME_SECONDS)
    if frames < len(target) * 2 or (background - keyword) / frames < ACCEPT_MARGIN:
        return None
    difference = (keyword - competitor) / frames
    if rival[:len(target) * 2] == target * 2 and difference >= REPEAT_MARGIN:
        return False, "repeated_phrase", " ".join(rival)
    if rival == target and difference < REPEAT_MARGIN:
        # The wake verifier has a filler loop for downstream command speech.
        # QA can accept a single utterance only when the alignment accounts
        # for the clip's speech, including after the keyword.
        extra = sum(stop - begin for word, begin, stop in rival_alignment if word.startswith("f_"))
        if extra <= 0.09:
            return True, "accepted", " ".join(target)
    return None


def trailing_speech_start(target, alignment):
    spoken = [(word, end) for word, _, end in alignment if word in target]
    if tuple(word for word, _ in spoken) != target:
        return None
    start = spoken[-1][1]
    trailing = sum(end - begin for word, begin, end in alignment if word.startswith("f_") and begin >= start)
    return start if trailing >= 0.15 else None


class PhraseQA:
    def __init__(self, root: Path, target: tuple[str, ...]):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        from room_verifier import Pronunciations, suggest_reject_phrases

        self.root = root
        self.target = target
        self.model = root / MODEL_ID / "model"
        self.env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
        self.env["PATH"] = os.pathsep.join(
            (str(root / "runtime/bin"), str(Path(sys.executable).parent), self.env.get("PATH", os.defpath))
        )
        alternatives = [tuple(WORD.findall(phrase)) for phrase in suggest_reject_phrases(" ".join(target), "en")]
        self.chains = list(dict.fromkeys([target * 2, *alternatives]))
        phonemizer = Pronunciations()
        phone_lines = (self.model / "phones/nonsilence_phones.txt").read_text(encoding="utf-8").splitlines()
        self.fillers = {f"f_{line.split()[0]}": tuple(line.split()) for line in phone_lines if line.split()}
        with closing(sqlite3.connect((root / MODEL_ID / "lexicon.db").as_uri() + "?mode=ro", uri=True)) as lexicon:
            self.words = _pronunciations(
                lexicon,
                sorted({*target, *(word for chain in self.chains for word in chain)}),
                {phone for line in phone_lines for phone in line.split()},
                phonemizer,
            )
        if any(word not in self.words for word in target):
            raise ValueError(f"Kaldi could not generate a pronunciation for {' '.join(target)}")
        self.chains = [chain for chain in self.chains if chain and chain != target and all(word in self.words for word in chain)]
        self.opening_chains = opening_repeat_chains(target)
        recipe = (RECIPE, target, self.words, self.chains)
        if self.opening_chains:
            recipe += (self.opening_chains,)
        fingerprint = hashlib.sha256(repr(recipe).encode()).hexdigest()
        self.graph = root / "graphs" / fingerprint
        self._prepare_graph()

    @classmethod
    def create(cls, phrase: str, language: str, cache: Path):
        target = target_words(phrase, language)
        platform_key = _platform()
        if not target or not platform_key or os.environ.get("MWW_TTS_KALDI_QA") == "0":
            return None
        root = (cache / RECIPE).absolute()
        _install(root, platform_key)
        return cls(root, target)

    def _prepare_graph(self):
        self.graph.parent.mkdir(parents=True, exist_ok=True)
        with self.graph.with_suffix(".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if self.graph.is_dir():
                return
            with tempfile.TemporaryDirectory(dir=self.graph.parent) as temporary:
                work = Path(temporary)
                (work / "utils").symlink_to(self.root / "utils", target_is_directory=True)
                (work / "am").symlink_to(self.model / "model", target_is_directory=True)
                (work / "path.sh").touch()
                dictionary = work / "dict"
                shutil.copytree(self.model / "phones", dictionary)
                lexicon = {**self.words, **self.fillers, "<unk>": ("SPN",), "<sil>": ("SIL",)}
                (dictionary / "lexicon.txt").write_text(
                    "".join(f"{word} {pronunciation}\n" for word, values in sorted(lexicon.items()) for pronunciation in values),
                    encoding="utf-8",
                )
                _run(["bash", "utils/prepare_lang.sh", "dict", "<unk>", "local", "lang"], cwd=work, env=self.env)
                grammar_paths = {
                    "target": _grammar([(self.target, 0)], self.fillers),
                    "background": _grammar([], self.fillers, background=True),
                    "competitor": _grammar([(self.target, 0), *((chain, 1) for chain in self.chains)], self.fillers),
                }
                if self.opening_chains:
                    rivals = dict.fromkeys((*self.chains, *self.opening_chains))
                    grammar_paths["opening"] = _grammar(
                        [(self.target, 0), *((chain, 1) for chain in rivals)], self.fillers
                    )
                for name, grammar in grammar_paths.items():
                    shutil.copytree(work / "lang", work / f"lang_{name}", symlinks=True)
                    symbols = f"lang_{name}/words.txt"
                    fst = _run(
                        ["fstcompile", f"--isymbols={symbols}", f"--osymbols={symbols}", "--acceptor"],
                        cwd=work, env=self.env, input_data=grammar.encode(),
                    ).stdout
                    _run(["fstarcsort", "--sort_type=ilabel", "-", f"lang_{name}/G.fst"], cwd=work, env=self.env, input_data=fst)
                    _run(["bash", "utils/mkgraph.sh", "--self-loop-scale", "1.0", f"lang_{name}", "am", f"graph_{name}"],
                         cwd=work, env=self.env)
                output = work / "output"
                output.mkdir()
                for name in grammar_paths:
                    directory = output / name
                    directory.mkdir()
                    for src in (work / f"graph_{name}/HCLG.fst", work / f"lang_{name}/words.txt",
                                work / f"lang_{name}/phones/word_boundary.int"):
                        shutil.copyfile(src, directory / src.name)
                output.rename(self.graph)

    def _decode(self, batch: Path, graph: str):
        location = f"graphs/{graph}"
        lat = _run(
            ["online2-wav-nnet3-latgen-faster", "--config=conf/online.conf", "--online=true",
             "--acoustic-scale=1", "--beam=10", "--lattice-beam=1", "--do-endpointing=false",
             "--frame-subsampling-factor=3", "am/final.mdl", f"{location}/HCLG.fst",
             "ark:spk2utt", "scp:wav.scp", "ark:-"],
            cwd=batch, env=self.env,
        ).stdout
        best = _run(["lattice-1best", "ark:-", "ark:-"], cwd=batch, env=self.env, input_data=lat).stdout
        costs_result = _run(["lattice-best-path", "ark:-", "ark:/dev/null"], cwd=batch, env=self.env, input_data=best)
        costs = {utterance: float(cost) for utterance, cost, _ in COST.findall(costs_result.stderr.decode(errors="replace"))}
        words = {}
        if graph != "background":
            alignment = _run(
                ["lattice-align-words", f"{location}/word_boundary.int", "am/final.mdl", "ark:-", "ark:-"],
                cwd=batch, env=self.env, input_data=best,
            ).stdout
            transcript = _run(["nbest-to-ctm", f"--frame-shift={FRAME_SECONDS}", "ark:-", "-"],
                              cwd=batch, env=self.env, input_data=alignment).stdout.decode()
            ids = {}
            for line in (batch / location / "words.txt").read_text(encoding="utf-8").splitlines():
                word, identifier = line.split()
                ids[identifier] = word
            for line in transcript.splitlines():
                utterance, _, start, duration, identifier, *_ = line.split()
                words.setdefault(utterance, []).append((ids[identifier], float(start), float(start) + float(duration)))
        if not costs:
            raise RuntimeError(f"Kaldi did not decode any clips with the {graph} graph")
        return costs, words

    def check(self, entries, read_audio, *, tail_pass=False):
        import numpy as np

        output = {}
        tails = []
        with tempfile.TemporaryDirectory(prefix="trainer-kaldi-") as scratch:
            batch = Path(scratch)
            (batch / "conf").mkdir()
            (batch / "am").symlink_to(self.model / "model", target_is_directory=True)
            (batch / "online").symlink_to(self.model / "online", target_is_directory=True)
            (batch / "graphs").symlink_to(self.graph, target_is_directory=True)
            for path in (self.model / "online/conf").iterdir():
                if path.suffix == ".conf":
                    text = path.read_text(encoding="utf-8")
                    text = re.sub(r"(=[^\n]*?/model/online/)conf/", "=conf/", text)
                    text = re.sub(r"=[^\n]*?/model/online/", "=online/", text)
                    (batch / "conf" / path.name).write_text(text, encoding="utf-8")
                elif path.is_file():
                    shutil.copyfile(path, batch / "conf" / path.name)
            graphs = ("target", "background", "competitor")
            if self.opening_chains and not tail_pass:
                graphs += ("opening",)
            with ThreadPoolExecutor(max_workers=len(graphs)) as executor:
                for offset in range(0, len(entries), BATCH_SIZE):
                    chunk = entries[offset:offset + BATCH_SIZE]
                    by_key = {}
                    for index, entry in enumerate(chunk):
                        key = f"utt{index:04d}"
                        samples = read_audio(Path(entry["path"]))[entry.get("kaldi_start_sample", 0):]
                        with wave.open(str(batch / f"{key}.wav"), "wb") as wav:
                            wav.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
                            wav.writeframes(np.clip(np.rint(samples * 32768), -32768, 32767).astype("<i2").tobytes())
                        by_key[key] = entry
                    (batch / "spk2utt").write_text("".join(f"{key} {key}\n" for key in by_key))
                    (batch / "wav.scp").write_text("".join(f"{key} {key}.wav\n" for key in by_key))
                    decoded = dict(zip(graphs, executor.map(lambda graph: self._decode(batch, graph), graphs)))
                    for key, entry in by_key.items():
                        target_alignment = decoded["target"][1].get(key, [])
                        rival_alignment = decoded["competitor"][1].get(key, [])
                        rival = tuple(word for word, _, _ in rival_alignment if not word.startswith(("f_", "<")))
                        costs = [decoded[graph][0].get(key) for graph in ("target", "background", "competitor")]
                        result = verdict(self.target, rival, costs, target_alignment, rival_alignment)
                        if "opening" in decoded and (result is None or result[0]):
                            opening_costs, opening_alignments = decoded["opening"]
                            result = opening_repeat_verdict(
                                self.target, costs[1], opening_costs.get(key), opening_alignments.get(key, [])
                            ) or result
                        if result is not None:
                            output[entry["id"]] = result
                        elif not tail_pass:
                            start = trailing_speech_start(self.target, target_alignment)
                            if start is not None:
                                tails.append(dict(entry, kaldi_start_sample=round(start * 16000)))
                    message = "Checking additional speech" if tail_pass else "Checking pronunciation"
                    print(f"{message}: {offset + len(chunk)}/{len(entries)} clip(s)", flush=True)
        # A second utterance with a casual pronunciation can lose to the
        # filler loop in a full-clip decode. Test that speech in isolation.
        if tails:
            for identifier, (accepted, reason, _) in self.check(tails, read_audio, tail_pass=True).items():
                if accepted or reason == "repeated_phrase":
                    output[identifier] = False, "repeated_phrase", " ".join(self.target * 2)
        return output
