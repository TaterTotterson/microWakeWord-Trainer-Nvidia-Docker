"""Shared modern-TTS catalog and routing helpers.

This module intentionally has no third-party dependencies. It is imported by
the web server, the shell-facing generator, and unit tests before any of the
large model environments have been installed.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Iterable, Mapping


# Legacy inputs migrate to the lightweight replacement.
TTS_MODE_MODERN = "modern"
TTS_MODE_PIPER_POCKET = "piper_pocket"
TTS_MODE_HYBRID = "hybrid"
TTS_MODE_PIPER = "piper"
TTS_MODES = (TTS_MODE_PIPER_POCKET, TTS_MODE_HYBRID, TTS_MODE_PIPER)
# Use Piper as an additional source whenever a compatible local model is
# available; routing automatically falls back to the modern providers when it
# is not.
DEFAULT_TTS_MODE = TTS_MODE_HYBRID
ACTIVE_TTS_POLICY = "qwen-pocket-v1"
MAX_REJECT_PHRASES = 3

# English is one TTS language, while these values control the accent mix used
# by providers that can follow a style instruction or clone a reference. The
# remaining providers continue contributing their available English voices.
DEFAULT_ENGLISH_ACCENT = "mixed"
ENGLISH_ACCENTS = {
    "mixed": "Mixed English",
    "australian": "Australian",
    "american": "American",
    "british": "British",
    "canadian": "Canadian",
    "irish": "Irish",
    "scottish": "Scottish",
    "new_zealand": "New Zealand",
    "indian": "Indian",
    "south_african": "South African",
}
MIXED_ENGLISH_ACCENTS = tuple(
    code for code in ENGLISH_ACCENTS if code != DEFAULT_ENGLISH_ACCENT
)

ENGINE_OMNIVOICE = "omnivoice"
ENGINE_QWEN3 = "qwen3"
ENGINE_MOSS = "moss"
ENGINE_POCKET = "pocket"
ENGINE_PIPER = "piper"
MODERN_ENGINES = (ENGINE_QWEN3, ENGINE_POCKET)

POCKET_LANGUAGES = {
    "en": "English", "fr": "French", "de": "German",
    "it": "Italian", "pt": "Portuguese", "es": "Spanish",
}


def preserve_huggingface_login(environment: dict[str, str]) -> None:
    """Retain an existing login before moving model downloads into trainer data."""
    from pathlib import Path

    if environment.get("HF_TOKEN_PATH") or environment.get("HF_TOKEN"):
        return
    original_home = environment.get("HF_HOME")
    if not original_home:
        original_home = str(Path(environment.get("XDG_CACHE_HOME", str(Path.home() / ".cache"))) / "huggingface")
    token_path = Path(original_home).expanduser() / "token"
    if token_path.is_file():
        environment["HF_TOKEN_PATH"] = str(token_path)

# Friendly/common codes whose OmniVoice IDs follow the model's catalog IDs.
OMNIVOICE_LANGUAGE_ALIASES = {
    "ar": "arb",  # Standard Arabic
    "ne": "npi",  # Nepali
}

QWEN_LANGUAGES = {
    "zh": "Chinese",
    "en": "English",
    "ja": "Japanese",
    "ko": "Korean",
    "de": "German",
    "fr": "French",
    "ru": "Russian",
    "pt": "Portuguese",
    "es": "Spanish",
    "it": "Italian",
}

# The upstream MOSS-TTS-Nano README calls this a 20-language list, although
# the published table currently contains the 19 concrete entries below.
MOSS_LANGUAGES = {
    "zh": "Chinese",
    "en": "English",
    "de": "German",
    "es": "Spanish",
    "fr": "French",
    "ja": "Japanese",
    "it": "Italian",
    "hu": "Hungarian",
    "ko": "Korean",
    "ru": "Russian",
    "fa": "Persian (Farsi)",
    "ar": "Arabic",
    "pl": "Polish",
    "pt": "Portuguese",
    "cs": "Czech",
    "da": "Danish",
    "sv": "Swedish",
    "el": "Greek",
    "tr": "Turkish",
}

# Used when the live OmniVoice catalog has not been downloaded yet. The web
# server expands this to the full upstream catalog and persists it locally.
COMMON_OMNIVOICE_LANGUAGES = {
    **QWEN_LANGUAGES,
    **MOSS_LANGUAGES,
    "af": "Afrikaans",
    "am": "Amharic",
    "as": "Assamese",
    "az": "Azerbaijani",
    "be": "Belarusian",
    "bg": "Bulgarian",
    "bn": "Bengali",
    "bs": "Bosnian",
    "ca": "Catalan",
    "cy": "Welsh",
    "et": "Estonian",
    "eu": "Basque",
    "fi": "Finnish",
    "fil": "Filipino",
    "gl": "Galician",
    "gu": "Gujarati",
    "he": "Hebrew",
    "hi": "Hindi",
    "hr": "Croatian",
    "hy": "Armenian",
    "id": "Indonesian",
    "ka": "Georgian",
    "kk": "Kazakh",
    "lt": "Lithuanian",
    "lv": "Latvian",
    "mk": "Macedonian",
    "ml": "Malayalam",
    "mr": "Marathi",
    "ms": "Malay",
    "my": "Burmese",
    "ne": "Nepali",
    "nl": "Dutch",
    "no": "Norwegian",
    "pa": "Punjabi",
    "ro": "Romanian",
    "sk": "Slovak",
    "sl": "Slovenian",
    "sq": "Albanian",
    "sr": "Serbian",
    "sw": "Swahili",
    "ta": "Tamil",
    "te": "Telugu",
    "th": "Thai",
    "uk": "Ukrainian",
    "ur": "Urdu",
    "vi": "Vietnamese",
    "yue": "Cantonese",
    "yo": "Yoruba",
    "zu": "Zulu",
}

QWEN_LANGUAGE_NAMES = dict(QWEN_LANGUAGES)


def parse_omnivoice_catalog(markdown: str) -> dict[str, dict[str, object]]:
    """Parse the upstream Markdown language table without dependencies."""

    entries: dict[str, dict[str, object]] = {}
    for line in str(markdown or "").splitlines():
        if not line.lstrip().startswith("|"):
            continue
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if len(cells) < 5 or not cells[0].isdigit():
            continue
        name, code, iso_code, duration_text = cells[1:5]
        code = code.strip().lower().replace("-", "_")
        if not code or any(
            character not in "abcdefghijklmnopqrstuvwxyz0123456789_"
            for character in code
        ):
            continue
        try:
            duration_hours = float(duration_text.replace(",", ""))
        except ValueError:
            duration_hours = 0.0
        entries[code] = {
            "name": name or code.upper(),
            "iso_639_3": iso_code,
            "duration_hours": duration_hours,
        }
    return entries


def normalize_tts_mode(value: object) -> str:
    token = str(value or DEFAULT_TTS_MODE).strip().lower().replace("-", "_")
    if token in {TTS_MODE_MODERN, "piper+pocket"}:
        return TTS_MODE_PIPER_POCKET
    return token if token in TTS_MODES else DEFAULT_TTS_MODE


def normalize_english_accent(value: object, language: object = "en") -> str:
    """Return a supported English accent emphasis or the mixed default."""

    language_code = str(language or "en").strip().lower().replace("-", "_")
    if language_code.split("_", 1)[0] != "en":
        return DEFAULT_ENGLISH_ACCENT

    token = str(value or DEFAULT_ENGLISH_ACCENT).strip().lower().replace("-", "_").replace(" ", "_")
    aliases = {
        "all": "mixed",
        "none": "mixed",
        "us": "american",
        "usa": "american",
        "uk": "british",
        "gb": "british",
        "australia": "australian",
        "canada": "canadian",
        "ireland": "irish",
        "scotland": "scottish",
        "new_zealand_english": "new_zealand",
        "south_africa": "south_african",
    }
    token = aliases.get(token, token)
    return token if token in ENGLISH_ACCENTS else DEFAULT_ENGLISH_ACCENT


def english_accent_options() -> list[dict[str, str]]:
    return [
        {"code": code, "label": label}
        for code, label in ENGLISH_ACCENTS.items()
    ]


def language_for_engine(engine: str, language: str) -> str:
    code = str(language or "en").strip().lower().replace("-", "_")
    if engine == ENGINE_OMNIVOICE:
        return OMNIVOICE_LANGUAGE_ALIASES.get(code, code)
    return code


def modern_engines_for_language(language: str) -> list[str]:
    """Return active providers only; retired engines cannot enter refills."""

    code = str(language or "en").strip().lower().replace("-", "_")
    engines = []
    if code in QWEN_LANGUAGES:
        engines.append(ENGINE_QWEN3)
    if code in POCKET_LANGUAGES:
        engines.append(ENGINE_POCKET)
    return engines


def engines_for_language(
    language: str,
    mode: object = DEFAULT_TTS_MODE,
    *,
    piper_available: bool = False,
) -> list[str]:
    selected_mode = normalize_tts_mode(mode)
    if selected_mode == TTS_MODE_PIPER:
        return [ENGINE_PIPER] if piper_available else []

    engines = modern_engines_for_language(language)
    if selected_mode == TTS_MODE_PIPER_POCKET:
        # Pocket is required: never silently add Qwen for unsupported languages.
        if ENGINE_POCKET not in engines:
            return []
        return ([ENGINE_PIPER] if piper_available else []) + [ENGINE_POCKET]
    if selected_mode == TTS_MODE_HYBRID and piper_available:
        engines.append(ENGINE_PIPER)
    return engines


def quality_for_engines(engines: Iterable[str]) -> str:
    engine_set = set(engines)
    if ENGINE_QWEN3 in engine_set and ENGINE_POCKET in engine_set:
        return "recommended"
    if engine_set.intersection(MODERN_ENGINES):
        return "supported"
    if ENGINE_OMNIVOICE in engine_set:
        return "experimental"
    return "legacy"


def distribute_samples(total: int, engines: Iterable[str]) -> dict[str, int]:
    """Distribute an exact sample total as evenly as possible."""

    ordered = list(dict.fromkeys(str(engine) for engine in engines if engine))
    if total < 0:
        raise ValueError("total must be non-negative")
    if not ordered:
        if total:
            raise ValueError("at least one engine is required")
        return {}

    quotient, remainder = divmod(total, len(ordered))
    return {
        engine: quotient + (1 if index < remainder else 0)
        for index, engine in enumerate(ordered)
    }


def normalize_reject_phrases(
    value: object, *, target_phrase: str = "", limit: int = MAX_REJECT_PHRASES,
) -> list[str]:
    """Keep the first distinct near-misses in the order supplied by the user."""
    if isinstance(value, str):
        values = re.split(r"[\r\n,]+", value)
    elif isinstance(value, (list, tuple)):
        values = value
    else:
        return []
    phrases: list[str] = []
    seen = {" ".join(target_phrase.casefold().split())}
    for item in values:
        phrase = " ".join(str(item or "").split())[:120].rstrip()
        key = phrase.casefold()
        if key and key not in seen:
            seen.add(key)
            phrases.append(phrase)
            if len(phrases) >= limit:
                break
    return phrases


def watcher_reject_phrases(data_dir: Path, phrase: str, environ: Mapping[str, str]) -> list[str]:
    """Reuse the legacy watcher's MicroWakeWord rejects for its companion models."""
    if environ.get("MWW_AUTO_REJECT_PHRASES") != "1":
        return []
    for work in (data_dir, data_dir / "work"):
        path = work / "generated_negative_samples" / ".generation_manifest.json"
        try:
            manifest = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(manifest, dict) or not isinstance(manifest.get("signature"), dict):
            continue
        signature = manifest["signature"]
        target = signature.get("target_phrase")
        phrases = signature.get("phrases")
        if (isinstance(target, str) and " ".join(target.casefold().split()) == " ".join(phrase.casefold().split())
                and isinstance(phrases, list)):
            return normalize_reject_phrases(phrases, target_phrase=phrase)
    return []
