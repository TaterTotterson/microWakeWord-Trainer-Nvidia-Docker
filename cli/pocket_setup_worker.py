#!/usr/bin/env python3
"""Browser sign-in and verified Pocket cloning downloads in its isolated runtime."""
from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path
import time
from urllib.parse import urlparse


LANGUAGES = {"en": "english", "fr": "french", "de": "german", "it": "italian", "pt": "portuguese", "es": "spanish"}
POCKET_VERSION = "4.0.1"
SETUP_VERSION = 1
HUMAN_OUTPUT = False


def emit(stage: str, message: str, **fields) -> None:
    if HUMAN_OUTPUT:
        print(message, flush=True)
        if fields.get("verification_url"):
            print("Sign-in URL: " + fields["verification_url"], flush=True)
        if fields.get("user_code"):
            print("Pairing code: " + fields["user_code"], flush=True)
    else:
        print(json.dumps({"stage": stage, "message": message, **fields}), flush=True)


def model_url(source: str) -> str:
    from huggingface_hub import hf_hub_url
    if not source.startswith("hf://"):
        raise ValueError("Expected a Hugging Face Pocket checkpoint")
    path, separator, revision = source[5:].partition("@")
    owner, repo, filename = path.split("/", 2)
    return hf_hub_url(owner + "/" + repo, filename, revision=revision if separator else None)


def connect() -> str:
    # These APIs are pinned with the isolated Pocket environment. Tokens and
    # device secrets stay in this process; only the public approval URL/code
    # are emitted to the application.
    from huggingface_hub.utils._oauth_device import request_device_code, poll_device_token
    from huggingface_hub._login import _save_oauth_token
    if os.environ.get("HF_TOKEN"):
        emit("error", "A configured Hugging Face token overrides browser sign-in. Use Check and download with that account, or remove the token setting first.")
        return ""
    info = request_device_code()
    url = info["verification_uri_complete"]
    parsed = urlparse(url)
    if parsed.scheme != "https" or parsed.netloc not in {"huggingface.co", "hf.co"} or parsed.path != "/oauth/device":
        raise ValueError("Unexpected Hugging Face sign-in address")
    emit("waiting", "Approve the sign-in request on Hugging Face, then return here.",
         verification_url=url, user_code=info["user_code"],
         expires_at=int(time.time()) + info["expires_in"])
    response = poll_device_token(info)
    _, account = _save_oauth_token(response)
    from huggingface_hub import constants
    for filename in (constants.HF_TOKEN_PATH, constants.HF_STORED_TOKENS_PATH):
        path = Path(filename)
        if path.is_file() and path.stat().st_uid == os.getuid():
            path.chmod(0o600)
    return account


def prepare(language: str, marker: Path, account: str = "") -> bool:
    from huggingface_hub import get_hf_file_metadata, get_token
    from huggingface_hub.errors import GatedRepoError, HfHubHTTPError
    from pocket_tts import TTSModel
    from pocket_tts.utils.config import CONFIGS_DIR, load_config
    from pocket_tts.utils.utils import download_if_necessary
    import torch

    emit("checking", "Checking access to Pocket's voice-cloning model…", account=account)
    config = load_config(CONFIGS_DIR / f"{LANGUAGES[language]}.yaml")
    token = get_token()
    try:
        get_hf_file_metadata(model_url(config.weights_path), token=token)
    except GatedRepoError:
        emit("needs_agreement" if token else "needs_login",
             "Open the Pocket agreement and accept it with your Hugging Face account, then check again."
             if token else "Accept the Pocket agreement, then connect your Hugging Face account.")
        return False
    except HfHubHTTPError as error:
        if error.response is not None and error.response.status_code in (401, 403):
            emit("needs_login", "Connect the Hugging Face account that has accepted the Pocket agreement.")
            return False
        raise

    emit("downloading", "Downloading and checking Pocket's voice-cloning model. This only needs to finish once.")
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    model = TTSModel.load_model(language=LANGUAGES[language])
    if not getattr(model, "has_voice_cloning", False):
        emit("needs_agreement", "Pocket's cloning model is unavailable. Accept its agreement with the connected account, then check again.")
        return False
    sources = [config.weights_path, config.flow_lm.lookup_table.tokenizer_path]
    files = {}
    for source in sources:
        path = Path(download_if_necessary(source)).resolve()
        files[str(path)] = path.stat().st_size
    record = {"setup_version": SETUP_VERSION, "pocket_version": POCKET_VERSION,
              "language": language, "files": files, "account": account}
    marker.parent.mkdir(parents=True, exist_ok=True)
    temporary = marker.with_suffix(f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(record))
    temporary.replace(marker)
    emit("ready", "Pocket voice cloning is ready. Its model is saved in this trainer’s data folder.", account=account)
    return True


def main() -> int:
    global HUMAN_OUTPUT
    parser = argparse.ArgumentParser()
    parser.add_argument("--action", choices=("connect", "check"), required=True)
    parser.add_argument("--language", choices=tuple(LANGUAGES), default="en")
    parser.add_argument("--marker", type=Path, required=True)
    parser.add_argument("--human", action="store_true", help="Show sign-in URL and pairing code for command-line setup")
    args = parser.parse_args()
    HUMAN_OUTPUT = args.human
    os.umask(0o077)
    logging.basicConfig(level=logging.ERROR)
    try:
        account = connect() if args.action == "connect" else ""
        if args.action == "connect" and not account:
            return 1
        return 0 if prepare(args.language, args.marker, account) else 1
    except Exception as error:
        # HTTP errors may contain credential-bearing URLs. Keep raw exception
        # text out of both browser state and training logs.
        name = type(error).__name__
        if name in {"DeviceCodeError", "OAuthError"}:
            message = "Sign-in was not completed or its code expired. Connect again to retry."
        elif isinstance(error, AttributeError) and error.name == "get_vocab_size":
            message = "Pocket's tokenizer is incompatible. Retry setup to repair it."
        elif isinstance(error, (ImportError, AttributeError)):
            message = "Pocket could not load its software dependencies. Update the trainer and retry setup."
        elif isinstance(error, (ConnectionError, TimeoutError)) or name in {"ConnectError", "ConnectTimeout", "ReadTimeout"}:
            message = "Pocket could not reach Hugging Face. Check your internet connection and try again."
        else:
            message = "Pocket setup could not finish. Please try again."
        emit("error", message)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
