"""Hugging Face Hub access shared by the VM scripts of ``schu-colab benchmark`` and ``schu-colab distill``.

Standard library only. ``schu_colab.scripts`` syncs this folder to ``/content/.schu-colab/hub`` beside each script
folder that names it in ``ScriptFolder.shared``, and ``benchmark_lib`` and ``distill_lib`` put it on ``sys.path``
from their own location, so the same import works on the VM and on the local computer. No Hugging Face token is
ever used (:func:`no_token`); the Hub API is asked through a fetcher (:func:`fetch_json`, injected in tests) and a
gated, private or unknown repo is refused, never read as public (:func:`ask_hub`, :func:`access_problem`).
"""

from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from typing import Any

#: The environment variables that carry a Hugging Face token.
TOKEN_VARIABLES = ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACE_HUB_TOKEN", "HF_API_TOKEN")
#: Where :func:`no_token` points the stored-token files: a path that does not exist.
NO_TOKEN_FILE = "/nonexistent/schu-colab-no-token"
#: The Hub API of model and dataset repos.
HF_MODEL_API = "https://huggingface.co/api/models/"
HF_DATASET_API = "https://huggingface.co/api/datasets/"
#: One part of a repo id (the owner or the name).
REPO_PART = r"[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9_-])?"
#: A repo id: ``owner/name`` or ``name``.
REPO_ID = re.compile(rf"(?:{REPO_PART}/)?{REPO_PART}")


def no_token(environ: Any = None) -> None:
    """Let Hugging Face libraries download without any token: in ``environ`` (default ``os.environ``) the token
    variables and the offline switches removed, the stored token disabled (``HF_HUB_DISABLE_IMPLICIT_TOKEN=1``)
    and the stored-token files pointed at :data:`NO_TOKEN_FILE` (``HF_TOKEN_PATH``, ``HF_STORED_TOKENS_PATH``)."""
    environ = os.environ if environ is None else environ
    for name in (*TOKEN_VARIABLES, "HF_HUB_OFFLINE", "HF_DATASETS_OFFLINE", "TRANSFORMERS_OFFLINE"):
        environ.pop(name, None)
    environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
    environ["HF_TOKEN_PATH"] = environ["HF_STORED_TOKENS_PATH"] = NO_TOKEN_FILE


def fetch_json(url: str) -> Any:
    """The JSON at ``url``, fetched without a token."""
    request = urllib.request.Request(url, headers={"User-Agent": "schu-colab"})
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.load(response)


class HubUnreachable(Exception):
    """The Hub API could not be asked (no answer, a network error); the message says what to do."""


#: HTTP codes that are the Hub's answer about the repo (private, gated, missing): refusals. Any other HTTP error
#: (429, 5xx) is the Hub not answering now.
REFUSAL_CODES = (401, 403, 404)


def ask_hub(fetch: Any, url: str) -> Any:
    """``fetch(url)``: the Hub API's JSON. An HTTP error with a :data:`REFUSAL_CODES` code (a private, gated or
    missing repo) is raised as it is; any other failure (another HTTP code such as 429 or 503, no answer, a network
    error, bad JSON) raises :class:`HubUnreachable`."""
    try:
        return fetch(url)
    except urllib.error.HTTPError as error:
        if error.code in REFUSAL_CODES:
            raise
        raise HubUnreachable(f"the Hub API did not answer ({url}: HTTP {error.code}); run the same command again "
                             "later") from error
    except Exception as error:
        raise HubUnreachable(f"the Hub API could not be reached ({url}: {type(error).__name__}: {error}); check the "
                             "VM's network and run the same command again") from error


def access_problem(info: dict[str, Any]) -> str | None:
    """Why the repo the Hub API described in ``info`` cannot be read without a token (``is gated (manual)``, ``is
    private``); None when it is public and ungated."""
    gated = info.get("gated", False)
    return f"is gated ({gated})" if gated else "is private" if info.get("private") else None
