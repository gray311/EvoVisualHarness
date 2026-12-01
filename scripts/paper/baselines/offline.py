"""What a baseline's job knows of the outside world: the gateway (its directory holds ``addr`` and ``token``), and no
other host. Imported by the adapters' in-container steps, which see this folder and nothing of the repository.

Proxy variables point at a dead port with the gateway exempt, so the clients reach the gateway and the code a model
writes (requests, urllib, pip, curl, git) reaches nothing else. A program that opens sockets itself is not stopped:
the transcripts are audited for that."""
from __future__ import annotations

import os
from pathlib import Path

DEAD = "http://127.0.0.1:9"


def gateway(directory: Path, tag: str) -> tuple[str, str]:
    """(the base URL for ``tag``, ending in /v1; the token to send as the API key)."""
    addr = (Path(directory) / "addr").read_text().strip()
    return f"{addr}/t/{tag}/v1", (Path(directory) / "token").read_text().strip()


def no_internet(directory: Path) -> dict[str, str]:
    """The proxy variables that leave only the gateway reachable."""
    host = (Path(directory) / "addr").read_text().strip().split("//", 1)[-1].rsplit(":", 1)[0]
    exempt = ",".join(["127.0.0.1", "localhost", host])
    return {"HTTPS_PROXY": DEAD, "HTTP_PROXY": DEAD, "https_proxy": DEAD, "http_proxy": DEAD, "ALL_PROXY": DEAD,
            "all_proxy": DEAD, "NO_PROXY": exempt, "no_proxy": exempt}


def go_offline(directory: Path) -> None:
    os.environ.update(no_internet(directory))
