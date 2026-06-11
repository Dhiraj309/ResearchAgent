from __future__ import annotations

import os
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from urllib.error import URLError
from urllib.request import urlopen


@dataclass
class ServerProcesses:
    uvicorn_process: subprocess.Popen
    tunnel_process: subprocess.Popen | None


def _get_port() -> int:
    return int(os.getenv("PORT", "8000"))


def wait_for_health(port: int, timeout_seconds: int = 60) -> bool:
    deadline = time.time() + timeout_seconds
    url = f"http://127.0.0.1:{port}/health"

    while time.time() < deadline:
        try:
            with urlopen(url, timeout=2) as response:
                return response.status == 200
        except URLError:
            time.sleep(1)

    return False


def start_cloudflare_tunnel(port: int | None = None) -> subprocess.Popen:
    resolved_port = port or _get_port()

    cloudflared_path = shutil.which("cloudflared")
    if not cloudflared_path:
        raise RuntimeError(
            "cloudflared was not found in PATH. "
            "Install cloudflared in the Kaggle notebook before starting the tunnel."
        )

    command = [
        cloudflared_path,
        "tunnel",
        "--url",
        f"http://127.0.0.1:{resolved_port}",
    ]

    return subprocess.Popen(command)


def launch_kaggle_server(
    *,
    port: int | None = None,
    start_tunnel: bool = True,
) -> ServerProcesses:
    resolved_port = port or _get_port()

    uvicorn_command = [
        sys.executable,
        "-m",
        "uvicorn",
        "app:app",
        "--host",
        "0.0.0.0",
        "--port",
        str(resolved_port),
    ]

    uvicorn_process = subprocess.Popen(uvicorn_command)

    healthy = wait_for_health(resolved_port)
    if not healthy:
        uvicorn_process.terminate()
        raise RuntimeError("Kaggle inference server did not become healthy.")

    tunnel_process = None
    if start_tunnel:
        tunnel_process = start_cloudflare_tunnel(resolved_port)

    return ServerProcesses(
        uvicorn_process=uvicorn_process,
        tunnel_process=tunnel_process,
    )
