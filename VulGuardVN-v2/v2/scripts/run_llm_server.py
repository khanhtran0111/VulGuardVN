"""Local LLM server for the LLM layer: llama.cpp `llama-server` (OpenAI-compatible), no paid API since 2026-12-02.

    python -m v2.scripts.run_llm_server start                              # main model (llm.yaml `model`)
    python -m v2.scripts.run_llm_server restart --model qwen3.5-2b-q4_k_m  # RQ5 verifier swap (llm.yaml `rq5_model`)
    python -m v2.scripts.run_llm_server status
    python -m v2.scripts.run_llm_server stop

Settings come from llm.yaml (`base_url`, `models`, `server`). The 4 GB card holds one model at a time, so a swap
stops the running server first. Log: artifacts/logs/llm_server.log. The server keeps running after this script
exits; `stop` ends it (it also finds a server started by hand on the same port).
"""
from __future__ import annotations

import argparse
import os
import signal
import subprocess
import time
from pathlib import Path
from urllib.parse import urlparse

import httpx

from ..config import artifacts_dir, get_logger, load_config
from ..llm.client import LLMServerError, check_server, model_file, server_root

log = get_logger("llm_server")


def _paths() -> tuple[Path, Path]:
    logs = artifacts_dir() / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    return logs / "llm_server.pid", logs / "llm_server.log"


def _server_pids(port: int) -> list[int]:
    """llama-server processes listening on `port` (pid file first, then /proc for a server started by hand)."""
    pids = []
    for proc in Path("/proc").iterdir():
        if not proc.name.isdigit():
            continue
        try:
            argv = (proc / "cmdline").read_bytes().split(b"\0")
        except OSError:
            continue
        if argv and argv[0].endswith(b"llama-server") and b"--port" in argv:
            i = argv.index(b"--port")
            if i + 1 < len(argv) and argv[i + 1] == str(port).encode():
                pids.append(int(proc.name))
    return pids


def _alias(cfg: dict, name: str | None) -> str:
    if name in (None, "main"):
        return cfg["model"]
    if name == "rq5":
        return cfg["rq5_model"]
    return name


def status(cfg: dict) -> bool:
    root = server_root(cfg)
    try:
        props = httpx.get(root + "/props", timeout=5).json()
        served = [m.get("id") for m in httpx.get(root + "/v1/models", timeout=5).json().get("data", [])]
    except Exception:  # noqa: BLE001
        log.info("no LLM server at %s", root)
        return False
    settings = props.get("default_generation_settings") or {}
    log.info("server %s: model %s (%s), slots %s, n_ctx %s", root, served, Path(str(props.get("model_path"))).name,
             props.get("total_slots"), settings.get("n_ctx"))
    return True


def stop(cfg: dict) -> None:
    port = urlparse(cfg["base_url"]).port or 8091
    pid_file, _ = _paths()
    pids = set(_server_pids(port))
    if pid_file.exists():
        try:
            pid = int(pid_file.read_text().strip())
            if Path(f"/proc/{pid}").exists():
                pids.add(pid)
        except ValueError:
            pass
        pid_file.unlink()
    if not pids:
        log.info("no LLM server running on port %d", port)
        return
    for pid in pids:
        os.kill(pid, signal.SIGTERM)
    deadline = time.time() + 30
    alive = set(pids)
    while alive and time.time() < deadline:
        alive = {p for p in alive if Path(f"/proc/{p}").exists()}
        time.sleep(0.5)
    for pid in alive:
        os.kill(pid, signal.SIGKILL)
    log.info("stopped llama-server (pid %s)", ", ".join(map(str, sorted(pids))))


def start(cfg: dict, alias: str, wait_s: int = 300) -> None:
    root = server_root(cfg)
    try:
        check_server(cfg, alias)
        log.info("already running: %s at %s", alias, root)
        return
    except LLMServerError:
        pass
    url = urlparse(cfg["base_url"])
    if _server_pids(url.port or 8091):
        raise SystemExit(f"another model is running on port {url.port} - use `restart --model {alias}`")
    gguf = model_file(cfg, alias)
    if not gguf.exists():
        repo = cfg["models"][alias].get("repo", "?")
        raise SystemExit(f"{gguf} missing - download it: hf download {repo} {gguf.name} --local-dir {gguf.parent}")
    srv = cfg["server"]
    binary = os.path.expanduser(os.getenv("LLAMA_SERVER") or srv["binary"])
    cmd = [binary, "-m", str(gguf), "--alias", alias, "-ngl", str(srv.get("n_gpu_layers", 99)),
           "-np", str(srv["slots"]), "-kvu", "-c", str(srv["ctx_size"]), "-ub", str(srv.get("ubatch", 512)),
           "-ctk", str(srv["cache_type"]), "-ctv", str(srv["cache_type"]), "-fa", "auto",
           "--host", url.hostname or "127.0.0.1", "--port", str(url.port or 8091)]
    pid_file, log_file = _paths()
    with log_file.open("a", encoding="utf-8") as handle:
        handle.write(f"\n=== {time.strftime('%Y-%m-%d %H:%M:%S')} {' '.join(cmd)}\n")
        handle.flush()
        proc = subprocess.Popen(cmd, stdout=handle, stderr=subprocess.STDOUT, start_new_session=True)
    pid_file.write_text(str(proc.pid))
    log.info("starting %s (pid %d), log %s", alias, proc.pid, log_file)
    deadline = time.time() + wait_s
    while time.time() < deadline:
        if proc.poll() is not None:
            pid_file.unlink(missing_ok=True)
            raise SystemExit(f"llama-server exited with code {proc.returncode} - see {log_file} (out of VRAM? another "
                             f"process on the GPU?)")
        try:
            if httpx.get(root + "/health", timeout=2).status_code == 200:
                check_server(cfg, alias)
                status(cfg)
                return
        except (httpx.HTTPError, LLMServerError):
            pass
        time.sleep(1)
    raise SystemExit(f"llama-server not healthy after {wait_s} s - see {log_file}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["start", "stop", "restart", "status"])
    parser.add_argument("--model", default=None, help="alias from llm.yaml `models`, or main / rq5 (default: main)")
    args = parser.parse_args()
    cfg = load_config("llm")
    if args.command == "status":
        raise SystemExit(0 if status(cfg) else 1)
    if args.command in {"stop", "restart"}:
        stop(cfg)
    if args.command in {"start", "restart"}:
        start(cfg, _alias(cfg, args.model))


if __name__ == "__main__":
    main()
