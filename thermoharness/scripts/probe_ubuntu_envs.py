"""Inspect candidate conda/venv Python environments and open local VLM ports on Ubuntu."""
from __future__ import annotations

import json
import os
import shutil
import socket
import subprocess
import urllib.request
from pathlib import Path


def check_python_bin(py_bin: Path) -> dict:
    code = (
        "import importlib.util, json, sys; "
        "pkgs = ['torch','vllm','sglang','openai','pydantic','cv2','numpy','scipy','PIL','pytest','transformers']; "
        "print(json.dumps({'python': sys.executable, 'ver': sys.version.split()[0], "
        "'pkgs': {p: bool(importlib.util.find_spec(p)) for p in pkgs}}))"
    )
    try:
        proc = subprocess.run([str(py_bin), "-c", code], capture_output=True, text=True, timeout=15)
        if proc.returncode == 0 and proc.stdout.strip():
            return json.loads(proc.stdout.strip().splitlines()[-1])
        return {"python": str(py_bin), "error": proc.stderr.strip()[:240]}
    except Exception as exc:
        return {"python": str(py_bin), "error": str(exc)}


def main() -> None:
    home = Path.home()
    candidates: list[Path] = []
    globs = [
        home / "miniconda3",
        home / "anaconda3",
        home / "mambaforge",
        Path("/opt/conda"),
        Path("/opt/miniconda3"),
        Path("/opt/anaconda3"),
        home / ".venv",
        Path("/mnt/data"),
    ]
    for base in globs:
        if not base.exists():
            continue
        direct = base / "bin" / "python"
        if direct.is_file():
            candidates.append(direct)
        envs_dir = base / "envs"
        if envs_dir.is_dir():
            for env_py in sorted(envs_dir.glob("*/bin/python")):
                if env_py.is_file():
                    candidates.append(env_py)
        for sub_py in sorted(base.glob("*venv*/bin/python")):
            if sub_py.is_file():
                candidates.append(sub_py)

    seen = set()
    env_reports = []
    for cand in candidates:
        res_path = str(cand)
        if res_path in seen:
            continue
        seen.add(res_path)
        env_reports.append(check_python_bin(cand))

    tools = {name: shutil.which(name) for name in ("conda", "mamba", "uv", "vllm", "sglang", "python3")}

    ports_status = []
    for port in (8000, 8001, 8008, 8080, 30000):
        open_flag = False
        models = None
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.5):
                open_flag = True
        except OSError:
            pass
        if open_flag:
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=1.5) as resp:
                    models = json.loads(resp.read().decode("utf-8"))
            except Exception as exc:
                models = {"error": str(exc)}
        ports_status.append({"port": port, "open": open_flag, "models": models})

    report = {
        "home": str(home),
        "which": tools,
        "envs": env_reports,
        "ports": ports_status,
        "path_head": os.environ.get("PATH", "").split(":")[:12],
    }
    out_path = Path("thermoharness/runs/ubuntu_envs.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(report, ensure_ascii=False, indent=2)
    out_path.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
