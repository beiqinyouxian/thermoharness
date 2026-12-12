"""Probe Qwen3-VL support in existing conda envs and clone/verify the 'thermoharness' env."""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

CONDA_ROOT = Path.home() / "miniconda3"
CONDA_BIN = CONDA_ROOT / "bin" / "conda"
ENVS_DIR = CONDA_ROOT / "envs"
CANDIDATE_ENVS = ("qwen38-vllm", "deepscan", "dyfo", "owlv2_pos", "vllm", "vlmeval_qwenvl")

PROBE_SNIPPET = r"""
import importlib.metadata, importlib.util, json, sys
out = {"python": sys.executable, "version": sys.version.split()[0], "pkgs": {}, "qwen3_vl": {}}
pkg_map = {"cv2": "opencv-python-headless", "PIL": "pillow", "yaml": "PyYAML"}
for name in ("torch", "vllm", "transformers", "openai", "pydantic", "cv2", "numpy", "scipy", "PIL", "yaml", "pytest", "httpx"):
    spec = importlib.util.find_spec(name)
    ver = None
    if spec is not None:
        for dist in (name, pkg_map.get(name, name), "opencv-python"):
            try:
                ver = importlib.metadata.version(dist)
                break
            except Exception:
                pass
    out["pkgs"][name] = {"ok": spec is not None, "version": ver}
try:
    import transformers
    out["qwen3_vl"]["transformers_has_cls"] = hasattr(transformers, "Qwen3VLForConditionalGeneration")
except Exception as exc:
    out["qwen3_vl"]["transformers_err"] = str(exc)[:200]
try:
    from vllm.model_executor.models import ModelRegistry
    supported = ModelRegistry.get_supported_archs() if hasattr(ModelRegistry, "get_supported_archs") else []
    out["qwen3_vl"]["vllm_has_cls"] = "Qwen3VLForConditionalGeneration" in supported
    out["qwen3_vl"]["vllm_registry_count"] = len(supported)
except Exception as exc:
    out["qwen3_vl"]["vllm_err"] = str(exc)[:200]
print(json.dumps(out))
"""


def run_probe_env(py_bin: Path) -> dict:
    if not py_bin.is_file():
        return {"present": False, "python": str(py_bin)}
    proc = subprocess.run([str(py_bin), "-c", PROBE_SNIPPET], capture_output=True, text=True, timeout=60)
    if proc.returncode != 0 or not proc.stdout.strip():
        return {"present": True, "python": str(py_bin), "rc": proc.returncode, "stderr": proc.stderr.strip()[-400:]}
    data = json.loads(proc.stdout.strip().splitlines()[-1])
    data["present"] = True
    return data


def probe_all() -> dict:
    usage = shutil.disk_usage(CONDA_ROOT if CONDA_ROOT.exists() else Path.home())
    envs = {}
    for name in (*CANDIDATE_ENVS, "thermoharness"):
        envs[name] = run_probe_env(ENVS_DIR / name / "bin" / "python")
    report = {
        "conda_bin": str(CONDA_BIN),
        "conda_exists": CONDA_BIN.is_file(),
        "disk_free_gb": round(usage.free / (1024**3), 2),
        "disk_total_gb": round(usage.total / (1024**3), 2),
        "envs": envs,
    }
    out = Path("thermoharness/runs/qwen3_env_probe.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(report, indent=2)
    out.write_text(text, encoding="utf-8")
    print(text)
    return report


def pick_best_clone(probe: dict) -> str:
    best_name = ""
    best_score = (-1, -1, -1)
    for name in CANDIDATE_ENVS:
        info = probe["envs"].get(name, {})
        if not info.get("present") or "pkgs" not in info:
            continue
        pkgs = info["pkgs"]
        q3 = info.get("qwen3_vl", {})
        if not (pkgs["torch"]["ok"] and pkgs["vllm"]["ok"] and pkgs["openai"]["ok"]):
            continue
        score = (
            int(bool(q3.get("vllm_has_cls"))) + int(bool(q3.get("transformers_has_cls"))),
            int(bool(pkgs["pydantic"]["ok"])) + int(bool(pkgs["numpy"]["ok"])) + int(bool(pkgs["cv2"]["ok"])),
            int(info.get("version", "0.0").startswith("3.12")),
        )
        if score > best_score:
            best_score = score
            best_name = name
    if not best_name:
        raise RuntimeError("No suitable vLLM conda env found to clone")
    return best_name


def create_thermoharness_env(clone_from: str | None) -> None:
    target_py = ENVS_DIR / "thermoharness" / "bin" / "python"
    if not target_py.is_file():
        if not clone_from:
            clone_from = pick_best_clone(probe_all())
        cmd = [str(CONDA_BIN), "create", "-y", "-n", "thermoharness", "--clone", clone_from]
        print(f"Cloning conda env '{clone_from}' -> 'thermoharness'...", flush=True)
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"conda clone failed (rc={proc.returncode}):\n{proc.stdout[-800:]}\n{proc.stderr[-800:]}")
        print(f"Cloned successfully from '{clone_from}'.", flush=True)
    else:
        print(f"Existing env found at {target_py}", flush=True)

    probe = run_probe_env(target_py)
    missing = [pkg for mod, pkg in (("yaml", "pyyaml"), ("pytest", "pytest")) if not probe["pkgs"][mod]["ok"]]
    if missing:
        uv_bin = Path.home() / ".local" / "bin" / "uv"
        if uv_bin.is_file():
            cmd = [str(uv_bin), "pip", "install", "--python", str(target_py), *missing]
        else:
            cmd = [str(target_py), "-m", "pip", "install", "-q", *missing]
        print(f"Installing missing packages in thermoharness: {missing}", flush=True)
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"Package install failed: {proc.stdout[-500:]}\n{proc.stderr[-500:]}")

    verify_code = (
        "import json, torch, vllm, transformers, openai, pydantic, cv2, numpy, PIL, yaml, pytest; "
        "from vllm.model_executor.models import ModelRegistry; "
        "archs = ModelRegistry.get_supported_archs() if hasattr(ModelRegistry, 'get_supported_archs') else []; "
        "print(json.dumps({"
        "'python': __import__('sys').executable, "
        "'cuda_available': torch.cuda.is_available(), "
        "'cuda_count': torch.cuda.device_count(), "
        "'torch': torch.__version__, "
        "'vllm': vllm.__version__, "
        "'transformers': transformers.__version__, "
        "'openai': openai.__version__, "
        "'pydantic': pydantic.__version__, "
        "'cv2': cv2.__version__, "
        "'numpy': numpy.__version__, "
        "'qwen3_vl_transformers': hasattr(transformers, 'Qwen3VLForConditionalGeneration'), "
        "'qwen3_vl_vllm': 'Qwen3VLForConditionalGeneration' in archs"
        "}, indent=2))"
    )
    proc = subprocess.run([str(target_py), "-c", verify_code], capture_output=True, text=True, timeout=60)
    if proc.returncode != 0:
        raise RuntimeError(f"Verification inside thermoharness failed:\n{proc.stderr[-800:]}")
    out = Path("thermoharness/runs/thermoharness_env_verified.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(proc.stdout.strip() + "\n", encoding="utf-8")
    print(proc.stdout.strip())


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--probe-only", action="store_true")
    group.add_argument("--create", action="store_true")
    p.add_argument("--clone-from", default=None)
    args = p.parse_args()
    if args.probe_only:
        probe_all()
    else:
        create_thermoharness_env(args.clone_from)


if __name__ == "__main__":
    main()
