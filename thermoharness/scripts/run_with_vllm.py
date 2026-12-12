"""Managed finite-lifetime vLLM runner for Qwen3-VL-8B-Instruct smoke and pilot benchmarks."""
from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ENVS = Path.home() / "miniconda3" / "envs"
THERMOHARNESS_PY = ENVS / "thermoharness" / "bin" / "python"
if not THERMOHARNESS_PY.is_file():
    THERMOHARNESS_PY = ENVS / "thermovista" / "bin" / "python"
if not THERMOHARNESS_PY.is_file():
    THERMOHARNESS_PY = Path(sys.executable)


def check_models_endpoint(port: int) -> tuple[bool, str]:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    url = f"http://127.0.0.1:{port}/v1/models"
    try:
        with opener.open(url, timeout=3.0) as resp:
            if resp.status == 200:
                return True, resp.read().decode("utf-8", errors="replace")
    except Exception as exc:
        return False, str(exc)
    return False, "non-200"


def run_child(cmd: list[str], env: dict[str, str]) -> None:
    print(f"[RUN] {' '.join(cmd)}", flush=True)
    proc = subprocess.run(cmd, env=env, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed (rc={proc.returncode}): {' '.join(cmd)}")


def terminate_server(proc: subprocess.Popen) -> None:
    if proc.poll() is not None:
        return
    try:
        pgid = os.getpgid(proc.pid)
        os.killpg(pgid, signal.SIGTERM)
        for _ in range(30):
            if proc.poll() is not None:
                return
            time.sleep(0.5)
        os.killpg(pgid, signal.SIGKILL)
    except ProcessLookupError:
        pass


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=("smoke3", "pilot50"), default="smoke3")
    p.add_argument("--condition", type=lambda name: name.replace("thermovista_v", "thermoharness_v", 1),
                   choices=("thermoharness_v4", "thermoharness_v8",
                            "thermoharness_v9", "thermoharness_v9_rgb", "thermoharness_v9_raw"), default="thermoharness_v9")
    p.add_argument("--model-path", default="/mnt/data/VLM/Qwen3-VL-8B-Instruct")
    p.add_argument("--served-name", default="Qwen3-VL-8B-Instruct")
    p.add_argument("--gpu", default="0")
    p.add_argument("--tensor-parallel-size", type=int, default=1)
    p.add_argument("--port", type=int, default=8010)
    p.add_argument("--max-model-len", type=int, default=6144)
    p.add_argument("--gpu-memory-utilization", type=float, default=0.92)
    p.add_argument("--concurrency", type=int, default=None)
    p.add_argument("--guided-json", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--out-dir", type=Path, default=Path("thermoharness/runs/qwen3_smoke3"))
    args = p.parse_args()

    if not THERMOHARNESS_PY.is_file():
        raise FileNotFoundError(f"thermoharness conda env not found at {THERMOHARNESS_PY}")
    py = str(THERMOHARNESS_PY)
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "vllm_server.log"

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = args.gpu
    env.setdefault("TOKENIZERS_PARALLELISM", "false")

    server_cmd = [
        py, "-m", "vllm.entrypoints.openai.api_server",
        "--model", args.model_path,
        "--served-model-name", args.served_name,
        "--host", "127.0.0.1",
        "--port", str(args.port),
        "--tensor-parallel-size", str(args.tensor_parallel_size),
        "--enable-prefix-caching",
        "--max-model-len", str(args.max_model_len),
        "--gpu-memory-utilization", str(args.gpu_memory_utilization),
        "--limit-mm-per-prompt", '{"image": 3}',
    ]
    print(f"[VLLM] Launching server on GPU={args.gpu} port={args.port} -> {log_path}", flush=True)
    log_file = log_path.open("w", encoding="utf-8")
    server = subprocess.Popen(
        server_cmd,
        env=env,
        stdout=log_file,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    base_url = f"http://127.0.0.1:{args.port}/v1"
    guided_flag = "--guided-json" if args.guided_json else "--no-guided-json"
    concurrency = args.concurrency or (2 if args.mode == "smoke3" else 4)

    try:
        ready = False
        deadline = time.monotonic() + 300.0
        while time.monotonic() < deadline:
            rc = server.poll()
            if rc is not None:
                log_file.flush()
                tail = "\n".join(log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-60:])
                raise RuntimeError(f"vLLM server exited prematurely (rc={rc}):\n{tail}")
            ok, payload = check_models_endpoint(args.port)
            if ok:
                print(f"[VLLM] Ready: {payload[:300]}", flush=True)
                ready = True
                break
            time.sleep(3.0)
        if not ready:
            log_file.flush()
            tail = "\n".join(log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-60:])
            raise TimeoutError(f"vLLM server timed out after 300s:\n{tail}")

        if args.mode == "smoke3":
            smoke_driver = (
                "import asyncio, json\n"
                "from pathlib import Path\n"
                "from thermoharness import HarnessConfig, OpenAIAsyncVLMClient, ThermoHarness\n"
                "from thermoharness.datasets import load_dv500, load_rgbth_bench, load_rgbt_ground\n"
                f"samples = [load_dv500(limit=1)[0], load_rgbth_bench(subset='pair', limit=1)[0], load_rgbt_ground(split='test', sources=('flir',), limit=1)[0]]\n"
                f"cfg = HarnessConfig(condition={args.condition!r}, save_thumbnails=True)\n"
                f"client = OpenAIAsyncVLMClient({args.served_name!r}, {base_url!r}, max_concurrency={concurrency}, guided_json={args.guided_json!r})\n"
                "async def go():\n"
                "    try:\n"
                "        h = ThermoHarness(cfg, client)\n"
                f"        rows = await h.run_batch(samples, {str(out_dir / 'smoke3.jsonl')!r}, concurrency={concurrency}, resume=False)\n"
                "        print(json.dumps({'episodes': len(rows), 'calls': client.calls, 'prompt_tokens_est': client.prompt_tokens_est, 'completion_tokens_est': client.completion_tokens_est, 'visual_tokens_est': client.visual_tokens_est}))\n"
                "    finally:\n"
                "        await client.close()\n"
                "asyncio.run(go())\n"
            )
            run_child([py, "-c", smoke_driver], env)
            run_child([py, "thermoharness/scripts/eval_metrics.py", str(out_dir / "smoke3.jsonl"), "--out", str(out_dir / "metrics.json")], env)
            run_child([py, "thermoharness/scripts/export_html_report.py", str(out_dir / "smoke3.jsonl"), "--out", str(out_dir / "smoke3.html")], env)
        else:
            traces = []
            for cond in ("static_dual", "vanilla_vista", args.condition):
                out_jsonl = out_dir / f"{cond}.jsonl"
                run_child([
                    py, "thermoharness/scripts/run_pilot_50.py",
                    "--condition", cond,
                    "--client", "openai",
                    "--model", args.served_name,
                    "--base-url", base_url,
                    "--concurrency", str(concurrency),
                    guided_flag,
                    "--save-thumbnails",
                    "--out", str(out_jsonl),
                ], env)
                traces.append(str(out_jsonl))
            run_child([py, "thermoharness/scripts/eval_metrics.py", *traces, "--out", str(out_dir / "metrics.json")], env)
            run_child([py, "thermoharness/scripts/export_html_report.py",
                       str(out_dir / f"{args.condition}.jsonl"), "--out",
                       str(out_dir / f"pilot_{args.condition}.html")], env)
    finally:
        terminate_server(server)
        log_file.close()
        print("[VLLM] Server stopped and GPU VRAM released.", flush=True)


if __name__ == "__main__":
    main()
