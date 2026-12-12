"""Run one reproducible condition into a dedicated checkpoint."""

import argparse
import asyncio
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import yaml
from thermoharness import (HarnessConfig, MockVLMClient, OpenAIAsyncVLMClient,
                             ThermoHarness)
from thermoharness.datasets import (DV_ROOT, TH_ROOT, GROUND_ROOT, SOURCES, load_dv500,
                                       load_rgbth_bench, load_rgbt_ground, generate_synthetic_suite)
from thermoharness.schemas import CONDITIONS, PALETTES


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", choices=["synthetic","dv500","rgbth","rgbt_ground","pilot"], default="synthetic")
    p.add_argument("--dv-root", default=DV_ROOT)
    p.add_argument("--th-root", default=TH_ROOT)
    p.add_argument("--ground-root", default=GROUND_ROOT)
    p.add_argument("--sources", choices=SOURCES, nargs="+", default=SOURCES)
    p.add_argument("--subset", choices=["all","pair","rgb_only"], default="all")
    p.add_argument("--split", choices=["train","val","test"], default="test")
    p.add_argument("--limit", type=int)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--use-tiff", action="store_true")
    p.add_argument("--config", type=Path, default=Path(__file__).resolve().parents[1]/"configs/default.yaml")
    p.add_argument("--condition", type=lambda name: name.replace("thermovista_v", "thermoharness_v", 1),
                   choices=CONDITIONS)
    p.add_argument("--save-thumbnails", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--palettes", nargs="+", choices=PALETTES, default=["white_hot"])
    p.add_argument("--concurrency", type=int, default=8)
    p.add_argument("--client", choices=["mock","openai"], default="mock")
    p.add_argument("--model", default="Qwen3-VL-8B-Instruct")
    p.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    p.add_argument("--guided-json", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--out", type=Path, required=True)
    return p


def samples_for(a):
    if a.dataset == "dv500":
        return load_dv500(a.dv_root, a.use_tiff, a.limit, a.seed)
    if a.dataset == "rgbth":
        return load_rgbth_bench(a.th_root, a.subset, a.limit, a.seed)
    if a.dataset == "rgbt_ground":
        return load_rgbt_ground(a.ground_root, a.split, a.sources, a.limit, a.seed)
    if a.dataset == "pilot":
        return (load_dv500(a.dv_root, a.use_tiff, 16, a.seed)
                + load_rgbth_bench(a.th_root, "pair", 9, a.seed)
                + load_rgbth_bench(a.th_root, "rgb_only", 8, a.seed)
                + load_rgbt_ground(a.ground_root, a.split, a.sources, 17, a.seed))
    if a.limit is not None and a.limit < 0:
        raise ValueError("negative limit")
    return generate_synthetic_suite(a.seed, a.out.parent/"fixtures")[:a.limit]


def client_for(a):
    if a.client == "mock":
        return MockVLMClient()
    return OpenAIAsyncVLMClient(a.model, a.base_url, max_concurrency=a.concurrency, guided_json=a.guided_json)


def config_for(a, n):
    data = yaml.safe_load(a.config.read_text(encoding="utf8")) or {}
    if a.condition:
        data["condition"] = a.condition
    if a.save_thumbnails is not None:
        data["save_thumbnails"] = a.save_thumbnails
    elif n <= 100:
        data["save_thumbnails"] = True
    return HarnessConfig.model_validate(data)


async def run(a):
    samples = samples_for(a)
    config = config_for(a, len(samples))
    client = client_for(a)
    try:
        h = ThermoHarness(config, client)
        rows = await h.run_batch(samples, a.out, concurrency=a.concurrency,
                                 resume=a.resume, palettes=tuple(a.palettes))
        print(json.dumps(dict(episodes=len(rows), out=str(a.out), calls_this_run=client.calls,
                              prompt_tokens_est=client.prompt_tokens_est,
                              completion_tokens_est=client.completion_tokens_est,
                              visual_tokens_est=client.visual_tokens_est)))
        return rows
    finally:
        await client.close()


if __name__ == "__main__":
    asyncio.run(run(parser().parse_args()))
