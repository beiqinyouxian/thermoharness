# thermoharness

This branch defaults to V9. The earlier architectures remain available as `--condition thermoharness_v4` and `--condition thermoharness_v8`.

* For paired questions with a source-colored thermal display, V9 keeps both original views. It estimates outline and heatmap offsets separately, checks for a scale bar, and can add a map of relative thermal extremes. It uses a single inference step. The display scores do not measure absolute temperature.
* For paired grounding with scalar thermal data and an RGB long side up to 1,024 pixels, V9 registers thermal contrast into the visible frame and enlarges the result. This can increase visual token usage. Other grounding requests retain V8's full views and its retry after an unusable box.
* Original RGB-only questions and scalar thermal questions use the V8 path. V4 remains available for crop-based QA and the original two-frame grounding protocol.

Install NumPy and OpenCV (for example, `pip install numpy opencv-python-headless`) for pixel-derived evidence. Without them, QA still uses the question-specific instructions and the original views. Grounding falls back to V8.

[Version history and evaluation](VERSIONS.md) · [Qwen3.5-9B benchmark and repeatability checks](evaluation/qwen35_9b.md)

Run commands from the repository root. For the synthetic smoke test, use Python 3.10 or newer with Pillow and PyYAML. For a live model, use a Python environment with PyTorch, vLLM, Transformers, and the OpenAI SDK.

## Smoke test

```bash
python thermoharness/scripts/run_tests.py
python -m thermoharness.scripts.run_benchmark \
  --dataset synthetic --client mock --palettes white_hot black_hot ironbow \
  --out runs/smoke.jsonl
python -m thermoharness.scripts.eval_metrics runs/smoke.jsonl
python -m thermoharness.scripts.export_html_report \
  runs/smoke.jsonl --out runs/smoke.html
```

The integration suite activates when the DV-500 mount exists. It checks all three benchmarks, both DV image formats and all grounding partitions. The synthetic mock exercises protocol transitions. Use a model endpoint for benchmark accuracy.

## Serve a model on Ubuntu

Run the server in its own terminal. The served model alias must match the harness `--model`. This example uses one of the four GPUs.

```bash
CUDA_VISIBLE_DEVICES=0 python \
  -m vllm.entrypoints.openai.api_server \
  --model /mnt/data/VLM/Qwen3-VL-8B-Instruct \
  --served-model-name Qwen3-VL-8B-Instruct \
  --host 127.0.0.1 --port 8000 --enable-prefix-caching \
  --max-model-len 6144 --gpu-memory-utilization 0.92 \
  --limit-mm-per-prompt '{"image":3}'
```

For larger concurrency or `--max-model-len 8192`+ across two 4090 GPUs, pass `--gpu 0,1 --tensor-parallel-size 2 --max-model-len 8192`. Or run a finite-lifetime managed smoke / 50-sample pilot directly (automatically starts and tears down vLLM so GPU VRAM is freed on exit):

```bash
python thermoharness/scripts/run_with_vllm.py --mode smoke3 --gpu 0 --port 8010 --out-dir thermoharness/runs/qwen3_smoke3
python thermoharness/scripts/run_with_vllm.py --mode pilot50 --gpu 0,1 --tensor-parallel-size 2 --max-model-len 8192 --port 8010 --out-dir thermoharness/runs/qwen3_pilot50
```

For a larger checkpoint adjust tensor parallelism, context length and GPU allocation to fit available memory. Set `OPENAI_API_KEY` for authenticated endpoints. `--no-guided-json` starts in JSON-object mode. The client also negotiates this fallback on an explicit unsupported-guidance HTTP 400.

## Pilot and benchmark

```bash
python3 -m thermoharness.scripts.run_pilot_50 \
  --client openai --concurrency 4 --save-thumbnails --out runs/pilot.jsonl

for dataset in dv500 rgbth rgbt_ground; do
  python3 -m thermoharness.scripts.run_benchmark \
    --dataset "$dataset" --client openai --condition thermoharness_v9 \
    --no-save-thumbnails --out "runs/${dataset}-v9.jsonl"
done

python3 -m thermoharness.scripts.eval_metrics runs/*-v9.jsonl --out runs/metrics.json
python3 -m thermoharness.scripts.export_html_report runs/pilot.jsonl --out runs/pilot.html
```

The pilot uses 16 DV questions, 9 RGB-Th pairs, 8 RGB-Th controls and 17 stratified grounding expressions. Use `--use-tiff` for DV page zero, `--subset pair` or `--subset rgb_only` for RGB-Th, and `--split val --sources flir m3fd mfad` for grounding validation. Baselines include `static_rgb`, `static_ir`, `static_dual` and `vanilla_vista`. RGB-only controls always receive the RGB anchor, including in static conditions. DV-500 retains paired input availability and its original RGB category metadata.

Use one output file per configuration and endpoint. Resume is enabled by default. A complete newline commits an episode. On restart, the reader removes a partial final line and skips completed sample/palette pairs. `--no-resume` replaces the selected checkpoint. Set `--no-save-thumbnails` to minimize disk use. Without thumbnails, HTML image links depend on the source paths being accessible. `run_batch` returns the requested traces in input order and retains them in memory. For large multi-palette experiments, use separate output files per source or palette and aggregate the files together.

## Isolating fusion effects

Run each condition on the **same** paired questions. `thermoharness_v9_rgb` withholds the thermal image and retains the original sample identity for scoring. `thermoharness_v9_raw` supplies both images and the new question-specific instructions, omitting measured geometry, palette cues and the derived image. The full condition uses all available evidence.

```bash
for mode in thermoharness_v9_rgb thermoharness_v9_raw thermoharness_v9; do
  python -m thermoharness.scripts.run_benchmark \
    --dataset rgbth --subset pair --client openai --condition "$mode" \
    --out "runs/pair-$mode.jsonl" --no-save-thumbnails
done
```

For grounding, compare V9 and V9 RGB on the same low-resolution scalar pairs. Both use the same single-view prompt, resize rule and image budget there. The raw condition uses the V8 grounding protocol. The RGB control always suppresses IR and therefore differs from V8 on large frames.

## Reading the traces

For display-encoded paired QA, `steps[].view_sources` describes model inputs. A derived view is labeled `fusion`. See `view_labels` to distinguish aligned RGB overlays from thermal-only highlights and `display_evidence` for the supplied cues. Grounding records the route, display dimensions, thermal shift and registration weight when applicable.

Each turn records active views, model actions and visual token estimates. Scalar thermal data use page zero. Source-colored thermal images retain their display colors and legend. To run Vanilla with the same thermal display, enable `vanilla_source_display` in the YAML configuration.

`QAcc` counts every question. `SAcc` counts all-correct skill blocks, with scene-clustered intervals for both measures. Use complete blocks for official SAcc. Grounding uses normalized xyxy IoU. CCC requires all three palettes, agreement of answered labels or pairwise box IoU of at least 0.5. `CCC_correct` also requires correctness on every palette. ECE and discrete AURC use answered rows. `rho_V` divides total presented visual tokens by the cost of showing each episode's global anchor once. All visual-token estimates use the actual transmitted PNG dimensions on a 28-pixel grid.
