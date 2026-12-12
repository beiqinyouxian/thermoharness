"""Reinspect the visible frame when a paired grounding request returns no usable box."""

import asyncio
import base64
import json
import math
import time

from PIL import Image, ImageOps

from .grounding_v4 import BOUNDING_BOX_SCHEMA, INSTRUCTION, run_grounding_episode
from .schemas import StepAction, valid_box
from .tools import BILINEAR, png, tokens
from .workspace import box_iou


def _recovery_view(rgb_path, budget, thumbnail):
    with Image.open(rgb_path) as source:
        source_size = source.size
        luminance, cb, cr = source.convert("YCbCr").split()
    luminance = ImageOps.autocontrast(luminance, cutoff=1)
    image = Image.merge("YCbCr", (luminance, cb, cr)).convert("RGB")
    # Preserve the entire coordinate frame. Small targets get more processor patches
    # when the second request has room for a larger single image.
    scale = min(1.5, 1440 / max(source_size))
    size = tuple(max(1, round(length * scale)) for length in source_size)
    while (cost := tokens(size)) > budget:
        shrink = min(.95, math.sqrt(budget / cost))
        size = tuple(max(1, int(length * shrink)) for length in size)
    image = image.resize(size, BILINEAR)
    image.info.clear()
    data = png(image)
    view = dict(view_id="e002", modality="rgb", source_size=list(source_size),
                display_size=list(size), tokens_est=tokens(size), transform="luminance_autocontrast")
    thumb = None
    if thumbnail:
        image.thumbnail((240, 240), BILINEAR)
        thumb = base64.b64encode(png(image)).decode("ascii")
    return view, data, thumb


async def run_recovery_grounding_episode(sample, cfg, client, palette):
    start = time.perf_counter()
    row = await run_grounding_episode(sample, cfg, client, palette)
    first = row["steps"][0]
    if row["answered"] or cfg.max_steps < 2 or len(first["grounding_views"]) < 2:
        return row

    view, data, thumbnail = await asyncio.to_thread(
        _recovery_view, sample.rgb_path, cfg.b_tok, cfg.save_thumbnails
    )
    ids = [view["view_id"]]
    prompt = (
        f"Referring expression: {json.dumps(sample.question, ensure_ascii=False)}\n"
        "Inspect this contrast-adjusted full visible image. Use landmarks and spatial relations "
        "to distinguish plausible candidates. Look closely for small, partly visible or occluded objects. "
        "Choose the best supported visible candidate and tightly enclose its visible extent. "
        "Return bbox_2d as [x_min, y_min, x_max, y_max] on the full image's 0–1000 grid, "
        "with the origin at the top left. Return an empty array if there is no plausible visible candidate."
    )
    step = dict(active_views=ids, next_active_views=ids, visual_tokens=view["tokens_est"],
                view_id=None, tool_output_meta={}, fusion_state=row["fusion_state"],
                grounding_views=[view], working_md="Reinspect the full visible frame after an unusable paired box.")
    try:
        response = await client.complete_json(
            INSTRUCTION, prompt, [("Contrast-adjusted RGB image", data)], BOUNDING_BOX_SCHEMA, max_tokens=64
        )
        box = response.get("bbox_2d") if isinstance(response, dict) else None
        if box != [] and not valid_box(box):
            raise ValueError("Return four ordered bbox_2d coordinates in 0..1000 or an empty array.")
        action = (StepAction("answer", answer_bbox=box, cited_evidence_ids=ids) if box
                  else StepAction("abstain", rationale="No plausible visible candidate on reinspection."))
    except ValueError as exc:
        step["feedback"] = str(exc)
        action = StepAction("abstain", rationale="Invalid grounding response on reinspection.")
    step["action"] = action.model_dump()
    first["next_active_views"] = ids
    row["steps"].append(step)
    if thumbnail is not None:
        row["view_thumbnails"][ids[0]] = thumbnail
    answered = action.action_type == "answer"
    iou = box_iou(action.answer_bbox, sample.bbox_1000)
    row.update(answered=answered, prediction=action.answer_text, answer_bbox=action.answer_bbox,
               final_action=step["action"], correct=answered and iou >= .5, iou=iou,
               confidence=action.verbal_confidence, visual_tokens=row["visual_tokens"] + view["tokens_est"],
               guardrail_rejections=row["guardrail_rejections"] + int("feedback" in step),
               latency_ms=(time.perf_counter() - start) * 1000)
    return row
