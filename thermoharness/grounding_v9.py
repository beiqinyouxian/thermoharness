"""Ground a small paired frame in one enlarged, RGB-anchored color image."""

import asyncio
import base64
import json
import math
import time

from PIL import Image

from .grounding_v4 import _answer_grounding
from .grounding_v8 import run_recovery_grounding_episode
from .tools import BILINEAR, DualImageBuffer, cv2, np, png, tokens, window


_MAX_SOURCE_SIDE = 1024
_EDGE_GRID = (384, 288)


def _edges(gray):
    # Hot and cold objects may have opposite polarity in the two cameras.
    small = cv2.resize(gray, _EDGE_GRID, interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (3, 3), .8)
    magnitude = cv2.magnitude(cv2.Sobel(small, cv2.CV_32F, 1, 0),
                              cv2.Sobel(small, cv2.CV_32F, 0, 1))
    return cv2.GaussianBlur(np.minimum(np.sqrt(magnitude), 13), (5, 5), 1.2)


def _register(visible, thermal):
    """Estimate a translation on gradient maps, always keeping RGB fixed."""
    margin = 8
    template = _edges(visible)[margin:-margin, margin:-margin]
    search = _edges(thermal)
    # OpenCV reports perfect correlation for a constant template.
    if not np.ptp(template) or not np.ptp(search):
        return thermal, 0., [0., 0.]
    scores = cv2.matchTemplate(search, template, cv2.TM_CCOEFF_NORMED)
    y, x = np.unravel_index(np.argmax(scores), scores.shape)
    peak = float(scores[y, x])
    dx, dy = int(x - margin), int(y - margin)
    shift = [0., 0.]
    # Ignore weak matches, small gains over zero shift and clipped peaks.
    if max(abs(dx), abs(dy)) == margin:
        return thermal, 0., shift
    if peak > .35 and peak - scores[margin, margin] > .008:
        height, width = visible.shape
        shift = [-dx * width / _EDGE_GRID[0], -dy * height / _EDGE_GRID[1]]
        affine = np.float32([[1, 0, shift[0]], [0, 1, shift[1]]])
        thermal = cv2.warpAffine(thermal, affine, (width, height), borderMode=cv2.BORDER_REFLECT)
    else:
        peak = float(scores[margin, margin])
    weight = min(1., max(0., (peak - .22) / .25))
    return thermal, weight, shift


def _thermal_contrast(visible, thermal, weight):
    """Add band-limited IR detail with local polarity and less gain in textured RGB."""
    scale = visible.shape[1] / _MAX_SOURCE_SIDE
    diameter = 2 * max(8, round(18 * scale)) + 1

    def mean(a):
        return cv2.boxFilter(a, -1, (diameter, diameter))

    def stats(a):
        avg = mean(a)
        # An 8-level noise floor stabilizes the gain in almost constant patches.
        return avg, np.sqrt(np.maximum(mean(a * a) - avg * avg, 0) + 64.)

    thermal = cv2.GaussianBlur(thermal, (0, 0), max(1.5, 2.8 * scale))
    rgb_mean, rgb_std = stats(visible)
    ir_mean, ir_std = stats(thermal)
    corr = (mean(visible * thermal) - rgb_mean * ir_mean) / (rgb_std * ir_std)
    polarity = np.clip(3 * corr + .45, -1, 1)
    gain = weight * (.22 + .40 * np.clip((40 - rgb_std) / 30, 0, 1))
    detail = np.clip((thermal - ir_mean) * np.clip(34. / ir_std, .6, 1.5), -80., 80.)
    return polarity * gain * detail


def _display_size(source_size, budget):
    scale = min(2.5, 1792 / max(source_size))
    size = tuple(max(1, round(n * scale)) for n in source_size)
    while (cost := tokens(size)) > budget:
        shrink = min(.95, math.sqrt(budget / cost))
        size = tuple(max(1, int(n * shrink)) for n in size)
    return size


def _prepare_view(sample, cfg):
    rgb_only = cfg.condition == "thermoharness_v9_rgb"
    if not rgb_only:
        if sample.modality_scope != "rgb_ir" or not sample.ir_path or cv2 is None or np is None:
            return None
        with Image.open(sample.rgb_path) as source:
            if max(source.size) > _MAX_SOURCE_SIDE:
                return None

    buf = DualImageBuffer(sample.rgb_path, None if rgb_only else sample.ir_path, source_aware_thermal=True)
    if buf.source_thermal is not None:
        return None  # A display palette does not carry scalar intensities.
    size = _display_size(buf.rgb.size, cfg.b_tok)
    view = dict(view_id="e000", modality="rgb", source_size=list(buf.rgb.size),
                display_size=list(size), tokens_est=tokens(size), transform="bicubic_rgb")
    if cv2 is None or np is None:
        image = buf.rgb.resize(size, getattr(Image, "Resampling", Image).BICUBIC)
        image.info.clear()
        data = png(image)
    else:
        rgb = np.asarray(buf.rgb)
        if buf.ir is not None:
            visible = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
            gray = buf.ir if buf.ir.mode == "L" else window(buf.ir, "native")
            thermal = np.asarray(gray, dtype=np.float32)
            if thermal.shape != visible.shape:
                thermal = cv2.resize(thermal, buf.rgb.size, interpolation=cv2.INTER_AREA)
            thermal, weight, shift = _register(visible, thermal)
            delta = _thermal_contrast(visible, thermal, weight)
            # The same increment on all channels preserves chroma up to saturation.
            rgb = np.clip(rgb.astype(np.float32) + delta[..., None] + .5, 0, 255).astype(np.uint8)
            view.update(modality="rgb+ir", transform="registered_thermal_contrast",
                        thermal_size=list(buf.ir.size), thermal_shift_px=shift, registration_weight=weight)
        enlarged = cv2.resize(rgb, size, interpolation=cv2.INTER_CUBIC)
        # Low compression avoids spending more time on PNG encoding than on fusion.
        _, encoded = cv2.imencode(".png", cv2.cvtColor(enlarged, cv2.COLOR_RGB2BGR),
                                  [cv2.IMWRITE_PNG_COMPRESSION, 1])
        data = encoded.tobytes()
        image = Image.fromarray(enlarged)
    thumbs = {}
    if cfg.save_thumbnails:
        image.thumbnail((240, 240), BILINEAR)
        thumbs[view["view_id"]] = base64.b64encode(png(image)).decode("ascii")
    return [view], [("RGB image", data)], thumbs, "scalar" if buf.ir is not None else None


async def run_fusion_grounding_episode(sample, cfg, client, palette):
    start = time.perf_counter()
    prepared = await asyncio.to_thread(_prepare_view, sample, cfg)
    if prepared is None:
        row = await run_recovery_grounding_episode(sample, cfg, client, palette)
        row["grounding_route"] = "v8"
        row["latency_ms"] = (time.perf_counter() - start) * 1000
        return row

    prompt = (f"Referring expression: {json.dumps(sample.question, ensure_ascii=False)}\n"
              "Look carefully at the full image. Use landmarks, spatial relations, shape and color to distinguish "
              "plausible candidates, including small, distant or partly visible objects. "
              "Choose the best supported candidate and tightly enclose its visible extent. "
              "Return bbox_2d as [x_min, y_min, x_max, y_max] for the RGB image. "
              "Normalize each axis independently to integers from 0 to 1000 across the full RGB image, "
              "with the origin at the top left. Return an empty bbox_2d array if no candidate is visible.")
    views, images, thumbs, thermal_mode = prepared
    row = await _answer_grounding(sample, cfg, client, palette, start, views, images, thumbs, thermal_mode, prompt)
    row["grounding_route"] = "fusion" if thermal_mode else "rgb"
    return row
