"""Native scalar measurements and immutable lossless display payloads."""

import hashlib
import io
import json
import math
from bisect import bisect_right
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageOps, ImageStat

try:
    import numpy as np
except ImportError:
    np = None
try:
    import cv2
except (ImportError, OSError):
    cv2 = None

from .schemas import PALETTES

FULL = (0, 0, 1000, 1000)
NEAREST = getattr(Image, "Resampling", Image).NEAREST
BILINEAR = getattr(Image, "Resampling", Image).BILINEAR


def bbox_1000_to_px(box, width, height):
    if box is None or len(box) != 4 or min(width, height) < 4:
        raise ValueError("need four coordinates and a grid of at least 4x4")
    def axis(a, b, n):
        if not all(type(v) in (float, int) and math.isfinite(v) for v in (a, b)):
            raise ValueError("non-numeric coordinate")
        a, b = [min(1000, max(0, v)) for v in (a, b)]
        if a >= b:
            raise ValueError("empty or inverted ROI")
        lo = min(n - 4, math.floor(a * n / 1000))
        return lo, min(n, max(lo + 4, math.ceil(b * n / 1000)))
    x, r = axis(box[0], box[2], width)
    y, b = axis(box[1], box[3], height)
    return x, y, r, b


def digest(*parts):
    return hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()[:24]


def png(im):
    stream = io.BytesIO()
    im.save(stream, format="PNG")
    return stream.getvalue()


def tokens(size):
    return math.ceil(size[0] / 28) * math.ceil(size[1] / 28)


def _hist(im):
    if im.mode == "L":
        return Counter({i: n for i, n in enumerate(im.histogram()) if n})
    if np is not None:
        vals, counts = np.unique(np.asarray(im), return_counts=True)
        return Counter(dict(zip(vals.tolist(), counts.tolist())))
    return Counter(im.getdata())


class Distribution:
    def __init__(self, hist):
        self.hist = +hist
        self.values = sorted(self.hist)
        self.n = sum(self.hist.values())
        if not self.n:
            raise ValueError("empty background; choose a smaller ROI or explicit bg_bbox")
        self.cumulative = []
        count = 0
        for v in self.values:
            count += self.hist[v]
            self.cumulative.append(count)

    def percentile(self, p):
        rank = p * (self.n - 1)
        lo, hi = math.floor(rank), math.ceil(rank)
        a = self.values[bisect_right(self.cumulative, lo)]
        b = self.values[bisect_right(self.cumulative, hi)]
        return a + (rank - lo) * (b - a)

    def stats(self):
        mean = sum(v * n for v, n in self.hist.items()) / self.n
        variance = sum((v - mean) ** 2 * n for v, n in self.hist.items()) / self.n
        return dict(median=self.percentile(.5), iqr=self.percentile(.75) - self.percentile(.25),
                    mean=mean, std=math.sqrt(variance), min=self.values[0], max=self.values[-1])


def _stretch(im, lo, hi):
    if hi <= lo:
        return Image.new("L", im.size, 128)
    scale = 255 / (hi - lo)
    if im.mode == "L":
        return im.point([max(0, min(255, round((x - lo) * scale))) for x in range(256)])
    return im.convert("F").point(lambda v: v * scale - lo * scale + .5).convert("L")


def window(im, mode):
    dist = Distribution(_hist(im))
    if mode == "percentile_2_98":
        return _stretch(im, dist.percentile(.02), dist.percentile(.98))
    if mode not in ("local_stretch", "clahe", "native"):
        raise ValueError("unknown window mode")
    if mode == "native":
        return im.copy() if im.mode == "L" else _stretch(im, 0, 65535)
    gray = _stretch(im, dist.values[0], dist.values[-1])
    if mode == "clahe":
        if cv2 is not None and np is not None:
            return Image.fromarray(cv2.createCLAHE(2.0, (8, 8)).apply(np.asarray(gray)))
        return ImageOps.equalize(gray)
    return gray


def color(gray, cmap):
    if cmap not in PALETTES:
        raise ValueError("unknown palette")
    if cmap == "ironbow":
        return ImageOps.colorize(gray, black="#100020", mid="#b62e48", white="#ffffbe")
    return (ImageOps.invert(gray) if cmap == "black_hot" else gray).convert("RGB")


def pair(rgb, ir, height=256):
    def scale(im):
        return im.resize((min(768, max(1, round(im.width * height / im.height))), height), NEAREST)
    a, b = scale(rgb), scale(ir)
    out = Image.new("RGB", (a.width + b.width + 2, height), "white")
    out.paste(a, (0, 0))
    out.paste(b, (a.width + 2, 0))
    return out


def _source_color_image(im):
    """Keep a display-encoded thermal image when chroma is sustained across its frame."""
    if im.mode not in {"RGB", "RGBA", "RGBX", "P", "PA", "YCbCr", "CMYK"}:
        return None
    if "A" in im.getbands() or "transparency" in im.info:
        rgba = im.convert("RGBA")
        display = Image.new("RGB", im.size, "white")
        display.paste(rgba.convert("RGB"), mask=rgba.getchannel("A"))
    else:
        display = im.convert("RGB")
    small = display.copy()
    small.thumbnail((160, 160), NEAREST)
    r, g, b = small.split()
    high = ImageChops.lighter(r, ImageChops.lighter(g, b))
    low = ImageChops.darker(r, ImageChops.darker(g, b))
    chroma = ImageChops.subtract(high, low).histogram()
    if sum(chroma[25:]) >= 0.01 * small.width * small.height:
        return display
    return None


def _source_pair(rgb, thermal):
    """Keep both complete frames and their aspect ratios within the display budget."""
    aspects = [im.width / im.height for im in (rgb, thermal)]
    height = max(1, min(512, int(958 / sum(aspects))))
    panels = [im.resize((max(1, min(958, round(height * aspect))), height), BILINEAR)
              for im, aspect in zip((rgb, thermal), aspects)]
    out = Image.new("RGB", (panels[0].width + 2 + panels[1].width, height), "white")
    out.paste(panels[0], (0, 0))
    out.paste(panels[1], (panels[0].width + 2, 0))
    return out


@dataclass(frozen=True)
class ImagePayload:
    data: bytes
    metadata_json: str
    scalar_png: bytes | None = None
    window_png: bytes | None = None

    @property
    def meta(self):
        return json.loads(self.metadata_json)


class DualImageBuffer:
    def __init__(self, rgb_path, ir_path=None, *, use_tiff=False, palette="white_hot",
                 token_budget=4096, tau_px=4.0, source_aware_thermal=False):
        with Image.open(rgb_path) as im:
            self.rgb = im.convert("RGB")
        self.rgb_id = str(Path(rgb_path).resolve())
        self.ir_id = str(Path(ir_path).resolve()) if ir_path else ""
        self.ir = None
        self.source_thermal = None
        if ir_path:
            with Image.open(ir_path) as im:
                im.seek(0)
                if source_aware_thermal:
                    self.source_thermal = _source_color_image(im)
                if self.source_thermal is None:
                    self.ir = im.convert("I") if im.mode.startswith(("I;16", "I")) else im.convert("L")
        self.palette = palette
        self.token_budget = token_budget
        self.tau_px = tau_px
        self._views = {}
        self.views = MappingProxyType(self._views)

    def _require_scalar_thermal(self):
        if self.source_thermal is not None:
            raise ValueError("Rendered thermal colors have no native scalar samples for this operation.")

    def _thermal(self):
        if self.source_thermal is not None:
            return self.source_thermal
        if self.ir is None:
            raise ValueError("thermal channel unavailable")
        return self.ir

    def rgb_diagnostics(self, im=None):
        gray = (self.rgb if im is None else im).convert("L")
        h = gray.histogram()
        n = gray.width * gray.height
        dark, glare = sum(h[:24]) / n, sum(h[236:]) / n
        stat = ImageStat.Stat(gray)
        return dict(luma_mean=stat.mean[0], luma_std=stat.stddev[0], dark_fraction=dark,
                    glare_fraction=glare, w_rgb=max(.05, 1 - .95 * (dark + glare)))

    def ir_diagnostics(self):
        if self.source_thermal is not None:
            return dict(thermal_source="rendered_color_image",
                        thermal_scale="Source colors and any visible legend; no native scalar samples.",
                        w_ir=1.0)
        if self.ir is None:
            return dict.fromkeys(("p05", "p25", "p50", "p75", "p95", "iqr", "saturation_fraction",
                                  "w_ir"), 0.0)
        dist = Distribution(_hist(self.ir))
        maximum = 255 if self.ir.mode == "L" else 65535
        sat = (dist.hist[0] + dist.hist[maximum]) / dist.n
        p = {f"p{i:02}": dist.percentile(i / 100) for i in (5, 25, 50, 75, 95)}
        return dict(**p, iqr=p["p75"] - p["p25"], saturation_fraction=sat,
                    w_ir=max(.05, (1 - .9 * sat) * (.5 if p["p95"] == p["p05"] else 1)))

    def _put(self, im, op, mod, box, lineage, scalar=None, gray=None, **extra):
        native = self.rgb if mod == "rgb" else self._thermal()
        source = self.rgb_id if mod == "rgb" else self.ir_id
        display = im.convert("RGB")
        display.thumbnail((960, 720), BILINEAR)
        while tokens(display.size) > self.token_budget:
            display = display.resize(tuple(max(1, int(v * .85)) for v in display.size), BILINEAR)
        vid = f"e{len(self._views):03d}"
        meta = dict(view_id=vid, operator=op, modality=mod, lineage_group=lineage,
                    quantity="interpretation", support=[source, list(native.size), list(box)],
                    tokens_est=tokens(display.size), size=list(display.size),
                    valid_fraction=1.0, q_reg=1.0, **{})
        meta.update(extra)
        self._views[vid] = ImagePayload(png(display), json.dumps(meta),
                                        png(scalar.convert("I;16") if scalar.mode == "I" else scalar)
                                        if scalar is not None else None,
                                        png(gray) if gray is not None else None)
        return meta

    def recall(self, view_id):
        return self._views[view_id].data

    def anchor(self, modality):
        if self._views:
            raise ValueError("anchor already exists")
        if modality == "rgb":
            return self._put(self.rgb, "preview", "rgb", (0, 0, *self.rgb.size),
                             digest(self.rgb_id, FULL), role="global_anchor")
        ir = self._thermal()
        box = (0, 0, *ir.size)
        single = modality == "ir"
        if self.source_thermal is not None:
            display = ir if single else _source_pair(self.rgb, ir)
            return self._put(display, "preview", "ir" if single else "rgb+ir", box,
                             digest("source_thermal_preview", modality, self.rgb_id, self.ir_id),
                             role="global_anchor", cmap="source")
        gray = window(ir, "native")
        display = color(gray, self.palette)
        return self._put(display if single else pair(self.rgb, display), "preview",
                         "ir" if single else "rgb+ir", box,
                         digest("ir_scalar_roi", self.ir_id, box) if single else digest("dual", self.rgb_id, self.ir_id),
                         role="global_anchor", cmap=self.palette)

    def _patch(self, bbox):
        ir = self._thermal()
        box = bbox_1000_to_px(FULL if bbox is None else bbox, *ir.size)
        return ir.crop(box), box

    def _rgb_patch(self, bbox):
        return self.rgb.crop(bbox_1000_to_px(FULL if bbox is None else bbox, *self.rgb.size))

    def dual_crop_zoom(self, bbox_1000):
        ir, box = self._patch(bbox_1000)
        rgb = self._rgb_patch(bbox_1000)
        norm = [min(1000, max(0, v)) for v in (bbox_1000 if bbox_1000 is not None else FULL)]
        if self.source_thermal is not None:
            return self._put(_source_pair(rgb, ir), "dual_crop_zoom", "rgb+ir", box,
                             digest("source_rgb_ir_crop", norm), cmap="source")
        im = pair(rgb, color(window(ir, "native"), self.palette))
        return self._put(im, "dual_crop_zoom", "rgb+ir", box, digest("rgb_ir_crop", norm))

    def render_window(self, bbox_1000=None, mode="percentile_2_98", cmap=None):
        self._require_scalar_thermal()
        patch, box = self._patch(bbox_1000)
        gray = window(patch, mode)
        cmap = cmap or self.palette
        return self._put(color(gray, cmap), "render_window", "ir", box,
                         digest("ir_scalar_roi", self.ir_id, box), patch, gray, cmap=cmap, mode=mode)

    def switch_colormap(self, view_id="", cmap="black_hot"):
        self._require_scalar_thermal()
        if view_id:
            v = self.views[view_id]
            if v.window_png is None:
                raise ValueError("select a thermal window or omit view_id")
            with Image.open(io.BytesIO(v.window_png)) as im:
                gray = im.copy()
            with Image.open(io.BytesIO(v.scalar_png)) as im:
                patch = im.copy()
            m = v.meta
            box, group, mode = m["support"][2], m["lineage_group"], m["mode"]
        else:
            patch, box = self._patch(None)
            mode = "percentile_2_98"
            gray = window(patch, mode)
            group = digest("ir_scalar_roi", self.ir_id, box)
        return self._put(color(gray, cmap), "switch_colormap", "ir", box, group, patch, gray,
                         mode=mode, cmap=cmap, parents=[view_id or "e000"])

    def compose_overlay(self, bbox_1000=None, mode="rgb_edge_on_ir"):
        self._require_scalar_thermal()
        patch, box = self._patch(bbox_1000)
        rgb = self._rgb_patch(bbox_1000).resize(patch.size, BILINEAR)
        gray = window(patch, "percentile_2_98")
        thermal = color(gray, self.palette)
        def edges(im):
            e = im.convert("L").filter(ImageFilter.FIND_EDGES).point(lambda x: 255 if x >= 40 else 0)
            ImageDraw.Draw(e).rectangle((0, 0, e.width - 1, e.height - 1), outline=0)
            return e
        re, te = edges(rgb), edges(gray)
        a, b = re.histogram()[255], te.histogram()[255]
        both = ImageChops.darker(re, te).histogram()[255]
        n = re.width * re.height
        denom = math.sqrt(a * b * (n - a) * (n - b))
        corr = (n * both - a * b) / denom if denom else 0.0
        if mode == "rgb_edge_on_ir":
            out = thermal.copy()
            out.paste((0, 255, 255), mask=re)
        elif mode == "ir_heat_on_rgb":
            threshold = Distribution(_hist(gray)).percentile(.75)
            mask = gray.point(lambda x: 145 if x >= threshold else 0)
            out = rgb.copy()
            out.paste((255, 96, 0), mask=mask)
        elif mode == "alpha":
            out = Image.blend(rgb, thermal, .5)
        else:
            raise ValueError("unknown overlay mode")
        delta = float(self.rgb.size != self.ir.size)
        return self._put(out, "compose_overlay", "rgb+ir", box, digest("overlay", self.ir_id, box),
                         mode=mode, edge_correlation=corr, requires_registration=bool(delta),
                         reg_uncertainty_px=delta, q_reg=math.exp(-delta / self.tau_px))

    def probe_thermal_stats(self, bbox_1000, bg_bbox_1000=None):
        self._require_scalar_thermal()
        patch, box = self._patch(bbox_1000)
        target = Distribution(_hist(patch))
        x, y, r, b = box
        if bg_bbox_1000 is None:
            margin = max(8, int(.35 * max(r - x, b - y)))
            bg = (max(0, x - margin), max(0, y - margin),
                  min(self.ir.width, r + margin), min(self.ir.height, b + margin))
            background = Distribution(_hist(self.ir.crop(bg)) - target.hist)
        else:
            other, bg = self._patch(bg_bbox_1000)
            background = Distribution(_hist(other))
        t, ref = target.stats(), background.stats()
        delta = t["median"] - ref["median"]
        rank = sum(n for v, n in background.hist.items() if v < t["median"])
        q = (rank + .5 * background.hist[t["median"]]) / background.n
        return self._put(color(window(patch, "native"), self.palette), "probe_thermal_stats", "ir",
                         box, digest("contrast", self.ir_id, box, bg, bg_bbox_1000 is None),
                         quantity="relative_contrast", target=t, background=ref, bg_box=list(bg),
                         bg_kind="annulus" if bg_bbox_1000 is None else "box",
                         contrast_delta=delta, z=delta / (ref["iqr"] + 1), q=q,
                         tier="tier2_relative", unit="relative_z",
                         rgb=self.rgb_diagnostics(self._rgb_patch(bbox_1000)))

    def read_pixels(self, bbox_1000, modality="ir"):
        units = {}
        if modality == "ir":
            patch, box = self._patch(bbox_1000)
            if self.source_thermal is None:
                patch = window(patch, "native")
            else:
                units = dict(unit="display_RGB_0_255", cmap="source")
        elif modality == "rgb":
            box = bbox_1000_to_px(FULL if bbox_1000 is None else bbox_1000, *self.rgb.size)
            patch = self.rgb.crop(box)
        else:
            raise ValueError("read_pixels mode must be rgb or ir")
        stat = ImageStat.Stat(patch)
        return self._put(patch, "read_pixels", modality, box, digest("pixels", modality, box),
                         quantity="display_pixels", mean=stat.mean,
                         min=[p[0] for p in stat.extrema], max=[p[1] for p in stat.extrema], **units)
