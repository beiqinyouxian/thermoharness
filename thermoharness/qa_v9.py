"""Question-directed evidence for paired, display-encoded thermograms.

Only image pixels and the current question enter this module. Color order is a
display heuristic, never a calibration or a measurement in degrees.
"""

import re

from PIL import Image

from .tools import cv2, np


_METHOD = (
    "Locate the object by its shape and neighbors in RGB. Match it in thermal, allowing for parallax, "
    "zoom and any heatmap offset from overlaid outlines. Read actual thermal colors inside that region. "
    "Ignore crosshairs, digits, arrows, borders and scales when finding extremes. Check the full image "
    "for competing regions. Warm or cool alone does not establish a global extreme. Nonuniform regions "
    "can have a small hotspot. Require concrete visual evidence for each part of the claim. In the "
    "observation name the relevant colors and strongest alternative before deciding."
)
_INTERPRETATION = (
    "In iron palettes, cold to hot is dark blue/black, purple, magenta, red, orange, yellow, white. "
    "Check the actual palette. A spot reading alone is not a scale bar. Separate camera viewpoint "
    "from internal heatmap-to-outline alignment. For hazards, look for an anomalous local pattern "
    "rather than normal warmth."
)
_GEOMETRY = (
    "Compare framing by the displacement of the same landmarks. Distinguish the viewpoint of the whole "
    "thermal frame relative to RGB from the correction needed to align the soft colored heatmap with "
    "its own sharp black outlines. Check for translation versus zoom."
)
_UNIFORMITY = (
    "A thermal surface is considered even when the bulk of it has the same general temperature. "
    "Small changes in shade, thin edge lines, dots, reflections and sensor noise are normal even on a "
    "uniform surface. Look for substantial patches with markedly different temperatures on the object "
    "itself. Describe its main color and whether any specified temperature level fits. Check the exact "
    "claim including any negation."
)
_PALETTE = (
    "Check the temperature palette of the original thermal frame. A proposed low-to-high sequence can "
    "skip intermediate colors. Compare each adjacent pair. A scale bar is a separate, narrow graded "
    "strip with a numeric range. A spot reading or colors in the scene alone do not count."
)
_IRON = ("black", "blue", "purple", "magenta", "red", "orange", "yellow", "white")


def _task(question):
    # A prefatory camera correction may appear before the actual question.
    claim = re.split(r"[.!]\s+", question.casefold())[-1]
    if re.search(r"\b(hottest|coldest|warmest|coolest)\b", claim):
        return "extremes"
    if re.search(r"\b(viewpoint|shift\w*|zoom\w*|field of view|align\w*|heatmap offset)\b", claim):
        return "geometry"
    if re.search(r"\b(scale bar|color scale|temperature scale|palette|sequence of colors|color order)\b", claim):
        return "palette"
    if (re.search(r"\b(uniform\w*|even temperature|equal temperature across)\b", claim)
            or ("consistent" in claim and "distribution" in claim)):
        return "uniformity"
    return "comparison"


def _gray(image):
    return cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)


def _blur(image, sigma):
    return cv2.GaussianBlur(image, (0, 0), sigma)


def _edges(image, sigma=1.3):
    mag = cv2.magnitude(cv2.Sobel(image, cv2.CV_32F, 1, 0), cv2.Sobel(image, cv2.CV_32F, 0, 1))
    return _blur(np.clip(mag - 18, 0, 100), sigma)


def _translation(source, target):
    """Signed displacement from source to target, on a common pixel grid."""
    h, w = source.shape
    y, x = h // 10, w // 10
    patch = source[y:-y, x:-x]
    if patch.std() < 1e-4 or target.std() < 1e-4:
        return 0, 0, 0., 0.
    scores = cv2.matchTemplate(target, patch, cv2.TM_CCOEFF_NORMED)
    _, peak, _, (u, v) = cv2.minMaxLoc(scores)
    return u - x, v - y, peak, float(scores[y, x])


def _scale_columns(image):
    """Look for consecutive monotone, colorful columns along a side margin."""
    h, w = image.shape[:2]
    stripe = image[int(h * .12):int(h * .88)]
    profile = cv2.resize(_gray(stripe).astype(np.float32), (w, 32), interpolation=cv2.INTER_AREA)
    delta = np.diff(profile, axis=0)
    monotonicity = abs(delta.sum(0)) / (abs(delta).sum(0) + .01)
    bar = ((np.ptp(profile, axis=0) > 140) & (monotonicity > .90)
           & (np.ptp(stripe, axis=2).mean(0) > 65))
    bar[w // 10:-w // 10] = False
    return cv2.morphologyEx(bar[None].astype(np.uint8), cv2.MORPH_OPEN,
                            np.ones((1, 3), np.uint8))[0].astype(bool)


def _iron_like(image):
    hue, saturation, _ = cv2.split(cv2.cvtColor(image, cv2.COLOR_RGB2HSV))
    strong = saturation > 65
    # Reject rainbow/green, near-gray and nearly flat displays.
    return (strong.mean() > .6 and ((hue > 36) & (hue < 110) & strong).mean() < .05
            and ((hue < 36) & strong).mean() > .01 and _gray(image).std() > 8)


def _registration(rgb, original, image, signal):
    """Estimate RGB -> sharp outlines and soft heat layer -> sharp outlines separately."""
    h, w = image.shape[:2]
    notes = {"geometry": "Weak global correspondence. Check different fields of view, missing objects "
                         "and zoom by matching at least two landmarks."}
    if abs((rgb.width / rgb.height) / (w / h) - 1) > .03:
        return notes, None
    visible = cv2.resize(np.asarray(rgb), (original.shape[1], original.shape[0]))
    intensity = _gray(original).astype(np.float32)
    sharp = _blur(np.clip(abs(intensity - _blur(intensity, 2)) - 5, 0, 40), 1.8)
    mask = (np.ptp(image, axis=2) >= 30).astype(np.float32)
    mask[int(h * .9):, :w // 4] = 0
    mask[:, :w // 30] = mask[:, -w // 30:] = 0
    mask = cv2.erode(mask, np.ones((7, 7), np.uint8))
    outlines = cv2.resize(sharp, (w, h)) * mask
    edges = cv2.resize(_edges(_gray(visible)), (w, h)) * mask
    dx, dy, peak, _ = _translation(edges, outlines)
    if peak <= .45 or abs(dx) >= w // 10 or abs(dy) >= h // 10:
        return notes, None

    if dx == dy == 0:
        notes["geometry"] = "The sharp outlines of both frames match on the same grid with no measurable shift."
    else:
        notes["geometry"] = (
            "Matching sharp outlines indicate the same image scale. In the thermal frame corresponding "
            f"landmarks appear {abs(dy / h * 100):.1f}% {'below' if dy > 0 else 'above'} and "
            f"{abs(dx / w * 100):.1f}% {'left' if dx < 0 else 'right'} of their RGB positions. "
            "Distinguish this framing shift from the offset of colors vs black contours."
        )
    soft = _edges(_blur(signal, 2) * 2, 2) * mask
    x, y, score, zero = _translation(soft, outlines)
    if score > .20 and score - zero > .02 and abs(x) < w * .08 and abs(y) < h * .08:
        notes["registration"] = (
            "Soft thermal boundaries fit sharp outlines better after translating heatmap "
            f"by {x:+d} px right, {y:+d} px down on {w}x{h} grid."
        )
    else:
        return notes, None
    # Transform heat pixels into the RGB grid only when both matches are reliable.
    return notes, (x - dx, y - dy)


def _extremes(rgb, image, signal, columns, offset):
    h, w = signal.shape
    # Exclude common readout and logo margins as well as the detected scale.
    signal[:, columns] = np.nan
    signal[:int(.08 * h), :int(.25 * w)] = np.nan
    signal[int(.92 * h):, :int(.21 * w)] = np.nan
    lo, hi = np.nanpercentile(signal, [1, 99])
    if hi - lo < 8:
        return None
    if offset is not None:
        dx, dy = offset
        signal = cv2.warpAffine(signal, np.float32([[1, 0, dx], [0, 1, dy]]), (w, h),
                                borderValue=float("nan"))
        canvas = cv2.resize(_gray(np.asarray(rgb)), (w, h), interpolation=cv2.INTER_AREA)
        label = "RGB with approximately aligned thermal extremes"
    else:
        canvas = _gray(image)
        label = "Thermal extremes in original IR coordinates"
    marked = np.stack([canvas] * 3, axis=2)
    marked[signal >= hi] = [255, 20, 20]
    marked[signal <= lo] = [0, 196, 255]
    return Image.fromarray(marked), label + ". Red = hottest 1%, cyan = coldest 1%. Approximate. Ignore graphics."


def evidence(question, frames, *, measure, allow_view):
    """Return model-facing context and an optional (image, label) for the same question."""
    task = _task(question)
    context = {"method": _METHOD, "interpretation": _INTERPRETATION}
    if task == "uniformity":
        return {"method": _UNIFORMITY}, None
    if task == "geometry":
        context = {"comparison": _GEOMETRY}
    if task == "palette":
        context = {"method": _PALETTE}
    if (not measure or task == "comparison" or (task == "extremes" and not allow_view)
            or np is None or cv2 is None or "ir" not in frames):
        return context, None

    ir = frames["ir"]
    ratio = min(1., 480 / max(ir.size))
    size = int(ir.width * ratio), int(ir.height * ratio)
    if min(size) < 48:
        return context, None
    original = np.asarray(ir)
    image = cv2.resize(original, size, interpolation=cv2.INTER_AREA)
    columns = _scale_columns(image)
    iron = _iron_like(image)
    if task == "palette":
        context["display"] = ("Vertical temperature scale detected at image margin." if columns.any() else
                              "No regular vertical color bar detected. Spot numbers are not a scale bar.")
        if iron:
            colors = re.findall(r"\b(?:" + "|".join(_IRON) + r")\b", question.casefold())
            context["likely_palette_low_to_high"] = list(_IRON)
            if len(colors) >= 2:
                ranks = [_IRON.index(color) for color in colors]
                context["color_ranks_in_mention_order"] = ranks
                context["successive_rank_changes"] = [b - a for a, b in zip(ranks, ranks[1:])]
        return context, None
    if not iron:
        return context, None
    # Relative iron-palette display score. Median filtering suppresses fine overlaid lines.
    red, green, blue = cv2.split(image.astype(np.float32))
    signal = _blur(cv2.medianBlur(red + green - .25 * blue, 5), 1.8)
    notes, offset = _registration(frames["rgb"], original, image, signal)
    if task == "geometry":
        context.update(notes)
        return context, None
    return context, _extremes(frames["rgb"], image, signal, columns, offset)
