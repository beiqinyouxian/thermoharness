"""Benchmark readers for the directory layouts in the Ubuntu probe."""

import io
import json
import pickle
import pickletools
import random
import tempfile
import zipfile
from collections import defaultdict
from pathlib import Path

from PIL import Image, ImageDraw

from .schemas import SampleRecord

DV_ROOT = "/mnt/data/dataset/DV-500"
TH_ROOT = "/mnt/data/dataset/RGB-Th-Bench/Data"
GROUND_ROOT = "/mnt/data/dataset/RGBT-Ground-Dataset"
SOURCES = ("flir", "m3fd", "mfad")


def _limit(rows, limit, seed):
    if limit is None:
        return rows
    if limit < 0:
        raise ValueError("negative limit")
    return random.Random(seed).sample(rows, min(len(rows), limit))


def _filename(name):
    if not isinstance(name, str) or not name or name in (".", "..") or any(
        c in name for c in ("/", "\\", ":", "\0")
    ):
        raise ValueError(f"invalid image filename {name!r}")
    return name


def load_dv500(root=DV_ROOT, use_tiff=False, limit=None, seed=42):
    root = Path(root)
    rows = []
    with (root / "dv500.jsonl").open(encoding="utf-8-sig") as f:
        for line in f:
            d = json.loads(line)
            stem = Path(_filename(d["image"])).stem
            ir = ("infrared_original/T" + stem + ".tiff") if use_tiff else ("infrared/" + stem + ".jpg")
            rows.append(SampleRecord(
                f"dv500:{d['question_id']}", "dv500", f"dv500:{stem}", d["text"],
                str(root/"HDRT"/"visible"/(stem+".jpg")), str(root/"HDRT"/ir),
                ground_truth_answer=d["ground_truth_answer"], source=d["category"],
                meta={"q_category":d["q_category"], "use_tiff":use_tiff}))
    return _limit(rows, limit, seed)


def _scene_file(scene, reference, optional=False):
    leaf = _filename(str(reference).replace("\\", "/").split("/")[-1])
    for name in dict.fromkeys([leaf, Path(leaf).stem+".jpg", Path(leaf).stem+".png"]):
        if (scene/name).is_file():
            return str(scene/name)
    if not optional:
        raise FileNotFoundError(scene/leaf)
    return None


def load_rgbth_bench(root=TH_ROOT, subset="all", limit=None, seed=42):
    if subset not in ("all", "pair", "rgb_only"):
        raise ValueError("invalid subset")
    root = Path(root)
    files = sorted(root.glob("Source [123]/*/questions.json"))
    if not files:
        raise FileNotFoundError(f"no scene questions in {root}")
    rows = []
    for path in files:
        scene = path.parent
        group = "rgbth:" + scene.relative_to(root).as_posix()
        for i, block in enumerate(json.loads(path.read_text(encoding="utf-8-sig"))["data"]):
            scope = {"Single RGB Image":"rgb_only", "RGB-Thermal Pair":"rgb_ir"}[block["data_type"]]
            if subset != "all" and (subset == "pair") != (scope == "rgb_ir"):
                continue
            refs = block["data_id"]
            refs = [refs] if isinstance(refs, str) else refs
            rgb = _scene_file(scene, refs[0])
            ir = _scene_file(scene, refs[1] if scope == "rgb_ir" else "thermal.jpg", scope == "rgb_only")
            entry = f"{group}:{i}"
            for j, qa in enumerate(block["QAs"]):
                rows.append(SampleRecord(
                    f"{entry}:{j}", "rgbth", group, qa["question"], rgb, ir, scope,
                    ground_truth_answer=qa["answer"].strip().capitalize(), entry_id=entry,
                    source=block["data_source"], skill_type=block["skill_type"]))
    return _limit(rows, limit, seed)


class PlainUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        raise ValueError("class resolution forbidden")

    def persistent_load(self, pid):
        raise ValueError("persistent references forbidden")


_ALLOWED = frozenset("""
PROTO FRAME STOP MARK NONE NEWTRUE NEWFALSE INT BININT BININT1 BININT2 LONG LONG1 LONG4
FLOAT BINFLOAT STRING BINSTRING SHORT_BINSTRING UNICODE BINUNICODE SHORT_BINUNICODE BINUNICODE8
EMPTY_LIST LIST APPEND APPENDS EMPTY_DICT DICT SETITEM SETITEMS EMPTY_TUPLE TUPLE TUPLE1
TUPLE2 TUPLE3 BINPUT LONG_BINPUT BINGET LONG_BINGET MEMOIZE PUT GET
""".split())
_MAX_BYTES = 64 * 1024 * 1024


def load_plain(path):
    path = Path(path)
    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as z:
            files = [i for i in z.infolist() if i.filename.split("/")[-1] == "data.pkl"]
            if len(files) != 1 or files[0].file_size > _MAX_BYTES:
                raise ValueError("expected one bounded data.pkl")
            raw = z.read(files[0])
    else:
        if path.stat().st_size > _MAX_BYTES:
            raise ValueError("oversized annotation")
        raw = path.read_bytes()
    for op, arg, pos in pickletools.genops(raw):
        if op.name not in _ALLOWED:
            raise ValueError(f"forbidden pickle opcode {op.name}")
        if op.name in ("BINPUT", "LONG_BINPUT", "PUT", "GET", "BINGET", "LONG_BINGET"):
            if not 0 <= int(arg) <= 2_000_000:
                raise ValueError("invalid memo index")
        if op.name == "STOP" and pos != len(raw)-1:
            raise ValueError("trailing annotation bytes")
    rows = PlainUnpickler(io.BytesIO(raw)).load()
    if not isinstance(rows, (list, tuple)):
        raise ValueError("expected row sequence")
    return rows


def load_rgbt_ground(root=GROUND_ROOT, split="test", sources=SOURCES, limit=None, seed=42):
    if split not in ("train", "val", "test") or not sources or not set(sources) <= set(SOURCES):
        raise ValueError("invalid grounding partition")
    root = Path(root)
    images = root/"image_data/rgbtvg/rgbtvg-images/all"
    rows = []
    for src in sources:
        prefix = f"rgbtvg_{src}"
        path = root/"ref_data_shuffled"/prefix/f"{prefix}_{split}.pth"
        for i, row in enumerate(load_plain(path)):
            if len(row) != 10:
                raise ValueError(f"{path} row {i} has invalid schema")
            filename, dims, xywh, expr, cls_id, scale = row[:6]
            _filename(filename)
            w, h = dims["width"], dims["height"]
            x, y, bw, bh = xywh
            px = [x, y, x+bw, y+bh]
            if not (0 <= x < px[2] <= w and 0 <= y < px[3] <= h):
                raise ValueError(f"{path} row {i} has out-of-bounds xywh")
            norm = [max(0, min(1000, round(v*1000/n))) for v, n in zip(px, (w,h,w,h))]
            group = f"rgbt_ground:{src}:{filename}"
            rows.append(SampleRecord(
                f"rgbt_ground:{split}:{src}:{i}", "rgbt_ground", group, expr,
                str(images/"rgb"/filename), str(images/"ir"/filename), task_type="grounding",
                bbox_px=px, bbox_1000=norm, split=split, source=src, scale_tag=scale,
                meta=dict(width=w, height=h, cls_id=cls_id, xywh=list(xywh))))
    if limit is None:
        return rows
    if limit < 0:
        raise ValueError("negative limit")
    rng = random.Random(seed)
    buckets = defaultdict(list)
    for row in rows:
        buckets[row.source, row.scale_tag].append(row)
    for bucket in buckets.values():
        rng.shuffle(bucket)
    scales = sorted({scale for _, scale in buckets})
    rng.shuffle(scales)
    keys = [(src, scales[(k+i) % len(scales)]) for k in range(len(scales))
            for i, src in enumerate(sources)]
    selected = []
    while any(buckets.values()) and len(selected) < limit:
        for key in keys:
            if buckets[key] and len(selected) < limit:
                selected.append(buckets[key].pop())
    return selected


_TEMP = None


def generate_synthetic_suite(seed=42, root=None):
    global _TEMP
    if root is None:
        if _TEMP is None:
            _TEMP = tempfile.TemporaryDirectory(prefix="thermoharness-")
        root = _TEMP.name
    root = Path(root)/f"synth-{seed}"
    root.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    rows = []
    for i, name in enumerate(("glare_vqa", "rgb_only_control", "grounding_shift", "thermal_dark_contrast")):
        rgb = Image.new("RGB", (96, 96), ["white", "gray", "gray", "black"][i])
        ir = Image.new("L", (96, 96), rng.randint(22, 48))
        shift = 3 if i == 2 else 0
        ImageDraw.Draw(rgb).rectangle((24+shift, 24, 71+shift, 71), fill=(160, 30, 20))
        ImageDraw.Draw(ir).rectangle((24, 24, 71, 71), fill=201)
        rp, ip = root/(name+"-rgb.png"), root/(name+"-ir.png")
        rgb.save(rp)
        ir.save(ip)
        question = ["Is the central patch thermally brighter than its surroundings?",
                    "Is the central patch red?", "Locate the central thermal rectangle.",
                    "Is the central patch hotter in relative display intensity?"][i]
        rows.append(SampleRecord(
            name, "synthetic", "synth:"+name, question, str(rp), str(ip),
            "rgb_only" if i == 1 else "rgb_ir", "grounding" if i == 2 else "yes_no",
            "" if i == 2 else "Yes", [24,24,72,72] if i == 2 else None,
            [250,250,750,750] if i == 2 else None, split="val", meta={"synthetic":True}))
    return rows
