"""Probe remote Ubuntu runtime environment, GPU VRAM, packages, VLM weights, and 3 RGB-T datasets."""
from __future__ import annotations

import importlib.metadata
import importlib.util
import io
import json
import os
import pickle
import pickletools
import subprocess
import sys
import zipfile
from collections import Counter
from pathlib import Path

DATA_ROOT = Path("/mnt/data/dataset")
VLM_ROOT = Path("/mnt/data/VLM")

PLAIN_OPCODES = {
    "PROTO", "EMPTY_LIST", "BINPUT", "MARK", "BINUNICODE", "EMPTY_DICT",
    "BININT1", "BININT2", "BININT", "SETITEMS", "BINGET", "LONG_BINPUT",
    "LONG_BINGET", "APPENDS", "APPEND", "SETITEM", "BINFLOAT", "STOP",
    "NEWTRUE", "NEWFALSE", "NONE", "TUPLE", "TUPLE1", "TUPLE2", "TUPLE3",
    "SHORT_BINUNICODE", "MEMOIZE", "FRAME", "INT", "FLOAT",
}


class PlainUnpickler(pickle.Unpickler):
    def find_class(self, module: str, name: str):
        raise ValueError(f"Unsupported pickle class: {module}.{name}")


def safe_load_pth(path: Path) -> list:
    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as zf:
            members = [m for m in zf.namelist() if m.endswith("data.pkl")]
            if not members:
                raise ValueError(f"No data.pkl in {path}")
            blob = zf.read(members[0])
    else:
        blob = path.read_bytes()
    opcodes = {op.name for op, _, _ in pickletools.genops(blob)}
    disallowed = opcodes - PLAIN_OPCODES
    if disallowed:
        raise ValueError(f"Disallowed pickle opcodes in {path}: {sorted(disallowed)}")
    return PlainUnpickler(io.BytesIO(blob)).load()


def probe_packages() -> dict[str, dict[str, str | bool | None]]:
    names = [
        "torch", "vllm", "sglang", "openai", "pydantic", "cv2", "numpy",
        "scipy", "PIL", "tifffile", "yaml", "pytest", "transformers", "httpx",
    ]
    pkg_map = {"cv2": "opencv-python-headless", "PIL": "pillow", "yaml": "PyYAML"}
    out: dict[str, dict[str, str | bool | None]] = {}
    for name in names:
        spec = importlib.util.find_spec(name)
        ver = None
        if spec is not None:
            for dist_name in (name, pkg_map.get(name, name), "opencv-python"):
                try:
                    ver = importlib.metadata.version(dist_name)
                    break
                except importlib.metadata.PackageNotFoundError:
                    pass
        out[name] = {"available": spec is not None, "version": ver}
    return out


def probe_dv500() -> dict:
    root = DATA_ROOT / "DV-500"
    jsonl_path = root / "dv500.jsonl"
    if not jsonl_path.is_file():
        return {"present": False, "path": str(jsonl_path)}
    rows = [json.loads(line) for line in jsonl_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    cat_counts = Counter(str(r.get("category")) for r in rows)
    qcat_counts = Counter(str(r.get("q_category")) for r in rows)
    checked = []
    for r in rows[:3]:
        stem = Path(r["image"]).stem
        vis = root / "HDRT" / "visible" / f"{stem}.jpg"
        ir = root / "HDRT" / "infrared" / f"{stem}.jpg"
        tiff = root / "HDRT" / "infrared_original" / f"T{stem}.tiff"
        tiff_pages = []
        if tiff.is_file():
            try:
                from PIL import Image
                import numpy as np
                with Image.open(tiff) as im:
                    for idx in range(getattr(im, "n_frames", 1)):
                        im.seek(idx)
                        arr = np.array(im)
                        tiff_pages.append({
                            "page": idx, "mode": im.mode, "shape": list(arr.shape),
                            "dtype": str(arr.dtype), "min": int(arr.min()), "max": int(arr.max()),
                        })
            except Exception as exc:
                tiff_pages.append({"error": str(exc)})
        checked.append({
            "stem": stem,
            "visible_exists": vis.is_file(),
            "infrared_exists": ir.is_file(),
            "tiff_exists": tiff.is_file(),
            "tiff_pages": tiff_pages,
        })
    return {
        "present": True,
        "total_lines": len(rows),
        "category_counts": dict(cat_counts),
        "q_category_counts": dict(qcat_counts),
        "sample_row_0": rows[0] if rows else None,
        "sample_row_250": rows[250] if len(rows) > 250 else None,
        "first3_files_check": checked,
    }


def probe_rgbth() -> dict:
    root = DATA_ROOT / "RGB-Th-Bench" / "Data"
    if not root.is_dir():
        return {"present": False, "path": str(root)}
    q_files = sorted(root.rglob("questions.json"))
    data_types = Counter()
    skill_types = Counter()
    total_qas = 0
    sample_pair = None
    for qf in q_files:
        payload = json.loads(qf.read_bytes().decode("utf-8-sig"))
        entries = payload.get("data", payload) if isinstance(payload, dict) else payload
        for entry in entries:
            dt = str(entry.get("data_type"))
            st = str(entry.get("skill_type"))
            qas = entry.get("QAs", [])
            data_types[dt] += len(qas)
            skill_types[st] += len(qas)
            total_qas += len(qas)
            if sample_pair is None and "Thermal" in dt and qas:
                scene_dir = qf.parent
                img_files = sorted(f.name for f in scene_dir.iterdir() if f.is_file() and f.suffix.lower() != ".json")
                sample_pair = {
                    "scene_rel": str(scene_dir.relative_to(root)),
                    "image_files": img_files,
                    "entry_meta": {k: entry[k] for k in entry if k != "QAs"},
                    "first_qa": qas[0],
                }
    return {
        "present": True,
        "scene_count": len(q_files),
        "total_qas": total_qas,
        "counts_by_data_type": dict(data_types),
        "counts_by_skill_type": dict(skill_types),
        "sample_pair": sample_pair,
    }


def probe_rgbt_ground() -> dict:
    root = DATA_ROOT / "RGBT-Ground-Dataset"
    if not root.is_dir():
        return {"present": False, "path": str(root)}
    ref_root = root / "ref_data_shuffled"
    img_root = root / "image_data" / "rgbtvg" / "rgbtvg-images" / "all"
    splits: dict[str, dict[str, int]] = {}
    samples: dict[str, list] = {}
    bbox_check: dict[str, dict[str, int]] = {}
    for src in ("flir", "m3fd", "mfad"):
        splits[src] = {}
        xywh_ok = 0
        xyxy_ok = 0
        total_checked = 0
        for split in ("train", "val", "test"):
            pth = ref_root / f"rgbtvg_{src}" / f"rgbtvg_{src}_{split}.pth"
            if pth.is_file():
                items = safe_load_pth(pth)
                splits[src][split] = len(items)
                for row in items:
                    w, h = row[1]["width"], row[1]["height"]
                    a, b, c, d = row[2]
                    total_checked += 1
                    if 0 <= a and 0 <= b and c >= 0 and d >= 0 and a + c <= w + 1 and b + d <= h + 1:
                        xywh_ok += 1
                    if 0 <= a < c <= w + 1 and 0 <= b < d <= h + 1:
                        xyxy_ok += 1
                if split == "test" and src in ("flir", "m3fd", "mfad"):
                    ex = []
                    for row in items[:2]:
                        img_name = row[0]
                        rgb_p = img_root / "rgb" / img_name
                        ir_p = img_root / "ir" / img_name
                        ex.append({
                            "len": len(row),
                            "row": list(row),
                            "rgb_exists": rgb_p.is_file(),
                            "ir_exists": ir_p.is_file(),
                        })
                    samples[f"{src}_test"] = ex
            else:
                splits[src][split] = -1
        bbox_check[src] = {"total": total_checked, "xywh_valid": xywh_ok, "xyxy_valid": xyxy_ok}

    res_check = {}
    try:
        from PIL import Image
        for src in ("flir", "m3fd"):
            if f"{src}_test" in samples and samples[f"{src}_test"]:
                img_name = samples[f"{src}_test"][0]["row"][0]
                dims = {}
                for mod in ("rgb", "ir"):
                    p = img_root / mod / img_name
                    if p.is_file():
                        with Image.open(p) as im:
                            dims[mod] = {"size": list(im.size), "mode": im.mode}
                res_check[src] = dims
    except Exception as exc:
        res_check["error"] = str(exc)

    return {
        "present": True,
        "splits": splits,
        "bbox_check": bbox_check,
        "img_root_exists": img_root.is_dir(),
        "samples": samples,
        "resolution_check": res_check,
    }


def main() -> None:
    try:
        gpus = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,memory.free", "--format=csv,noheader"],
            capture_output=True, text=True, check=False,
        ).stdout.strip()
    except Exception as exc:
        gpus = f"error: {exc}"

    vlm_entries = sorted(p.name for p in VLM_ROOT.iterdir()) if VLM_ROOT.is_dir() else []
    report = {
        "cwd": os.getcwd(),
        "python_version": sys.version,
        "gpus": gpus.splitlines() if gpus else [],
        "packages": probe_packages(),
        "vlm_dirs": vlm_entries,
        "dv500_audit": probe_dv500(),
        "rgbth_audit": probe_rgbth(),
        "rgbt_ground_audit": probe_rgbt_ground(),
    }
    out_path = Path("thermoharness/runs/probe_env_report.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(report, ensure_ascii=False, indent=2)
    out_path.write_text(text, encoding="utf-8")
    print(f"Wrote {out_path} ({len(text)} bytes)")
    print(text)


if __name__ == "__main__":
    main()
