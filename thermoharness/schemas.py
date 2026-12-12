"""Shared wire contracts. Both runtimes apply the same strict JSON checks."""

import copy
import json
import math
import types
from dataclasses import asdict, dataclass, field, fields, MISSING
from functools import lru_cache
from typing import Any, Literal, Union, get_args, get_origin, get_type_hints

try:
    from pydantic import BaseModel, create_model
except ImportError:
    BaseModel = create_model = None


Palette = Literal["white_hot", "black_hot", "ironbow"]
Condition = Literal[
    "static_rgb", "static_ir", "static_dual", "vanilla_vista",
    "thermoharness_v4", "thermoharness_v8",
    "thermoharness_v9", "thermoharness_v9_rgb", "thermoharness_v9_raw",
]
Tool = Literal[
    "", "dual_crop_zoom", "render_window", "compose_overlay",
    "probe_thermal_stats", "switch_colormap", "read_pixels", "recall",
]
FusionMode = Literal[
    "full_shafer", "no_dedup", "no_discount", "no_conflict_routing", "verbal_confidence",
]
PALETTES = get_args(Palette)
CONDITIONS = get_args(Condition)


def _schema(t):
    origin, args = get_origin(t), get_args(t)
    if t is Any:
        return {}
    if origin is Literal:
        return {"type": "string", "enum": list(args)}
    if origin in (Union, types.UnionType):
        return {"anyOf": [_schema(a) for a in args]}
    if origin is list:
        return {"type": "array", "items": _schema(args[0])}
    if origin is dict:
        return {"type": "object", "additionalProperties": _schema(args[1])}
    return {"type": {str: "string", int: "integer", float: "number",
                     bool: "boolean", type(None): "null"}[t]}


@lru_cache(None)
def _contract(cls):
    hints = get_type_hints(cls)
    props = {f.name: _schema(hints[f.name]) for f in fields(cls)}
    required = [f.name for f in fields(cls)
                if f.default is MISSING and f.default_factory is MISSING]
    return dict(type="object", properties=props, required=required, additionalProperties=False)


def _matches(value, spec):
    if not spec:
        return True
    if "anyOf" in spec:
        return any(_matches(value, s) for s in spec["anyOf"])
    kind = spec["type"]
    if kind == "array":
        return isinstance(value, list) and all(_matches(x, spec["items"]) for x in value)
    if kind == "object":
        return isinstance(value, dict) and all(
            isinstance(k, str) and _matches(v, spec["additionalProperties"])
            for k, v in value.items())
    if kind == "number":
        return type(value) in (int, float) and math.isfinite(value)
    typ = {"string": str, "integer": int, "boolean": bool, "null": type(None)}[kind]
    return type(value) is typ and ("enum" not in spec or value in spec["enum"])


@lru_cache(None)
def _pydantic_contract(cls):
    hints = get_type_hints(cls)
    return create_model(cls.__name__ + "Wire", **{f.name: (hints[f.name], ...) for f in fields(cls)})


@dataclass
class Record:
    def __post_init__(self):
        data = vars(self)
        for name, spec in _contract(type(self))["properties"].items():
            if not _matches(data[name], spec):
                raise ValueError(f"invalid {type(self).__name__}.{name}")
        if BaseModel is not None:
            _pydantic_contract(type(self))(**data)
        json.dumps(data, allow_nan=False)

    def model_dump(self):
        return asdict(self)

    @classmethod
    def model_validate(cls, data):
        if isinstance(data, cls):
            data = data.model_dump()
        if not isinstance(data, dict):
            raise ValueError(f"expected {cls.__name__} object")
        try:
            return cls(**copy.deepcopy(data))
        except TypeError as exc:
            raise ValueError(str(exc)) from exc

    def model_copy(self, *, update=None):
        return type(self).model_validate({**self.model_dump(), **(update or {})})

    @classmethod
    def model_json_schema(cls):
        return copy.deepcopy(_contract(cls))


def valid_box(box):
    return (isinstance(box, list) and len(box) == 4
            and all(type(x) is int and 0 <= x <= 1000 for x in box)
            and box[0] < box[2] and box[1] < box[3])


def _action_box(box):
    if box is None or box == []:
        return None
    if (not isinstance(box, list) or len(box) != 4
            or any(type(v) not in (int, float) or (type(v) is float and not math.isfinite(v))
                   for v in box)):
        raise ValueError("expected four finite xyxy coordinates")
    # An integer box already uses the 1000-grid, even for a tiny corner ROI.
    if any(type(v) is float for v in box) and all(0 <= v <= 1 for v in box):
        box = [v * 1000 for v in box]
    x1, y1, x2, y2 = [round(max(0, min(1000, v))) for v in box]
    ordered = [min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)]
    if not valid_box(ordered):
        raise ValueError("expected non-degenerate normalized xyxy in 0..1000")
    return ordered


@dataclass
class StepAction(Record):
    action_type: Literal["tool", "answer", "abstain"]
    tool_name: Tool = ""
    bbox: list[int] | None = None
    bg_bbox: list[int] | None = None
    mode: str = ""
    cmap: Palette = "white_hot"
    view_id: str = ""
    answer_text: str = ""
    answer_bbox: list[int] | None = None
    cited_evidence_ids: list[str] = field(default_factory=list)
    focal_masses: dict[str, float] = field(default_factory=dict)
    verbal_confidence: float = 0.5
    rule_id: str = ""
    rationale: str = ""

    def __post_init__(self):
        if self.action_type == "tool_call":
            self.action_type = "tool"
        self.bbox = _action_box(self.bbox)
        self.bg_bbox = _action_box(self.bg_bbox)
        self.answer_bbox = _action_box(self.answer_bbox)
        if isinstance(self.focal_masses, list):
            pairs = self.focal_masses
            try:
                self.focal_masses = {p["hypothesis"]: p["mass"] for p in pairs}
            except (KeyError, TypeError) as exc:
                raise ValueError("invalid focal assignment") from exc
            if len(pairs) != len(self.focal_masses):
                raise ValueError("duplicate hypothesis")
        super().__post_init__()
        if (self.action_type == "tool") != bool(self.tool_name):
            raise ValueError("only tool actions carry a tool name")
        if not 0 <= self.verbal_confidence <= 1:
            raise ValueError("confidence outside [0,1]")
        m = self.focal_masses
        if m:
            if any(value < 0 or value > 1.05 for value in m.values()):
                raise ValueError("focal masses must be probabilities summing to one")
            total = math.fsum(m.values())
            if not 0.95 <= total <= 1.05:
                raise ValueError("focal masses must be probabilities summing to one")
            if max(m.values()) > 1 or not math.isclose(total, 1.0, rel_tol=0.0, abs_tol=1e-15):
                self.focal_masses = {key: value / total for key, value in m.items()}


STEP_ACTION_JSON_SCHEMA = StepAction.model_json_schema()
for _name in ("bbox", "bg_bbox", "answer_bbox"):
    _array = STEP_ACTION_JSON_SCHEMA["properties"][_name]["anyOf"][0]
    _array.update(minItems=4, maxItems=4, items=dict(type="integer", minimum=0, maximum=1000))


@dataclass
class SampleRecord(Record):
    sample_id: str
    dataset: str
    group_id: str
    question: str
    rgb_path: str
    ir_path: str | None = None
    modality_scope: Literal["rgb_only", "rgb_ir"] = "rgb_ir"
    task_type: Literal["yes_no", "grounding"] = "yes_no"
    ground_truth_answer: str = ""
    bbox_px: list[float] | None = None
    bbox_1000: list[int] | None = None
    split: str = "test"
    source: str = ""
    skill_type: str = ""
    entry_id: str = ""
    scale_tag: str = ""
    meta: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        super().__post_init__()
        if not all(s.strip() for s in (self.sample_id, self.group_id, self.question, self.rgb_path)):
            raise ValueError("missing sample identity, question or image")
        if self.task_type == "grounding":
            b = self.bbox_1000
            # A subpixel reference may collapse on the 1000-grid after rounding.
            if b is None or len(b) != 4 or not (0 <= b[0] <= b[2] <= 1000
                                                and 0 <= b[1] <= b[3] <= 1000):
                raise ValueError("invalid reference box")
        elif self.ground_truth_answer not in ("Yes", "No"):
            raise ValueError("expected Yes or No reference")


@dataclass
class HarnessConfig(Record):
    condition: Condition = "thermoharness_v9"
    max_steps: int = 8
    b_vis: int = 3
    b_tok: int = 4096
    pruning: Literal["full", "fifo", "recency", "no_pruning"] = "full"
    fusion_mode: FusionMode = "full_shafer"
    tau_px: float = 4.0
    tau_k: float = 0.35
    tau_unc: float = 0.8
    guardrail_enabled: bool = True
    save_thumbnails: bool = False
    source_aware_thermal: bool = True
    vanilla_source_display: bool = False

    @classmethod
    def model_validate(cls, data):
        # Accept exported configs that still include the retired crop-policy fields.
        if isinstance(data, dict):
            data = data.copy()
            data.pop("allow_uncited_crop", None)
            data.pop("allow_global_answer", None)
        return super().model_validate(data)

    def __post_init__(self):
        if isinstance(self.condition, str):
            self.condition = self.condition.replace("thermovista_v", "thermoharness_v", 1)
        super().__post_init__()
        if min(self.max_steps, self.b_vis, self.b_tok) < 1 or self.tau_px <= 0:
            raise ValueError("budgets and registration scale must be positive")
        if not all(0 <= x <= 1 for x in (self.tau_k, self.tau_unc)):
            raise ValueError("threshold outside [0,1]")
