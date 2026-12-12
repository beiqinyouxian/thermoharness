"""Episode execution, provenance and crash-recoverable JSONL checkpoints."""

import asyncio
import base64
import hashlib
import io
import json
import os
import time
from contextlib import contextmanager
from pathlib import Path
from PIL import Image

from .fusion import ShaferEvidenceFusion, THERMAL_LANGUAGE
from .schemas import HarnessConfig, PALETTES, SampleRecord, StepAction
from .tools import DualImageBuffer, digest, png
from .workspace import VisualWorkspace, box_iou

VANILLA = ("dual_crop_zoom", "read_pixels", "recall")
SYNTAX = dict(dual_crop_zoom="bbox", read_pixels="bbox, mode rgb|ir", recall="view_id")


def _action_examples(task_type, allowed, view_id):
    examples = {}
    if "dual_crop_zoom" in allowed:
        examples["tool"] = dict(action_type="tool", tool_name="dual_crop_zoom",
                                bbox=[200, 250, 600, 750], focal_masses={})
    elif "recall" in allowed:
        examples["tool"] = dict(action_type="tool", tool_name="recall", view_id=view_id,
                                focal_masses={})
    answer = dict(action_type="answer", cited_evidence_ids=[view_id], focal_masses={"THETA": 1.0})
    if task_type == "grounding":
        answer["answer_bbox"] = [220, 300, 510, 650]
    else:
        answer["answer_text"] = "Yes"
    examples["answer"] = answer
    return examples


def _setup(sample, config, palette):
    only = sample.modality_scope == "rgb_only"
    static = config.condition.startswith("static_")
    modality = "rgb" if only else config.condition[7:] if static else "dual"
    use_source = config.condition == "vanilla_vista" and config.vanilla_source_display
    buf = DualImageBuffer(sample.rgb_path, None if only or modality == "rgb" else sample.ir_path,
                          palette=palette, token_budget=config.b_tok, tau_px=config.tau_px,
                          source_aware_thermal=(use_source and not only))
    anchor = buf.anchor(modality)
    reliability = {**buf.rgb_diagnostics(), **({} if only or modality == "rgb" else buf.ir_diagnostics())}
    return buf, anchor, reliability


def _execute(buf, ws, a):
    name = a.tool_name
    if name == "recall":
        ws.recall(a.view_id)
        return ws.views[a.view_id]
    if name == "dual_crop_zoom":
        return buf.dual_crop_zoom(a.bbox)
    if name == "read_pixels":
        return buf.read_pixels(a.bbox, a.mode or "ir")
    raise ValueError("unknown tool")


@contextmanager
def _locked(path):
    """Advisory writer lock released by the OS after interruption."""
    with path.open("a+b") as f:
        if os.name == "nt":
            import msvcrt
            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def _recover(stream):
    records = {}
    stream.seek(0)
    while True:
        start = stream.tell()
        line = stream.readline()
        if not line:
            break
        if not line.endswith(b"\n"):
            stream.truncate(start)
            break
        row = json.loads(line)
        key = row["checkpoint_key"]
        if key in records:
            raise ValueError("duplicate completed checkpoint")
        records[key] = row
    stream.seek(0, 2)
    return records


class ThermoHarness:
    def __init__(self, config: HarnessConfig, client):
        self.config, self.client = config, client

    async def run_episode(self, sample: SampleRecord, palette: str | None = None):
        cfg, palette = self.config, palette or "white_hot"
        if palette not in PALETTES:
            raise ValueError("invalid episode palette")
        if cfg.condition.startswith("thermoharness_v"):
            if sample.task_type == "grounding":
                if cfg.condition in ("thermoharness_v9", "thermoharness_v9_rgb"):
                    from .grounding_v9 import run_fusion_grounding_episode
                    return await run_fusion_grounding_episode(sample, cfg, self.client, palette)
                if cfg.condition != "thermoharness_v4":
                    from .grounding_v8 import run_recovery_grounding_episode
                    return await run_recovery_grounding_episode(sample, cfg, self.client, palette)
                from .grounding_v4 import run_grounding_episode
                return await run_grounding_episode(sample, cfg, self.client, palette)
            from .qa_v4 import run_qa_episode
            return await run_qa_episode(sample, cfg, self.client, palette)
        return await self._run_baseline(sample, cfg, palette)

    async def _run_baseline(self, sample, cfg, palette):
        start = time.perf_counter()
        buf, anchor, rel = await asyncio.to_thread(_setup, sample, cfg, palette)
        static = cfg.condition.startswith("static_")
        only = sample.modality_scope == "rgb_only"
        hs = ("Yes", "No") if sample.task_type == "yes_no" else ("target_present_match", "ambiguous_or_mismatch")
        fusion = ShaferEvidenceFusion(hs, cfg.fusion_mode, cfg.tau_px)
        ws = VisualWorkspace(buf, cfg.b_vis, cfg.b_tok, cfg.pruning)
        ws.add_view(anchor)
        ws.working["reliability"] = rel
        conditions = []
        if rel["w_rgb"] < .65:
            conditions.append("degraded_rgb")
        if THERMAL_LANGUAGE.search(sample.question+" "+sample.skill_type):
            conditions.append("thermal")
        if any(s in sample.question.lower() for s in ("glass", "reflect", "water", "gloss", "asphalt")):
            conditions.append("reflection")
        allowed = () if static else ("recall",) if only else VANILLA
        mass_keys = [*hs, "THETA"]
        step_limit = 1 if static else cfg.max_steps
        steps, done = [], []
        final = StepAction("abstain", rationale="step budget exhausted")
        vis_tokens = 0
        ids = ws.select_active(fusion.state)
        for turn in range(step_limit):
            images = [(i, buf.recall(i)) for i in ids]
            cost = sum(ws.views[i]["tokens_est"] for i in ids)
            vis_tokens += cost
            context = dict(sample_id=sample.sample_id, step=turn, question=sample.question,
                           condition=cfg.condition, modality_scope=sample.modality_scope,
                           task_type=sample.task_type, palette=palette, hypotheses=list(hs),
                           steps_remaining=step_limit-turn, focal_mass_keys=mass_keys,
                           action_examples=_action_examples(sample.task_type, allowed, ids[-1]),
                           action_format=(
                               "Examples show the JSON format. Choose your own answer, box, evidence and masses "
                               "from the displayed images. Omit unused fields. Evidence IDs belong in "
                               "cited_evidence_ids. Use only focal_mass_keys in focal_masses. "
                               "Use {} for a tool request with no new belief about a displayed view. "
                               "Otherwise assign total mass 1 to the last cited view's hypotheses. "
                               "Once you have enough evidence, answer within the remaining steps."),
                           guide_rules=[], sample_meta={
                               "synthetic":sample.dataset == "synthetic", "skill_type":sample.skill_type},
                           guide_md="",
                           working_md=ws.serialize_working_md(), executed_tools=done.copy(),
                           evidence_ledger={k: {"operator":v["operator"], "modality":v["modality"]}
                                            for k,v in ws.views.items()},
                           active_views=list(ids), allowed_tools={t:SYNTAX[t] for t in allowed})
            step = dict(active_views=list(ids), visual_tokens=cost, view_id=None, tool_output_meta={})
            finished = False
            try:
                a = StepAction.model_validate(await self.client.propose_step(context, images))
                step["action"] = a.model_dump()
                if a.action_type == "tool" and a.tool_name not in allowed:
                    raise ValueError("tool unavailable in this condition")
                if any(i not in ws.views for i in a.cited_evidence_ids):
                    raise ValueError("unknown citation")
                if a.focal_masses and cfg.fusion_mode != "verbal_confidence":
                    if a.focal_masses.keys() - mass_keys:
                        raise ValueError(f"focal_masses keys must come from {mass_keys}. "
                                         "Place view IDs in cited_evidence_ids.")
                    if not a.cited_evidence_ids:
                        raise ValueError("cite the view supporting focal_masses")
                    vid = a.cited_evidence_ids[-1]
                    v = ws.views[vid]
                    weights = {"rgb":rel["w_rgb"], "ir":rel.get("w_ir", 0)}
                    w = min(weights[m] for m in v["modality"].split("+"))
                    fusion.add_group(dict(v, group_id=vid, masses=a.focal_masses, w_mod=w,
                                          q_valid=v["valid_fraction"]))
                    v["discrimination"] = {h:abs(a.focal_masses.get(h, 0) -
                                                  a.focal_masses.get(hs[1-hs.index(h)], 0)) for h in hs}
                if a.action_type == "tool":
                    meta = await asyncio.to_thread(_execute, buf, ws, a)
                    if a.tool_name != "recall":
                        ws.add_view(meta)
                    done.append(a.tool_name)
                    step.update(view_id=meta["view_id"], tool_output_meta=meta.copy())
                    ws.working["decision"] = f"Acquired {meta['view_id']} via {a.tool_name}."
                else:
                    final, finished = a, True
                    ws.working["decision"] = json.dumps(dict(action=a.action_type, answer=a.answer_text,
                                                             box=a.answer_bbox, cites=a.cited_evidence_ids))
            except (ValueError, KeyError) as exc:
                step["feedback"] = str(exc)
                ws.working["decision"] = "Rejected action. " + str(exc)
            ids = ws.select_active(fusion.state)
            step.update(fusion_state=fusion.state, working_md=ws.serialize_working_md(),
                        next_active_views=list(ids))
            steps.append(step)
            if finished:
                break
        answered = final.action_type == "answer" and (
            final.answer_bbox is not None if sample.task_type == "grounding" else final.answer_text in ("Yes","No"))
        iou = box_iou(final.answer_bbox, sample.bbox_1000)
        correct = answered and (iou >= .5 if sample.task_type == "grounding"
                                else final.answer_text == sample.ground_truth_answer)
        thumbs = {}
        if cfg.save_thumbnails:
            for vid in buf.views:
                with Image.open(io.BytesIO(buf.recall(vid))) as im:
                    im.thumbnail((240, 240))
                    thumbs[vid] = base64.b64encode(png(im)).decode("ascii")
        confidence = final.verbal_confidence
        hypothesis = hs[0] if sample.task_type == "grounding" else final.answer_text
        if cfg.fusion_mode != "verbal_confidence":
            confidence = fusion.state["betp"].get(hypothesis, confidence)
        return dict(**sample.model_dump(), condition=cfg.condition, palette=palette, model=self.client.model,
                    conditions=conditions, guide_rules=[], steps=steps,
                    answered=answered, prediction=final.answer_text, answer_bbox=final.answer_bbox,
                    final_action=final.model_dump(), correct=correct, iou=iou, confidence=confidence,
                    fusion_state=fusion.state, executed_tools=done, guardrail_rejections=0,
                    **({"thermal_input_mode": "source_color" if buf.source_thermal is not None else "scalar"}
                       if not only and cfg.condition == "vanilla_vista" and cfg.vanilla_source_display else {}),
                    visual_tokens=vis_tokens, anchor_tokens=anchor["tokens_est"], view_thumbnails=thumbs,
                    latency_ms=(time.perf_counter()-start)*1000)

    async def run_batch(self, samples: list[SampleRecord], out_jsonl: Path | str, *,
                        resume=True, concurrency=8, palettes=("white_hot",)):
        if concurrency < 1 or not palettes or not set(palettes) <= set(PALETTES):
            raise ValueError("invalid batch options")
        path = Path(out_jsonl)
        path.parent.mkdir(parents=True, exist_ok=True)
        config_id = self.config.model_dump()
        versioned = self.config.condition.startswith("thermoharness_")
        if not versioned:
            del config_id["source_aware_thermal"]
        if self.config.condition != "vanilla_vista" or not self.config.vanilla_source_display:
            del config_id["vanilla_source_display"]
        version = "0.2.0"
        if versioned:
            package = Path(__file__).resolve().parent
            modules = [(source.name, hashlib.sha256(source.read_bytes()).hexdigest())
                       for source in sorted(package.glob("*.py"))]
            version = digest(self.config.condition.replace("_", "-"), modules)
        run_id = digest(version, config_id, self.client.model,
                        getattr(self.client, "base_url", ""), [])
        jobs = {}
        for s in samples:
            for p in palettes:
                key = digest(run_id, s.model_dump(), p)
                jobs[key] = (s,p)
        with _locked(path.with_name(path.name+".lock")), path.open("a+b") as stream:
            if not resume:
                stream.truncate(0)
            completed = _recover(stream)
            if any(row.get("run_id") != run_id for row in completed.values()):
                raise ValueError("checkpoint configuration differs; use another output path")
            pending = iter((k, s, p) for k,(s,p) in jobs.items() if k not in completed)
            async def worker():
                for key, sample, palette in pending:
                    row = await self.run_episode(sample, palette)
                    row.update(checkpoint_key=key, run_id=run_id)
                    stream.write((json.dumps(row, ensure_ascii=False, allow_nan=False,
                                             separators=(",", ":"))+"\n").encode())
                    stream.flush()
                    os.fsync(stream.fileno())
                    completed[key] = row
            workers = [asyncio.create_task(worker()) for _ in range(min(len(jobs), concurrency))]
            try:
                await asyncio.gather(*workers)
            finally:
                for task in workers:
                    task.cancel()
                await asyncio.gather(*workers, return_exceptions=True)
        return [completed[k] for k in jobs]
