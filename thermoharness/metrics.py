"""Sample-weighted metrics. Abstentions contribute zero to unconditional accuracy."""

import math
import random
from collections import defaultdict
from itertools import combinations
from statistics import mean

from .schemas import PALETTES
from .workspace import box_iou


def avg(values):
    vals = list(values)
    return mean(vals) if vals else 0.


def quantile(values, p):
    if not values:
        return 0.
    s = sorted(values)
    rank = p*(len(s)-1)
    lo, hi = math.floor(rank), math.ceil(rank)
    return s[lo] + (rank-lo)*(s[hi]-s[lo])


def cluster_bootstrap_ci(values, group_ids, n_boot=500, seed=42):
    if len(values) != len(group_ids) or n_boot < 1:
        raise ValueError("invalid bootstrap inputs")
    groups = defaultdict(list)
    for g, x in zip(group_ids, values):
        groups[g].append(x)
    blocks = [(sum(v), len(v)) for _,v in sorted(groups.items())]
    if not blocks:
        return [None, None]
    rng = random.Random(seed)
    estimates = []
    for _ in range(n_boot):
        draw = rng.choices(blocks, k=len(blocks))
        estimates.append(sum(x for x,n in draw)/sum(n for x,n in draw))
    return [quantile(estimates,.025), quantile(estimates,.975)]


def compute_qa_metrics(records):
    n = len(records)
    answered = sum(bool(r["answered"]) for r in records)
    correct = sum(bool(r["answered"] and r["correct"]) for r in records)
    return dict(n=n, answered=answered, correct=correct, accuracy=correct/n if n else 0.,
                coverage=answered/n if n else 0., selective_accuracy=correct/answered if answered else 0.)


def _skill_scores(rows):
    blocks = defaultdict(list)
    for r in rows:
        blocks[(r["group_id"],r["entry_id"],r["skill_type"])].append(r["answered"] and r["correct"])
    return blocks


def _rgbth(rows):
    blocks = _skill_scores(rows)
    return dict(n=len(rows), blocks=len(blocks), QAcc=compute_qa_metrics(rows)["accuracy"],
                SAcc=avg(all(v) for v in blocks.values()))


def compute_rgbth_metrics(records):
    groups = sorted({r["skill_type"] for r in records})
    blocks = _skill_scores(records)
    return dict(**_rgbth(records),
                pair_812=_rgbth([r for r in records if r["modality_scope"]=="rgb_ir"]),
                rgb_only_1044=_rgbth([r for r in records if r["modality_scope"]=="rgb_only"]),
                per_skill_type={g:_rgbth([r for r in records if r["skill_type"]==g]) for g in groups},
                QAcc_ci95=cluster_bootstrap_ci([r["answered"] and r["correct"] for r in records],
                                               [r["group_id"] for r in records]),
                SAcc_ci95=cluster_bootstrap_ci([all(v) for v in blocks.values()], [k[0] for k in blocks]))


def compute_grounding_metrics(records):
    def score(rows):
        vals = [box_iou(r.get("answer_bbox"), r["bbox_1000"]) if r["answered"] else 0. for r in rows]
        return dict(n=len(vals), acc_at_05=avg(x>=.5 for x in vals), mean_iou=avg(vals),
                    acc_at_025=avg(x>=.25 for x in vals))
    return dict(**score(records), per_source={
        s:score([r for r in records if r["source"]==s]) for s in ("flir","m3fd","mfad")},
        per_scale_tag={s:score([r for r in records if r["scale_tag"]==s]) for s in ("small","normal","large")})


def consistent(rows):
    if not rows or any(not r["answered"] for r in rows):
        return False
    if rows[0]["task_type"] == "grounding":
        return all(box_iou(a["answer_bbox"], b["answer_bbox"]) >= .5 for a,b in combinations(rows,2))
    return len({r["prediction"] for r in rows}) == 1


def compute_ccc(records_by_sample_palette):
    panels = []
    incomplete = 0
    for panel in records_by_sample_palette.values():
        if isinstance(panel, dict):
            rows = list(panel.values())
        else:
            rows = list(panel)
        if len(rows) != 3 or {r["palette"] for r in rows} != set(PALETTES):
            incomplete += 1
            continue
        panels.append(rows)
    return dict(n=len(panels), incomplete=incomplete, CCC=avg(consistent(p) for p in panels),
                CCC_correct=avg(consistent(p) and all(r["correct"] for r in p) for p in panels))


def _pairs(probs, outcomes):
    if len(probs) != len(outcomes) or any(not math.isfinite(p) or not 0 <= p <= 1 for p in probs):
        raise ValueError("invalid confidence panel")
    if any(y not in (True,False) for y in outcomes):
        raise ValueError("outcomes must be binary")
    return list(zip(probs,outcomes))


def compute_ece(probs, outcomes, n_bins=10):
    if n_bins < 1:
        raise ValueError("positive bin count required")
    bins = defaultdict(list)
    for p,y in _pairs(probs,outcomes):
        bins[min(n_bins-1,int(p*n_bins))].append(p-y)
    return sum(abs(sum(b)) for b in bins.values())/len(probs) if probs else 0.


def compute_aurc(probs, outcomes):
    """Discrete risk–coverage AUC, averaging uniformly over orders within ties."""
    ties = defaultdict(list)
    for p,y in _pairs(probs,outcomes):
        ties[p].append(1-y)
    risks = []
    errors = count = 0
    for p in sorted(ties, reverse=True):
        block = ties[p]
        risk = avg(block)
        risks.extend((errors+i*risk)/(count+i) for i in range(1,len(block)+1))
        errors += sum(block)
        count += len(block)
    return avg(risks)


def compute_efficiency(records):
    vis = sum(r["visual_tokens"] for r in records)
    anchors = sum(r["anchor_tokens"] for r in records)
    lat = [r["latency_ms"] for r in records]
    return dict(mean_steps=avg(len(r["steps"]) for r in records),
                mean_tool_calls=avg(len(r["executed_tools"]) for r in records),
                mean_visual_tokens=avg(r["visual_tokens"] for r in records),
                rho_V=vis/anchors if anchors else 0., latency_p50_ms=quantile(lat,.5),
                latency_p95_ms=quantile(lat,.95),
                guardrail_rejections=sum(r["guardrail_rejections"] for r in records))
