"""Discounted conjunctive combination on a binary frame."""

import math
import re
from itertools import combinations
from typing import get_args

from .schemas import FusionMode

THERMAL_LANGUAGE = re.compile(
    r"therm|infrared|temperature|heat|hotter|colder|warmest|coldest|\bLWIR\b", re.I)


def probability(x):
    if type(x) not in (int, float) or not math.isfinite(x) or not 0 <= x <= 1:
        raise ValueError("expected probability")
    return x


class ShaferEvidenceFusion:
    def __init__(self, hypotheses=("Yes", "No"), mode="full_shafer", tau_px=4.0):
        self.hypotheses = tuple(hypotheses)
        if len(self.hypotheses) != 2 or len(set(self.hypotheses) | {"THETA"}) != 3:
            raise ValueError("expected two distinct named hypotheses")
        if mode not in get_args(FusionMode) or not math.isfinite(tau_px) or tau_px <= 0:
            raise ValueError("invalid fusion settings")
        self.mode, self.tau_px = mode, tau_px
        self.groups = {}

    def add_group(self, group):
        h, j = self.hypotheses
        m = group["masses"]
        if set(m) - {h, j, "THETA"} or abs(sum(map(probability, m.values())) - 1) > 1e-6:
            raise ValueError("invalid focal assignment for this frame")
        delta = group.get("reg_uncertainty_px", 0)
        if not math.isfinite(delta) or delta < 0:
            raise ValueError("invalid registration uncertainty")
        reg = math.exp(-delta / self.tau_px) if group.get("requires_registration") else 1.
        alpha = probability(group.get("w_mod", 1.)) * reg * probability(group.get("q_valid", 1.))
        if self.mode == "no_discount":
            alpha = 1.
        key = (group["lineage_group"], group["quantity"])
        if self.mode == "no_dedup":
            key = len(self.groups)
        a, b = (alpha * m.get(k, 0) / sum(m.values()) for k in (h, j))
        self.groups[key] = (group["group_id"], group["modality"], a, b, max(0., 1-a-b), alpha)
        return key

    def combine(self):
        h, j = self.hypotheses
        a, b, theta = 0., 0., 1.
        cross, ids = 0., []
        for _, _, u, v, t, _ in self.groups.values():
            a, b, theta = (a * (u+t) + theta*u, b * (v+t) + theta*v, theta*t)
        for left, right in combinations(self.groups.values(), 2):
            if {left[1], right[1]} == {"rgb", "ir"}:
                conflict = left[2]*right[3] + left[3]*right[2]
                if conflict > cross:
                    cross, ids = conflict, [left[0], right[0]]
        norm = a+b+theta
        total = norm <= 1e-9
        state = dict(mode=self.mode, hypotheses=list(self.hypotheses),
                     fusion_status="total_conflict" if total else "ok", total_conflict=total,
                     K_all=max(0., min(1., 1-norm)), K_conflict=cross,
                     kappa={h: cross, j: cross}, conflicting_group_ids=ids,
                     groups=[dict(group_id=r[0], modality=r[1], alpha=r[5]) for r in self.groups.values()],
                     bel={}, pl={}, betp={}, m_theta=None)
        if not total:
            a, b, theta = a/norm, b/norm, theta/norm
            state.update(bel={h:a, j:b}, pl={h:a+theta, j:b+theta},
                         betp={h:a+theta/2, j:b+theta/2}, m_theta=theta)
        return state

    @property
    def state(self):
        return self.combine()
