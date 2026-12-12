"""Budgeted working set backed by the episode's immutable PNG store."""

import json


def box_iou(a, b):
    if a is None or b is None:
        return 0.
    x, y, r, d = a
    u, v, s, t = b
    common = max(0, min(r, s)-max(x, u)) * max(0, min(d, t)-max(y, v))
    union = max(0, r-x)*max(0, d-y) + max(0, s-u)*max(0, t-v) - common
    return common / union if union else 0.


def _iou(a, b):
    return box_iou(a[2], b[2]) if a[:2] == b[:2] else 0.


class VisualWorkspace:
    def __init__(self, buffer, B_vis=3, B_tok=4096, strategy="full"):
        if min(B_vis, B_tok) < 1 or strategy not in {"full", "fifo", "recency", "no_pruning"}:
            raise ValueError("invalid workspace settings")
        self.buffer, self.B_vis, self.B_tok, self.strategy = buffer, B_vis, B_tok, strategy
        self.views, self.touch, self.working = {}, {}, {}
        self.tick = 0
        self.active_ids, self.fusion_state = (), {}
        self.requested = ""

    def add_view(self, meta, parents=None):
        vid = meta["view_id"]
        parents = meta.get("parents", [] if not self.views else ["e000"]) if parents is None else parents
        if vid in self.views or any(p not in self.views for p in parents):
            raise ValueError("invalid view DAG")
        if not self.views and (vid != "e000" or meta["tokens_est"] > self.B_tok):
            raise ValueError("first view must be an anchor within budget")
        self.tick += 1
        self.views[vid] = dict(meta, parents=list(parents), inserted=self.tick)
        self.touch[vid] = self.tick

    def recall(self, view_id):
        payload = self.buffer.recall(view_id)
        self.tick += 1
        self.touch[view_id] = self.tick
        self.requested = view_id
        return payload

    def utility(self, vid, selected=()):
        v, s = self.views[vid], self.fusion_state
        novelty = 1 - max((_iou(v["support"], self.views[i]["support"]) for i in selected), default=0.)
        info = 0.
        for h in s.get("unresolved", s.get("hypotheses", [])):
            demand = max(s.get("kappa", {}).get(h, 0), s.get("m_theta") or 0,
                         s["pl"].get(h, 1) - s["bel"].get(h, 0))
            gain = v.get("discrimination", {}).get(h, 0.)
            info = max(info, demand * gain)
        quality = v.get("valid_fraction", 1.) * v.get("q_reg", 1.)
        return (info + novelty + quality - v["tokens_est"] / self.B_tok) / 4

    def select_active(self, fusion_state=None):
        if fusion_state is not None:
            self.fusion_state = fusion_state
        selected = ["e000"]
        left = self.B_tok - self.views["e000"]["tokens_est"]
        while len(selected) < self.B_vis:
            pool = [v for v in self.views if v not in selected and self.views[v]["tokens_est"] <= left]
            if not pool:
                break
            def rank(v):
                if self.strategy == "full":
                    score = self.utility(v, selected)
                elif self.strategy == "recency":
                    score = self.touch[v]
                else:
                    score = self.views[v]["inserted"] * (-1 if self.strategy == "no_pruning" else 1)
                return v == self.requested, score, self.views[v]["inserted"]
            v = max(pool, key=rank)
            selected.append(v)
            left -= self.views[v]["tokens_est"]
        self.requested = ""
        self.active_ids = tuple(selected)
        return self.active_ids

    def serialize_working_md(self):
        s = self.fusion_state
        def compact(obj):
            return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))
        lines = ["# WORKING.md", "## A. Modality Reliability",
                 compact(self.working.get("reliability", {})),
                 "## B. Competing Hypotheses & Shafer State",
                 compact({k: s.get(k) for k in ("bel", "pl", "betp", "K_conflict", "m_theta")}),
                 "## C. Thermal Probe Evidence"]
        for vid, v in self.views.items():
            if "z" in v:
                lines.append(compact({k: v[k] for k in ("view_id", "z", "q", "tier", "unit", "bg_kind")}))
            elif v["operator"] == "read_pixels":
                lines.append(compact({k: v[k] for k in ("view_id", "mean", "min", "max")}))
        lines.append("## D. Active View Index")
        for vid in self.active_ids:
            v = self.views[vid]
            lines.append(compact({k: v[k] for k in ("view_id", "operator", "support", "parents", "tokens_est")}))
        lines.extend(["## E. Decision & Grounding", self.working.get("decision", "unresolved")])
        return "\n".join(lines)
