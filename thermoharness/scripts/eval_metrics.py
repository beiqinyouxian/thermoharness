"""Aggregate a checkpoint by condition, dataset and palette."""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from thermoharness.metrics import (compute_aurc, compute_ccc, compute_ece, compute_efficiency,
                                      compute_grounding_metrics, compute_qa_metrics, compute_rgbth_metrics)


def evaluate(records):
    groups = defaultdict(list)
    for r in records:
        groups[r["dataset"], r["condition"], r.get("run_id","")].append(r)
    result = {}
    for (dataset, condition, run), rows in sorted(groups.items()):
        panels = defaultdict(dict)
        for r in rows:
            p = r["palette"]
            if p in panels[r["sample_id"]]:
                raise ValueError("duplicate sample and palette within a run")
            panels[r["sample_id"]][p] = r
        summary = dict(CCC=compute_ccc(panels), palettes={})
        for p in sorted({r["palette"] for r in rows}):
            subset = [r for r in rows if r["palette"]==p]
            answers = [r for r in subset if r["answered"] and r.get("confidence_source") != "unestimated"]
            probs, outcomes = [r["confidence"] for r in answers], [r["correct"] for r in answers]
            s = dict(efficiency=compute_efficiency(subset), ECE=compute_ece(probs,outcomes) if answers else None,
                     AURC=compute_aurc(probs,outcomes) if answers else None, calibration_n=len(answers))
            qa = [r for r in subset if r["task_type"]=="yes_no"]
            ground = [r for r in subset if r["task_type"]=="grounding"]
            if qa:
                s["qa"] = compute_qa_metrics(qa)
            if ground:
                s["grounding"] = compute_grounding_metrics(ground)
            if dataset == "rgbth":
                s["rgbth"] = compute_rgbth_metrics(qa)
            summary["palettes"][p] = s
        result["/".join(filter(None, (dataset,condition,run)))] = summary
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("traces", nargs="+", type=Path)
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    rows = []
    for path in a.traces:
        with path.open(encoding="utf8") as f:
            rows.extend(json.loads(line) for line in f if line.strip())
    text = json.dumps(evaluate(rows), ensure_ascii=False, indent=2, allow_nan=False)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(text+"\n", encoding="utf8")
    else:
        print(text)


if __name__ == "__main__":
    main()
