"""Portable trace inspector. Render untrusted annotations and model output as text."""

import argparse
import base64
import html
import json
from pathlib import Path


def esc(x):
    return html.escape(str(x), quote=True)


def pre(obj):
    value = obj if isinstance(obj,str) else json.dumps(obj, ensure_ascii=False, indent=2)
    return "<pre>"+esc(value)+"</pre>"


STYLE = """
:root{color-scheme:dark}*{box-sizing:border-box}body{font:16px/1.5 system-ui;background:#10151c;
color:#e5eaf0;margin:2rem auto;padding:0 1rem;max-width:1050px}article{background:#19212b;
padding:1.2rem;margin:1rem 0;border:1px solid #384857;border-radius:10px}
summary{cursor:pointer;padding:.4rem}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#121921;
padding:.8rem;border-radius:6px}input,select{font:inherit;padding:.4rem;margin-right:.7rem}
a{color:#8ed8ff}figure{display:inline-block;margin:.4rem}img{max-width:210px;max-height:160px}
.good{color:#8be4a8}.bad{color:#ffaba8}h2{font-size:1.12rem;margin:.3rem 0}
"""
SCRIPT = """
const search=document.querySelector('#search'), filter=document.querySelector('#result');
function refresh(){for(const c of document.querySelectorAll('article')){
c.hidden=!c.dataset.search.includes(search.value.toLowerCase())||
(filter.value!=='all'&&filter.value!==c.dataset.result)}}
search.oninput=refresh;filter.onchange=refresh;
"""


def _card(r):
    ok = "correct" if r["correct"] else "incorrect"
    search = " ".join(str(r[k]) for k in ("sample_id","question","dataset","condition","palette"))
    label = f"IoU {r['iou']:.3f}" if r["task_type"]=="grounding" else f"Acc {int(r['correct'])}"
    gt = r["bbox_1000"] if r["task_type"]=="grounding" else r["ground_truth_answer"]
    pred = r["answer_bbox"] if r["task_type"]=="grounding" else r["prediction"]
    parts = [f'<article data-search="{esc(search.lower())}" data-result="{ok}">',
             f'<small>{esc(r["sample_id"])} · {esc(r["condition"])} · {esc(r["palette"])}</small>',
             f'<h2>{esc(r["question"])}</h2>',
             f'<b class="{"good" if r["correct"] else "bad"}">{ok} · {esc(label)}</b>',
             f'<p>Reference {esc(gt)} &nbsp; Prediction {esc(pred if r["answered"] else "abstain")}</p>']
    thumbs = r.get("view_thumbnails", {})
    if thumbs:
        for vid, encoded in thumbs.items():
            if not base64.b64decode(encoded, validate=True).startswith(b"\x89PNG\r\n\x1a\n"):
                raise ValueError("expected PNG thumbnail")
            parts.append(f'<figure><img loading="lazy" alt="{esc(vid)}" src="data:image/png;base64,'
                         f'{esc(encoded)}"><figcaption>{esc(vid)}</figcaption></figure>')
    else:
        for k in ("rgb_path","ir_path"):
            if r.get(k):
                link = Path(r[k]).resolve().as_uri()
                parts.append(f'<a href="{esc(link)}">{esc(k)}</a> ')
    s = r["fusion_state"]
    parts.append(pre({k:s.get(k) for k in ("bel","pl","betp","K_conflict","fusion_status")}))
    for i, step in enumerate(r["steps"]):
        act = step.get("routed_action", step.get("action", {}))
        name = act.get("tool_name") or act.get("action_type","invalid")
        parts.extend([f'<details><summary>Turn {i} · {esc(name)}</summary>',
                      pre({k:v for k,v in step.items() if k!="working_md"}),
                      pre(step["working_md"]), "</details>"])
    return "".join(parts)+"</article>\n"


def export_html_report(records, out):
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf8") as f:
        f.write('<!doctype html><html lang="en"><meta charset="utf-8">'
                '<meta name="viewport" content="width=device-width,initial-scale=1">'
                '<title>thermoharness episodes</title><style>'+STYLE+'</style><main>'
                '<h1>thermoharness episodes</h1><input type="search" id="search" '
                'aria-label="Filter episodes" placeholder="Filter episodes">'
                '<select id="result" aria-label="Result"><option value="all">All results</option>'
                '<option>correct</option><option>incorrect</option></select>')
        for r in records:
            f.write(_card(r))
        f.write('</main><script>'+SCRIPT+'</script></html>')
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("traces", type=Path)
    p.add_argument("--out", required=True, type=Path)
    a = p.parse_args()
    with a.traces.open(encoding="utf8") as f:
        export_html_report((json.loads(line) for line in f if line.strip()), a.out)
