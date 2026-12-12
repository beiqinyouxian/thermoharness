import asyncio
import io
import json
import pickle
import tempfile
import threading
import unittest
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from PIL import Image
from thermoharness import (HarnessConfig, MockVLMClient, OpenAIAsyncVLMClient,
                             StepAction, ThermoHarness)
from thermoharness.datasets import (DV_ROOT, SOURCES, generate_synthetic_suite, load_dv500,
                                       load_plain, load_rgbt_ground, load_rgbth_bench)
from thermoharness.fusion import ShaferEvidenceFusion
from thermoharness.metrics import compute_aurc, compute_ece, compute_rgbth_metrics
from thermoharness.schemas import CONDITIONS, PALETTES, STEP_ACTION_JSON_SCHEMA
from thermoharness.scripts.eval_metrics import evaluate
from thermoharness.scripts.export_html_report import export_html_report
from thermoharness.tools import DualImageBuffer, bbox_1000_to_px, tokens
from thermoharness.workspace import VisualWorkspace

ROI = [250,250,750,750]


class Fixture(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.samples = generate_synthetic_suite(root=self.root)

    def buffer(self):
        s = self.samples[0]
        return DualImageBuffer(s.rgb_path, s.ir_path)


class ToolTests(Fixture):
    def test_geometry(self):
        self.assertEqual(bbox_1000_to_px([-1,-45,2050,1001],80,100), (0,0,80,100))
        self.assertEqual(bbox_1000_to_px([999,999,1000,1000],80,100), (76,96,80,100))
        for bad in ([3], [10,50,20,50], [500,0,200,100], [1001,1,1200,900]):
            with self.assertRaises(ValueError):
                bbox_1000_to_px(bad,96,96)

    def test_views(self):
        b = self.buffer()
        b.anchor("dual")
        crop = b.dual_crop_zoom(ROI)
        self.assertEqual(crop["tokens_est"], tokens(crop["size"]))
        self.assertEqual(crop["modality"], "rgb+ir")
        group = None
        for mode in ("clahe","local_stretch","percentile_2_98"):
            for palette in PALETTES:
                m = b.render_window(ROI, mode, palette)
                self.assertEqual(m["lineage_group"], group or m["lineage_group"])
                group = m["lineage_group"]
                switched = b.switch_colormap(m["view_id"], palette)
                self.assertEqual(switched["lineage_group"], group)
                self.assertEqual(b.recall(m["view_id"]), b.recall(switched["view_id"]))
        for mode in ("alpha","ir_heat_on_rgb","rgb_edge_on_ir"):
            m = b.compose_overlay(ROI, mode)
            self.assertFalse(m["requires_registration"])
            self.assertIn("edge_correlation", m)
        self.assertLess(b.rgb_diagnostics()["w_rgb"], .65)
        self.assertIn("w_ir", b.ir_diagnostics())
        p = b.probe_thermal_stats(ROI)
        self.assertEqual(p["q"], 1)
        self.assertEqual(p["z"], 201-p["background"]["median"])
        self.assertEqual(p["unit"], "relative_z")
        same = b.probe_thermal_stats(ROI, ROI)
        self.assertEqual((same["z"], same["q"]), (0,.5))
        self.assertNotIn("q", b.read_pixels(ROI, "rgb"))
        self.assertEqual(b.read_pixels(ROI)["mean"], [201])
        with self.assertRaises(ValueError):
            b.probe_thermal_stats([0,0,1000,1000])

    def test_tiff_native_and_registration(self):
        path = self.root/"native.tiff"
        first = Image.new("I;16", (48,48), 12345)
        first.save(path, save_all=True, append_images=[Image.new("I;16",(48,48),25000)])
        b = DualImageBuffer(self.samples[0].rgb_path, path, use_tiff=True)
        self.assertEqual(b.probe_thermal_stats(ROI)["target"]["median"], 12345)
        self.assertLess(b.compose_overlay(ROI)["q_reg"], 1)
        m = b.render_window(ROI)
        self.assertEqual(b.switch_colormap(m["view_id"])["support"], m["support"])

    def test_schema_and_plain_pickle(self):
        a = StepAction.model_validate(dict(action_type="answer", focal_masses=[dict(hypothesis="Yes",mass=1)]))
        self.assertEqual(a.model_copy().focal_masses, {"Yes":1})
        self.assertFalse(STEP_ACTION_JSON_SCHEMA["additionalProperties"])
        for args in (dict(answer_bbox=[5,5,5,2]), dict(foo=True), dict(verbal_confidence=float("nan"))):
            with self.assertRaises(ValueError):
                StepAction.model_validate(dict(action_type="answer", **args))
        path = self.root/"test.pth"
        raw = pickle.dumps([["frame.jpg",{"width":50}]], protocol=2)
        path.write_bytes(raw)
        expected = load_plain(path)
        with zipfile.ZipFile(path,"w") as z:
            z.writestr("archive/data.pkl",raw)
        self.assertEqual(load_plain(path), expected)
        path.write_bytes(pickle.dumps(Path))
        with self.assertRaises(ValueError):
            load_plain(path)

    def test_focal_mass_roundoff(self):
        for mass in (.48, .52):
            with self.subTest(mass=mass):
                action = StepAction.model_validate(dict(action_type="answer", focal_masses={"Yes": mass, "THETA": mass}))
                self.assertEqual(action.focal_masses, {"Yes": .5, "THETA": .5})
        for masses in ({"Yes": .9}, {"Yes": 1.1}, {"Yes": 1.01, "No": -.01}, {"Yes": float("nan")}):
            with self.subTest(masses=masses), self.assertRaises(ValueError):
                StepAction.model_validate(dict(action_type="answer", focal_masses=masses))

    def test_model_bounding_boxes(self):
        cases = [([], None), ([.75, .25, .25, .75], ROI),
                 ([1010, 900, -10, 100], [0, 100, 1000, 900])]
        for name in ("bbox", "bg_bbox", "answer_bbox"):
            for value, expected in cases:
                with self.subTest(field=name, value=value):
                    action = StepAction.model_validate({"action_type": "answer", name: value})
                    self.assertEqual(getattr(action, name), expected)
        for invalid in ([0, 1, 2], [5, 8, 5, 2], [1100, 3, 1200, 8],
                        [False, 0, 8, 9], [0, 1, float("inf"), 4]):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                StepAction.model_validate(dict(action_type="answer", answer_bbox=invalid))


class FusionWorkspaceTests(Fixture):
    def test_fusion(self):
        a = dict(group_id="x", lineage_group="X", quantity="v", modality="rgb", masses={"Yes":1.}, w_mod=.5)
        baseline = ShaferEvidenceFusion()
        for mode, expected in [("full_shafer",.5),("no_dedup",.75),("no_discount",1.)]:
            f = ShaferEvidenceFusion(mode=mode)
            for _ in range(2):
                f.add_group(a)
            self.assertAlmostEqual(f.state["bel"]["Yes"], expected)
        baseline.add_group(dict(a,w_mod=1.))
        baseline.add_group(dict(a,group_id="y",lineage_group="Y",modality="ir",masses={"No":1},w_mod=1.))
        s = baseline.state
        self.assertTrue(s["total_conflict"])
        self.assertEqual(s["K_conflict"], 1.)
        self.assertEqual(s["betp"], {})
        self.assertEqual(s["conflicting_group_ids"], ["x","y"])

    def test_workspace(self):
        b = self.buffer()
        ws = VisualWorkspace(b, 3, 4096)
        ws.add_view(b.anchor("dual"))
        for i in range(4):
            ws.add_view(b.render_window([20*i,20*i,600,600]))
        active = ws.select_active(ShaferEvidenceFusion().state)
        self.assertEqual(active[0], "e000")
        self.assertEqual(len(active), 3)
        old = next(k for k in b.views if k not in active)
        self.assertEqual(ws.recall(old), b.views[old].data)
        self.assertIn(old, ws.select_active())
        for letter in "ABCDE":
            self.assertIn("## "+letter+".", ws.serialize_working_md())


class HarnessTests(Fixture):
    def test_vanilla_grounding_rejects_invalid_mass_keys_and_retries(self):
        hypotheses = ["target_present_match", "ambiguous_or_mismatch"]

        def first_tool(context):
            self.assertEqual(set(context["focal_mass_keys"]), set(hypotheses + ["THETA"]))
            examples = context["action_examples"]
            for kind in ("tool", "answer"):
                action = StepAction.model_validate(examples[kind])
                self.assertEqual(action.action_type, kind)
                self.assertTrue(set(action.focal_masses) <= set(context["focal_mass_keys"]))
            return dict(action_type="tool_call", tool_name="dual_crop_zoom", bbox=ROI, focal_masses={})

        answer = dict(action_type="answer", answer_text="rectangle", answer_bbox=ROI, cited_evidence_ids=["e001"])
        script = [first_tool, dict(answer, focal_masses={"e001": 1}),
                  dict(answer, focal_masses={hypotheses[0]: .8, "THETA": .2})]
        cfg = HarnessConfig(condition="vanilla_vista", max_steps=len(script))
        harness = ThermoHarness(cfg, MockVLMClient({"*": script}))
        row = asyncio.run(harness.run_episode(self.samples[2]))
        self.assertEqual(row["executed_tools"], ["dual_crop_zoom"])
        self.assertTrue(row["answered"], row["steps"])
        self.assertEqual(row["answer_bbox"], ROI)
        prior = ShaferEvidenceFusion(hypotheses).state
        for step in row["steps"][:2]:
            self.assertEqual(step["fusion_state"], prior)
        self.assertIn("feedback", row["steps"][1])
        self.assertGreater(row["fusion_state"]["bel"][hypotheses[0]], 0)

    def test_conditions(self):
        self.assertEqual(HarnessConfig().condition, "thermoharness_v9")
        self.assertEqual(set(CONDITIONS), {
            "static_rgb", "static_ir", "static_dual", "vanilla_vista", "thermoharness_v4", "thermoharness_v8",
            "thermoharness_v9", "thermoharness_v9_rgb", "thermoharness_v9_raw",
        })

        async def check():
            for mode in CONDITIONS:
                with self.subTest(condition=mode):
                    cfg = HarnessConfig(condition=mode)
                    h = ThermoHarness(cfg, MockVLMClient())
                    row = await h.run_episode(self.samples[0])
                    self.assertTrue(row["answered"], row["steps"])
                    self.assertEqual(row["condition"], mode)
                    expected = ["dual_crop_zoom", "read_pixels"] if mode == "vanilla_vista" else []
                    self.assertEqual(row["executed_tools"], expected)
                    control = await h.run_episode(self.samples[1])
                    self.assertEqual(control["executed_tools"], [])
                    self.assertEqual(control["final_action"]["cited_evidence_ids"], ["e000"])
                    self.assertEqual(control["steps"][0]["active_views"], ["e000"])
        asyncio.run(check())

    def test_batch_metrics_html(self):
        async def case():
            client = MockVLMClient()
            h = ThermoHarness(HarnessConfig(save_thumbnails=True),client)
            out = self.root/"rows.jsonl"
            rows = await h.run_batch(self.samples,out,palettes=PALETTES,concurrency=2)
            self.assertEqual(len(rows),12)
            n = client.calls
            with out.open("ab") as f:
                f.write(b'{"partial":')
            resumed = await h.run_batch(self.samples,out,palettes=PALETTES)
            self.assertEqual(client.calls,n)
            self.assertEqual(rows,resumed)
            self.assertEqual(len(out.read_text(encoding="utf8").splitlines()),12)
            result = next(iter(evaluate(rows).values()))
            self.assertEqual(result["CCC"]["CCC_correct"],1)
            self.assertEqual(result["palettes"]["white_hot"]["grounding"]["acc_at_05"],1)
            report = export_html_report(rows,self.root/"index.html").read_text(encoding="utf8")
            for term in (rows[0]["condition"], "data:image/png;base64,", "K_conflict", "<details>"):
                self.assertIn(term,report)
            with self.assertRaises(RuntimeError):
                client.train()
        asyncio.run(case())
        rows = [dict(group_id="g",entry_id="e",skill_type="s",modality_scope="rgb_ir",
                     answered=True,correct=x) for x in (True,False)]
        self.assertEqual(compute_rgbth_metrics(rows)["QAcc"],.5)
        self.assertEqual(compute_rgbth_metrics(rows)["SAcc"],0)
        self.assertAlmostEqual(compute_ece([.1,.9],[False,True]),.1)
        self.assertAlmostEqual(compute_aurc([.1,.9],[False,True]),.25)

    def test_stdlib_http_fallback(self):
        seen = []
        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                return
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                seen.append(body)
                if "guided_json" in body:
                    self.send_error(400,"unsupported guided_json")
                    return
                if len(seen)==2:
                    self.send_error(429)
                    return
                msg = 'Result follows\n```json\n{"action_type":"abstain"}\n```'
                response = json.dumps({"choices":[{"message":{"content":msg}}]}).encode()
                self.send_response(200)
                self.end_headers()
                self.wfile.write(response)
        server = ThreadingHTTPServer(("127.0.0.1",0),Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            async def case():
                client = OpenAIAsyncVLMClient("local",f"http://127.0.0.1:{server.server_port}/v1",use_sdk=False)
                image = io.BytesIO()
                Image.new("RGB",(8,8)).save(image,"PNG")
                for _ in range(2):
                    a = await client.propose_step({},[("e000",image.getvalue())])
                    self.assertEqual(a.action_type,"abstain")
                self.assertEqual(client.calls,4)
                self.assertFalse(client.guided)
                self.assertEqual(seen[-1]["response_format"],{"type":"json_object"})
            asyncio.run(case())
        finally:
            server.shutdown()
            server.server_close()
            thread.join()


@unittest.skipUnless(Path(DV_ROOT).is_dir(), "Ubuntu /mnt/data/dataset/DV-500 mount unavailable")
class UbuntuIntegration(unittest.TestCase):
    def inspect_sample(self,s):
        b = DualImageBuffer(s.rgb_path,s.ir_path)
        b.anchor("dual")
        for m in (b.dual_crop_zoom(ROI), b.compose_overlay(ROI), b.probe_thermal_stats(ROI)):
            self.assertGreater(m["tokens_est"],0)

    def test_dv_and_rgbth(self):
        dv = load_dv500()
        self.assertEqual(len(dv),500)
        self.inspect_sample(dv[0])
        self.inspect_sample(load_dv500(use_tiff=True,limit=1)[0])
        th = load_rgbth_bench()
        self.assertEqual(len({s.group_id for s in th}),29)
        self.assertEqual(len(th),1856)
        self.assertEqual(sum(s.modality_scope=="rgb_ir" for s in th),812)
        self.assertEqual(sum(s.modality_scope=="rgb_only" for s in th),1044)
        self.inspect_sample(next(s for s in th if s.modality_scope=="rgb_ir"))

    def test_ground(self):
        for split,n in [("test",10124),("val",2032),("train",26604)]:
            rows = load_rgbt_ground(split=split)
            self.assertEqual(len(rows),n)
            for s in rows:
                x,y,w,h = s.meta["xywh"]
                width,height = s.meta["width"],s.meta["height"]
                self.assertEqual(s.bbox_px,[x,y,x+w,y+h])
                self.assertTrue(0<=x<x+w<=width and 0<=y<y+h<=height)
                self.assertEqual(s.bbox_1000,[round(v*1000/k) for v,k in
                                               zip(s.bbox_px,(width,height,width,height))])
            for src in SOURCES:
                self.inspect_sample(next(s for s in rows if s.source==src))


if __name__ == "__main__":
    unittest.main()
