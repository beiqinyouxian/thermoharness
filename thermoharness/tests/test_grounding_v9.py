import base64
import io
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from PIL import Image, ImageDraw, PngImagePlugin

from thermoharness import HarnessConfig, SampleRecord, ThermoHarness, grounding_v9
from thermoharness.tools import tokens


requires_cv = unittest.skipIf(grounding_v9.cv2 is None or grounding_v9.np is None, "OpenCV unavailable")


class FusionGroundingTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        rgb = Path(directory.name) / "private-visible.png"
        ir = Path(directory.name) / "private-thermal.png"
        metadata = PngImagePlugin.PngInfo()
        metadata.add_text("label", "private-description")
        frame = Image.new("RGB", (384, 288), (60, 80, 100))
        ImageDraw.Draw(frame).rectangle((80, 75, 190, 215), fill=(150, 170, 190))
        frame.save(rgb, pnginfo=metadata)
        heat = Image.new("L", frame.size, 45)
        ImageDraw.Draw(heat).rectangle((82, 75, 192, 215), fill=225)
        heat.save(ir)
        self.box = [105, 210, 450, 730]
        self.sample = SampleRecord("private-id", "test", "group", 'The blue "box".', str(rgb), str(ir),
                                   task_type="grounding", bbox_1000=self.box, meta={"private-key": 42})

    async def episode(self, condition="thermoharness_v9", sample=None, boxes=None, **options):
        cfg = HarnessConfig(condition=condition, **options)
        results = [{"bbox_2d": b} for b in (boxes or [self.box])]
        client = SimpleNamespace(model="scripted", complete_json=AsyncMock(side_effect=results))
        row = await ThermoHarness(cfg, client).run_episode(sample or self.sample)
        return row, client.complete_json.await_args_list

    @requires_cv
    def test_clipped_peak_disables_transfer(self):
        np = grounding_v9.np
        visible = np.random.default_rng(7).uniform(0, 255, (288, 384)).astype(np.float32)
        thermal = np.roll(visible, 8, axis=1)
        output, weight, shift = grounding_v9._register(visible, thermal)
        self.assertIs(output, thermal)
        self.assertEqual(weight, 0)
        self.assertEqual(shift, [0., 0.])

    @requires_cv
    async def test_fused_frame_keeps_rgb_geometry_and_trace(self):
        row, [call] = await self.episode(save_thumbnails=True, b_vis=1)
        instruction, prompt, [(label, data)], schema = call.args
        self.assertEqual(label, "RGB image")
        self.assertNotIn("private-", instruction + prompt + str(schema))
        self.assertNotIn(str(self.box), prompt)
        self.assertIn('The blue \\"box\\".', prompt)
        self.assertEqual(row["thermal_input_mode"], "scalar")
        self.assertEqual(row["grounding_route"], "fusion")
        self.assertEqual(row["iou"], 1)
        self.assertEqual(row["final_action"]["cited_evidence_ids"], ["e000"])
        [step] = row["steps"]
        [view] = step["grounding_views"]
        self.assertEqual(view["modality"], "rgb+ir")
        self.assertEqual(view["thermal_shift_px"], [-2, 0])
        self.assertEqual(view["source_size"], [384, 288])
        self.assertEqual(view["display_size"], [960, 720])
        with Image.open(io.BytesIO(data)) as image:
            self.assertEqual(list(image.size), view["display_size"])
            self.assertNotIn("label", image.info)
            self.assertEqual(tokens(image.size), row["visual_tokens"])
        self.assertEqual(row["visual_tokens"], row["anchor_tokens"])
        self.assertEqual(step["visual_tokens"], view["tokens_est"])
        with Image.open(io.BytesIO(base64.b64decode(row["view_thumbnails"]["e000"]))) as thumb:
            self.assertEqual(thumb.size, (240, 180))
        _, [control] = await self.episode("thermoharness_v9_rgb")
        self.assertEqual(control.args[1], prompt)
        self.assertNotEqual(data, control.args[2][0][1])

    async def test_rgb_control_never_opens_ir_and_preserves_original_sample(self):
        sample = self.sample.model_copy(update={"ir_path": "does-not-exist.png"})
        for backend in (grounding_v9.cv2, None):
            with self.subTest(opencv=backend is not None), patch.object(grounding_v9, "cv2", backend):
                row, [call] = await self.episode("thermoharness_v9_rgb", sample=sample)
                self.assertEqual({k: row[k] for k in sample.model_dump()}, sample.model_dump())
                self.assertEqual(row["grounding_route"], "rgb")
                self.assertNotIn("thermal_input_mode", row)
                self.assertEqual(len(call.args[2]), 1)
                with Image.open(io.BytesIO(call.args[2][0][1])) as image:
                    self.assertEqual(image.size, (960, 720))
                    self.assertEqual(image.getpixel((4, 4)), (60, 80, 100))
                    self.assertNotIn("label", image.info)

    @requires_cv
    async def test_threshold_mismatched_grids_and_minimum_budget(self):
        Image.new("RGB", (512, 1024), (120, 120, 120)).save(self.sample.rgb_path)
        Image.new("I;16", (256, 512), 50000).save(self.sample.ir_path)
        for budget in (1, 48, 4096):
            with self.subTest(budget=budget):
                row, [call] = await self.episode(b_tok=budget, b_vis=1)
                self.assertEqual(row["grounding_route"], "fusion")
                [view] = row["steps"][0]["grounding_views"]
                self.assertEqual(view["thermal_size"], [256, 512])
                self.assertEqual(view["registration_weight"], 0)
                with Image.open(io.BytesIO(call.args[2][0][1])) as image:
                    self.assertEqual(tokens(image.size), row["visual_tokens"])
                    self.assertLessEqual(row["visual_tokens"], budget)
                    self.assertEqual(image.getpixel((0, 0)), (120, 120, 120))
                    if budget == 4096:
                        self.assertEqual(image.size, (896, 1792))

    async def test_v8_fallback_preserves_source_colors_and_recovery(self):
        Image.new("RGB", (384, 288), (12, 78, 230)).save(self.sample.ir_path)
        row, [first, second] = await self.episode(boxes=[[], self.box])
        self.assertEqual(row["grounding_route"], "v8")
        self.assertEqual(row["condition"], "thermoharness_v9")
        self.assertEqual(row["thermal_input_mode"], "source_color")
        with Image.open(io.BytesIO(first.args[2][1][1])) as image:
            self.assertEqual(image.getpixel((4, 4)), (12, 78, 230))
        self.assertEqual(len(second.args[2]), 1)
        self.assertTrue(row["correct"])

    async def test_other_v8_fallbacks_and_raw_ablation(self):
        for update in ({"ir_path": None}, {"modality_scope": "rgb_only", "ir_path": "missing.png"}):
            row, [call] = await self.episode(sample=self.sample.model_copy(update=update))
            self.assertEqual(row["grounding_route"], "v8")
            self.assertEqual(len(call.args[2]), 1)
        with patch.object(grounding_v9, "cv2", None):
            row, [call] = await self.episode()
            self.assertEqual(row["grounding_route"], "v8")
            self.assertEqual(len(call.args[2]), 2)
        _, [raw] = await self.episode("thermoharness_v9_raw")
        self.assertEqual(len(raw.args[2]), 2)
        Image.new("RGB", (512, 1025), (40, 60, 80)).save(self.sample.rgb_path)
        row, [call] = await self.episode()
        self.assertEqual(row["grounding_route"], "v8")
        self.assertEqual(len(call.args[2]), 2)

    async def test_invalid_and_empty_boxes_abstain_with_one_view(self):
        for condition in ("thermoharness_v9", "thermoharness_v9_rgb"):
            for box, rejections in (([], 0), ([500, 10, 12, 20], 1)):
                with self.subTest(condition=condition, box=box):
                    row, [call] = await self.episode(condition, boxes=[box], b_tok=8, b_vis=1)
                    self.assertEqual(len(call.args[2]), 1)
                    self.assertFalse(row["answered"])
                    self.assertEqual(row["guardrail_rejections"], rejections)
                    self.assertEqual(row["view_thumbnails"], {})
