import base64
import io
import tempfile
import unittest
from pathlib import Path

from PIL import Image, PngImagePlugin

from thermoharness.harness import ThermoHarness
from thermoharness.schemas import HarnessConfig, SampleRecord


class GroundingClient:
    model = "grounding-test"

    def __init__(self, response):
        self.response = response
        self.calls = []

    async def complete_json(self, instruction, prompt, images, schema, max_tokens):
        self.calls.append((instruction, prompt, images, schema, max_tokens))
        return self.response


class GroundingV4Tests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.rgb = self.root / "private-rgb-name.png"
        self.ir = self.root / "private-ir-name.png"
        meta = PngImagePlugin.PngInfo()
        meta.add_text("annotation", "private-image-metadata")
        Image.new("RGB", (1280, 720), (180, 100, 75)).save(self.rgb, pnginfo=meta)
        Image.new("RGB", (1280, 720), (30, 100, 200)).save(self.ir, pnginfo=meta)
        self.sample = SampleRecord(
            sample_id="private-sample-id", dataset="test", group_id="private-group-id",
            question='Locate the sign marked "EXIT".', rgb_path=str(self.rgb), ir_path=str(self.ir),
            task_type="grounding", bbox_1000=[101, 202, 303, 404],
            skill_type="private-skill", meta={"class_name": "private-label"},
        )

    async def test_separate_native_panels_and_private_prompt(self):
        client = GroundingClient({"bbox_2d": [101, 202, 303, 404]})
        cfg = HarnessConfig(condition="thermoharness_v4", save_thumbnails=True)
        harness = ThermoHarness(cfg, client)
        path = self.root / "trace.jsonl"
        [row] = await harness.run_batch([self.sample], path)
        self.assertEqual([row], await harness.run_batch([self.sample], path))
        [(instruction, prompt, images, schema, _)] = client.calls
        self.assertIn('Locate the sign marked \\"EXIT\\".', prompt)
        self.assertNotIn("private-", instruction + prompt + str(schema))
        self.assertNotIn("101", prompt)
        self.assertEqual([label for label, _ in images], ["RGB image", "Corresponding thermal image"])
        for (_, data), color in zip(images, [(180, 100, 75), (30, 100, 200)]):
            with Image.open(io.BytesIO(data)) as image:
                self.assertEqual(image.size, (1280, 720))
                self.assertEqual(image.getpixel((10, 10)), color)
                self.assertNotIn("annotation", image.info)
        self.assertEqual(row["answer_bbox"], [101, 202, 303, 404])
        self.assertEqual(row["iou"], 1)
        self.assertTrue(row["correct"])
        self.assertEqual(row["confidence_source"], "unestimated")
        self.assertEqual(row["steps"][0]["active_views"], ["e000", "e001"])
        self.assertEqual(row["final_action"]["cited_evidence_ids"], ["e000", "e001"])
        self.assertEqual(row["anchor_tokens"], row["visual_tokens"])
        for value in row["view_thumbnails"].values():
            self.assertTrue(base64.b64decode(value, validate=True).startswith(b"\x89PNG"))

    async def test_rgb_only_budget_and_malformed_response(self):
        client = GroundingClient({"bbox_2d": [303, 202, 101, 404]})
        cfg = HarnessConfig(condition="thermoharness_v4", b_vis=1, b_tok=48)
        sample = self.sample.model_copy(update={"modality_scope": "rgb_only", "ir_path": "absent.png"})
        row = await ThermoHarness(cfg, client).run_episode(sample)
        self.assertFalse(row["answered"])
        self.assertEqual(row["guardrail_rejections"], 1)
        self.assertIn("ordered bbox_2d", row["steps"][0]["feedback"])
        self.assertLessEqual(row["visual_tokens"], 48)
        self.assertEqual([label for label, _ in client.calls[0][2]], ["RGB image"])

    async def test_empty_box_preserves_abstention(self):
        client = GroundingClient({"bbox_2d": []})
        cfg = HarnessConfig(condition="thermoharness_v4")
        row = await ThermoHarness(cfg, client).run_episode(self.sample)
        self.assertIsNone(row["answer_bbox"])
        self.assertFalse(row["answered"])
        self.assertEqual(row["guardrail_rejections"], 0)

    async def test_minimum_vision_budgets_still_make_progress(self):
        for budget in (1, 2):
            with self.subTest(budget=budget):
                client = GroundingClient({"bbox_2d": []})
                cfg = HarnessConfig(condition="thermoharness_v4", b_tok=budget)
                row = await ThermoHarness(cfg, client).run_episode(self.sample)
                self.assertEqual(row["visual_tokens"], budget)
                self.assertEqual(len(client.calls[0][2]), budget)
