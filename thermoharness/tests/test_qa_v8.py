import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

from PIL import Image

from thermoharness.harness import ThermoHarness
from thermoharness.schemas import HarnessConfig, SampleRecord


class ModalityStepBudgetTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        root = Path(scratch.name)
        rgb, color_ir, scalar_ir = (root / name for name in ("rgb.png", "display.png", "signal.png"))
        Image.new("RGB", (110, 90), (50, 60, 70)).save(rgb)
        Image.new("RGB", (90, 110), (220, 35, 15)).save(color_ir)
        Image.new("L", (90, 110), 160).save(scalar_ir)
        self.color = SampleRecord("sample", "field", "scene", "Does the panel have a border?",
                                  str(rgb), str(color_ir), ground_truth_answer="Yes")
        self.rgb_only = self.color.model_copy(update={"modality_scope": "rgb_only"})
        self.scalar = self.color.model_copy(update={"ir_path": str(scalar_ir)})
        self.provisional = dict(observation="The panel edge is faint.", answer="No", confidence=.6,
                                focus="rgb", bbox=[100, 150, 350, 400])
        self.verification = dict(observation="The crop shows the border.", answer="Yes", confidence=.8)

    async def compare_with_v4(self, sample, cfg, v4_steps, *responses):
        current = SimpleNamespace(model="scripted", complete_json=AsyncMock(side_effect=responses))
        reference = SimpleNamespace(model="scripted", complete_json=AsyncMock(side_effect=responses))
        earlier = cfg.model_copy(update={"condition": "thermoharness_v4", "max_steps": v4_steps})
        trace = await ThermoHarness(cfg, current).run_episode(sample)
        expected = await ThermoHarness(earlier, reference).run_episode(sample)
        self.assertEqual(current.complete_json.await_args_list, reference.complete_json.await_args_list)
        self.assertEqual(trace["condition"], "thermoharness_v8")
        for field in ("steps", "final_action", "executed_tools", "visual_tokens", "anchor_tokens", "answered"):
            self.assertEqual(trace[field], expected[field], field)
        return trace

    async def test_rgb_and_colored_display_match_one_step_v4(self):
        cfg = HarnessConfig(condition="thermoharness_v8")
        for sample in (self.rgb_only, self.color):
            with self.subTest(scope=sample.modality_scope):
                trace = await self.compare_with_v4(sample, cfg, 1, self.provisional)
                self.assertEqual(len(trace["steps"]), 1)
                self.assertEqual(trace["executed_tools"], [])
                self.assertEqual(trace["prediction"], "No")

    async def test_scalar_keeps_v4_crop_and_total_step_limit(self):
        cfg = HarnessConfig(condition="thermoharness_v8")
        for limit in (1, 8):
            with self.subTest(max_steps=limit):
                trace = await self.compare_with_v4(self.scalar, cfg.model_copy(update={"max_steps": limit}),
                                                   limit, self.provisional, self.verification)
                self.assertEqual(trace["thermal_input_mode"], "scalar")
                self.assertEqual(trace["prediction"], "No" if limit == 1 else "Yes")

    async def test_colored_pair_remains_one_step_with_combined_preview_and_invalid_answer(self):
        cfg = HarnessConfig(condition="thermoharness_v8", b_vis=1, b_tok=2)
        invalid_answer = dict(self.provisional, answer="unknown")
        trace = await self.compare_with_v4(self.color, cfg, 1, invalid_answer)
        self.assertEqual(trace["thermal_input_mode"], "source_color")
        self.assertEqual(trace["steps"][0]["active_views"], ["e000"])
        self.assertIn("feedback", trace["steps"][0])
        self.assertFalse(trace["answered"])
        self.assertLessEqual(trace["visual_tokens"], cfg.b_tok)
