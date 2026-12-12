import base64
import io
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

from PIL import Image

from thermoharness.harness import ThermoHarness
from thermoharness.schemas import HarnessConfig, SampleRecord


class GroundingRecoveryTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "secret-filename.png"
        Image.linear_gradient("L").resize((128, 96)).convert("RGB").save(self.path)
        self.box = [45, 100, 555, 700]
        self.sample = SampleRecord("private-id", "sample", "group", "The chair by the window.",
                                   str(self.path), str(self.path), task_type="grounding", bbox_1000=self.box)

    async def episode(self, results, **options):
        cfg = HarnessConfig(condition="thermoharness_v8", save_thumbnails=True, **options)
        client = SimpleNamespace(model="scripted", complete_json=AsyncMock(side_effect=results))
        trace = await ThermoHarness(cfg, client).run_episode(self.sample)
        return trace, client.complete_json.await_args_list

    async def test_keep_valid_first_box_even_when_it_misses(self):
        trace, calls = await self.episode([{"bbox_2d": [0, 0, 15, 15]}])
        self.assertEqual(len(calls), 1)
        self.assertTrue(trace["answered"])
        self.assertFalse(trace["correct"])

    async def test_retry_only_with_second_step_and_dual_first_view(self):
        for options in ({"max_steps": 1}, {"b_vis": 1}, {"b_tok": 1}):
            with self.subTest(**options):
                trace, calls = await self.episode([{"bbox_2d": []}], **options)
                self.assertEqual(len(calls), 1)
                self.assertFalse(trace["answered"])

    async def test_recover_in_full_rgb_coordinates_with_independent_evidence(self):
        for first, rejections in (([], 0), ([5, 4, 3, 2], 1)):
            with self.subTest(first=first):
                trace, calls = await self.episode([{"bbox_2d": first}, {"bbox_2d": self.box}], b_tok=48)
                self.assertEqual(len(calls), 2)
                self.assertTrue(trace["correct"])
                self.assertEqual(trace["guardrail_rejections"], rejections)
                self.assertEqual(trace["final_action"]["cited_evidence_ids"], ["e002"])
                first_step, recovery = trace["steps"]
                self.assertEqual(first_step["next_active_views"], recovery["active_views"])
                [view] = recovery["grounding_views"]
                self.assertEqual(view["source_size"], [128, 96])
                self.assertGreater(view["display_size"][0], 128)
                self.assertLessEqual(view["tokens_est"], 48)
                self.assertEqual(trace["visual_tokens"], trace["anchor_tokens"] + view["tokens_est"])
                instruction, prompt, images, _ = calls[1].args
                self.assertNotIn("private-id", instruction + prompt)
                self.assertNotIn(str(self.box), prompt)
                self.assertEqual(len(images), 1)
                with Image.open(io.BytesIO(images[0][1])) as im:
                    self.assertEqual(list(im.size), view["display_size"])
                self.assertTrue(base64.b64decode(trace["view_thumbnails"]["e002"]).startswith(b"\x89PNG"))

    async def test_both_passes_can_abstain(self):
        trace, calls = await self.episode([{"bbox_2d": []}, {"bbox_2d": []}])
        self.assertEqual(len(calls), 2)
        self.assertFalse(trace["answered"])
        self.assertIsNone(trace["answer_bbox"])
