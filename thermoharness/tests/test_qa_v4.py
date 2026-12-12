import io
import json
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from thermoharness.qa_v4 import run_qa_episode
from thermoharness.schemas import HarnessConfig, SampleRecord


class BinaryClient:
    model = "scripted-qa"

    def __init__(self, *responses):
        self.responses = iter(responses)
        self.calls = []

    async def complete_json(self, instruction, prompt, images, schema, max_tokens):
        self.calls.append((instruction, json.loads(prompt), images, schema, max_tokens))
        return next(self.responses)


class BinaryReasoningTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        rgb = root / "visible.png"
        ir = root / "colored-thermal.png"
        Image.new("RGB", (100, 80), (50, 70, 40)).save(rgb)
        Image.new("RGB", (80, 100), (200, 50, 30)).save(ir)
        self.sample = SampleRecord("private-id", "private-dataset", "private-group", "Does the target have a border?",
                                   str(rgb), str(ir), ground_truth_answer="No", skill_type="private-skill")
        self.cfg = HarnessConfig(condition="thermoharness_v4")

    async def test_typed_prompt_uses_labeled_native_views(self):
        client = BinaryClient(dict(observation="The target has a continuous edge.", answer="Yes", confidence=.72))
        trace = await run_qa_episode(self.sample, self.cfg, client, "white_hot")
        instruction, prompt, views, schema, _ = client.calls[0]
        joined = instruction + json.dumps(prompt) + str([label for label, _ in views])
        self.assertNotIn("private-", joined)
        self.assertNotIn(self.sample.ir_path, joined)
        self.assertEqual(schema["properties"]["answer"]["enum"], ["Yes", "No"])
        self.assertEqual([label for label, _ in views], ["e000 visible RGB", "e001 thermal image"])
        with Image.open(io.BytesIO(views[-1][1])) as thermal:
            self.assertEqual(thermal.getpixel((3, 3)), (200, 50, 30))
        self.assertEqual(trace["thermal_input_mode"], "source_color")
        self.assertEqual(trace["prediction"], "Yes")
        self.assertFalse(trace["correct"])
        self.assertEqual(trace["visual_tokens"], trace["anchor_tokens"])

    async def test_requests_at_most_one_local_view(self):
        bbox = [100, 150, 460, 550]
        client = BinaryClient(dict(observation="The edge is faint.", answer="Yes", confidence=.53,
                                   focus="rgb", bbox=bbox),
                              dict(observation="The crop shows no closed border.", answer="No", confidence=.73,
                                   focus="rgb", bbox=bbox))
        trace = await run_qa_episode(self.sample, self.cfg, client, "white_hot")
        self.assertEqual(len(client.calls), 2)
        self.assertEqual([len(call[2]) for call in client.calls], [2, 3])
        self.assertEqual(trace["executed_tools"], ["read_pixels"])
        self.assertEqual(trace["steps"][0]["tool_output_meta"]["bbox"], bbox)
        self.assertEqual(trace["steps"][1]["active_views"], ["e000", "e001", "e002"])
        self.assertEqual(trace["final_action"]["cited_evidence_ids"], ["e000", "e001", "e002"])
        self.assertTrue(trace["correct"])

    async def test_rgb_only_and_fallback_on_invalid_verification(self):
        rgb_only = self.sample.model_copy(update={"modality_scope": "rgb_only", "ir_path": "unused-missing.png"})
        client = BinaryClient(dict(observation="The visible outline appears open.", answer="No", confidence=.60,
                                   focus="rgb", bbox=[100, 150, 460, 550]),
                              dict(observation="The visible crop is inconclusive.", answer="unknown", confidence=.70))
        trace = await run_qa_episode(rgb_only, self.cfg, client, "white_hot")
        self.assertNotIn("thermal_display", client.calls[0][1])
        self.assertEqual(len(client.calls[0][2]), 1)
        self.assertEqual(trace["prediction"], "No")
        self.assertEqual(trace["final_action"]["cited_evidence_ids"], ["e000"])
        self.assertIn("feedback", trace["steps"][-1])

    async def test_combined_preview_respects_a_single_view_and_token_budget(self):
        limited = self.cfg.model_copy(update={"b_vis": 1, "b_tok": 2})
        client = BinaryClient(dict(observation="The target has no border.", answer="No", confidence=.61))
        trace = await run_qa_episode(self.sample, limited, client, "white_hot")
        self.assertLessEqual(trace["visual_tokens"], 2)
        self.assertEqual(client.calls[0][2][0][0], "e000 RGB left, thermal right")
        self.assertTrue(trace["correct"])
