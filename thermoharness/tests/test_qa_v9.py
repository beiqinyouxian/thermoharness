import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from PIL import Image

from thermoharness import HarnessConfig, SampleRecord, ThermoHarness, qa_v9
from thermoharness.tools import np, cv2


class FusionQATests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.rgb = Path(folder.name) / "visible.png"
        self.ir = self.rgb.with_name("display.png")
        Image.new("RGB", (256, 192), "grey").save(self.rgb)
        ramp = Image.new("RGB", (1, 192))
        for y in range(192):
            ramp.putpixel((0, y), (255, 220 - y, 0))
        ramp.resize((256, 192)).save(self.ir)
        self.pair = SampleRecord("example", "lab", "group", "Is the top hottest?", str(self.rgb), str(self.ir),
                                 ground_truth_answer="Yes")

    async def episode(self, sample, version="v9", **options):
        client = SimpleNamespace(model="fixture", complete_json=AsyncMock(
            return_value=dict(observation="Bright stripe", answer="Yes", confidence=.8)))
        config = HarnessConfig(condition="thermoharness_" + version, **options)
        row = await ThermoHarness(config, client).run_episode(sample)
        client.complete_json.assert_awaited_once()
        return row, client.complete_json.await_args

    async def test_rgb_control_cannot_read_thermal(self):
        self.ir.unlink()
        row, call = await self.episode(self.pair, "v9_rgb")
        self.assertEqual(row["modality_scope"], "rgb_ir")
        self.assertEqual(row["steps"][0]["view_sources"], ["rgb"])
        self.assertNotIn("thermal_input_mode", row)
        self.assertEqual(len(call.args[2]), 1)
        self.assertNotIn("display", json.loads(call.args[1]))

    async def test_unchanged_v8_inputs(self):
        Image.new("L", (40, 40), 123).save(self.ir)
        visible = self.pair.model_copy(update={"modality_scope": "rgb_only", "ir_path": "missing"})
        for sample in (self.pair, visible):
            v8, expected = await self.episode(sample, "v8")
            v9, actual = await self.episode(sample)
            self.assertEqual(actual, expected)
            self.assertEqual(v8["steps"], v9["steps"])

    async def test_raw_keeps_anchors_and_budget(self):
        raw, call = await self.episode(self.pair, "v9_raw")
        full, augmented = await self.episode(self.pair, save_thumbnails=True)
        self.assertEqual(call.args[2], augmented.args[2][:2])
        self.assertEqual(raw["steps"][0]["view_sources"], ["rgb", "ir"])
        self.assertEqual(len(full["view_thumbnails"]), len(augmented.args[2]))
        if cv2 is not None:
            self.assertEqual(full["steps"][0]["view_sources"], ["rgb", "ir", "fusion"])
            self.assertIn("original IR coordinates", augmented.args[2][2][0])
        for limit in (1, 2, 3):
            row, call = await self.episode(self.pair, b_vis=limit, b_tok=2)
            self.assertLessEqual(len(call.args[2]), min(limit, 2))
            self.assertLessEqual(row["visual_tokens"], 2)
            self.assertEqual(len(row["steps"][0]["view_sources"]), len(call.args[2]))

    async def test_metadata_and_reference_never_enter_evidence(self):
        question = "Is the thermal viewpoint shifted?"
        sample = self.pair.model_copy(update={"question": question})
        _, one = await self.episode(sample)
        _, two = await self.episode(sample.model_copy(update={
            "dataset": "different", "group_id": "xyz", "ground_truth_answer": "No",
            "skill_type": "secret", "entry_id": "abc", "sample_id": "second",
            "meta": {"answer": "No"}, "source": "secret",
        }))
        self.assertEqual(one, two)
        self.assertNotIn("secret", one.args[1])

    async def test_missing_cv_and_ambiguous_palette_skip_overlay(self):
        with patch.object(qa_v9, "cv2", None):
            _, call = await self.episode(self.pair)
            self.assertEqual(len(call.args[2]), 2)
        for color in ("green", "red"):
            Image.new("RGB", (256, 192), color).save(self.ir)
            _, call = await self.episode(self.pair)
            self.assertEqual(len(call.args[2]), 2)

    def test_claim_is_separate_from_alignment_preamble(self):
        self.assertEqual(qa_v9._task("Shift the map to align it. Is the wall coldest?"), "extremes")
        self.assertEqual(qa_v9._task("Should the map shift left?"), "geometry")
        self.assertEqual(qa_v9._task("Is there a scale bar?"), "palette")
        self.assertEqual(qa_v9._task("Do the two panels have equal temperatures?"), "comparison")
        self.assertEqual(qa_v9._task("Is the pipe consistent with a leak?"), "comparison")
        self.assertEqual(qa_v9._task("Is the lid nonuniform?"), "comparison")

    @unittest.skipIf(cv2 is None or np is None, "Optional OpenCV and NumPy")
    def test_overlay_maps_ir_to_visible_coordinates(self):
        image = np.zeros((120, 160, 3), np.uint8)
        signal = np.full((120, 160), 50., np.float32)
        signal[45:60, 60:75] = 100
        signal[65:80, 60:75] = 0
        result, label = qa_v9._extremes(Image.fromarray(image), image, signal,
                                        np.zeros(160, bool), (20, -5))
        self.assertIn("RGB", label)
        self.assertEqual(result.getpixel((85, 50)), (255, 20, 20))
        self.assertEqual(result.getpixel((85, 70)), (0, 196, 255))
        self.assertEqual(result.getpixel((65, 50)), (0, 0, 0))

    @unittest.skipIf(cv2 is None or np is None, "Optional OpenCV and NumPy")
    def test_signed_registration_and_constant_guard(self):
        grid = np.random.default_rng(47).normal(size=(120, 140)).astype(np.float32)
        target = np.roll(grid, (6, -4), axis=(0, 1))
        dx, dy, score, _ = qa_v9._translation(grid, target)
        self.assertEqual((dx, dy), (-4, 6))
        self.assertGreater(score, .99)
        self.assertEqual(qa_v9._translation(grid * 0, target)[2], 0.)

    @unittest.skipIf(cv2 is None or np is None, "Optional OpenCV and NumPy")
    def test_detect_separate_scale(self):
        image = np.full((200, 160, 3), (100, 0, 125), np.uint8)
        self.assertFalse(qa_v9._scale_columns(image).any())
        level = np.arange(200, dtype=np.float32)[:, None]
        image[:, -8:-3, 0] = 255 - 1.25 * level
        image[:, -8:-3, 1] = 255 - 1.25 * level
        image[:, -8:-3, 2] = 0
        np.testing.assert_array_equal(np.flatnonzero(qa_v9._scale_columns(image)), np.arange(152, 157))
