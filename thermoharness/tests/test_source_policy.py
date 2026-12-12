"""Model-visible actions for source-rendered heatmaps and checkpoint compatibility."""
import asyncio

from PIL import Image
from test_harness import Fixture
from thermoharness import HarnessConfig, MockVLMClient, ThermoHarness
from thermoharness.tools import digest


class RecordingClient(MockVLMClient):
    def __init__(self, actions):
        super().__init__({"*": actions})
        self.contexts = []
        self.anchors = []

    async def propose_step(self, context, images):
        self.contexts.append(context.copy())
        self.anchors.append(images[0][1])
        return await super().propose_step(context, images)


class SourcePolicyTests(Fixture):
    def setUp(self):
        super().setUp()
        source = self.root / "display.png"
        Image.new("RGB", (96, 64), (220, 60, 22)).save(source)
        self.sample = self.samples[0].model_copy(update={"ir_path":str(source)})

    def test_vanilla_original_color_is_opt_in(self):
        direct = dict(action_type="answer", answer_text="Yes", cited_evidence_ids=["e000"])
        anchors = []
        for use_color in (False, True):
            cfg = HarnessConfig(condition="vanilla_vista", vanilla_source_display=use_color)
            client = RecordingClient([direct])
            row = asyncio.run(ThermoHarness(cfg, client).run_episode(self.sample))
            self.assertEqual(row.get("thermal_input_mode"), "source_color" if use_color else None)
            self.assertNotIn("thermal_display", client.contexts[0])
            self.assertIn("action_examples", client.contexts[0])
            anchors.append(client.anchors[0])
        self.assertNotEqual(*anchors)

    def test_baseline_checkpoint_compatibility(self):
        direct = dict(action_type="answer", answer_text="Yes", cited_evidence_ids=["e000"])
        for condition in ("static_dual", "vanilla_vista"):
            with self.subTest(condition=condition):
                cfg = HarnessConfig(condition=condition, max_steps=1)
                client = RecordingClient([direct])
                harness = ThermoHarness(cfg, client)
                path = self.root / (condition + ".jsonl")
                row, = asyncio.run(harness.run_batch([self.sample], path))
                # Historical baseline identities included these defaults and an empty guide list.
                original = dict(condition=condition, max_steps=1, b_vis=3, b_tok=4096,
                                pruning="full", fusion_mode="full_shafer", tau_px=4.0, tau_k=.35,
                                tau_unc=.8, guardrail_enabled=True, save_thumbnails=False)
                self.assertEqual(row["run_id"], digest("0.2.0", original, client.model, "", []))
                resumed = asyncio.run(harness.run_batch([self.sample], path))
                self.assertEqual(resumed, [row])
                self.assertEqual(len(client.contexts), 1)

    def test_checkpoint_rejects_a_different_condition(self):
        path = self.root / "predictions.jsonl"
        client = MockVLMClient()
        default = ThermoHarness(HarnessConfig(), client)
        baseline = ThermoHarness(HarnessConfig(condition="static_dual"), client)
        asyncio.run(default.run_batch([self.sample], path))
        saved = path.read_bytes()
        with self.assertRaisesRegex(ValueError, "checkpoint configuration differs"):
            asyncio.run(baseline.run_batch([self.sample], path))
        self.assertEqual(path.read_bytes(), saved)
