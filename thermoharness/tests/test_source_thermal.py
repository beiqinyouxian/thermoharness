"""Source-rendered and scalar thermal imagery expose different evidence."""
import io
import tempfile
import unittest
from pathlib import Path

from PIL import Image, ImageDraw

from thermoharness.tools import DualImageBuffer


class SourceThermalTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.rgb = self.root / "rgb.png"
        Image.new("RGB", (80, 40), "black").save(self.rgb)
        # PIL luminance of either color is 76. A scalar conversion loses this boundary.
        self.red = (255, 0, 0)
        self.green = (0, 130, 0)
        self.ir = self.root / "thermal.png"
        image = Image.new("RGB", (80, 40), self.red)
        draw = ImageDraw.Draw(image)
        draw.rectangle((40, 0, 79, 39), fill=self.green)
        draw.rectangle((70, 36, 79, 39), fill=(0, 0, 255))
        image.save(self.ir)

    def buffer(self, path=None, aware=True):
        return DualImageBuffer(self.rgb, path or self.ir, source_aware_thermal=aware)

    @staticmethod
    def display(buf, meta):
        with Image.open(io.BytesIO(buf.recall(meta["view_id"]))) as image:
            return image.convert("RGB")

    def test_anchor_crop_and_read_pixels_keep_source_color_and_legend(self):
        self.assertEqual(Image.new("RGB",(1,1),self.red).convert("L").getpixel((0,0)),
                         Image.new("RGB",(1,1),self.green).convert("L").getpixel((0,0)))
        buf = self.buffer()
        diag = buf.ir_diagnostics()
        self.assertEqual(diag["thermal_source"], "rendered_color_image")
        self.assertGreater(diag["w_ir"], 0)
        self.assertNotIn("p50", diag)
        meta = buf.anchor("dual")
        full = self.display(buf, meta)
        half = (full.width - 2) // 2
        self.assertAlmostEqual(half / full.height, 2, delta=.02)
        self.assertEqual(full.getpixel((half // 2, full.height // 2)), (0, 0, 0))
        self.assertEqual(full.getpixel((half + 2 + half // 4, full.height // 2)), self.red)
        self.assertEqual(full.getpixel((half + 2 + 3 * half // 4, full.height // 2)), self.green)
        self.assertEqual(full.getpixel((full.width-2, full.height-2)), (0, 0, 255))
        self.assertLessEqual(meta["tokens_est"], buf.token_budget)
        roi = [500, 0, 750, 500]
        crop = self.display(buf, buf.dual_crop_zoom(roi))
        self.assertEqual(crop.getpixel((3 * crop.width // 4, crop.height // 2)), self.green)
        pixels = buf.read_pixels(roi, "ir")
        self.assertEqual(pixels["unit"], "display_RGB_0_255")
        self.assertEqual(pixels["mean"], list(self.green))
        self.assertEqual(pixels["min"], pixels["max"])
        self.assertEqual(self.display(buf, pixels).getpixel((0,0)), self.green)
        self.assertEqual(buf.read_pixels(roi, "rgb")["mean"], [0., 0., 0.])

    def test_scalar_operations_require_a_scalar_input(self):
        buf = self.buffer()
        buf.anchor("ir")
        for f in (buf.render_window, buf.switch_colormap, buf.compose_overlay,
                  lambda: buf.probe_thermal_stats([100, 100, 600, 600])):
            with self.subTest(f=f), self.assertRaisesRegex(ValueError, "no native scalar"):
                f()
        legacy = self.buffer(aware=False)
        self.assertIsNone(legacy.source_thermal)
        original = self.display(legacy, legacy.anchor("ir"))
        self.assertEqual(original.getpixel((10,10)), original.getpixel((50,10)))
        self.assertIn("p50", legacy.ir_diagnostics())
        self.assertEqual(legacy.render_window()["operator"], "render_window")

    def test_scalar_and_near_grayscale_inputs_keep_legacy_bytes(self):
        for mode, value in (("RGB", (99, 101, 100)), ("L", 112), ("I;16", 49152)):
            with self.subTest(mode=mode):
                p = self.root / ("scalar-" + mode.replace(";","") + ".png")
                Image.new(mode, (24,32), value).save(p)
                old, new = self.buffer(p, False), self.buffer(p, True)
                self.assertIsNone(new.source_thermal)
                self.assertEqual(new.ir_diagnostics(), old.ir_diagnostics())
                for b in (new, old):
                    b.anchor("dual")
                    b.dual_crop_zoom([100, 100, 600, 600])
                for key in ("e000","e001"):
                    self.assertEqual(old.recall(key), new.recall(key))
                self.assertEqual(new.render_window()["operator"], "render_window")

    def test_palette_and_rgba_sources(self):
        for mode in ("P", "RGBA"):
            with self.subTest(mode=mode):
                path = self.root / ("source-" + mode + ".png")
                image = Image.new(mode, (40,20))
                if mode == "P":
                    image.putpalette([101,21,222] + [0] * 765)
                else:
                    image.paste((101,21,222,255), (0,0,40,20))
                image.save(path)
                buf = self.buffer(path)
                self.assertEqual(self.display(buf, buf.anchor("ir")).getpixel((0,0)), (101,21,222))


if __name__ == "__main__":
    unittest.main()
