import io, sys, unittest, wave
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from radiance_client import (audio_from_wav, image_tensor_from_png, mask_png,
                           png_from_image_tensor, rgba_png)

import numpy as np
from PIL import Image


def _np(x):
    """The converters return torch tensors inside ComfyUI and numpy arrays without torch."""
    return x.numpy() if hasattr(x, "numpy") else np.asarray(x)


class T(unittest.TestCase):
    def test_png_roundtrip_clamps(self):
        # ComfyUI IMAGE is [B, H, W, C] float 0..1; out of range must clamp, not wrap.
        img = np.array([[[[-0.5] * 3, [0.25] * 3], [[1.0] * 3, [2.0] * 3]]], dtype=np.float32)
        raw = png_from_image_tensor(img)
        self.assertTrue(raw.startswith(b"\x89PNG"))
        back = _np(image_tensor_from_png(raw))
        self.assertEqual(back.shape, (1, 2, 2, 3))
        self.assertEqual(back.dtype, np.float32)
        self.assertAlmostEqual(float(back[0, 0, 0, 0]), 0.0, places=3)
        self.assertAlmostEqual(float(back[0, 0, 1, 0]), 64 / 255, places=3)
        self.assertAlmostEqual(float(back[0, 1, 1, 0]), 1.0, places=3)

    def test_batch_takes_the_first_frame(self):
        img = np.zeros((3, 4, 5, 3), dtype=np.float32)
        self.assertEqual(_np(image_tensor_from_png(png_from_image_tensor(img))).shape,
                         (1, 4, 5, 3))

    def test_single_channel_becomes_rgb(self):
        img = np.full((1, 2, 2, 1), 0.5, dtype=np.float32)
        im = Image.open(io.BytesIO(png_from_image_tensor(img)))
        self.assertEqual(im.mode, "RGB")

    def test_transparent_png_composites_on_white(self):
        buf = io.BytesIO()
        Image.new("RGBA", (2, 2), (0, 0, 0, 0)).save(buf, format="PNG")
        back = _np(image_tensor_from_png(buf.getvalue()))
        self.assertAlmostEqual(float(back.min()), 1.0, places=3)

    def test_mask_alpha_is_inverted(self):
        # ComfyUI: 1 = repaint. Radiance: repaint where transparent (alpha 0).
        mask = np.array([[[1.0, 0.0]]], dtype=np.float32)  # [1, 1, 2]
        im = Image.open(io.BytesIO(mask_png(mask)))
        self.assertEqual(im.mode, "RGBA")
        self.assertEqual([im.getpixel((x, 0))[3] for x in range(2)], [0, 255])

    def test_mask_resized_to_the_reference(self):
        mask = np.zeros((1, 4, 4), dtype=np.float32)
        self.assertEqual(Image.open(io.BytesIO(mask_png(mask, size=(8, 6)))).size, (8, 6))

    def test_rgba_png_keeps_the_fourth_channel(self):
        img = np.zeros((1, 2, 2, 4), dtype=np.float32)
        img[0, ..., 3] = 0.5
        im = Image.open(io.BytesIO(rgba_png(img)))
        self.assertEqual(im.mode, "RGBA")
        self.assertEqual(im.getpixel((0, 0))[3], 128)

    def test_rgba_png_with_mask_inverts_it(self):
        # LoadImage outputs mask = 1 - alpha; the shape routes want alpha back.
        img = np.full((1, 2, 2, 3), 0.25, dtype=np.float32)
        mask = np.array([[[1.0, 0.0], [0.0, 1.0]]], dtype=np.float32)
        im = Image.open(io.BytesIO(rgba_png(img, mask)))
        self.assertEqual(im.mode, "RGBA")
        self.assertEqual([im.getpixel((x, y))[3] for x, y in ((0, 0), (1, 0), (0, 1), (1, 1))],
                         [0, 255, 255, 0])
        self.assertEqual(im.getpixel((0, 0))[:3], (64, 64, 64))

    def test_rgba_png_resizes_the_mask_to_the_picture(self):
        img = np.zeros((1, 2, 3, 3), dtype=np.float32)
        mask = np.zeros((1, 4, 6), dtype=np.float32)
        im = Image.open(io.BytesIO(rgba_png(img, mask)))
        self.assertEqual(im.size, (3, 2))

    def test_rgba_png_without_mask_is_opaque(self):
        img = np.full((1, 2, 2, 3), 0.5, dtype=np.float32)
        im = Image.open(io.BytesIO(rgba_png(img)))
        self.assertEqual(im.getpixel((0, 0))[3], 255)

    def test_stereo_wav_from_server(self):
        pcm = np.zeros((480, 2), dtype="<i2")  # [N, C]: interleaved, as a WAV stores it
        pcm[10, 0] = 16384
        buf = io.BytesIO()
        with wave.open(buf, "wb") as w:
            w.setnchannels(2); w.setsampwidth(2); w.setframerate(48000)
            w.writeframes(pcm.tobytes())
        back = audio_from_wav(buf.getvalue())
        wf = _np(back["waveform"])
        self.assertEqual(back["sample_rate"], 48000)
        self.assertEqual(wf.shape, (1, 2, 480))
        self.assertAlmostEqual(float(wf[0, 0, 10]), 0.5, places=3)
        self.assertEqual(float(wf[0, 1, 10]), 0.0)

    def test_mono_wav_from_server(self):
        buf = io.BytesIO()
        with wave.open(buf, "wb") as w:
            w.setnchannels(1); w.setsampwidth(2); w.setframerate(24000)
            w.writeframes(np.array([0, 16384, -16384], dtype="<i2").tobytes())
        back = audio_from_wav(buf.getvalue())
        self.assertEqual(_np(back["waveform"]).shape, (1, 1, 3))
        self.assertEqual(back["sample_rate"], 24000)


if __name__ == "__main__":
    unittest.main()
