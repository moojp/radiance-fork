import sys, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from radiance_client import snap_size, parse_size

CAPS = {"image_size_multiple": 32, "image_max_output_pixels": 1344 * 768}


class TestSize(unittest.TestCase):
    def test_parse(self):
        self.assertEqual(parse_size("1024x1024"), (1024, 1024))
        self.assertEqual(parse_size(" 1024 X 512 "), (1024, 512))
        with self.assertRaises(ValueError):
            parse_size("big")
        with self.assertRaises(ValueError):
            parse_size("1024")

    def test_snap_down_to_multiple(self):
        self.assertEqual(snap_size(1000, 1000, CAPS), (992, 992))

    def test_area_cap_keeps_aspect(self):
        self.assertEqual(snap_size(2048, 2048, CAPS), (992, 992))  # 984064 <= 1032192 px

    def test_wide_ratio(self):
        self.assertEqual(snap_size(2560, 640, CAPS), (2016, 480))  # 967680 px, about 4:1

    def test_tiny_side_rounds_up_to_one_grid_step(self):
        self.assertEqual(snap_size(16, 16, CAPS), (32, 32))

    def test_law_that_fits_no_grid_step_raises(self):
        with self.assertRaises(ValueError):
            snap_size(64, 64, {"image_size_multiple": 32, "image_max_output_pixels": 500})

    def test_auto(self):
        self.assertEqual(snap_size(0, 0, CAPS), (0, 0))  # 0 means "let the server choose"

    def test_missing_caps_pass_through(self):
        self.assertEqual(snap_size(1500, 1500, {}), (1500, 1500))


if __name__ == "__main__":
    unittest.main()