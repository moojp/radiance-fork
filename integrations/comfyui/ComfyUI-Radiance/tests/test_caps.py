import sys, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from radiance_client import caps_of

CARD_IMG = {"id": "qwen-image", "state": "cold", "capabilities": {
    "image_generation": True, "image_size_multiple": 32}}
CARD_BARE = {"id": "ltx-2.5", "state": "cold"}
CARD_NULL = {"id": "fasth3", "state": "failed", "capabilities": None}
CARDS = [CARD_IMG, CARD_BARE, CARD_NULL]


class TestCapsOf(unittest.TestCase):
    def test_listed_model_returns_its_capabilities(self):
        self.assertEqual(caps_of(CARDS, "qwen-image"),
                         {"image_generation": True, "image_size_multiple": 32})

    def test_card_without_capabilities_is_empty_not_none(self):
        # a model that has never loaded: listed, so every check is left to the server
        self.assertEqual(caps_of(CARDS, "ltx-2.5"), {})
        self.assertEqual(caps_of(CARDS, "fasth3"), {})

    def test_unlisted_model_is_none(self):
        self.assertIsNone(caps_of(CARDS, "nope"))
        self.assertIsNone(caps_of([], "qwen-image"))

    def test_result_is_a_copy(self):
        caps_of(CARDS, "qwen-image")["image_size_multiple"] = 1
        self.assertEqual(CARD_IMG["capabilities"]["image_size_multiple"], 32)


if __name__ == "__main__":
    unittest.main()
