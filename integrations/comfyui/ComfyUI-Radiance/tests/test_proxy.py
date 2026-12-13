import sys, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from radiance_client import proxy_target


class TestProxyTarget(unittest.TestCase):
    def test_models_path(self):
        self.assertEqual(proxy_target("models", "http://127.0.0.1:8084"),
                         "http://127.0.0.1:8084/v1/models")

    def test_https_accepted(self):
        self.assertEqual(proxy_target("models", "https://radiance.example:8000"),
                         "https://radiance.example:8000/v1/models")

    def test_trailing_slashes_stripped(self):
        self.assertEqual(proxy_target("models", "http://host:8000///"),
                         "http://host:8000/v1/models")

    def test_loras_path_names_the_model(self):
        self.assertEqual(proxy_target("loras", "http://host:8000/", "qwen-image"),
                         "http://host:8000/v1/loras?model=qwen-image")

    def test_loras_model_is_url_encoded(self):
        self.assertEqual(proxy_target("loras", "http://host:8000", "a b/c&d=e?"),
                         "http://host:8000/v1/loras?model=a%20b%2Fc%26d%3De%3F")

    def test_loras_without_model_raises(self):
        for model in (None, "", "   "):
            with self.assertRaises(ValueError):
                proxy_target("loras", "http://host:8000", model)

    def test_bad_scheme_raises(self):
        for url in ("ftp://host:8000", "file:///etc/passwd", "host:8000", "javascript:alert(1)",
                    "//host:8000"):
            with self.assertRaises(ValueError, msg=url):
                proxy_target("models", url)

    def test_query_or_fragment_raises(self):
        # appended after a query or fragment, /v1/models would leave the path
        for url in ("http://host:8000/?x=", "http://host:8000#a", "http://host:8000/?"):
            with self.assertRaises(ValueError, msg=url):
                proxy_target("models", url)

    def test_empty_url_raises(self):
        for url in ("", "   ", None, "http://", "https:///"):
            with self.assertRaises(ValueError, msg=repr(url)):
                proxy_target("models", url)

    def test_unknown_kind_raises(self):
        for kind in ("", "chat", "videos", "../models"):
            with self.assertRaises(ValueError, msg=kind):
                proxy_target(kind, "http://host:8000", "m")


if __name__ == "__main__":
    unittest.main()
