import base64, json, sys, threading, unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from radiance_client import Client, RadianceError

SEEN: list[tuple[str, dict, bytes]] = []
REPLY: dict = {}


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):  # keep the test output clean
        pass

    def _body(self):
        n = int(self.headers.get("Content-Length") or 0)
        return self.rfile.read(n) if n else b""

    def do_GET(self):
        code, payload = REPLY.get(self.path.split("?")[0], (200, {"data": []}))
        raw = payload if isinstance(payload, bytes) else json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/" + ("octet-stream" if isinstance(payload, bytes) else "json"))
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_POST(self):
        body = self._body()
        SEEN.append((self.path, dict(self.headers), body))
        code, payload = REPLY.get(self.path, (200, {"ok": True}))
        raw = json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)


class Stub(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.srv = HTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=cls.srv.serve_forever, daemon=True).start()
        cls.url = f"http://127.0.0.1:{cls.srv.server_address[1]}"

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()
        cls.srv.server_close()

    def setUp(self):
        SEEN.clear(); REPLY.clear()
        self.c = Client(self.url)

    def test_json_post(self):
        REPLY["/v1/images/generations"] = (200, {"data": [{"b64_json": "YWJj"}]})
        out = self.c.post_json("/v1/images/generations", {"model": "m", "prompt": "p"})
        self.assertEqual(out["data"][0]["b64_json"], "YWJj")
        self.assertEqual(json.loads(SEEN[0][2]), {"model": "m", "prompt": "p"})
        self.assertEqual(SEEN[0][1]["Content-Type"], "application/json")

    def test_multipart_post(self):
        REPLY["/v1/images/edits"] = (200, {"data": [{"b64_json": "eA=="}]})
        self.c.post_form("/v1/images/edits", {"model": "m"},
                         [("image", ("a.png", b"\x89PNG bits", "image/png"))])
        headers = SEEN[0][1]["Content-Type"]
        self.assertTrue(headers.startswith("multipart/form-data"))
        self.assertIn(b'name="model"', SEEN[0][2])
        self.assertIn(b'name="image"; filename="a.png"', SEEN[0][2])
        self.assertIn(b"\x89PNG bits", SEEN[0][2])

    def test_error_body_becomes_radiance_error(self):
        REPLY["/v1/images/generations"] = (400, {"error": {"message": "size is too big",
                                                           "param": "size"}})
        with self.assertRaises(RadianceError) as cm:
            self.c.post_json("/v1/images/generations", {})
        self.assertIn("size is too big", str(cm.exception))
        self.assertEqual(cm.exception.param, "size")

    def test_error_without_an_error_field_keeps_text(self):
        REPLY["/v1/videos"] = (503, {"nope": True})
        with self.assertRaises(RadianceError) as cm:
            self.c.post_json("/v1/videos", {})
        self.assertIn("nope", str(cm.exception))
        self.assertEqual(cm.exception.status, 503)

    def test_error_that_is_not_json_keeps_text(self):
        REPLY["/v1/models"] = (502, b"upstream is down")
        with self.assertRaises(RadianceError) as cm:
            self.c.get_json("/v1/models")
        self.assertEqual(str(cm.exception), "upstream is down")
        self.assertEqual(cm.exception.status, 502)

    def test_error_that_is_json_but_not_an_object_keeps_text(self):
        REPLY["/v1/videos"] = (500, ["boom"])
        with self.assertRaises(RadianceError) as cm:
            self.c.post_json("/v1/videos", {})
        self.assertIn("boom", str(cm.exception))
        self.assertEqual(cm.exception.status, 500)

    def test_get_bytes(self):
        REPLY["/v1/videos/x/content"] = (200, b"MP4BYTES")
        self.assertEqual(self.c.get_bytes("/v1/videos/x/content"), b"MP4BYTES")

    def test_poll_until_done(self):
        REPLY["/v1/videos/j1"] = (200, {"status": "queued"})
        states = [{"status": "queued"}, {"status": "in_progress", "progress": 40},
                  {"status": "completed", "progress": 100}]

        def fetch():
            return states.pop(0) if states else {"status": "completed"}

        self.assertTrue(self.c.poll_job("/v1/videos/j1", fetch=fetch, timeout=5,
                                        interval=0.01).get("status") == "completed")

    def test_poll_fails_forward(self):
        with self.assertRaises(RadianceError):
            self.c.poll_job("/v1/videos/j2", fetch=lambda: {"status": "failed",
                                                            "error": {"message": "vram"}},
                            timeout=2, interval=0.01)

    def test_poll_times_out(self):
        with self.assertRaises(TimeoutError):
            self.c.poll_job("/v1/videos/j3", fetch=lambda: {"status": "queued"},
                            timeout=0.05, interval=0.01)

    def test_connection_refused_is_named(self):
        with self.assertRaises(RadianceError) as cm:
            Client("http://127.0.0.1:1").get_json("/v1/models")
        self.assertIn("cannot reach", str(cm.exception))

    def test_empty_server_url_is_named(self):
        with self.assertRaises(RadianceError) as cm:
            Client("  ").get_json("/v1/models")
        self.assertIn("server_url is empty", str(cm.exception))

    def test_models_reads_data(self):
        REPLY["/v1/models"] = (200, {"object": "list", "data": [{"id": "a"}, {"id": "b"}]})
        self.assertEqual([m["id"] for m in self.c.models()], ["a", "b"])

    def test_speech_bytes(self):
        REPLY["/v1/audio/speech"] = (200, {"x": 1})
        self.assertEqual(self.c.post_json_bytes("/v1/audio/speech", {"model": "m"}), b'{"x": 1}')

    def test_b64_images_helper(self):
        REPLY["/x"] = (200, {"data": [{"b64_json": base64.b64encode(b"img").decode()}]})
        out = self.c.post_json("/x", {})
        self.assertEqual(self.c.images_b64(out), [b"img"])


if __name__ == "__main__":
    unittest.main()