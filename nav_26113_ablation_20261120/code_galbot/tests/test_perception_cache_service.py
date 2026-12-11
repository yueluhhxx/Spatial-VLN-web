"""Cache provenance is recorded before construction, without models or sockets."""
import io
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from spatialvln import perception, perception_service


class PerceptionCacheServiceTests(unittest.TestCase):
    def run_service(self, asset_root, cache_argument=None):
        received = []
        closed = []

        def model_factory(**kwargs):
            path = Path(kwargs["cache_path"])
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()
            return SimpleNamespace(backend={"descriptor": "fake-observation-model"},
                                   descriptor=SimpleNamespace(max_new_tokens=90),
                                   close=lambda: closed.append('model'))

        class FakeServer:
            def __init__(self, address, handler):
                self.handler = handler

            def serve_forever(self):
                handler = object.__new__(self.handler)
                handler.path = "/health"
                handler.reply = lambda status, data: received.append((status, data))
                handler.do_GET()

            def server_close(self):
                closed.append('server')

        argv = ["perception_service", "--device", "cpu"]
        if cache_argument is not None:
            argv.extend(["--cache-path", str(cache_argument)])
        with patch.object(sys, "argv", argv), \
                patch.dict(sys.modules, {"torch": SimpleNamespace(set_num_threads=lambda _: None)}), \
                patch.object(perception, "ASSET_ROOT", asset_root), \
                patch.object(perception, "SpatialPerception", side_effect=model_factory), \
                patch.object(perception_service, "ThreadingHTTPServer", FakeServer), \
                patch("sys.stdout", new_callable=io.StringIO):
            perception_service.main()
        self.assertEqual(closed, ['server', 'model'])
        self.assertEqual(received[0][0], 200)
        self.assertEqual(received[0][1]["max_new_tokens"], 90)
        self.assertEqual(received[0][1]["source_sha256"], perception_service.implementation_sha256())
        return received[0][1]

    def test_new_explicit_cache_reports_absent_before_model_creates_it(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cache = root / "run with spaces" / "perception.sqlite"
            health = self.run_service(root, cache)
            self.assertTrue(cache.exists())
            self.assertEqual(health["cache_path"], str(cache.resolve()))
            self.assertFalse(health["cache_existed_at_startup"])

    def test_existing_explicit_cache_reports_existing(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cache = root / "perception.sqlite"
            cache.touch()
            health = self.run_service(root, cache)
            self.assertTrue(health["cache_existed_at_startup"])

    def test_no_argument_preserves_shared_default_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            health = self.run_service(root)
            self.assertEqual(health["cache_path"], str(root / "cache/perception.sqlite"))
            self.assertFalse(health["cache_existed_at_startup"])


if __name__ == "__main__":
    unittest.main()
