import importlib
import sys
import types
import unittest


class ServerJobsTest(unittest.TestCase):
    def setUp(self) -> None:
        class HTTPException(Exception):
            def __init__(self, status_code: int, detail: str) -> None:
                super().__init__(detail)
                self.status_code = status_code
                self.detail = detail

        sys.modules.setdefault("fastapi", types.SimpleNamespace(HTTPException=HTTPException))
        sys.modules.setdefault("torch", types.SimpleNamespace(cuda=types.SimpleNamespace(empty_cache=lambda: None)))
        self.jobs = importlib.import_module("server.jobs")
        self.jobs.clear_model_cache()

    def tearDown(self) -> None:
        self.jobs.clear_model_cache()

    def test_cached_model_keeps_demucs_and_whisper_resident(self) -> None:
        demucs = object()
        whisper = object()

        self.assertIs(self.jobs.cached_model("demucs:best", lambda: demucs), demucs)
        self.assertIs(self.jobs.cached_model("whisper:large-v3", lambda: whisper), whisper)
        self.assertEqual(self.jobs.model_cache_keys(), ["demucs:best", "whisper:large-v3"])
        self.assertIs(self.jobs.cached_model("demucs:best", lambda: object()), demucs)


if __name__ == "__main__":
    unittest.main()
