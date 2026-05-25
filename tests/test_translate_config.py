import unittest
from unittest.mock import patch

from subber.config import _merge_translate


class TranslateConfigTest(unittest.TestCase):
    def test_api_defaults_derive_from_legacy_remote_and_model(self) -> None:
        cfg = _merge_translate({
            "remote": {"host": "10.0.0.2", "port": 9000},
            "model": {"alias": "my-model"},
            "server": {"ctx": 65536},
            "batch": {"stream": False},
        })

        self.assertEqual(cfg.api.base_url, "http://10.0.0.2:9000/v1")
        self.assertEqual(cfg.api.model, "my-model")
        self.assertEqual(cfg.api.ctx, 65536)
        self.assertFalse(cfg.api.stream)

    def test_api_section_overrides_legacy_fields(self) -> None:
        cfg = _merge_translate({
            "api": {
                "base_url": "http://provider.example/v1/",
                "model": "provider-model",
                "api_key": "secret",
                "stream": False,
                "ctx": 131072,
            },
            "remote": {"host": "10.0.0.2", "port": 9000},
            "model": {"alias": "legacy-model"},
        })

        self.assertEqual(cfg.api.base_url, "http://provider.example/v1")
        self.assertEqual(cfg.api.model, "provider-model")
        self.assertEqual(cfg.api.api_key, "secret")
        self.assertFalse(cfg.api.stream)
        self.assertEqual(cfg.api.ctx, 131072)

    def test_env_overrides_api_section(self) -> None:
        with patch.dict(
            "os.environ",
            {
                "TRANSLATE_API_BASE_URL": "http://env.example/v1",
                "TRANSLATE_API_MODEL": "env-model",
                "TRANSLATE_API_KEY": "env-key",
                "TRANSLATE_API_STREAM": "0",
                "TRANSLATE_API_CTX": "4096",
            },
        ):
            cfg = _merge_translate({
                "api": {
                    "base_url": "http://provider.example/v1",
                    "model": "provider-model",
                    "api_key": "secret",
                    "stream": True,
                    "ctx": 32768,
                }
            })

        self.assertEqual(cfg.api.base_url, "http://env.example/v1")
        self.assertEqual(cfg.api.model, "env-model")
        self.assertEqual(cfg.api.api_key, "env-key")
        self.assertFalse(cfg.api.stream)
        self.assertEqual(cfg.api.ctx, 4096)


if __name__ == "__main__":
    unittest.main()
