import unittest
from unittest.mock import patch

from subber.config import _merge_services


class ServicesConfigTest(unittest.TestCase):
    def test_audio_service_uses_services_section(self) -> None:
        cfg = _merge_services({
            "services": {
                "audio": {
                    "host": "10.0.0.8",
                    "port": 18082,
                    "prefer": False,
                    "require": False,
                }
            }
        })

        self.assertEqual(cfg.audio.host, "10.0.0.8")
        self.assertEqual(cfg.audio.port, 18082)
        self.assertFalse(cfg.audio.prefer)
        self.assertFalse(cfg.audio.require)

    def test_audio_service_falls_back_to_legacy_whisper_remote(self) -> None:
        cfg = _merge_services({
            "whisper": {
                "remote": {
                    "host": "10.0.0.9",
                    "port": 28082,
                    "prefer": True,
                    "require": False,
                }
            }
        })

        self.assertEqual(cfg.audio.host, "10.0.0.9")
        self.assertEqual(cfg.audio.port, 28082)
        self.assertTrue(cfg.audio.prefer)
        self.assertFalse(cfg.audio.require)

    def test_audio_service_env_overrides_yaml(self) -> None:
        with patch.dict(
            "os.environ",
            {
                "AUDIO_SERVICE_HOST": "env-host",
                "AUDIO_SERVICE_PORT": "38082",
                "AUDIO_SERVICE_PREFER": "0",
                "AUDIO_SERVICE_REQUIRE": "1",
            },
        ):
            cfg = _merge_services({
                "services": {
                    "audio": {
                        "host": "yaml-host",
                        "port": 18082,
                        "prefer": True,
                        "require": False,
                    }
                }
            })

        self.assertEqual(cfg.audio.host, "env-host")
        self.assertEqual(cfg.audio.port, 38082)
        self.assertFalse(cfg.audio.prefer)
        self.assertTrue(cfg.audio.require)


if __name__ == "__main__":
    unittest.main()
