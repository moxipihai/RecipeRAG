import json
import os
import unittest
from unittest.mock import patch, MagicMock
from pathlib import Path
from tempfile import TemporaryDirectory

from src import config
from scripts import server


class WindowsTests(unittest.TestCase):
    def test_env_has_priority(self):
        with (
            patch.dict(os.environ, {"DEEPSEEK_API_KEY": "test-value"}),
            patch.object(config, "windows_key") as saved,
        ):
            self.assertEqual(config.local_key(), "test-value")
            saved.assert_not_called()

    def test_fallback(self):
        with (
            patch.dict(os.environ, {"DEEPSEEK_API_KEY": ""}),
            patch.object(config, "windows_key", return_value="test"),
        ):
            self.assertEqual(config.local_key(), "test")

    def test_foreign_process_is_never_stopped(self):
        with (
            TemporaryDirectory() as temp,
            patch.object(server, "STATE", Path(temp) / "server.json"),
            patch.object(server.psutil, "Process") as create,
        ):
            process = create.return_value
            process.create_time.return_value = 123
            process.cmdline.return_value = ["python", "other.py"]
            server.STATE.write_text(json.dumps({"pid": 11, "created": 123}))
            server.stop()
            process.terminate.assert_not_called()
            process.cmdline.return_value = ["python", *server.ARGS]
            process.cwd.return_value = str(server.ROOT)
            process.create_time.return_value = 124
            self.assertIsNone(server.managed())

    def test_repeated_start(self):
        with (
            patch.object(server, "managed", return_value=MagicMock()),
            patch.object(server, "listening", return_value=True),
            patch.object(server, "healthy", return_value=True),
            patch.object(server.subprocess, "Popen") as spawn,
        ):
            server.start()
            spawn.assert_not_called()
