import os
import tempfile
import unittest
from pathlib import Path

from src.env import load_env_file


class EnvTests(unittest.TestCase):
    def test_load_env_file(self):
        with tempfile.TemporaryDirectory() as directory:
            env_path = Path(directory) / ".env"
            env_path.write_text(
                "TEST_APP_SETTING=loaded\n# ignored\n",
                encoding="utf-8",
            )
            previous = os.environ.pop("TEST_APP_SETTING", None)
            try:
                load_env_file(env_path)
                self.assertEqual(
                    os.environ.get("TEST_APP_SETTING"),
                    "loaded",
                )
            finally:
                os.environ.pop("TEST_APP_SETTING", None)
                if previous is not None:
                    os.environ["TEST_APP_SETTING"] = previous


if __name__ == "__main__":
    unittest.main()
