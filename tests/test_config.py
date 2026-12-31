"""config 的 .env 解析与配置校验测试。"""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

from contract_qa.config import ConfigError, get_settings, load_env


class LoadEnvFileTest(unittest.TestCase):
    def setUp(self):
        self._managed = [
            "DOTENV_TEST_A",
            "DOTENV_TEST_B",
            "DOTENV_TEST_C",
            "DOTENV_TEST_MULTI",
            "DOTENV_TEST_DUP",
            "DOTENV_TEST_EXISTING",
            "DOTENV_TEST_BAD_KEY",
        ]
        self._old = {key: os.environ.get(key) for key in self._managed}
        for key in self._managed:
            os.environ.pop(key, None)

    def tearDown(self):
        for key, value in self._old.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value

    def test_full_file_uses_dotenv_syntax(self):
        with tempfile.TemporaryDirectory() as tmp:
            env = Path(tmp) / ".env"
            env.write_text(
                "export DOTENV_TEST_A=1\n"
                'DOTENV_TEST_B="x y # not comment"\n'
                "DOTENV_TEST_C=v  # note\n"
                'DOTENV_TEST_MULTI="line1\\nline2"\n'
                "BAD LINE\n",
                encoding="utf-8",
            )
            values = load_env(env)
        self.assertEqual(
            values,
            {
                "DOTENV_TEST_A": "1",
                "DOTENV_TEST_B": "x y # not comment",
                "DOTENV_TEST_C": "v",
                "DOTENV_TEST_MULTI": "line1\nline2",
            },
        )
        self.assertEqual(os.environ["DOTENV_TEST_B"], "x y # not comment")

    def test_duplicate_key_last_value_wins_in_file_and_environment(self):
        with tempfile.TemporaryDirectory() as tmp:
            env = Path(tmp) / ".env"
            env.write_text("DOTENV_TEST_DUP=first\nDOTENV_TEST_DUP=second\n", encoding="utf-8")
            values = load_env(env)
        self.assertEqual(values, {"DOTENV_TEST_DUP": "second"})
        self.assertEqual(os.environ["DOTENV_TEST_DUP"], "second")

    def test_existing_environment_variable_is_not_overridden(self):
        os.environ["DOTENV_TEST_EXISTING"] = "from-env"
        with tempfile.TemporaryDirectory() as tmp:
            env = Path(tmp) / ".env"
            env.write_text("DOTENV_TEST_EXISTING=from-file\n", encoding="utf-8")
            values = load_env(env)
        self.assertEqual(values["DOTENV_TEST_EXISTING"], "from-file")
        self.assertEqual(os.environ["DOTENV_TEST_EXISTING"], "from-env")

    def test_parsed_key_with_illegal_characters_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            env = Path(tmp) / ".env"
            env.write_text("BAD.KEY=value\n", encoding="utf-8")
            with self.assertRaises(ConfigError):
                load_env(env)

    def test_missing_file_returns_empty(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(load_env(Path(tmp) / "nope.env"), {})


class EnvFloatTest(unittest.TestCase):
    def setUp(self):
        self._old = os.environ.get("BM25_WEIGHT")

    def tearDown(self):
        if self._old is None:
            os.environ.pop("BM25_WEIGHT", None)
        else:
            os.environ["BM25_WEIGHT"] = self._old

    def test_weight_read_from_env(self):
        os.environ["BM25_WEIGHT"] = "0.7"
        self.assertEqual(get_settings().bm25_weight, 0.7)

    def test_bad_weight_raises_config_error(self):
        os.environ["BM25_WEIGHT"] = "abc"
        with self.assertRaises(ConfigError):
            get_settings()

    def test_negative_weight_raises(self):
        os.environ["BM25_WEIGHT"] = "-1"
        with self.assertRaises(ConfigError):
            get_settings()


if __name__ == "__main__":
    unittest.main()
