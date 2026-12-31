import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from contract_qa.cli import discover_documents, run_check


class DiscoverDocumentsTests(unittest.TestCase):
    def test_returns_only_pdf_files_in_stable_order(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            raw_dir = Path(directory)
            (raw_dir / "b.pdf").touch()
            (raw_dir / "a.PDF").touch()
            (raw_dir / "notes.txt").touch()
            (raw_dir / "nested").mkdir()
            (raw_dir / "nested" / "c.pdf").touch()

            self.assertEqual(
                [path.name for path in discover_documents(raw_dir)],
                ["a.PDF", "b.pdf"],
            )

    def test_missing_directory_returns_empty_list(self) -> None:
        self.assertEqual(discover_documents(Path("does-not-exist")), [])


class RunCheckTests(unittest.TestCase):
    def test_fresh_clone_without_processed_dir_passes(self) -> None:
        """全新 clone 里 data/processed 尚未由 parse 生成，不应把 check 判为失败。"""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ("data/raw", "docs", "src/contract_qa", "tests"):
                (root / name).mkdir(parents=True)
            register = root / "data" / "document-register.csv"
            register.write_text("doc_id,file_name,status\n", encoding="utf-8")

            output = io.StringIO()
            with (
                patch("contract_qa.cli.PROJECT_ROOT", root),
                patch("contract_qa.cli.REGISTER_PATH", register),
                redirect_stdout(output),
            ):
                code = run_check()

        self.assertEqual(code, 0)
        self.assertIn("未生成", output.getvalue())


if __name__ == "__main__":
    unittest.main()
