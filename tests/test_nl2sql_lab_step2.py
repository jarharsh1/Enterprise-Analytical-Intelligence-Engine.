"""Offline regression checks for the completed NL2SQL Lab Step 1–2 cells.

Mocks isolate the notebook from the network and database. These checks do not
replace a real fresh-kernel run or establish measured model/token evidence.
"""

import contextlib
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch


NOTEBOOK = Path(__file__).resolve().parents[1] / "NL2SQL_Lab.ipynb"


class TestLabStep2(unittest.TestCase):
    def run_cells(self, usage, expected_cached, expected_message):
        notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
        ids = (
            "database-init",
            "0c357622",
            "df738912",
            "91571007",
            "step02-scenarios",
        )
        # Execute the committed cells in their actual order, without hidden state.
        cells = [cell for cell in notebook["cells"] if cell.get("id") in ids]
        self.assertEqual(tuple(cell["id"] for cell in cells), ids)

        # Deliberately return SQL-looking text to test the execution boundary.
        model_output = "SELECT COUNT(*) FROM customers;"
        response = SimpleNamespace(
            model="mock-model",
            choices=[SimpleNamespace(
                finish_reason="stop",
                message=SimpleNamespace(content=model_output),
            )],
            usage=usage,
        )
        completion = Mock(return_value=response)
        api = Mock(return_value=SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=completion))
        ))
        conn = Mock()
        conn.execute.return_value = conn
        conn.fetchone.return_value = (5000,)
        modules = {
            "openai": SimpleNamespace(OpenAI=api),
            "duckdb": SimpleNamespace(connect=Mock(return_value=conn)),
            "dotenv": SimpleNamespace(load_dotenv=Mock()),
        }
        namespace = {}
        output = io.StringIO()

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data_dir = root / "data_generation" / "sample_data"
            data_dir.mkdir(parents=True)
            for table in ("centres", "customers", "items", "transactions"):
                (data_dir / f"{table}.csv").touch()

            with (
                patch.dict(sys.modules, modules),
                patch.dict(os.environ, {"OPENAI_API_KEY": "test-only"}),
                patch.object(Path, "cwd", return_value=root),
                contextlib.redirect_stdout(output),
            ):
                for cell in cells:
                    exec(compile("".join(cell["source"]), cell["id"], "exec"), namespace)

        completion.assert_called_once()
        request = completion.call_args.kwargs
        self.assertEqual([m["role"] for m in request["messages"]], ["system", "user"])
        self.assertNotIn("tools", request)
        self.assertNotIn("5000", str(request))
        self.assertIs(namespace["response"], response)
        self.assertEqual(namespace["metadata"]["model"], "mock-model")
        self.assertEqual(namespace["metadata"]["content"], model_output)
        self.assertEqual(namespace["metadata"]["finish_reason"], "stop")
        self.assertEqual(namespace["metadata"]["input_tokens"], getattr(usage, "prompt_tokens", None))
        self.assertEqual(namespace["metadata"]["output_tokens"], getattr(usage, "completion_tokens", None))
        self.assertEqual(namespace["metadata"]["total_tokens"], getattr(usage, "total_tokens", None))
        self.assertEqual(namespace["metadata"]["cached_input_tokens"], expected_cached)
        self.assertEqual(namespace["customer_count"], 5000)
        self.assertIn(expected_message, output.getvalue())
        self.assertIn("Trusted database count: 5,000", output.getvalue())
        # Only application-owned SQL is allowed; no model output reaches execute().
        conn.execute.assert_called_with("SELECT COUNT(*) FROM customers")
        self.assertEqual(conn.execute.call_count, 9)
        self.assertNotIn(model_output, [call.args[0] for call in conn.execute.call_args_list])

    def test_missing_usage(self):
        self.run_cells(None, None, "Cached-input details not reported")

    def test_missing_cache_details(self):
        self.run_cells(SimpleNamespace(
            prompt_tokens=40, completion_tokens=10, total_tokens=50
        ), None, "Cached-input details not reported")

    def test_missing_cached_tokens_field(self):
        self.run_cells(SimpleNamespace(
            prompt_tokens=40, completion_tokens=10, total_tokens=50,
            prompt_tokens_details=SimpleNamespace()
        ), None, "Cached-input details not reported")

    def test_zero_cached_tokens(self):
        self.run_cells(SimpleNamespace(
            prompt_tokens=40, completion_tokens=10, total_tokens=50,
            prompt_tokens_details=SimpleNamespace(cached_tokens=0)
        ), 0, "Zero cached input tokens reported")

    def test_nonzero_cached_tokens(self):
        self.run_cells(SimpleNamespace(
            prompt_tokens=40, completion_tokens=10, total_tokens=50,
            prompt_tokens_details=SimpleNamespace(cached_tokens=15)
        ), 15, "Reported cached input tokens: 15")


if __name__ == "__main__":
    unittest.main()
