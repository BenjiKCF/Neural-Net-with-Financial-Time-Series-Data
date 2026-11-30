"""Keep result continuation bound to the same project after a repository rename."""

import importlib.util
import io
import json
import os
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

MODULE_PATH = Path(__file__).resolve().parents[1] / "scripts" / "wait_part4_shards.py"
SPEC = importlib.util.spec_from_file_location("wait_part4_shards", MODULE_PATH)
waiter = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(waiter)


class RepositoryIdentityTests(unittest.TestCase):
    def test_renamed_repository_uses_current_api_path(self):
        base = "https://api.github.com/repos/BenjiKCF/MIRA/actions/runs/46426960492"
        responses = {
            base: {
                "name": "Part 4 matched neural research",
                "head_branch": "codex/part4-neural-research-20261130",
            },
            base + "/jobs?per_page=100": {
                "jobs": [
                    {"name": f"train ({name})", "status": "completed", "conclusion": "success"}
                    for name in waiter.ARMS
                ]
            },
            base + "/artifacts?per_page=100": {
                "artifacts": [
                    {"name": "part4-fit-" + name, "expired": False} for name in waiter.ARMS
                ]
            },
        }

        def response_for(request, timeout):
            self.assertEqual(timeout, 60)
            return io.BytesIO(json.dumps(responses[request.full_url]).encode())

        environment = {
            "GITHUB_REPOSITORY_ID": "85841405",
            "GITHUB_REPOSITORY": "BenjiKCF/MIRA",
            "GITHUB_TOKEN": "test-token",
        }
        with (
            patch.dict(os.environ, environment, clear=True),
            patch.object(sys, "argv", ["wait_part4_shards.py", "--run-id", "46426960492"]),
            patch.object(waiter, "urlopen", side_effect=response_for) as get,
            patch.object(waiter.time, "sleep") as sleep,
            redirect_stdout(io.StringIO()),
        ):
            waiter.main()
        self.assertEqual(get.call_count, 3)
        sleep.assert_not_called()

    def test_wrong_or_missing_repository_id_blocks_before_token_or_network(self):
        for repository_id in ("99999999", None):
            with self.subTest(repository_id=repository_id):
                environment = {"GITHUB_REPOSITORY": "BenjiKCF/MIRA"}
                if repository_id is not None:
                    environment["GITHUB_REPOSITORY_ID"] = repository_id
                # No token is supplied: an identity failure must precede token access.
                with (
                    patch.dict(os.environ, environment, clear=True),
                    patch.object(
                        sys, "argv", ["wait_part4_shards.py", "--run-id", "46426960492"]
                    ),
                    patch.object(waiter, "urlopen") as get,
                    self.assertRaisesRegex(ValueError, "declared research repository only"),
                ):
                    waiter.main()
                get.assert_not_called()


if __name__ == "__main__":
    unittest.main()
