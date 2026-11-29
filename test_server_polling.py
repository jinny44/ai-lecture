import json
import threading
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from unittest.mock import patch

import engine
from server import Handler


class PollingApiTests(unittest.TestCase):
    def setUp(self):
        self.events = [
            {"type": "stage", "id": 1},
            {"type": "final", "winner": {"name": "demo"}},
        ]

        def fake_pipeline(target):
            self.assertEqual(target, "oncology")
            yield from self.events

        self.pipeline_patch = patch.object(engine, "run_pipeline", fake_pipeline)
        self.pipeline_patch.start()
        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()
        self.base = f"http://127.0.0.1:{self.httpd.server_port}"

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()
        self.thread.join(timeout=2)
        self.pipeline_patch.stop()

    def test_post_job_then_poll_returns_events_and_completion(self):
        request = urllib.request.Request(
            self.base + "/api/run",
            data=json.dumps({"target": "oncology"}).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=2) as response:
            self.assertEqual(response.status, 202)
            job_id = json.load(response)["job_id"]

        url = f"{self.base}/api/events?id={job_id}&after=0"
        with urllib.request.urlopen(url, timeout=2) as response:
            result = json.load(response)

        self.assertEqual(result["events"], self.events)
        self.assertEqual(result["next"], 2)
        self.assertTrue(result["done"])

    def test_rejects_non_string_target_without_crashing(self):
        request = urllib.request.Request(
            self.base + "/api/run",
            data=b'{"target": []}',
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with self.assertRaises(urllib.error.HTTPError) as error:
            urllib.request.urlopen(request, timeout=2)
        self.assertEqual(error.exception.code, 400)

    def test_alphafold_mode_runs_structure_only(self):
        structure_events = [
            {"type": "af_start", "uniprot": "P00533"},
            {"type": "af_done", "source": "alphafold-db"},
        ]

        def fake_structure(target):
            self.assertEqual(target, "oncology")
            yield from structure_events

        request = urllib.request.Request(
            self.base + "/api/run",
            data=json.dumps({"target": "oncology", "mode": "alphafold"}).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with patch.object(engine, "run_pipeline", side_effect=AssertionError("screening started")), \
                patch.object(engine, "run_alphafold", fake_structure, create=True):
            with urllib.request.urlopen(request, timeout=2) as response:
                job_id = json.load(response)["job_id"]

            for _ in range(40):
                with urllib.request.urlopen(
                    f"{self.base}/api/events?id={job_id}&after=0", timeout=2
                ) as response:
                    result = json.load(response)
                if result["done"]:
                    break
                threading.Event().wait(0.01)

        self.assertEqual(result["events"], structure_events)
        self.assertTrue(result["done"])
        self.assertIsNone(result["error"])


if __name__ == "__main__":
    unittest.main()
