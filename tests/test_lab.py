import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import subprocess
import sys
import threading
import unittest

import lab


class RouterLabTests(unittest.TestCase):
    def setUp(self):
        self.book = {
            profile["id"]: {c: lab.mock_result(profile, c) for c in lab.CONFIGS}
            for profile in lab.profiles("test")
        }

    def test_cli_mock_smoke(self):
        result = subprocess.run(
            [sys.executable, "lab.py", "evaluate", "--policy", "rule"],
            check=True, capture_output=True, text=True,
        )
        self.assertEqual(json.loads(result.stdout)["profiles"], 8)

    def test_student_entry_is_left_open(self):
        result = subprocess.run(
            [sys.executable, "lab.py", "evaluate", "--policy", "student"],
            capture_output=True, text=True,
        )
        self.assertEqual(result.returncode, 2)
        self.assertIn("Implement choose_config in router.py", result.stderr)

    def test_only_previous_probe_reaches_policy(self):
        def student(profile, configs, observations):
            self.assertNotIn("id", profile)
            self.assertEqual(set(configs), set(lab.CONFIGS))
            if observations:
                self.assertEqual(len(observations), 1)
                self.assertEqual(observations[0]["config_id"], "base")
                return "cache"
            return "base"
        result = lab.evaluate("test", self.book, student, 2, .8)
        self.assertEqual(result["profiles"], 8)
        self.assertTrue(all(d["tested"] == ["base", "cache"] for d in result["details"]))

    def test_invalid_or_duplicate_candidate(self):
        for candidate, budget in [("invalid", 1), ("base", 2)]:
            with self.subTest(candidate=candidate), self.assertRaises(ValueError):
                lab.evaluate("test", self.book, lambda *args: candidate, budget, .8)

    def test_quality_gate(self):
        for rows in self.book.values():
            rows["base"]["quality"] = .1
        result = lab.evaluate("test", self.book, lab.fixed_policy, 1, .8)
        self.assertEqual(result["quality_failures"], 8)
        self.assertEqual(result["no_feasible_config"], 0)

    def test_measured_adapter_uses_completions_endpoint(self):
        requests = []

        class FakeVLLM(BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass

            def do_POST(self):
                data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                requests.append((self.path, data))
                payload = json.dumps({"choices": [{"text": "value_12 = 1000"}]}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(payload)

        with ThreadingHTTPServer(("127.0.0.1", 0), FakeVLLM) as server:
            worker = threading.Thread(target=server.serve_forever)
            worker.start()
            try:
                profile = next(lab.profiles("dev"))
                result = lab.measured_result(profile, "base",
                                             f"http://127.0.0.1:{server.server_port}/v1",
                                             "toy-coder", 1, 2, 5)
            finally:
                server.shutdown()
                worker.join()
        self.assertEqual(result["requests"], 2)
        self.assertEqual(result["quality"], 1.0)
        self.assertTrue(all(path == "/v1/completions" and item["model"] == "toy-coder"
                            for path, item in requests))


if __name__ == "__main__":
    unittest.main()
