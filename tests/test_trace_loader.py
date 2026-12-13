import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from trace_loader import load_tool_calls


def make_event(**overrides):
    event = {
        "event": "tool_call",
        "trajectory_id": "traj-1",
        "call_index": 0,
        "task_id": "task-1",
        "cache_key": "prefix-a",
        "start_ns": 10,
        "end_ns": 20,
        "result": {"stdout": "ok", "exit_code": 0},
        "phase": "training",
    }
    event.update(overrides)
    return event


class TraceLoaderTests(unittest.TestCase):
    def test_loads_valid_trace_and_filters_phase(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "events.jsonl"
            rows = [
                make_event(call_index=0, phase="training", start_ns=10, end_ns=20),
                make_event(call_index=1, phase="evaluation", start_ns=30, end_ns=40),
            ]
            path.write_text("".join(json.dumps(r) + "\n" for r in rows))
            all_calls = load_tool_calls(path, "all")
            train_calls = load_tool_calls(path, "training")
        self.assertEqual(len(all_calls), 2)
        self.assertEqual(len(train_calls), 1)
        self.assertEqual(train_calls[0].phase, "training")

    def test_rejects_duplicate_requests(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "events.jsonl"
            row = make_event()
            path.write_text(json.dumps(row) + "\n" + json.dumps(row) + "\n")
            with self.assertRaisesRegex(ValueError, "Duplicate request"):
                load_tool_calls(path)

    def test_rejects_mixed_raw_and_exported_events(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            row = json.dumps(make_event()) + "\n"
            (root / "events.jsonl").write_text(row)
            (root / "events-123.jsonl").write_text(row)
            with self.assertRaisesRegex(ValueError, "mixes raw and exported"):
                load_tool_calls(root)

    def test_rejects_invalid_timestamps_and_empty_key(self):
        with tempfile.TemporaryDirectory() as d:
            bad_time = Path(d) / "bad_time.jsonl"
            bad_time.write_text(json.dumps(make_event(start_ns=50, end_ns=10)) + "\n")
            with self.assertRaises(ValueError):
                load_tool_calls(bad_time)

            bad_key = Path(d) / "bad_key.jsonl"
            bad_key.write_text(json.dumps(make_event(cache_key="")) + "\n")
            with self.assertRaises(ValueError):
                load_tool_calls(bad_key)


if __name__ == "__main__":
    unittest.main()
