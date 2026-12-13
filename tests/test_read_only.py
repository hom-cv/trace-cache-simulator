import sys
from pathlib import Path
import unittest
import tempfile
import json

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from read_only import is_read_only
from test_replay import make_record as record
from replay import (
    BASE,
    CacheEngine as Engine,
    prepare_trace as prepare,
    run_replay as replay,
)


class ClassifierTests(unittest.TestCase):
    def test_simple_commands(self):
        for cmd in [
            "ls",
            "ls -la /app",
            "pwd",
            "pwd -P",
            "cat /app/a.py",
            'cat -n "a file"',
            "/bin/cat -- a",
        ]:
            with self.subTest(cmd=cmd):
                self.assertTrue(is_read_only(cmd))

    def test_ambiguous_commands(self):
        for cmd in [
            "cat",
            "cat -",
            "cat --help",
            "ls; touch x",
            "cat x > y",
            "ls | head",
            "pwd && ls",
            "cat $(touch x)",
            "cat `pwd`",
            "ls\nrm x",
            "python a.py",
            "echo x",
            "cd /app",
            "ls \\; touch x",
            "X=1 ls",
            "sudo cat x",
        ]:
            with self.subTest(cmd=cmd):
                self.assertFalse(is_read_only(cmd))


class ReconstructionTests(unittest.TestCase):
    def test_read_history_removed_but_mutations_retained(self):
        events = []
        for trajectory, commands in [
            ("one", ["ls", "write file", "cat file"]),
            ("two", ["pwd", "write file", "cat file"]),
        ]:
            events.append(
                dict(event="trajectory_start", trajectory_id=trajectory, root_id="root")
            )
            parent = "root"
            for i, command in enumerate(commands):
                prefix = trajectory + str(i)
                events.append(
                    dict(
                        event="tool_call",
                        trajectory_id=trajectory,
                        call_index=i,
                        task_id="task",
                        cache_key=prefix,
                        parent_prefix_id=parent,
                        prefix_id=prefix,
                        tool="bash",
                        arguments={"command": command},
                        state_mutating=True,
                        start_ns=i * 2,
                        end_ns=i * 2 + 1,
                        result={"stdout": "ok", "exit_code": 0},
                        phase="training",
                    )
                )
                parent = prefix
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "events.jsonl"
            path.write_text("".join(json.dumps(e) + "\n" for e in events))
            base = prepare(path, "all")
            changed = prepare(path, "all", True)
        base_write = [r for r in base if r["event"]["call_index"] == 1]
        new_write = [r for r in changed if r["event"]["call_index"] == 1]
        self.assertNotEqual(base_write[0]["path"], base_write[1]["path"])
        self.assertEqual(new_write[0]["path"], new_write[1]["path"])
        for r in changed:
            if r["event"]["call_index"] == 2:
                self.assertEqual(len(r["path"]), 2)
                self.assertTrue(r["history"][0]["mutating"])
                self.assertFalse(r["history"][-1]["mutating"])


@unittest.skipUnless(
    (BASE / "tvcache-engine/target/debug/tvcache-replay-engine").exists(),
    "build Rust engine first",
)
class StatelessReplayTests(unittest.TestCase):
    def setUp(self):
        self.e = Engine()

    def tearDown(self):
        self.e.close()

    def test_read_miss_does_not_advance_live_state_or_snapshot(self):
        read = record("t", ["cat file"], 0, 3000)
        read["mutating"] = False
        write = record("t", ["write file"], 4000, 4001)
        write["mutating"] = True
        s, rows = replay(self.e, [read, write], "LRU", 100)
        self.assertEqual(rows[-1]["resume_depth"], 0)
        self.assertEqual(s["counters"]["fresh_environments"], 1)
        self.assertEqual(s["counters"]["suffix_replayed_calls"], 0)
        # Read runtime accumulates debt but only the subsequent write snapshots.
        self.assertEqual(s["counters"]["snapshot_creations"], 1)

    def test_read_results_remain_state_dependent(self):
        read = record("t", ["cat file"], 0, 1)
        read["mutating"] = False
        write = record("t", ["write file"], 2, 3)
        read2 = record("t", ["write file", "cat file"], 4, 5, [write])
        read2["mutating"] = False
        s, _ = replay(self.e, [read, write, read2], "LRU", 100)
        self.assertEqual(s["hits"], 0)

    def test_read_not_in_suffix_replay(self):
        write = record("a", ["write"], 0, 1)
        read = record("b", ["cat"], 2, 3)
        read["mutating"] = False
        hit = record("b", ["write"], 4, 5)
        final = record("b", ["write", "next"], 6, 7, [hit])
        s, _ = replay(self.e, [write, read, hit, final], "LRU", 100)
        self.assertEqual(s["hits"], 1)
        self.assertEqual(s["counters"]["suffix_replayed_calls"], 1)
        self.assertEqual(s["counters"]["executions"], 4)
