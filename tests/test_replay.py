import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from trace_loader import ToolCall
from replay import BASE, CacheEngine, POLICIES, run_replay


def make_record(traj, keys, start_ms, end_ms, history=None):
    key = keys[-1]
    call = ToolCall(
        traj + ":" + str(len(keys)),
        "t",
        "/".join(keys),
        int(start_ms * 1e6),
        int(end_ms * 1e6),
        1,
        key,
        True,
        True,
        1,
        "training",
        0,
    )
    r = dict(
        call=call,
        event=dict(result={"stdout": key, "exit_code": 0}),
        task="t",
        trajectory=traj,
        path=keys,
        component=key,
    )
    r["history"] = (history or []) + [r]
    return r


@unittest.skipUnless(
    (BASE / "tvcache-engine/target/debug/tvcache-replay-engine").exists(),
    "build Rust engine first",
)
class ReplayTests(unittest.TestCase):
    def setUp(self):
        self.engine = CacheEngine()

    def tearDown(self):
        self.engine.close()

    def test_hit_does_not_advance_live_environment(self):
        a = make_record("first", ["A"], 0, 1)
        b = make_record("first", ["A", "B"], 2, 3, [a])
        a2 = make_record("second", ["A"], 4, 5)
        b2 = make_record("second", ["A", "B"], 6, 7, [a2])
        c = make_record("second", ["A", "B", "C"], 8, 9, [a2, b2])
        s, rows = run_replay(self.engine, [a, b, a2, b2, c], "LRU", 100)
        self.assertEqual(s["hits"], 2)
        self.assertEqual(s["counters"]["suffix_replayed_calls"], 2)
        self.assertEqual(s["counters"]["executions"], 5)
        self.assertEqual(s["counters"]["fresh_environments"], 2)
        self.assertEqual(rows[-1]["resume_depth"], 0)

    def test_ancestor_snapshot_resumes_instead_of_replaying(self):
        a = make_record("first", ["A"], 0, 3000)
        a2 = make_record("second", ["A"], 4000, 4001)
        b = make_record("second", ["A", "B"], 5000, 5001, [a2])
        s, rows = run_replay(self.engine, [a, a2, b], "LFU", 100)
        self.assertEqual(s["hits"], 1)
        self.assertEqual(s["counters"]["snapshot_creations"], 1)
        self.assertEqual(s["counters"]["snapshot_restores"], 1)
        self.assertEqual(s["counters"]["suffix_replayed_calls"], 0)
        self.assertIsNone(s["snapshot_operation_cost_ms"])
        self.assertIsNone(s["snapshot_storage_bytes"])
        self.assertTrue(rows[-1]["snapshot_restore"])

    def test_no_hit_until_completed(self):
        a = make_record("first", ["A"], 0, 10)
        b = make_record("second", ["A"], 1, 11)
        s, _ = run_replay(self.engine, [a, b], "LRU", 100)
        self.assertEqual(s["hits"], 0)

    def test_disabled_capacity_no_hits(self):
        a = make_record("first", ["A"], 0, 1)
        b = make_record("second", ["A"], 2, 3)
        s, _ = run_replay(self.engine, [a, b], "LFU", 0)
        self.assertEqual(s["hits"], 0)
        self.assertEqual(s["final_graph"]["nodes"], 0)

    def test_explicit_fork_scenario_cost(self):
        a = make_record("first", ["A"], 0, 3000)
        a2 = make_record("second", ["A"], 4000, 4001)
        b = make_record("second", ["A", "B"], 5000, 5001, [a2])
        s, _ = run_replay(self.engine, [a, a2, b], "LFU", 100, fork_ms=10)
        self.assertEqual(s["snapshot_operation_cost_ms"], 20)

    def test_conflicts_not_cached(self):
        a = make_record("first", ["A"], 0, 1)
        b = make_record("second", ["A"], 2, 3)
        b["call"] = ToolCall(
            "other", "t", "A", 2000000, 3000000, 1, "different", True, True
        )
        s, _ = run_replay(self.engine, [a, b], "LRU", 100)
        self.assertEqual(s["hits"], 0)
        self.assertEqual(s["final_graph"]["nodes"], 0)

    def test_snapshot_cost_and_storage_accounting(self):
        costs = {
            "tasks": {"t": {"create_ms": 100, "restore_ms": 50, "storage_bytes": 1000}}
        }
        a = make_record("a", ["A"], 0, 10000)
        a2 = make_record("b", ["A"], 10001, 10002)
        b = make_record("b", ["A", "B"], 10003, 10004, [a2])
        s, _ = run_replay(self.engine, [a, a2, b], "COST", 100, snapshot_costs=costs)
        self.assertEqual(s["counters"]["snapshot_creations"], 1)
        self.assertEqual(s["counters"]["snapshot_restores"], 1)
        self.assertEqual(s["snapshot_operation_cost_ms"], 150)
        self.assertEqual(s["snapshot_storage_bytes"], 1000)
        self.assertEqual(s["modeled_service_work_ms"], 10151)
        self.assertEqual(s["modeled_service_work_saved_ms"], -149)

    def test_all_active_policies_respect_byte_budget(self):
        costs = {
            "tasks": {"t": {"create_ms": 100, "restore_ms": 50, "storage_bytes": 1000}}
        }
        records = [
            make_record(str(i), [str(i)], i * 10001, i * 10001 + 10000)
            for i in range(3)
        ]
        for policy in POLICIES:
            s, _ = run_replay(
                self.engine, records, policy, 4096, unit="bytes", snapshot_costs=costs
            )
            self.assertLessEqual(s["final_graph"]["bytes"], 4096)
            self.assertEqual(s["hits"] + s["misses"], 3)


if __name__ == "__main__":
    unittest.main()
