import unittest
from test_replay import make_record as record
from replay import CacheEngine as Engine, run_replay as replay


class LiveCostTests(unittest.TestCase):
    def setUp(self):
        self.engine = Engine()

    def tearDown(self):
        self.engine.close()

    def scenario(self, available=0):
        a = record("one", ["A"], 0, 100)
        a["execution_cost_ms"] = 10
        a2 = record("two", ["A"], 101, 102)
        a2["execution_cost_ms"] = 10
        b = record("two", ["A", "B"], 103, 110, [a2])
        b["execution_cost_ms"] = 3
        profile = {
            "snapshots": {
                "A": {
                    "create_ms": 2,
                    "restore_ms": 1,
                    "storage_bytes": 1000,
                    "available_ns": available,
                }
            }
        }
        return [a, a2, b], profile

    def test_actual_compute_cost_not_live_request_latency(self):
        rows, profile = self.scenario()
        s, _ = replay(self.engine, rows, "LRU", 100, live_profile=profile)
        self.assertEqual(s["no_cache_tool_work_ms"], 23)
        self.assertEqual(s["modeled_service_work_ms"], 16)
        self.assertEqual(s["hits"], 1)
        self.assertEqual(s["counters"]["snapshot_restores"], 1)

    def test_no_early_or_unmeasured_snapshot(self):
        rows, profile = self.scenario(10**12)
        s, _ = replay(self.engine, rows, "LFU", 100, live_profile=profile)
        self.assertEqual(s["counters"]["snapshot_creations"], 0)
        self.assertEqual(s["counters"]["suffix_replayed_calls"], 1)
        self.assertEqual(s["modeled_service_work_ms"], 23)

    def test_no_cache_control_and_byte_budget(self):
        rows, profile = self.scenario()
        s, _ = replay(self.engine, rows, "SIZE", 0, live_profile=profile)
        self.assertEqual(s["modeled_service_work_ms"], 23)
        self.assertEqual(s["snapshot_operation_cost_ms"], 0)
        self.assertEqual(s["final_graph"]["bytes"], 0)
        for policy in ["LRU", "LFU"]:
            with self.assertRaises(ValueError):
                replay(
                    self.engine,
                    rows,
                    policy,
                    500,
                    unit="bytes",
                    interval_ms=0,
                    live_profile=profile,
                )
            s, _ = replay(
                self.engine,
                rows,
                policy,
                2548,
                unit="bytes",
                interval_ms=0,
                live_profile=profile,
            )
            self.assertLessEqual(s["final_graph"]["bytes"], 2548)
        for policy in ["COST", "SIZE"]:
            s, _ = replay(
                self.engine,
                rows,
                policy,
                500,
                unit="bytes",
                interval_ms=0,
                live_profile=profile,
            )
            self.assertLessEqual(s["final_graph"]["bytes"], 500)

    def test_epoch_prefix_uses_same_full_trace_conflict_mask(self):
        from dataclasses import replace

        first = record("one", ["A"], 0, 1)
        repeat = record("two", ["A"], 2, 3)
        changed = record("three", ["A"], 4, 5)
        changed["call"] = replace(changed["call"], fingerprint="different-output")
        records = [first, repeat, changed]
        full, decisions = replay(self.engine, records, "LRU", 100, interval_ms=0)
        partial, rows = replay(
            self.engine,
            records[:2],
            "LRU",
            100,
            interval_ms=0,
            conflict_records=records,
        )
        self.assertEqual(rows, decisions[:2])
        self.assertEqual(partial["hits"], 0)
        without_mask, _ = replay(self.engine, records[:2], "LRU", 100, interval_ms=0)
        self.assertEqual(without_mask["hits"], 1)

    def test_lifecycle_includes_final_cleanup_without_double_startup(self):
        rows, profile = self.scenario()
        life = {
            "tasks": {
                "t": dict(
                    fresh_start_ms=5,
                    fixture_setup_ms=2,
                    fresh_teardown_ms=3,
                    restored_teardown_ms=4,
                    snapshot_delete_ms=6,
                )
            }
        }
        s, _ = replay(
            self.engine, rows, "LRU", 100, live_profile=profile, lifecycle_costs=life
        )
        self.assertEqual(s["service_work"]["fresh_start_ms"], 5)
        self.assertEqual(s["service_work"]["fixture_setup_ms"], 2)
        self.assertEqual(s["service_work"]["container_teardown_ms"], 7)
        self.assertEqual(s["service_work"]["snapshot_deletion_ms"], 6)
        self.assertEqual(s["modeled_service_work_ms"], 36)
        self.assertEqual(s["modeled_work_excluding_removal_ms"], 23)
        self.assertEqual(s["no_cache_work_excluding_removal_ms"], 37)
        self.assertEqual(s["deferred_removal_work_ms"], 13)
        self.assertEqual(s["no_cache_total_service_work_ms"], 43)
        off, _ = replay(
            self.engine, rows, "LRU", 0, live_profile=profile, lifecycle_costs=life
        )
        self.assertEqual(off["modeled_service_work_ms"], 43)
        self.assertEqual(off["modeled_service_work_saved_ms"], 0)
        small, _ = replay(
            self.engine,
            rows,
            "LRU",
            2548,
            unit="bytes",
            interval_ms=0,
            live_profile=profile,
            lifecycle_costs=life,
        )
        self.assertEqual(
            small["service_work"]["snapshot_deletion_ms"],
            small["counters"]["snapshot_creations"] * 6,
        )

    def test_invalid_lifecycle_costs_rejected(self):
        rows, profile = self.scenario()
        life = {
            "tasks": {
                "t": dict(
                    fresh_start_ms=5,
                    fixture_setup_ms=2,
                    fresh_teardown_ms=3,
                    restored_teardown_ms=4,
                    snapshot_delete_ms=float("nan"),
                )
            }
        }
        with self.assertRaises(ValueError):
            replay(
                self.engine,
                rows,
                "LRU",
                100,
                live_profile=profile,
                lifecycle_costs=life,
            )


if __name__ == "__main__":
    unittest.main()
