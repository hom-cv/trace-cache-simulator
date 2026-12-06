import json,sys,tempfile,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from tvcache_replay import Engine,replay,BASE
from test_tvcache_replay import record
from calibration import build

@unittest.skipUnless((BASE/'tvcache-engine/target/debug/tvcache-replay-engine').exists(),'build Rust engine first')
class CostReplayTests(unittest.TestCase):
    def setUp(self):self.e=Engine();self.costs={'tasks':{'t':{'create_ms':100,'restore_ms':50,'storage_bytes':1000}}}
    def tearDown(self):self.e.close()
    def test_snapshot_cost_and_storage_accounting(self):
        a=record('a',['A'],0,10000);a2=record('b',['A'],10001,10002);b=record('b',['A','B'],10003,10004,[a2])
        s,_=replay(self.e,[a,a2,b],'COST',100,snapshot_costs=self.costs)
        self.assertEqual(s['counters']['snapshot_creations'],1)
        self.assertEqual(s['counters']['snapshot_restores'],1)
        self.assertEqual(s['snapshot_operation_cost_ms'],150)
        self.assertEqual(s['snapshot_storage_bytes'],1000)
        self.assertEqual(s['modeled_service_work_ms'],10151)
        self.assertEqual(s['modeled_service_work_saved_ms'],-149)
    def test_zero_capacity_is_real_no_cache_control(self):
        s,_=replay(self.e,[record('a',['A'],0,10000)],'SIZE',0,snapshot_costs=self.costs)
        self.assertEqual(s['counters']['snapshot_creations'],0)
        self.assertEqual(s['modeled_service_work_saved_ms'],0)
    def test_missing_calibration_is_not_free(self):
        with self.assertRaisesRegex(ValueError,'Missing CPU calibration'):
            replay(self.e,[record('a',['A'],0,1)],'LRU',1,snapshot_costs={'tasks':{}})
    def test_all_policies_final_byte_budget(self):
        records=[record(str(i),[str(i)],i*10001,i*10001+10000) for i in range(3)]
        for policy in ('LRU','LFU','COST','SIZE','DENSITY','PROBATION','EXACT','SKETCH'):
            s,_=replay(self.e,records,policy,4096,unit='bytes',snapshot_costs=self.costs)
            self.assertLessEqual(s['final_graph']['bytes'],4096)
            self.assertEqual(s['hits']+s['misses'],3)

class CalibrationTests(unittest.TestCase):
    def test_only_validated_samples_enter_medians(self):
        rows=[]
        for rep,valid in enumerate((True,True,False)):
            identity=dict(task_id='t',trajectory_id='tr',prefix_id='p',repetition=rep)
            rows += [dict(event='snapshot_probe',**identity,app_files_equal=True,fork_isolated=True,
                source_prefix_matches=rep==0,snapshot_create_ms=[10,20,10000][rep],snapshot_restore_ms=5,
                snapshot_archive_allocated_bytes=1024),dict(event='continuation_check',**identity,verified=valid)]
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);(p/'manifest.json').write_text('{}');(p/'measurements.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
            profile=build(p)
        self.assertEqual(profile['tasks']['t']['create_ms'],15)
        self.assertEqual(profile['tasks']['t']['samples'],2)
        self.assertEqual(profile['tasks']['t']['source_matching_samples'],1)
        self.assertEqual(len(profile['excluded']),1)
