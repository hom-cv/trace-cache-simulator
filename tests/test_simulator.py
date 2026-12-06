import json
from pathlib import Path
import sys
import tempfile
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from simulator import Call, Cache, load_calls, replay


def call(key,start,end=None,size=1,**kw):
    return Call(f'{key}:{start}', 'task', key, start, start+1 if end is None else end,
                size, kw.pop('fingerprint',key),kw.pop('successful',True),kw.pop('mutating',False),**kw)


class ReplayTests(unittest.TestCase):
    def test_lru_vs_lfu_eviction(self):
        calls=[call(k,i*2) for i,k in enumerate('AABCA')]
        lru,_=replay(calls,'LRU',2);lfu,_=replay(calls,'LFU',2)
        self.assertEqual((lru['hits'],lfu['hits']),(1,2))
        self.assertEqual((lru['evictions'],lfu['evictions']),(2,1))
        self.assertEqual(lru['reasons']['evicted'],1)

    def test_lfu_lru_tie_break(self):
        c=Cache('LFU',2,'entries')
        c.admit('A',1);c.admit('B',1);c.hit('A');c.hit('B');c.admit('C',1)
        self.assertEqual(set(c.entries),{'B','C'})

    def test_lfu_resets_on_readmission(self):
        c=Cache('LFU',1,'entries');c.admit('A',1)
        for _ in range(4):c.hit('A')
        c.admit('B',1);c.admit('A',1)
        self.assertEqual(c.entries['A'].frequency,1)

    def test_bytes_may_require_multiple_evictions(self):
        for policy in ('LRU','LFU'):
            c=Cache(policy,6,'bytes');c.admit('A',2);c.admit('B',2);c.admit('C',2)
            c.admit('D',5)
            self.assertEqual((c.used,c.evictions),(5,3))
            self.assertLessEqual(c.peak,6)
            c.admit('too-big',7);self.assertNotIn('too-big',c.entries)

    def test_no_hit_before_completion(self):
        s,rows=replay([call('A',0,10),call('A',2,12),call('A',10,11)],capacity=2)
        self.assertEqual([r['reason'] for r in rows],['cold','inflight','hit'])
        self.assertEqual(s['hits'],1)

    def test_admission_orders_by_completion_not_start(self):
        # B finishes first; slow A then evicts B. The second B must miss.
        s,rows=replay([call('A',0,10),call('B',1,2),call('B',11,12)],capacity=1)
        self.assertEqual(rows[-1]['reason'],'evicted')
        self.assertEqual(s['hits'],0)

    def test_redundant_completion_does_not_promote_lfu(self):
        s,rows=replay([call('A',0,3),call('A',1,4),call('B',5,6),
                       call('C',7,8),call('A',9,10)],'LFU',2)
        self.assertFalse(rows[-1]['hit'])

    def test_zero_capacity(self):
        for unit in ('bytes','entries'):
            s,_=replay([call('A',0),call('A',2)],capacity=0,unit=unit)
            self.assertEqual((s['hits'],s['misses'],s['evictions'],s['peak_resident_size']),(0,2,0,0))

    def test_oversized_results_do_not_evict_residents(self):
        s,rows=replay([call('A',0,size=2),call('B',2,size=100),call('A',4,size=2)],capacity=3,unit='bytes')
        self.assertEqual((s['hits'],s['evictions']),(1,0))
        self.assertEqual(rows[1]['reason'],'disabled_or_oversize')

    def test_error_admission_is_explicit(self):
        calls=[call('A',0,successful=False),call('A',2,successful=False)]
        s,_=replay(calls);self.assertEqual(s['bypasses'],2)
        s,_=replay(calls,include_errors=True);self.assertEqual(s['hits'],1)

    def test_conflicting_results_bypass_entire_key(self):
        s,rows=replay([call('A',0,fingerprint='one'),call('A',2,fingerprint='two')])
        self.assertEqual((s['conflicting_keys'],s['bypasses'],s['hits']),(1,2,0))

    def test_mutation_modes(self):
        calls=[call('A',0,mutating=True),call('A',2,mutating=True)]
        s,_=replay(calls,mode='result-only');self.assertEqual(s['hits'],0)
        s,_=replay(calls,mode='stateful');self.assertEqual((s['hits'],s['assumed_environment_restores']),(1,1))

    def test_policy_versions_do_not_invalidate(self):
        s,rows=replay([call('A',0,step=1,policy_version=0),call('A',2,step=2,policy_version=1)])
        self.assertTrue(rows[-1]['hit']);self.assertEqual(len(s['groups']),2)

    def test_task_namespaces(self):
        a=call('A',0)
        b=Call('other','other-task','A',2,3,1,'A',True,False)
        s,_=replay([a,b]);self.assertEqual(s['hits'],0)

    def test_accounting_and_capacity_invariants(self):
        calls=[call(str(i%7),i*2,size=i%7+1) for i in range(100)]
        for policy in ('LRU','LFU'):
            for cap in (0,1,8,100):
                s,rows=replay(calls,policy,cap,'bytes')
                self.assertEqual(s['hits']+s['misses'],len(calls))
                self.assertEqual(sum(s['reasons'].values()),len(calls))
                self.assertTrue(all(r['resident_size']<=cap for r in rows))
                self.assertLessEqual(s['peak_resident_size'],cap)


class LoaderTests(unittest.TestCase):
    def fixture(self,root):
        e=dict(event='tool_call',trajectory_id='t',call_index=0,task_id='task',cache_key='state',
               start_ns=1,end_ns=2,result={'stdout':'hi','exit_code':0},phase='training')
        p=root/'events.jsonl';p.write_text(json.dumps(e)+'\n');return p,e

    def test_missing_mutation_is_conservative(self):
        with tempfile.TemporaryDirectory() as d:
            p,_=self.fixture(Path(d));calls=load_calls(p)
            self.assertTrue(calls[0].mutating);self.assertGreater(calls[0].size,0)

    def test_duplicate_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            p,e=self.fixture(Path(d));p.write_text((json.dumps(e)+'\n')*2)
            with self.assertRaisesRegex(ValueError,'Duplicate'):load_calls(p)

    def test_missing_key_and_invalid_time_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            p,e=self.fixture(Path(d));e['end_ns']=0;p.write_text(json.dumps(e)+'\n')
            with self.assertRaises(ValueError):load_calls(p)
            e['end_ns']=2;del e['cache_key'];p.write_text(json.dumps(e)+'\n')
            with self.assertRaises(ValueError):load_calls(p)

    def test_raw_and_export_mixture_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            p,e=self.fixture(Path(d));(p.parent/'events-123.jsonl').write_text(json.dumps(e)+'\n')
            with self.assertRaisesRegex(ValueError,'mixes'):load_calls(p.parent)


if __name__=='__main__':unittest.main()
