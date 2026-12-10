import hashlib
import json
import sqlite3
import tempfile
import threading
import unittest
from array import array
from collections import Counter
from pathlib import Path
from types import SimpleNamespace as NS

from nexus_simple.context._round3_cold import batch_archive, exact_shortcut, hydrate_stats
from nexus_simple.retrieval._round3_vectors import MatrixBlocks, load_rows, score_rows


class ArchiveTests(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory(); self.addCleanup(self.dir.cleanup)
        self.db = sqlite3.connect(Path(self.dir.name)/'round3.sqlite');self.addCleanup(self.db.close)
        self.db.executescript('''CREATE TABLE cold_records(id INTEGER PRIMARY KEY,namespace TEXT,content_hash TEXT,source TEXT,doc_id TEXT,text TEXT,entities_json TEXT,tokens_json TEXT,created_rev INT);
        CREATE INDEX ns_hash ON cold_records(namespace,content_hash);
        CREATE TABLE cold_postings(namespace TEXT,term TEXT,record_id INT,PRIMARY KEY(namespace,term,record_id)) WITHOUT ROWID;''')
        self.s=self.store();hydrate_stats(self.s)
    def store(self,ns='x'):
        return NS(_conn=self.db,namespace=ns,_lock=threading.RLock(),_cold_hashes=set(),_cold_count=0,_df=Counter(),_archive_rev=0,_probe_cache={},_has_fts5=False,_hash=lambda s:hashlib.sha256(s.encode()).hexdigest())
    def add(self,texts):
        return batch_archive(self.s,[(t,'s','') for t in texts],1,lambda t, max_items:[],str.split,lambda t,ts,es:ts)
    def test_batch_dedup_rollback_reopen_delete_and_update(self):
        docs=['common rare'+str(i) for i in range(200)]
        self.assertEqual(self.add(docs+docs),200);self.assertEqual(self.add(docs),0)
        self.assertEqual(self.db.execute('SELECT COUNT(*) FROM cold_postings').fetchone()[0],400)
        statements=[];self.db.set_trace_callback(statements.append);s=self.store();hydrate_stats(s);self.db.set_trace_callback(None)
        self.assertEqual(s._df,self.s._df);self.assertEqual(s._cold_count,200)
        self.assertFalse(any('tokens_json from cold_records' in t.lower() for t in statements))
        self.db.execute("CREATE TRIGGER fail BEFORE INSERT ON cold_records WHEN new.text='bad' BEGIN SELECT RAISE(ABORT,'fail');END")
        with self.assertRaises(sqlite3.IntegrityError):self.add(['new'+str(i) for i in range(75)]+['bad'])
        self.assertEqual(self.db.execute('SELECT COUNT(*) FROM cold_records').fetchone()[0],200);self.assertEqual(self.s._cold_count,200)
        self.db.execute('DELETE FROM cold_records WHERE id=1');self.db.execute("UPDATE cold_records SET tokens_json=?,namespace='y' WHERE id=2",(json.dumps(['other','other']),));self.db.commit()
        s=self.store();hydrate_stats(s);self.assertEqual(s._df['common'],198);self.assertFalse(s._df['rare0'])
        y=self.store('y');hydrate_stats(y);self.assertEqual(y._df,Counter(other=1))
    def test_candidates_identical_or_original_groupby(self):
        self.add(['common other'+(' rare' if i%8==0 else '')+' d'+str(i) for i in range(220)])
        for q in [[('common',1.2)],[('common',1.2),('other',2.0)],[('common',1.0),('rare',3.0)],[('d224',4.),('rare',3.)]]:
            for k in (1,12,70):
                fast=exact_shortcut(self.db,'x',q,k,self.s._df,220)
                sql='WITH q(t,w) AS (VALUES '+','.join(['(?,?)']*len(q))+') SELECT p.record_id,SUM(q.w) s,COUNT(*) h FROM q JOIN cold_postings p ON p.term=q.t AND p.namespace=? GROUP BY p.record_id ORDER BY s DESC,h DESC,p.record_id DESC LIMIT ?'
                orig=self.db.execute(sql,(*(x for pair in q for x in pair),'x',k)).fetchall()
                if fast is not None:self.assertEqual(fast,orig)
                if len(q)==1:self.assertIsNotNone(fast)
    def test_legacy_archive_migration(self):
        self.db.executescript('DROP TRIGGER nx_cold_df_ai; DROP TRIGGER nx_cold_df_ad; DROP TRIGGER nx_cold_df_au; DROP TABLE cold_df_v3;')
        self.db.execute("INSERT INTO cold_records(namespace,content_hash,tokens_json) VALUES('x','h','[\"a\",\"a\"]')");self.db.commit()
        s=self.store();hydrate_stats(s);self.assertEqual(s._df,Counter(a=1))


class VectorTests(unittest.TestCase):
    def test_blocks_compaction_and_scores(self):
        import numpy as np
        rng=np.random.default_rng(42); m=rng.normal(size=(501,32)).astype('f');q=m[5];b=MatrixBlocks(37)
        for i in range(0,len(m),13):b.append(m[i:i+13])
        for dead in (set(),{1},set(range(0,500,2)),set(range(200,380))):
            expected=m@q;expected[list(dead)]=-np.inf
            for matrix,blocks in [(m,None),(None,b)]:
                got=score_rows(matrix,blocks,q,dead);np.testing.assert_allclose(got,expected,atol=1e-5);np.testing.assert_array_equal(np.argsort(got)[-5:],np.argsort(expected)[-5:])
        dead=set(range(1,490,3));b.compact(dead);np.testing.assert_array_equal(b.dense(),m[[i for i in range(len(m)) if i not in dead]])
        b.compact(set(range(b.size)));self.assertEqual(b.size,0);self.assertFalse(b.parts);b.append(m[:3]);np.testing.assert_array_equal(b.dense(),m[:3])
    def test_sqlite_direct_matrix(self):
        import numpy as np
        db=sqlite3.connect(':memory:');self.addCleanup(db.close);db.execute('CREATE TABLE vec_turns(turn_id,source,text,vec)');m=np.arange(91,dtype='f').reshape(13,7)
        db.executemany('INSERT INTO vec_turns VALUES(?,?,?,?)',((i,'s',str(i),v.tobytes()) for i,v in enumerate(m)));db.commit()
        for b in (None,MatrixBlocks(4)):
            idx=NS(conn=db,_blocks=b,_row_by_tid={},_items=[]);load_rows(idx,lambda blob:array('f',blob));np.testing.assert_array_equal(idx._mat if b is None else b.dense(),m);self.assertTrue(all(r[3] is None for r in idx._items));self.assertEqual(idx._row_by_tid[9],9)


class RuntimeTests(unittest.TestCase):
    def test_kv_accept_reject_mixed(self):
        import torch
        from nexus_simple.runtimes._round3_kv import generate_cached
        class Toy:
            def __init__(self,bias=0):self.bias=bias;self.widths=[];self.crops=[]
            def advance(self,tokens,cache):
                self.widths.append(tokens.shape[1]);whole=tokens if cache is None else torch.cat((cache,tokens),1)
                v=(whole.cumsum(1)[:,-tokens.shape[1]:]+self.bias+1)%19
                if self.bias==20:v=(whole.cumsum(1)[:,-tokens.shape[1]:]+1+(whole[:,-tokens.shape[1]:]%3==0))%19
                return 100*torch.nn.functional.one_hot(v,19).float(),whole
            def crop(self,cache,n):self.crops.append(n);return cache[:,:n]
        for bias in (0,1,20):
            for temp in (0,0.01):
                for n in (0,1,2,3,4,17):
                    t,d=Toy(),Toy(bias);ctx=torch.arange(12).reshape(1,-1);ref=ctx.clone();dec=NS(gamma=3,temperature=temp,stats=dict(target_calls=0,draft_calls=0,total_tokens=0,accepted_tokens=0))
                    for _ in range(n):ref=torch.cat((ref,(ref.sum(1,keepdim=True)+1)%19),1)
                    out=generate_cached(dec,ctx,n,t,d);self.assertTrue(torch.equal(ref,out));self.assertEqual(dec.stats['total_tokens'],n)
                    self.assertTrue(all(x<=4 for x in t.widths[1:]) and all(x==1 for x in d.widths[1:]))
                    if n==17 and bias==1:self.assertTrue(t.crops and d.crops)
    def test_staging_restores_cpu_tensor_objects(self):
        import torch
        from nexus_simple.runtimes._round3_stream import ExpertMaster,LayerSlots
        m=torch.nn.Linear(4,4).eval();p=m.weight;x=torch.ones(1,4);ref=m(x);master=ExpertMaster(m);master.stage('cpu');self.assertIsNot(m.weight,p);self.assertTrue(torch.equal(ref,m(x)));master.restore();self.assertIs(m.weight,p)
        slots=LayerSlots();self.assertIs(slots.bind((0,'weight'),p),slots.bind((0,'weight'),p))


if __name__=='__main__':unittest.main()
