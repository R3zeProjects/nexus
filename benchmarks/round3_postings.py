"""Exact candidate SQL only, warm in-memory DB; not full search_cold latency."""
import argparse
import math
import sqlite3
import statistics
import time
from nexus_simple.context._round3_cold import exact_shortcut


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--rows',type=int,default=100000);ap.add_argument('--runs',type=int,default=15);a=ap.parse_args()
    n=a.rows;k=128; db=sqlite3.connect(':memory:');db.execute('CREATE TABLE cold_postings(namespace,term,record_id INTEGER,PRIMARY KEY(namespace,term,record_id)) WITHOUT ROWID')
    df={}
    for term,step in [('common',1),('frequent',2),('rare',211)]:
        seq=range(0,n,step);df[term]=len(seq);db.executemany('INSERT INTO cold_postings VALUES(?,?,?)',( ('s',term,i) for i in seq))
    for keys in [('common',),('common','frequent'),('common','rare')]:
        q=sorted((t,math.log1p(n/df[t])) for t in keys)
        sql='WITH q(t,w) AS (VALUES '+','.join(['(?,?)']*len(q))+') SELECT p.record_id,SUM(q.w) s,COUNT(*) h FROM q JOIN cold_postings p ON p.namespace=? AND p.term=q.t GROUP BY p.record_id ORDER BY s DESC,h DESC,p.record_id DESC LIMIT ?'
        def old():return db.execute(sql,(*(x for pair in q for x in pair),'s',k)).fetchall()
        def new():
            r=exact_shortcut(db,'s',q,k,df,n)
            return old() if r is None else r
        expected=old(); assert new()==expected
        times=[[],[]]
        for turn in range(a.runs):
            for j in ((0,1) if turn%2==0 else (1,0)):
                start=time.perf_counter();result=(old,new)[j]();times[j].append((time.perf_counter()-start)*1000);assert result==expected
        print(' + '.join(keys),'old/new ms (median, p95):',[(round(statistics.median(t),3),round(sorted(t)[math.ceil(.95*len(t))-1],3)) for t in times])
    db.close()

if __name__=='__main__':main()
