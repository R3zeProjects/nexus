"""SQLite archive optimizations. Existing ranking uses stem DF, NOT raw-posting DF."""
from collections import Counter
import json
import sqlite3


def tokens(expr):
    return f"json_each(CASE WHEN json_valid({expr}) THEN {expr} ELSE '[]' END)"


def hydrate_stats(store):
    db, ns = store._conn, store.namespace
    # Keep the legacy path on SQLite builds without JSON1.
    try:
        db.execute("SELECT value FROM json_each('[1]')").fetchone()
    except sqlite3.OperationalError:
        for ch, raw in db.execute('SELECT content_hash,tokens_json FROM cold_records WHERE namespace=?',(ns,)):
            store._cold_hashes.add(ch)
            store._cold_count += 1
            try:
                store._df.update(set(json.loads(raw)))
            except ValueError:
                pass
        return
    db.execute('SAVEPOINT nx_df')
    try:
        exists = db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='cold_df_v3'").fetchone()
        if not exists:
            db.execute('CREATE TABLE cold_df_v3(ns TEXT NOT NULL,term TEXT NOT NULL,n INTEGER NOT NULL, PRIMARY KEY(ns,term)) WITHOUT ROWID')
            db.execute('INSERT INTO cold_df_v3 SELECT r.namespace,j.value,count(DISTINCT r.id) FROM cold_records r, '+tokens('r.tokens_json')+' j GROUP BY r.namespace,j.value')
            add = ('INSERT INTO cold_df_v3 SELECT DISTINCT new.namespace,value,1 FROM '+tokens('new.tokens_json')+' WHERE true ON CONFLICT(ns,term) DO UPDATE SET n=n+1;')
            sub = ('UPDATE cold_df_v3 SET n=n-1 WHERE ns=old.namespace AND term IN (SELECT value FROM '+tokens('old.tokens_json')+'); DELETE FROM cold_df_v3 WHERE ns=old.namespace AND term IN (SELECT value FROM '+tokens('old.tokens_json')+') AND n=0;')
            for op, event, body in [('ai','INSERT',add),('ad','DELETE',sub),('au','UPDATE OF namespace,tokens_json',sub+add)]:
                db.execute(f'CREATE TRIGGER nx_cold_df_{op} AFTER {event} ON cold_records BEGIN {body} END')
        store._df.update(dict(db.execute('SELECT term,n FROM cold_df_v3 WHERE ns=?',(ns,))))
        for (h,) in db.execute('SELECT content_hash FROM cold_records WHERE namespace=?',(ns,)):
            store._cold_hashes.add(h)
            store._cold_count += 1
    except BaseException:
        db.execute('ROLLBACK TO nx_df')
        raise
    finally:
        db.execute('RELEASE nx_df')


def batch_archive(store, items, rev, entities_fn, terms_fn, index_fn):
    """Bound temporary payloads; publish counters/hashes only after transaction commit."""
    if not items:
        return 0
    db, ns = store._conn, store.namespace
    new = set()
    counts = Counter()
    base = 'INSERT INTO cold_records(namespace,content_hash,source,doc_id,text,entities_json,tokens_json,created_rev) VALUES '
    with store._lock, db:
        for off in range(0,len(items),64):
            records = []
            metadata = {}
            for raw, src, doc_id in items[off:off+64]:
                text = (raw or '').strip()
                if not text:
                    continue
                h = store._hash(text)
                if h in new or h in store._cold_hashes:
                    continue
                ents = entities_fn(text,max_items=12)
                toks = sorted(set(terms_fn(text)))
                counts.update(toks)
                new.add(h)
                records.append((ns,h,src or 'turn',doc_id or '',text,json.dumps(ents,ensure_ascii=False),json.dumps(toks,ensure_ascii=False),int(rev)))
                metadata[h] = (index_fn(text,toks,ents),text)
            if not records:
                continue
            if sqlite3.sqlite_version_info >= (3,35,0):
                sql = base + ','.join(['(?,?,?,?,?,?,?,?)']*len(records)) + ' RETURNING content_hash,id'
                pairs = db.execute(sql,[v for row in records for v in row]).fetchall()
            else:
                pairs = [(row[1],db.execute(base+'(?,?,?,?,?,?,?,?)',row).lastrowid) for row in records]
            db.executemany('INSERT OR IGNORE INTO cold_postings(namespace,term,record_id) VALUES(?,?,?)', ((ns,t,rid) for h,rid in pairs for t in metadata[h][0]))
            if store._has_fts5:
                db.executemany('INSERT INTO cold_fts(rowid,text) VALUES(?,?)',((rid,metadata[h][1]) for h,rid in pairs))
        # Keep the same instance lock through commit and publication.
        db.commit()
        if new:
            store._cold_hashes.update(new)
            store._df.update(counts)
            store._cold_count += len(new)
            store._archive_rev += 1
            store._probe_cache.clear()
        return len(new)


def exact_shortcut(db, ns, chunk, limit, stem_df, count=None):
    """Return SQL's exact top candidates or None to request original GROUP BY.

    Every row matching all positive terms attains the maximum possible score.
    Scan bounded descending IDs of one anchor. Unlike stopword deletion, this
    cannot suppress a common-only match. Handles one-term probes in O(limit).
    """
    if not chunk or len(chunk)>12 or any(w<=0 for _,w in chunk):
        return None
    anchor = min((t for t,_ in chunk),key=lambda t:stem_df.get(t,1))
    others = [t for t,_ in chunk if t!=anchor]
    sql = ('SELECT a.record_id FROM (SELECT record_id FROM cold_postings WHERE namespace=? AND term=? '
           'ORDER BY record_id DESC LIMIT ?) a ')
    params = [ns,anchor,limit if not others else max(512,limit*4)]
    if others:
        sql += 'WHERE '+' AND '.join('EXISTS(SELECT 1 FROM cold_postings p WHERE p.namespace=? AND p.term=? AND p.record_id=a.record_id)' for _ in others)+' '
        for t in others:
            params.extend((ns,t))
    ids = db.execute(sql+'ORDER BY a.record_id DESC LIMIT ?',(*params,limit)).fetchall()
    if others and len(ids)<limit:
        # A document outside the rare union can gain at most the common-term
        # score. Only discard common-only documents when this bound proves it.
        if count is None:
            return None
        rare = [t for t,_ in chunk if stem_df.get(t,1) <= count*0.5]
        if not rare or len(rare)==len(chunk):
            return None
        cap = min(700,max(128,4*limit))
        marks = ','.join('?' for _ in rare)
        candidates = [r[0] for r in db.execute('SELECT DISTINCT record_id FROM cold_postings WHERE namespace=? AND term IN ('+marks+') LIMIT ?', (ns,*rare,cap+1))]
        if not limit<=len(candidates)<=cap:
            return None
        vs = ','.join(['(?)']*len(candidates)); qs = ','.join(['(?,?)']*len(chunk))
        sql = (f'WITH ids(id) AS (VALUES {vs}), q(t,w) AS (VALUES {qs}) '
               'SELECT ids.id,SUM(q.w) AS s,COUNT(*) AS h FROM ids CROSS JOIN q CROSS JOIN cold_postings p '
               'WHERE p.namespace=? AND p.term=q.t AND p.record_id=ids.id '
               'GROUP BY ids.id ORDER BY s DESC,h DESC,ids.id DESC LIMIT ?')
        ranked = db.execute(sql,(*candidates,*(x for pair in chunk for x in pair),ns,limit)).fetchall()
        bound = sum(w for t,w in chunk if t not in rare)
        return ranked if len(ranked)==limit and ranked[-1][1]>bound+1e-10*(1+bound) else None
    weight = sum(w for _,w in chunk)
    return [(rid,weight,len(chunk)) for (rid,) in ids]
