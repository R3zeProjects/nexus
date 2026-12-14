"""S04 standalone contract tests. Each test owns its disposable archive directory."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager
from dataclasses import replace
import errno
import hashlib
from pathlib import Path
import random
import shutil
import sqlite3
import tempfile
import threading
import unittest
from unittest.mock import patch

from nexus_f04 import QuotaError
from nexus_f04.archive import (
    ArchiveCounts, ArchiveFormatError, ArchiveLimits, ArchiveMismatch, ArchiveReceipt,
    BatchConflict, ColdArchive, read_legacy,
)
from nexus_f04.batch import Profile, prepare_document
from nexus_f04.documents import (
    Key, Material, ReferenceMismatch, Snapshot, VersionConflict, legacy_hash,
)


def item(doc="A", text="Lorem", *, ns="lab", owner="alice", version=1, source=None):
    return Material(Key(ns, owner, doc, version), source if source is not None else "doc:"+doc, text)


A = item()
B = item("B")
C = item("C","c")
OLD_SCHEMA = """CREATE TABLE cold_records (
    id INTEGER PRIMARY KEY AUTOINCREMENT, namespace TEXT NOT NULL, content_hash TEXT NOT NULL,
    source TEXT NOT NULL, doc_id TEXT NOT NULL DEFAULT '', text TEXT NOT NULL,
    entities_json TEXT NOT NULL DEFAULT '[]', tokens_json TEXT NOT NULL DEFAULT '[]',
    created_rev INTEGER NOT NULL DEFAULT 0)"""


def old_file(path):
    with closing(sqlite3.connect(path)) as db, db:
        db.execute(OLD_SCHEMA)
        for ns, doc, text in (("lab","A","Lorem"), ("lab","","текст"), ("other","B","Lorem")):
            db.execute("INSERT INTO cold_records(namespace,content_hash,source,doc_id,text,"
                       "entities_json,tokens_json,created_rev) VALUES(?,?,?,?,?,?,?,?)",
                       (ns,legacy_hash(text),"source",doc,text,'["Item"]','["abc","def"]',7))


def change(path, sql, args=()):
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.execute(sql,args)


@contextmanager
def injected(cls):
    original=sqlite3.connect
    def connect(*args,**kwargs):
        return original(*args,**kwargs,factory=cls)
    with patch("sqlite3.connect",side_effect=connect):
        yield


class ArchiveChecks(unittest.TestCase):
    def setUp(self):
        temp=tempfile.TemporaryDirectory(prefix="F04 cold # ")
        self.addCleanup(temp.cleanup)
        self.root=Path(temp.name)
        self.path=self.root/"База ? # %.sqlite"

    def create(self, **kw):
        return ColdArchive.create(self.path,"lab",**kw)

    def opened(self, ns="lab", **kw):
        return ColdArchive.open(self.path,ns,**kw)

    def write(self,db,*entries,name="test"):
        return db.write(name,Snapshot(entries),retain=True)

    def check_counts(self,db,*expected):
        self.assertEqual(db.audit(allowed=True),ArchiveCounts(*expected))

    def test_C01_new(self):
        db=self.create()
        self.assertTrue(self.path.is_file())
        self.assertEqual(self.opened().store_id,db.store_id)
        self.assertEqual(len(db.store_id),32)
        self.assertEqual(db.limits,ArchiveLimits())
        self.assertEqual(db.namespace,"lab")
        self.check_counts(db,0,0,0,0,0)
        self.assertIsNone(self.opened().lookup("missing",allowed=True))

    def test_C02_empty_and_single(self):
        db=self.create()
        first=self.write(db,name="empty")
        second=self.write(db,A)
        self.assertEqual((first.revision,second.revision),(1,2))
        self.assertIs(type(first),ArchiveReceipt)
        self.assertEqual(self.opened().load(first,allowed=True),Snapshot(()))
        self.assertEqual(self.opened().load(second,allowed=True),Snapshot((A,)))
        self.assertEqual(self.opened().lookup("test",allowed=True),second)
        self.check_counts(db,2,1,1,1,5)

    def test_C03_positions(self):
        db=self.create()
        batch=Snapshot((A,A,B,C,B))
        receipt=db.write("data",batch,retain=True)
        load=self.opened().load(receipt,allowed=True)
        self.assertEqual(load,batch)
        self.assertEqual(load.positions,(0,0,1,2,1))
        self.assertEqual(load.body_for,(0,0,1))
        self.check_counts(db,1,5,3,2,6)

    def test_C04_owner(self):
        db=self.create()
        second=item(owner="bob",source="not-a-command")
        batch=Snapshot((A,second))
        receipt=db.write("data",batch,retain=True)
        self.assertEqual(receipt.seal,batch.seal)
        for ref in batch.references:
            self.assertEqual(db.read(ref,allowed=True),"Lorem")
            self.assertRaises(ReferenceMismatch,db.read,replace(ref,source="other"),allowed=True)
        self.check_counts(self.opened(),1,2,2,1,5)

    def test_C05_repeat(self):
        db=self.create()
        token=self.write(db,A,C,A)
        self.assertEqual(self.write(self.opened(),A,C,A),token)
        for other in ((C,A,A),(A,C),(A,C,A,A),(replace(A,source="changed"),C,replace(A,source="changed")),
                      (replace(A,text="changed"),C,replace(A,text="changed"))):
            with self.assertRaises(BatchConflict):
                self.write(db,*other)
        self.assertEqual(self.opened().load(token,allowed=True),Snapshot((A,C,A)))
        self.check_counts(db,1,3,2,2,6)

    def test_C06_version(self):
        db=self.create()
        before=self.write(db,A)
        next_item=item(version=2,text="changed")
        after=self.write(db,next_item,A,name="new")
        self.assertEqual((before.revision,after.revision),(1,2))
        self.assertEqual(self.opened().load(before,allowed=True),Snapshot((A,)))
        self.assertEqual(db.load(after,allowed=True),Snapshot((next_item,A)))
        self.check_counts(db,2,3,2,2,12)

    def test_C07_late_conflict(self):
        db=self.create()
        first=self.write(db,A)
        for changed in (replace(A,source="wrong"),replace(A,text="other")):
            with self.assertRaises(VersionConflict):
                self.write(db,B,C,changed,name="late")
            self.assertIsNone(db.lookup("late",allowed=True))
            self.check_counts(db,1,1,1,1,5)
        self.assertEqual(self.write(db,C,name="later").revision,first.revision+1)

    def test_C08_namespaces(self):
        db=self.create()
        other=self.opened("other")
        x=self.write(db,A)
        y=self.write(other,item(ns="other"))
        self.assertEqual(x.revision,y.revision)
        self.assertEqual(x.store_id,y.store_id)
        self.assertRaises(ArchiveMismatch,db.load,y,allowed=True)
        self.assertRaises(ArchiveMismatch,other.load,x,allowed=True)
        self.assertRaises(ArchiveMismatch,db.write,"bad",Snapshot((B,item(ns="other"))),retain=True)
        self.assertRaises(ReferenceMismatch,other.read,Snapshot((A,)).references[0],allowed=True)
        self.check_counts(db,1,1,1,1,5)
        self.check_counts(other,1,1,1,1,5)

    def test_C09_permissions(self):
        db=self.create()
        token=self.write(db,A)
        ref=Snapshot((A,)).references[0]
        before=self.path.read_bytes()
        with patch("sqlite3.connect",side_effect=AssertionError("unexpected open")):
            self.assertRaises(PermissionError,db.write,"no",Snapshot((C,)))
            self.assertRaises(PermissionError,db.lookup,"test")
            self.assertRaises(PermissionError,db.load,token)
            self.assertRaises(PermissionError,db.read,ref)
            self.assertRaises(PermissionError,db.audit)
            self.assertRaises(PermissionError,read_legacy,self.root/"missing","lab")
            self.assertRaises(TypeError,db.write,"no",Snapshot((B,)),retain=1)
            self.assertRaises(TypeError,db.audit,allowed="yes")
        self.assertEqual(self.path.read_bytes(),before)
        self.assertNotIn("Lorem",repr(db)+repr(token))
        self.assertIsNone(db.lookup("no",allowed=True))

    def test_C10_types(self):
        for bad in (True,0.0,None):
            self.assertRaises(TypeError,ColdArchive.create,self.path,"lab",timeout_ms=bad)
        for size in (-1,60001):
            self.assertRaises(ValueError,ColdArchive.create,self.path,"lab",timeout_ms=size)
        self.assertRaises(ValueError,ColdArchive.create,self.path," lab")
        self.assertRaises(ValueError,ColdArchive.create,":memory:","lab")
        self.assertRaises(ValueError,ColdArchive.create,"file:archive?mode=memory","lab")
        self.assertRaises(TypeError,ColdArchive.create,self.path,"lab",limits={})
        self.assertFalse(self.path.exists())
        db=self.create(timeout_ms=0)
        self.assertRaises(TypeError,db.write,"x",(A,),retain=True)
        self.assertRaises(TypeError,db.lookup,1,allowed=True)
        self.assertRaises(TypeError,db.load,"id",allowed=True)
        self.assertRaises(TypeError,db.read,"text",allowed=True)
        for id_ in (""," a","a ","a\0b","🙂"*65):
            self.assertRaises(ValueError,db.write,id_,Snapshot((A,)),retain=True)
        self.assertEqual(self.write(db,A,name="🙂"*64).revision,1)

    def test_C11_closed_paths(self):
        self.assertRaises(FileNotFoundError,ColdArchive.open,self.path,"lab")
        self.assertFalse(self.path.exists())
        for data in (b"",b"Not an archive",b"SQLite format 3\0"+bytes(90)):
            self.path.write_bytes(data)
            self.assertRaises(ArchiveFormatError,ColdArchive.open,self.path,"lab")
            self.assertRaises(FileExistsError,ColdArchive.create,self.path,"lab")
            self.assertEqual(self.path.read_bytes(),data)
        old_file(self.root/"old.sqlite")
        self.assertRaises(ArchiveFormatError,ColdArchive.open,self.root/"old.sqlite","lab")

    def test_C12_file_replaced(self):
        db=self.create()
        old=self.write(db,A)
        original=self.root/"previous.sqlite"
        self.path.rename(original)
        self.assertRaises(FileNotFoundError,db.lookup,"test",allowed=True)
        self.assertFalse(self.path.exists())
        current=self.create()
        self.assertNotEqual(current.store_id,db.store_id)
        self.assertRaises(ArchiveMismatch,db.write,"new",Snapshot((B,)),retain=True)
        self.assertRaises(ArchiveMismatch,current.load,old,allowed=True)
        self.check_counts(current,0,0,0,0,0)

    def cap(self,field,n,seq,extra):
        db=self.create(limits=ArchiveLimits(**{field:n}))
        receipt=self.write(db,*seq)
        before=db.audit(allowed=True)
        self.assertEqual(self.write(db,*seq),receipt)
        with self.assertRaises(QuotaError) as err:
            self.write(db,*extra,name="extra")
        self.assertEqual(err.exception.resource,field)
        self.assertEqual(err.exception.maximum,n)
        self.assertGreater(err.exception.observed,n)
        self.assertEqual(self.opened().audit(allowed=True),before)
        self.assertEqual(db.load(receipt,allowed=True),Snapshot(tuple(seq)))
        self.assertIsNone(db.lookup("extra",allowed=True))

    def test_C13_batches(self):
        self.cap("max_batches",1,(A,),())

    def test_C14_positions(self):
        self.cap("max_positions",2,(A,A),(A,))

    def test_C15_versions(self):
        self.cap("max_versions",1,(A,),(B,))

    def test_C16_bodies(self):
        self.cap("max_bodies",1,(A,B),(C,))

    def test_C17_utf8(self):
        self.cap("max_body_bytes",6,(item(text="🙂Я"),),(C,))

    def test_C18_limits(self):
        self.assertRaises(TypeError,ArchiveLimits,max_versions=True)
        self.assertRaises(ValueError,ArchiveLimits,max_body_bytes=-1)
        self.assertRaises(ValueError,ArchiveLimits,max_batches=16385)
        caps=ArchiveLimits(max_body_bytes=0,max_positions=0)
        db=self.create(limits=caps)
        self.assertEqual(self.opened().limits,caps)
        self.write(db)
        with self.assertRaises(QuotaError):
            self.write(self.opened(),item(text=""),name="another")
        self.check_counts(db,1,0,0,0,0)

    def test_C19_payload(self):
        db=self.create()
        token=self.write(db,A)
        for query,param in (("body",b"Xorem"),("points",4),("octets",7),("hint","0"*32)):
            copy=self.root/(query+".sqlite")
            shutil.copyfile(self.path,copy)
            target=ColdArchive.open(copy,"lab")
            change(copy,"UPDATE f04_bodies SET "+query+"=?",(param,))
            self.assertRaises(ArchiveFormatError,target.load,token,allowed=True)
            self.assertRaises(ArchiveFormatError,target.audit,allowed=True)

    def test_C20_missing_position(self):
        db=self.create()
        token=self.write(db,A,C)
        change(self.path,"DELETE FROM f04_positions WHERE ordinal=0")
        self.assertRaises(ArchiveFormatError,db.load,token,allowed=True)
        self.assertRaises(ArchiveFormatError,db.audit,allowed=True)

    def test_C21_order(self):
        db=self.create()
        token=self.write(db,A,C)
        change(self.path,"UPDATE f04_positions SET doc_id=CASE doc_id WHEN 'A' THEN 'C' ELSE 'A' END")
        self.assertRaises(ArchiveFormatError,db.load,token,allowed=True)
        self.assertRaises(ArchiveFormatError,db.audit,allowed=True)

    def test_C22_orphan(self):
        db=self.create()
        self.write(db,A)
        change(self.path,"INSERT INTO f04_versions(ns,owner,doc_id,version,source,digest) "
                         "SELECT ns,owner,'orphan',version,source,digest FROM f04_versions")
        self.assertRaises(ArchiveFormatError,db.audit,allowed=True)

    def test_C23_format(self):
        db=self.create()
        self.write(db,A)
        for i,query in enumerate(("PRAGMA user_version=9",
                                  "CREATE TABLE unexpected(id INT)",
                                  "UPDATE f04_info SET max_versions=1",
                                  "UPDATE f04_batches SET seal='"+("0"*64)+"'",
                                  "UPDATE f04_scopes SET revision=7")):
            copy=self.root/f"{i}.sqlite"
            shutil.copyfile(self.path,copy)
            change(copy,query)
            with self.assertRaises(ArchiveFormatError):
                ColdArchive.open(copy,"lab").audit(allowed=True)

    def test_C24_busy(self):
        db=self.create(timeout_ms=0)
        first=self.write(db,A)
        with closing(sqlite3.connect(self.path,isolation_level=None)) as other:
            other.execute("BEGIN IMMEDIATE")
            self.assertEqual(db.load(first,allowed=True),Snapshot((A,)))
            with self.assertRaises(sqlite3.OperationalError) as error:
                self.write(db,C,name="next")
            if hasattr(error.exception,"sqlite_errorcode"):
                self.assertEqual(error.exception.sqlite_errorcode,sqlite3.SQLITE_BUSY)
            other.rollback()
        self.assertEqual(self.write(db,C,name="next").revision,2)

    def test_C25_sqlite_full(self):
        class Full(sqlite3.Connection):
            def execute(self,sql,*params):
                if sql.strip().upper().startswith("BEGIN IMMEDIATE"):
                    pages=super().execute("PRAGMA page_count").fetchone()[0]
                    limit=super().execute(f"PRAGMA max_page_count={pages}").fetchone()[0]
                    assert pages==limit
                return super().execute(sql,*params)
        db=self.create()
        first=self.write(db,A)
        big=item("big","x"*262144)
        with injected(Full):
            with self.assertRaises(sqlite3.OperationalError) as error:
                self.write(db,C,big,name="full")
            if hasattr(error.exception,"sqlite_errorcode"):
                self.assertEqual(error.exception.sqlite_errorcode,sqlite3.SQLITE_FULL)
            else:
                self.assertIn("full",str(error.exception).lower())
        self.check_counts(self.opened(),1,1,1,1,5)
        self.assertIsNone(db.lookup("full",allowed=True))
        self.assertEqual(db.load(first,allowed=True),Snapshot((A,)))
        self.assertEqual(self.write(db,C,big,name="full").revision,2)

    def test_C26_commit_error(self):
        class Refuse(sqlite3.Connection):
            def commit(self):
                raise OSError(errno.EIO,"synthetic commit error")
        db=self.create()
        self.write(db,A)
        with injected(Refuse):
            self.assertRaises(OSError,self.write,db,B,C,name="later")
        self.check_counts(db,1,1,1,1,5)
        self.assertEqual(self.write(db,B,C,name="later").revision,2)

    def test_C27_concurrent(self):
        db=self.create()
        barrier=threading.Barrier(6)
        def run(index):
            worker=self.opened()
            barrier.wait(timeout=15)
            return self.write(worker,A,C,name="shared" if index%2 else f"b-{index}")
        with ThreadPoolExecutor(max_workers=6) as pool:
            receipts=list(pool.map(run,range(6)))
        self.assertEqual(len(set(receipts[1::2])),1)
        self.assertEqual(sorted(set(r.revision for r in receipts)),[1,2,3,4])
        self.check_counts(db,4,8,2,2,6)

    def test_C28_legacy(self):
        old_file(self.path)
        before=self.path.read_bytes()
        rows=read_legacy(self.path,"lab",allowed=True)
        self.assertEqual([r.label.record_id for r in rows],[1,2])
        self.assertEqual(rows[1].label.doc_id,"")
        self.assertEqual(rows[0].label.created_rev,7)
        self.assertEqual(rows[0].text,"Lorem")
        self.assertEqual(rows[1].entities,("Item",))
        self.assertEqual(rows[0].tokens,("abc","def"))
        self.assertTrue({"owner","version","trusted","positions","original"}<=set(rows[0].unknown_fields))
        self.assertEqual(len(read_legacy(self.path,"other",allowed=True)),1)
        self.assertEqual(read_legacy(self.path,"absent",allowed=True),())
        self.assertEqual(self.path.read_bytes(),before)
        self.assertEqual(list(self.root.iterdir()),[self.path])

    def test_C29_legacy_corrupt(self):
        old_file(self.path)
        for i,field in enumerate(("content_hash='0000'","entities_json='{}'",
                                  "tokens_json='[1]'","tokens_json='['","text='wrong'")):
            copy=self.root/str(i)
            shutil.copyfile(self.path,copy)
            change(copy,"UPDATE cold_records SET "+field+" WHERE id=2")
            self.assertRaises(ArchiveFormatError,read_legacy,copy,"lab",allowed=True)

    def test_C30_legacy_limits(self):
        old_file(self.path)
        for limit in (ArchiveLimits(max_positions=1),ArchiveLimits(max_bodies=1),
                      ArchiveLimits(max_body_bytes=14)):
            self.assertRaises(QuotaError,read_legacy,self.path,"lab",allowed=True,limits=limit)
        rows=read_legacy(self.path,"lab",allowed=True,limits=ArchiveLimits(max_body_bytes=15))
        self.assertEqual(len(rows),2)
        self.assertEqual(len(read_legacy(self.path,"other",allowed=True,
                                         limits=ArchiveLimits(max_body_bytes=5))),1)

    def test_C31_sidecars(self):
        old_file(self.path)
        for ext in ("-wal","-shm","-journal"):
            copy=self.root/("old"+ext+".sqlite")
            shutil.copyfile(self.path,copy)
            Path(str(copy)+ext).touch()
            self.assertRaises(ArchiveFormatError,read_legacy,copy,"lab",allowed=True)
        other=self.root/"new.sqlite"
        ColdArchive.create(other,"lab")
        self.assertRaises(ArchiveFormatError,read_legacy,other,"lab",allowed=True)

    def test_C32_literal(self):
        db=self.create()
        values=("","  ","\tHello\r\n","\0中\0Я🙂","é","e\u0301")
        snap=Snapshot(tuple(item(str(i),s) for i,s in enumerate(values)))
        token=db.write("literal",snap,retain=True)
        self.assertEqual(self.opened().load(token,allowed=True),snap)
        self.check_counts(db,1,6,6,6,sum(len(s.encode()) for s in values))
        with closing(sqlite3.connect(self.path)) as conn:
            for body,points,octets,hint,digest in conn.execute(
                    "SELECT body,points,octets,hint,digest FROM f04_bodies"):
                text=body.decode()
                self.assertEqual((points,octets,hint,digest),
                                 (len(text),len(body),legacy_hash(text),hashlib.sha256(body).hexdigest()))

    def test_C33_rebuild_plan(self):
        snap=Snapshot((item(text="аааа"),B))
        db=self.create()
        token=db.write("snapshot",snap,retain=True)
        loaded=self.opened().load(token,allowed=True)
        def plan(source):
            return prepare_document(source,source.references[0],Profile(2,1,True)).dispatch(
                "test",(False,True,False))
        self.assertEqual(plan(snap),plan(loaded))
        self.assertEqual([t.payload for t in plan(loaded).tasks],["[A#1] аа","[A#3] аа"])

    def test_C34_backup(self):
        db=self.create()
        tokens=[self.write(db,A,C,A,name="first"),self.write(db,B,C,name="second")]
        target=self.root/"saved.sqlite"
        with closing(sqlite3.connect(self.path)) as source,closing(sqlite3.connect(target)) as backup:
            source.backup(backup)
        newer=self.write(db,A,name="newer")
        old=ColdArchive.open(target,"lab")
        for receipt in tokens:
            self.assertEqual(old.load(receipt,allowed=True),db.load(receipt,allowed=True))
        self.assertIsNone(old.lookup("newer",allowed=True))
        self.assertRaises(ArchiveMismatch,old.load,newer,allowed=True)
        self.check_counts(old,2,5,3,2,6)

    def test_C35_separate(self):
        db=self.create()
        other=ColdArchive.create(self.root/"second.sqlite","lab")
        x=self.write(db,A)
        y=self.write(other,A)
        self.assertEqual(x.seal,y.seal)
        for wrong in (y,replace(x,revision=2),replace(x,batch_id="absent"),
                      replace(x,seal=Snapshot((C,)).seal)):
            self.assertRaises(ArchiveMismatch,db.load,wrong,allowed=True)
        self.assertRaises(TypeError,replace,x,revision=True)

    def test_C36_generated(self):
        db=self.create()
        rng=random.Random(404)
        inputs=[item(str(i),str(i%7),owner=str(i%4)) for i in range(32)]
        receipts=[]
        versions=set()
        bodies=set()
        positions=0
        for n in range(48):
            selected=tuple(rng.choices(inputs,k=rng.randrange(16)))
            snap=Snapshot(selected)
            versions.update(snap.references)
            bodies.update(x.text for x in selected)
            positions+=len(selected)
            token=db.write("seq-"+str(n),snap,retain=True)
            receipts.append((token,snap))
        db=self.opened()
        rng.shuffle(receipts)
        for token,snap in receipts:
            self.assertEqual(db.load(token,allowed=True),snap)
            self.assertEqual(db.write(token.batch_id,snap,retain=True),token)
        self.check_counts(db,48,positions,len(versions),len(bodies),len(bodies))


if __name__=="__main__":
    unittest.main(verbosity=2)
