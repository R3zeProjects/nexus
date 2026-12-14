"""Pure public F04 S03 checks. No fixtures, temporary DB, model or installed Nexus needed."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import FrozenInstanceError, replace
from itertools import permutations, product
import random
import unittest

from nexus_f04 import Limits, QuotaError
from nexus_f04.documents import Key, Material, Page, ReferenceMismatch, Snapshot
from nexus_f04.batch import (
    ChunkerError, Link, MappingError, Profile, Reply, prepare_document, prepare_many, prepare_one,
)

SKIP = "dedup_skipped"


def replies(data):
    return tuple(Reply(t.link, "s"+str(i)) for i,t in enumerate(data.tasks))


def result(plan, mask=None):
    ready = plan.dispatch("test", skipped=mask)
    return ready.project(replies(ready)[::-1])


def document(text="abcdefgh", name="D", owner="alpha", version=1, source="doc:D"):
    item=Material(Key("demo",owner,name,version),source,text)
    snapshot=Snapshot((item,))
    return snapshot,snapshot.references[0]


def body_chunks(value, *, max_chars, overlap):
    if not value.strip():
        return []
    return [value[i:i+max_chars] for i in range(0,len(value),max_chars)]


class BatchChecks(unittest.TestCase):
    def quota(self, resource, fn, *args):
        with self.assertRaises(QuotaError) as err:
            fn(*args)
        self.assertEqual(err.exception.resource,resource)
        self.assertGreater(err.exception.observed,err.exception.maximum)

    def test_B01_single(self):
        plan=prepare_one(" A ")
        self.assertEqual(plan.parts[0].text,"A")
        self.assertEqual(plan.ranges,((0,1),))
        self.assertEqual(result(plan).public(),"s0")
        self.assertEqual(result(plan,(True,)).public(),SKIP)
        self.assertEqual(result(plan).statuses,("s0",))

    def test_B02_blank(self):
        for text,source in product((""," ","\r\n\t","\u00a0"),(False,True)):
            profile=Profile(source=source)
            plan=prepare_one(text,profile)
            self.assertEqual((plan.ranges,plan.parts),(((0,0),),()))
            self.assertEqual(result(plan).public(),"empty")
            self.assertEqual(result(prepare_document(*document(text),profile)).public(),
                             {"doc_id":"D","chunks":0,"statuses":0})

    def test_B03_last_position(self):
        plan=prepare_one("abcdefgh",Profile(4,0))
        self.assertEqual(result(plan).public(),"chunked:2:s1")
        self.assertEqual(result(plan,(False,True)).public(),"chunked:2:"+SKIP)
        self.assertEqual(result(plan,(True,False)).public(),"chunked:2:s0")

    def test_B04_empty_ranges(self):
        self.assertEqual(result(prepare_many([])).public(),[])
        data=prepare_many(["","a"," ", "bcde","\t"],Profile(2,0))
        self.assertEqual(data.ranges,((0,0),(0,1),(1,1),(1,3),(3,3)))
        self.assertEqual([(p.input_index,p.ordinal) for p in data.parts],[(1,0),(3,0),(3,1)])
        self.assertEqual(result(data).public(),["s0","s1","s2"])
        self.assertEqual([result(data).by_input(i) for i in range(5)],
                         [(),("s0",),(),("s1","s2"),()])

    def test_B05_middle_duplicate(self):
        data=prepare_many(["A","A","B"])
        out=data.dispatch("id",skipped=(False,True,False))
        self.assertEqual(out.slots,(0,None,1))
        self.assertEqual([t.payload for t in out.tasks],["A","B"])
        self.assertEqual([t.link.ordinal for t in out.tasks],[0,1])
        self.assertEqual(out.project(replies(out)).public(),["s0",SKIP,"s1"])

    def test_B06_no_auto_dedup(self):
        data=prepare_many(["A"," A ","A"])
        self.assertEqual(data.dispatch("id").slots,(0,1,2))
        self.assertEqual(result(data).statuses,("s0","s1","s2"))
        self.assertEqual(result(data,(True,False,True)).statuses,(SKIP,"s0",SKIP))
        self.assertEqual(result(data,(True,)*3).public(),[SKIP]*3)
        self.assertEqual(data.dispatch("id",(True,)*3).tasks,())

    def test_B07_unordered(self):
        data=prepare_many(["abc","d","efg"],Profile(1,0))
        dispatch=data.dispatch("id",(True,False,True,False,False,False,True))
        self.assertEqual(dispatch.slots,(None,0,None,1,2,3,None))
        items=replies(dispatch)
        out=dispatch.project((items[2],items[0],items[3],items[1]))
        self.assertEqual(out.by_input(2),("s2","s3",SKIP))
        self.assertEqual(out.statuses,(SKIP,"s0",SKIP,"s1","s2","s3",SKIP))

    def test_B08_document_tags(self):
        data=prepare_document(*document(),Profile(4,0))
        self.assertEqual([p.text for p in data.parts],["abcd","efgh"])
        self.assertEqual([t.payload for t in data.dispatch("d").tasks],
                         ["[D#1] abcd","[D#2] efgh"])
        self.assertEqual(result(data).public(),{"doc_id":"D","chunks":2,"statuses":2})
        self.assertEqual(result(data,(True,False)).public(),result(data).public())
        self.assertEqual(result(prepare_document(*document("A"))).public(),
                         {"doc_id":"D","chunks":1,"statuses":1})

    def test_B09_exact_citations(self):
        snap,ref=document("aaaa")
        page=Page(snap,ref,2,1)
        plan=prepare_document(snap,ref,Profile(2,1,True))
        self.assertEqual(tuple(p.citation for p in plan.parts),page.citations)
        self.assertEqual([page.quote(p.citation) for p in plan.parts],["aa"]*3)
        self.assertEqual([(p.span.start,p.span.end,p.span.overlap) for p in plan.parts],
                         [(0,2,0),(1,3,1),(2,4,1)])
        self.assertEqual([t.payload for t in plan.dispatch("a",(False,True,False)).tasks],
                         ["[D#1] aa","[D#3] aa"])
        self.assertEqual(plan.dispatch("a",(False,True,False)).slots,(0,None,1))

    def test_B10_wrong_source(self):
        snap,ref=document("xxxx")
        other,foreign=document("xxxx",owner="beta")
        self.assertRaises(ReferenceMismatch,prepare_document,snap,foreign)
        self.assertRaises(TypeError,prepare_document,"text",ref)
        self.assertRaises(TypeError,prepare_document,snap,"doc:D")
        data=prepare_document(snap,ref,Profile(source=True))
        self.assertRaises(ReferenceMismatch,Page(other,foreign).quote,data.parts[0].citation)

    def test_B11_unicode(self):
        text=" \tБ.\r\n👩\u200d💻\0 е\u0308\n   "
        for width,over in ((1,0),(3,2),(4,1),(9,2)):
            data=prepare_one(text,Profile(width,over,True))
            self.assertEqual("".join(p.text[p.span.overlap:] for p in data.parts),text)
            for p in data.parts:
                self.assertEqual(p.text,text[p.span.start:p.span.end])
                self.assertIsNone(p.citation)

    def test_B12_unknown_coordinates(self):
        for profile in (Profile(2,0),Profile(2,0,False,body_chunks)):
            plan=prepare_document(*document("aaaa"),profile)
            for p in plan.parts:
                self.assertIsNone(p.span)
                self.assertIsNone(p.citation)
                self.assertIsNotNone(p.reference)
        self.assertIsNone(prepare_one("exact").parts[0].span)

    def test_B13_once(self):
        calls=[]
        def custom(text, *, max_chars, overlap):
            calls.append((text,max_chars,overlap))
            return body_chunks(text,max_chars=max_chars,overlap=overlap)
        profile=Profile(4,0,False,custom)
        for plan in (prepare_one("abcdefgh",profile), prepare_document(*document(),profile),
                     prepare_many(["a","", "b"],profile)):
            result(plan)
            result(plan)
        self.assertEqual(calls,[(t,4,0) for t in ("abcdefgh","abcdefgh","a","","b")])

    def test_B14_copy(self):
        source=["one","two"]
        reused=[]
        def custom(t,**_):
            source[:]=["mutated"]
            reused[:]=[t.upper()]
            return reused
        plan=prepare_many(source,Profile(chunker=custom))
        reused.clear()
        self.assertEqual([p.text for p in plan.parts],["ONE","TWO"])
        calls=[]
        profile=Profile(chunker=lambda x,**kw:calls.append(x) or [x])
        self.assertRaises(TypeError,prepare_many,["ok",7],profile)
        self.assertRaises(UnicodeError,prepare_many,["ok","\ud800"],profile)
        self.assertEqual(calls,[])

    def test_B15_invalid_plugin(self):
        self.assertTrue(issubclass(ChunkerError,ValueError))
        for bad in (None,"text",[""],[False],["ok",None],["\ud800"],["long"],[],iter(["x"]),("x",)):
            profile=Profile(3,0,False,lambda *a,**kw:bad)
            self.assertRaises(ChunkerError,prepare_one,"foo",profile)
        self.assertRaises(ChunkerError,prepare_one,"  ",Profile(chunker=lambda *a,**kw:["invented"]))

    def test_B16_plugin_failure(self):
        calls=[]
        def bad(text,**_):
            calls.append(text)
            if text=="end":
                raise RuntimeError("private content")
            return [text]
        with self.assertRaises(ChunkerError) as err:
            prepare_many(["a","end"],Profile(chunker=bad))
        self.assertEqual(calls,["a","end"])
        self.assertNotIn("private content",str(err.exception))
        self.assertIsNone(err.exception.__context__)
        self.assertEqual(result(prepare_many(["a","end"])).public(),["s0","s1"])
        for error in (MemoryError,KeyboardInterrupt,SystemExit):
            def stop(*_,**kw): raise error()
            self.assertRaises(error,prepare_one,"abc",Profile(chunker=stop))

    def test_B17_types(self):
        class Text(str): pass
        class Entries(list): pass
        for bad in (Text("x"),b"x",True,1,None):
            self.assertRaises(TypeError,prepare_one,bad)
            self.assertRaises(TypeError,prepare_many,[bad])
            self.assertRaises(TypeError,prepare_one,"x",bad)
        for bad in ("hi",Entries(["a"]),(),iter(["hi"]),None):
            self.assertRaises(TypeError,prepare_many,bad)
        self.assertRaises(TypeError,Profile,True,0)
        self.assertRaises(TypeError,Profile,6,True)
        self.assertRaises(ValueError,Profile,6,6)
        self.assertRaises(ValueError,Profile,6,-1)
        self.assertRaises(TypeError,Profile,source=1)
        self.assertRaises(TypeError,Profile,limits=None)
        self.assertRaises(TypeError,Profile,chunker=0)
        self.assertRaises(ValueError,Profile,chunker=body_chunks,source=True)
        self.assertRaises(UnicodeError,prepare_one,"\udc00")

    def test_B18_input_limits(self):
        self.assertEqual(len(prepare_many([""]*4096).ranges),4096)
        self.quota("max_items",prepare_many,[""]*4097)
        for key,cap in (("max_input_chars",3),("max_input_bytes",7)):
            def bound(n): return Profile(limits=Limits(**{key:n}))
            self.assertEqual(len(prepare_many(["Я","🙂a"],bound(cap)).parts),2)
            self.quota(key,prepare_many,["Я","🙂a"],bound(cap-1))

    def test_B19_output_limits(self):
        for key,cap in (("max_windows",2),("max_window_chars",4),("max_output_bytes",7)):
            def bound(n): return Profile(limits=Limits(**{key:n}))
            self.assertEqual(len(prepare_many(["ab","🙂a"],bound(cap)).parts),2)
            self.quota(key,prepare_many,["ab","🙂a"],bound(cap-1))
        snap,ref=document("abcdefgh",name="Я"*512)
        total=sum(len((f"[{ref.key.doc_id}#{i}] abcd").encode()) for i in (1,2))
        def limit(n): return Profile(4,0,limits=Limits(max_output_bytes=n))
        self.assertEqual(len(prepare_document(snap,ref,limit(total)).parts),2)
        self.quota("max_output_bytes",prepare_document,snap,ref,limit(total-1))
        self.quota("max_windows",prepare_one,"a",Profile(
            chunker=lambda *a,**kw:["x"]*3,limits=Limits(max_windows=2)))

    def test_B20_mask_and_attempt(self):
        data=prepare_many(["A","B"])
        for invalid in ("", " a","a ","a\tb","a\0b","a"*129,"🙂"*33):
            self.assertRaises(ValueError,data.dispatch,invalid)
        data.dispatch("🙂"*32)
        for invalid in (False,None,1,b"x"):
            self.assertRaises(TypeError,data.dispatch,invalid)
        for mask in ((False,),(),(False,True,False)):
            self.assertRaises(MappingError,data.dispatch,"run",mask)
        for mask in ([False,True],(0,False),(None,False),False,"01"):
            self.assertRaises(TypeError,data.dispatch,"run",mask)

    def test_B21_incomplete_or_duplicate(self):
        data=prepare_many(["a","b"]).dispatch("id")
        first,second=replies(data)
        for wrong in ((),(first,),(first,first),(first,replace(first,status="other")),
                      (first,second,first),(first,Reply(replace(first.link,ordinal=7),"bad"))):
            self.assertRaises(MappingError,data.project,wrong)
        self.assertRaises(TypeError,data.project,[first,second])
        self.assertRaises(TypeError,data.project,(first,"s1"))
        self.assertEqual(data.project((second,first)).public(),["s0","s1"])
        self.assertRaises(MappingError,prepare_many([]).dispatch("none").project,(first,))

    def test_B22_wrong_attempt(self):
        base=prepare_many(["a","a"])
        data=base.dispatch("id",(True,False))
        for other in (base.dispatch("retry",(True,False)),base.dispatch("id",(False,True)),
                      prepare_many([" a","a"]).dispatch("id",(True,False)),
                      prepare_many(["a","a",""]).dispatch("id",(True,False))):
            self.assertRaises(MappingError,data.project,replies(other))
        self.assertEqual(data.project(replies(base.dispatch("id",(True,False)))).statuses,(SKIP,"s0"))

    def test_B23_link(self):
        good="a"*64
        self.assertRaises(TypeError,Reply,"not a link","ok")
        for bad in ("",good+"a","A"*64,"a"*63+" ","a"*63+"\n"):
            self.assertRaises(ValueError,Link,bad,0)
        self.assertRaises(TypeError,Link,b"1"*64,0)
        for bad in (True,False,0.0,None):
            self.assertRaises(TypeError,Link,good,bad)
        for bad in (-1,100000):
            self.assertRaises(ValueError,Link,good,bad)
        self.assertEqual(Link(good,99999).ordinal,99999)

    def test_B24_status(self):
        link=Link("b"*64,0)
        self.assertEqual(Reply(link,"🙂"*64).status,"🙂"*64)
        for status in (""," "," a","a ","a\nb","a\0b","a"*257,"🙂"*64+"a",SKIP):
            self.assertRaises(ValueError,Reply,link,status)
        for status in (None,1,False,b"ok"):
            self.assertRaises(TypeError,Reply,link,status)
        self.assertRaises(UnicodeError,Reply,link,"x\ud800")

    def test_B25_immutable(self):
        secret="private-text"
        plan=prepare_document(*document(secret,secret,secret))
        data=plan.dispatch(secret)
        reply=Reply(data.tasks[0].link,secret)
        out=data.project((reply,))
        for obj,attr in ((plan,"parts"),(plan.parts[0],"text"),(data,"tasks"),
                         (data.tasks[0],"payload"),(reply,"status"),(out,"statuses")):
            self.assertNotIn(secret,repr(obj))
            self.assertRaises((AttributeError,FrozenInstanceError),setattr,obj,attr,None)
        out.public().clear()
        self.assertEqual(out.public()["doc_id"],secret)
        values=result(prepare_many(["x"]))
        values.public().clear()
        self.assertEqual(values.public(),["s0"])

    def test_B26_input_index(self):
        out=result(prepare_many(["a","b"]))
        for index in (-1,2,3):
            self.assertRaises(IndexError,out.by_input,index)
        for index in (True,"1",None):
            self.assertRaises(TypeError,out.by_input,index)
        self.assertRaises(IndexError,result(prepare_many([])).by_input,0)

    def test_B27_exhaustive(self):
        total=0
        for n in range(6):
            plan=prepare_many(["A"]*n)
            for mask in product((False,True),repeat=n):
                data=plan.dispatch("ordered",mask)
                visible=[i for i,skip in enumerate(mask) if not skip]
                expected=[SKIP if skip else "s"+str(visible.index(i)) for i,skip in enumerate(mask)]
                for response in permutations(replies(data)):
                    self.assertEqual(data.project(response).public(),expected)
                    total+=1
        self.assertEqual(total,415)

    def test_B28_generated(self):
        rng=random.Random(304)
        for trial in range(512):
            raw=["".join(rng.choices("Я🙂.x",k=rng.randrange(9))) for _ in range(rng.randrange(10))]
            expected=[]
            plan=prepare_many(raw,Profile(3,0,True))
            # The corpus contains no space after punctuation, so every cut is hard.
            windows=[[s[j:j+3] for j in range(0,len(s),3)] for s in raw]
            sent=[]
            mask=[]
            for row in windows:
                group=[]
                for body in row:
                    skip=bool(rng.randrange(2))
                    mask.append(skip)
                    group.append(SKIP if skip else "s"+str(len(sent)))
                    if not skip:
                        sent.append(body)
                expected.append(tuple(group))
            data=plan.dispatch(str(trial),tuple(mask))
            self.assertEqual([t.payload for t in data.tasks],sent)
            packets=list(replies(data))
            rng.shuffle(packets)
            out=data.project(tuple(packets))
            self.assertEqual([out.by_input(i) for i in range(len(raw))],expected)

    def test_B29_repeat_and_overlap(self):
        compat=prepare_one("abcdefgh",Profile(5,2))
        exact=prepare_one("abcdefgh",Profile(5,2,True))
        self.assertEqual([p.text for p in compat.parts],["abcde","defgh","gh"])
        self.assertEqual([p.text for p in exact.parts],["abcde","defgh"])
        pieces=prepare_one("z"*1024,Profile(4,3,True)).parts
        self.assertEqual([(p.span.start,p.span.end) for p in pieces],[(i,i+4) for i in range(1021)])

    def test_B30_threads(self):
        plan=prepare_many(["one","two","one"])
        def calculate(i):
            data=plan.dispatch("trial-"+str(i),(False,False,True))
            return data.tasks[0].link.fingerprint,data.project(replies(data)).statuses
        with ThreadPoolExecutor(max_workers=8) as pool:
            outcomes=list(pool.map(calculate,range(64)))
        self.assertEqual(len(set(outcomes)),64)
        self.assertEqual(outcomes,[calculate(i) for i in range(64)])

    def test_B31_fingerprint(self):
        plans=[prepare_one("A"),prepare_many(["A"]),prepare_one("A",Profile(source=True)),
               prepare_one("A",Profile(10,0)),prepare_one("A",Profile(chunker=body_chunks)),
               prepare_one("A",Profile(limits=Limits(max_input_bytes=1)))]
        for opts in ({},{"owner":"other"},{"source":"other"},{"name":"E"},{"version":2}):
            plans.append(prepare_document(*document("A",**opts)))
        ids={plan.dispatch("same").tasks[0].link for plan in plans}
        self.assertEqual(len(ids),len(plans))

    def test_B32_shapes(self):
        self.assertEqual(result(prepare_many(["","A","B"," "])).public(),["s0","s1"])
        name="manual#1] [fake#4"
        plan=prepare_document(*document("abcdefghijkl",name),Profile(1,0))
        self.assertEqual(plan.dispatch("id").tasks[9].payload,"["+name+"#10] j")
        self.assertEqual(result(plan).public(),{"doc_id":name,"chunks":12,"statuses":12})
        self.assertIs(type(result(plan).public()["statuses"]),int)


if __name__=="__main__":
    unittest.main(verbosity=2)
