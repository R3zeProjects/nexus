"""Offline consumer of already measured, matched Titan performance rounds."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import statistics
from collections import Counter
from decimal import Decimal
from fractions import Fraction
from pathlib import Path

PLAN = "titan-perf-plan/v1"
REPORT = "titan-perf-rounds/v1"
HERO = ("0.7.4", "ca8ba5dcb3c320b23a0d600673d9ead735b5af7b",
        "54a628ef7ad72dbad0746bfaf2f9ee059875e6eb733ae522076ae3d93f8e96ce")
METRICS = {
    # unit, orientation, needs reliable timing environment
    "wall_p50_ms": ("ms", "lower", True),
    "wall_p95_ms": ("ms", "lower", True),
    "cpu_mean_ms_query": ("ms/query", "lower", True),
    "peak_rss_mib": ("MiB", "lower", False),
    "throughput_queries_s": ("queries/s", "higher", True),
    "throughput_tokens_s": ("tokens/s", "higher", True),
}
LIMITS = {"lower": Fraction(11,10), "higher": Fraction(9,10)}
STEAL_LIMIT = Fraction(1,20)
ALPHA = Fraction(1,20)
WORKLOAD = {"operation","corpus_sha256","parameters_sha256","environment_sha256","region","answer_schema"}
LEGACY = {
    "A": HERO,
    "B": ("0.8.41","d663a4fd2c67297e52bcda9b9a3f6f5b93437a3b",
          "fdee0e2597aeab37fa015ac012eb8afb5ad69b0957f6308fb3981b19a8c1661c"),
    "C": ("0.8.49","81b87d7460d5f811b5d0eb9fb1b01051cf2bbd78",
          "5c533584ccc4df7b8e3456c3411cf4c34f4743708911e1c124d0e94738b2eb64"),
}


def need(ok, reason):
    if not ok:
        raise ValueError(reason)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def canonical(value):
    return json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(",",":")).encode()


def unique_object(items):
    result = {}
    for key, value in items:
        need(key not in result, "duplicate_json_key")
        result[key] = value
    return result


def nonfinite(_value):
    raise ValueError("nonfinite_json")


def load_json(path):
    with path.open("rb") as file:
        raw = file.read(16 * 1024 * 1024 + 1)
    need(len(raw) <= 16 * 1024 * 1024, "report_too_large")
    return raw, json.loads(raw, object_pairs_hook=unique_object, parse_float=Decimal, parse_constant=nonfinite)


def shape(value, keys, field):
    need(type(value) is dict and value.keys() == set(keys), "schema:" + field)


def hextext(value, digits):
    return type(value) is str and re.fullmatch(r"[a-f0-9]{"+str(digits)+r"}",value) is not None


def identifier(value):
    return type(value) is str and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,47}",value) is not None


def real(value):
    need(type(value) is str and re.fullmatch(r"[0-9]{1,12}(?:\.[0-9]{1,12})?",value) is not None,
         "decimal_string_required")
    return Fraction(value)


def version_tuple(version):
    if type(version) is not str or re.fullmatch(r"(?:0|[1-9][0-9]{0,3})(?:\.(?:0|[1-9][0-9]{0,3})){2}",version) is None:
        raise ValueError("version_format")
    return tuple(map(int,version.split(".")))


def build_label(version):
    return ("Hero " if version_tuple(version)<(0,8,0) else "Titan ") + version


def validate_workload(work):
    shape(work,WORKLOAD,"workload")
    for field in ("corpus_sha256","parameters_sha256","environment_sha256"):
        need(hextext(work[field],64),"digest:"+field)
    for field in ("operation","region","answer_schema"):
        need(type(work[field]) is str and 0<len(work[field])<=160 and work[field].strip()==work[field],
             "workload_field:"+field)


def plan_validate(plan):
    shape(plan,{"schema","candidate","hero","cases","metrics","design","rounds"},"plan")
    need(plan["schema"]==PLAN,"plan_schema_id")
    cases=plan["cases"]
    need(type(cases) is dict and 1<=len(cases)<=12,"case_count")
    need(identifier(plan["candidate"]) and plan["candidate"] in cases,"candidate_case")
    hero=plan["hero"]
    need(hero is None or identifier(hero) and hero in cases and hero!=plan["candidate"],"hero_case")
    for label,case in cases.items():
        need(identifier(label),"case_id")
        shape(case,{"version","commit","wheel_sha256","workload"},"case")
        version_tuple(case["version"])
        need(hextext(case["commit"],40) and hextext(case["wheel_sha256"],64),"case_pin")
        validate_workload(case["workload"])
    need(len({c["wheel_sha256"] for c in cases.values()})==len(cases),"duplicate_package_identity")
    if hero is not None:
        h=cases[hero]
        need((h["version"],h["commit"],h["wheel_sha256"])==HERO,"hero_anchor_pin")
    ms=plan["metrics"]
    need(type(ms) is list and 1<=len(ms)<=len(METRICS) and
         all(type(m) is str and m in METRICS for m in ms) and len(set(ms))==len(ms),"metrics")
    design=plan["design"]
    shape(design,{"pairing","independent_rounds","isolated_timing","method_record_sha256","note"},"design")
    need(design["pairing"]=="predeclared-matched-rounds" and type(design["independent_rounds"]) is bool
         and type(design["isolated_timing"]) is bool and hextext(design["method_record_sha256"],64)
         and type(design["note"]) is str and 1<=len(design["note"].strip())<=600,"design_fields")
    rounds=plan["rounds"]
    need(type(rounds) is list and 1<=len(rounds)<=512,"plan_round_count")
    expected=set()
    for r in rounds:
        shape(r,{"id","order"},"planned_round")
        need(identifier(r["id"]) and r["id"] not in expected,"duplicate_planned_round")
        expected.add(r["id"])
        order=r["order"]
        need(type(order) is list and all(identifier(c) for c in order)
             and len(order)==len(cases) and set(order)==cases.keys(),"planned_round_order")


def report_validate(report, plan, plan_pin):
    shape(report,{"schema","plan_sha256","rounds"},"report")
    need(report["schema"]==REPORT and report["plan_sha256"]==plan_pin,"report_plan_pin")
    rows=report["rounds"]
    need(type(rows) is list and len(rows)<=len(plan["rounds"]),"report_round_count")
    expected={r["id"] for r in plan["rounds"]}
    seen=set()
    for r in rows:
        shape(r,{"id","order","samples"},"reported_round")
        need(identifier(r["id"]) and r["id"] in expected and r["id"] not in seen,"unexpected_or_duplicate_round")
        seen.add(r["id"])
        order=r["order"]
        need(type(order) is list and all(identifier(c) and c in plan["cases"] for c in order)
             and len(set(order))==len(order),"reported_round_order")
        samples=r["samples"]
        need(type(samples) is dict and samples.keys()<=plan["cases"].keys(),"reported_cases")
        for sample in samples.values():
            shape(sample,{"workload_sha256","answer_sha256","guest_steal","values"},"sample")
            ans=sample["answer_sha256"]
            need(hextext(sample["workload_sha256"],64) and (ans is None or hextext(ans,64)),"sample_digest")
            steal=sample["guest_steal"]
            need(steal is None or 0<=real(steal)<=1,"guest_steal_fraction")
            values=sample["values"]
            need(type(values) is dict and values.keys()<=set(plan["metrics"]),"sample_metric")
            for key, entry in values.items():
                shape(entry,{"unit","value"},"metric_value")
                need(entry["unit"]==METRICS[key][0],"unit:"+key)
                need(real(entry["value"])>0,"metric_positive:"+key)


def order_ci(ratios, reference_count):
    """Two-sided sign inversion on paired ratios; Bonferroni within this metric."""
    n=len(ratios)
    if n==0:
        return None
    target=ALPHA/(2*reference_count)
    accepted=0
    mass=0
    for k in range(1,(n+1)//2+1):
        mass+=math.comb(n,k-1)
        if Fraction(mass,2**n)>target:
            break
        accepted=k
    if not accepted:
        return None
    x=sorted(ratios)
    return x[accepted-1],x[n-accepted],accepted


def raw_label(ratio):
    approx=f"{Decimal(ratio.numerator)/Decimal(ratio.denominator):.8f}"
    return {"display":approx,"exact":str(ratio)}


def orient(lo,hi,kind):
    tolerance=LIMITS[kind]
    if kind=="lower":
        return "PASS" if hi<=tolerance else "FAIL" if lo>tolerance else "INDETERMINATE"
    return "PASS" if lo>=tolerance else "FAIL" if hi<tolerance else "INDETERMINATE"


def assess(plan, report, plan_pin, report_pin, input_kind):
    plan_validate(plan)
    report_validate(report,plan,plan_pin)
    cases=plan["cases"]
    candidate,hero=plan["candidate"],plan["hero"]
    cohort={k:v for k,v in cases.items() if v["workload"]==cases[candidate]["workload"]}
    refs=sorted(cohort.keys()-{candidate})
    work_pin=sha(canonical(cases[candidate]["workload"]))
    expected=[(r["id"],r["order"]) for r in plan["rounds"]]
    records=report["rounds"]
    rows={r["id"]:r["samples"] for r in records}
    sequence_intact=[(r["id"],r["order"]) for r in records]==expected
    balanced=all(sum(order.index(candidate)<order.index(ref) for _,order in expected)*2==len(expected)
                 for ref in refs)
    results={}
    for metric in plan["metrics"]:
        unit,orient_to,timing=METRICS[metric]
        result=results[metric]={"unit":unit,"direction":orient_to,"limit":str(Decimal("1.10" if orient_to=="lower" else "0.90"))}
        values={k:[s[k] for s in rows.values() if k in s and metric in s[k]["values"]] for k in cohort}
        missing=sorted(k for k, v in values.items() if not v)
        complete=all(len(v)==len(expected) for v in values.values()) and sequence_intact
        observed=[sample for block in values.values() for sample in block]
        flags=set()
        if hero is None:
            flags.add("hero_anchor_missing")
        elif hero not in cohort:
            flags.add("hero_workload_mismatch")
        if missing:
            flags.add("missing_metric_evidence")
        if observed and not complete:
            flags.add("unpaired_or_incomplete_rounds")
        if any(s["workload_sha256"]!=work_pin for s in observed):
            flags.add("workload_mismatch")
        ds={s["answer_sha256"] for s in observed}
        if len(ds-{None})>1:
            flags.add("answer_mismatch")
        if observed and None in ds:
            flags.add("answer_digest_missing")
        if not balanced:
            flags.add("unbalanced_pair_order")
        if not plan["design"]["independent_rounds"]:
            flags.add("independence_not_established")
        if timing:
            if not plan["design"]["isolated_timing"]:
                flags.add("timing_isolation_not_established")
            steals=[real(s["guest_steal"]) for s in observed if s["guest_steal"] is not None]
            if any(x>=STEAL_LIMIT for x in steals):
                flags.add("high_steal")
            if len(steals)!=len(observed):
                flags.add("steal_telemetry_missing")
        result["reasons"]=sorted(flags)
        result["observed_rounds_by_case"]={k:len(v) for k,v in values.items()}
        if flags & {"answer_mismatch","workload_mismatch","hero_workload_mismatch"}:
            result["status"]="NOT COMPARABLE"
        elif flags & {"hero_anchor_missing","missing_metric_evidence","answer_digest_missing"}:
            result["status"]="NOT RUN"
        elif flags:
            result["status"]="INDETERMINATE"
        else:
            samples={k:[real(s["values"][metric]["value"]) for s in v] for k,v in values.items()}
            point={k:statistics.median(samples[k]) for k in refs}
            fn=min if orient_to=="lower" else max
            result["best_observed_reference"]=fn(refs,key=point.__getitem__)
            result["comparisons"]={}
            for ref in refs:
                ratios=[a/b for a,b in zip(samples[candidate],samples[ref],strict=True)]
                interval=order_ci(ratios,len(refs))
                if interval is None:
                    result["comparisons"][ref]={"status":"INDETERMINATE","reason":"too_few_rounds_for_interval"}
                    continue
                lo,hi,k=interval
                result["comparisons"][ref]={"status":orient(lo,hi,orient_to),"median_ratio":raw_label(statistics.median(ratios)),
                    "ci_low":raw_label(lo),"ci_high":raw_label(hi),"paired_rounds":len(ratios),"order_statistic_k":k}
            v={x["status"] for x in result["comparisons"].values()}
            result["status"]="FAIL" if "FAIL" in v else "PASS" if v=={"PASS"} else "INDETERMINATE"
    return {"gate":"T-A-PERF-ACCEPT-10","input":input_kind,"plan_sha256":plan_pin,"report_sha256":report_pin,
            "method":"paired median ratio, exact sign-test inversion at simultaneous 95% within each metric (Bonferroni)",
            "design":plan["design"],"cases":{k:dict(v,label=build_label(v["version"])) for k,v in cases.items()},
            "candidate":candidate,"hero_anchor":hero,"eligible_references":refs,
            "excluded_different_workload":sorted(cases.keys()-cohort.keys()),"metrics":results}


def as_decimal_string(x):
    # For archived ns/KiB evidence: at most 12 decimal places, not a gate ratio.
    return f"{Decimal(x.numerator)/Decimal(x.denominator):.12f}".rstrip("0").rstrip(".") or "0"


def legacy_adapter(data, source_pin):
    """Map the known historical report; its descriptive intervals are never accepted as CI."""
    need(data["task"]=="T-A-RETRIEVAL-COST-049","legacy_task")
    proto=data["plan"]
    fixture=proto["fixture"]
    need(fixture["sha256"]=="8379c34270522d1e3f89a5608fb24264fb0bfb9ae85a6716401fa334bc3f3bd0"
         and sha(json.dumps([fixture["facts"],fixture["queries"]],ensure_ascii=False).encode())==fixture["sha256"],
         "legacy_corpus")
    orders=proto["rounds"]
    need(len(orders)==24 and Counter(orders)==dict.fromkeys(("ABC","ACB","BAC","BCA","CAB","CBA"),4)
         and proto["passes"]==20 and proto["warmup_passes"]==2,"legacy_protocol")
    expected_params={"top_k":6,"min_score":None,"max_chars":4096,"check_cold":False,"promote_cold":False}
    need(proto["params"]==expected_params and data["cpu"]==7,"legacy_parameters")
    work={"operation":"NexusMemory.ask_context","corpus_sha256":fixture["sha256"],
          "parameters_sha256":sha(canonical(expected_params)),
          "environment_sha256":sha(canonical([data["cpu_model"],data["cpu"],data["python"]])),
          "region":"fixed hot asks; peak RSS includes process setup","answer_schema":"ControllerContext four-field digest"}
    work_pin=sha(canonical(work))
    cases={}
    for k,(version,commit,pin) in LEGACY.items():
        expected=data["installed"][k]
        need((expected["version"],expected["source_commit"],expected["wheel_sha256"])==(version,commit,pin)
             and expected["single_link_copy"] is True,"legacy_package_pin")
        cases[k]={"version":version,"commit":commit,"wheel_sha256":pin,"workload":work}
    metrics=["wall_p50_ms","wall_p95_ms","cpu_mean_ms_query","peak_rss_mib"]
    p={"schema":PLAN,"candidate":"C","hero":"A","cases":cases,"metrics":metrics,
       "design":{"pairing":"predeclared-matched-rounds","independent_rounds":False,"isolated_timing":False,
                 "method_record_sha256":source_pin,
                 "note":"Historical descriptive series; independence for acceptance not established. Archived CIs ignored."},
       "rounds":[{"id":f"r{i+1}","order":list(a)} for i,a in enumerate(orders)]}
    result=[]
    records=data["records"]
    need(len(records)==72,"legacy_record_count")
    total=stolen=0
    for i,plan_round in enumerate(p["rounds"]):
        group=records[3*i:3*i+3]
        order=plan_round["order"]
        need([r["case"] for r in group]==order and all(r["round"]==i+1 and r["order"]=="".join(order) for r in group),
             "legacy_round_pairing")
        samples={}
        for r in group:
            run=r["measure"]
            ns=run["samples_ns"]
            need(len(ns)==180 and all(type(pair) is list and len(pair)==2
                 and all(type(x) is int and x>0 for x in pair) for pair in ns),"legacy_samples")
            wall=sorted(x[0] for x in ns)
            a,b=wall[89],wall[90]
            cpu=sum(x[1] for x in ns)
            rss=run["peak_rss_kib"]
            t,sc=[run["cpu_ticks_during_loop"][k] for k in ("total","steal")]
            need(type(rss) is int and rss>0 and type(t) is int and type(sc) is int and 0<=sc<=t
                 and run["affinity"]==[7],"legacy_environment")
            total+=t
            stolen+=sc
            vals=[Fraction(a+b,2_000_000),Fraction(wall[170],1_000_000),
                  Fraction(cpu,len(ns)*1_000_000),Fraction(rss,1024)]
            answer=run["answer_digest"] if run["stable_within_process"] is True else None
            samples[r["case"]]={"workload_sha256":work_pin,"answer_sha256":answer,
                                "guest_steal":as_decimal_string(Fraction(sc,t)) if t else None,
                                "values":{k:{"unit":METRICS[k][0],"value":as_decimal_string(v)}
                                          for k,v in zip(metrics,vals,strict=True)}}
        result.append(dict(plan_round,samples=samples))
    pp=sha(canonical(p))
    r={"schema":REPORT,"plan_sha256":pp,"rounds":result}
    out=assess(p,r,pp,source_pin,"archived retrieval .49")
    out["legacy"]={"archive_sha256":source_pin,"archived_CIs_used":False,
                   "guest_steal_fraction":raw_label(Fraction(stolen,total)) if total else None,
                   "max_acceptable_steal_fraction":"0.05"}
    return out


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report",type=Path)
    modes=parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--plan",type=Path)
    modes.add_argument("--legacy-049",action="store_true")
    parser.add_argument("--method-record",type=Path,help="Design/provenance record pinned in --plan")
    args=parser.parse_args(argv)
    if bool(args.plan)!=bool(args.method_record):
        parser.error("--plan requires --method-record; archive mode does not accept a replacement protocol")
    try:
        raw,report=load_json(args.report)
        rh=sha(raw)
        if args.legacy_049:
            out=legacy_adapter(report,rh)
        else:
            raw_plan,plan=load_json(args.plan)
            with args.method_record.open("rb") as f:
                method=f.read(1024*1024+1)
            need(0<len(method)<=1024*1024 and sha(method)==plan["design"]["method_record_sha256"],
                 "method_record_pin")
            out=assess(plan,report,sha(raw_plan),rh,"strict paired report")
            out["method_record_sha256_verified"]=sha(method)
    except (ValueError,TypeError,KeyError,OSError,RecursionError,OverflowError,ArithmeticError) as exc:
        print(json.dumps({"result":"INVALID INPUT","reason":str(exc) if type(exc) is ValueError else type(exc).__name__}))
        return 2
    print(json.dumps(out,ensure_ascii=False,indent=2,sort_keys=True))
    verdicts={v["status"] for v in out["metrics"].values()}
    return 1 if "FAIL" in verdicts else 0 if verdicts=={"PASS"} else 3


if __name__=="__main__":
    raise SystemExit(main())
