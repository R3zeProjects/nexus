"""Fast acceptance-policy tests. No package import, model, subprocess workload or benchmark."""

import copy
import itertools
from fractions import Fraction

import pytest

from scripts import verify_titan_perf_acceptance as gate

H = "3"*64
C = "a"*64
R = "1"*64
ROW = "9"*64
WORK = {"operation":"synthetic search","corpus_sha256":C,"parameters_sha256":R,
        "environment_sha256":H,"region":"fixed hot asks","answer_schema":"synthetic digest"}


def sample(name, value, *, steal="0.01", answer=ROW, work=WORK):
    return {"workload_sha256":gate.sha(gate.canonical(work)),"answer_sha256":answer,
            "guest_steal":steal,"values":{name:{"unit":gate.METRICS[name][0],"value":value}}}


def fixture(name="wall_p50_ms", ratios=None, with_second=False):
    version,commit,pin=gate.HERO
    work=WORK.copy()
    cases={"A":{"version":version,"commit":commit,"wheel_sha256":pin,"workload":work},
           "C":{"version":"0.8.49","commit":"b"*40,"wheel_sha256":"b"*64,"workload":work}}
    if with_second:
        cases["B"]={"version":"0.8.41","commit":"c"*40,"wheel_sha256":"c"*64,"workload":work}
    if ratios is None:
        ratios=["1.00"]*12
    cycle=list(itertools.permutations(cases))
    planned=[{"id":f"r{i+1}","order":list(cycle[i%len(cycle)])} for i in range(len(ratios))]
    p={"schema":gate.PLAN,"candidate":"C","hero":"A","cases":cases,"metrics":[name],
       "design":{"pairing":"predeclared-matched-rounds","independent_rounds":True,"isolated_timing":True,
                 "method_record_sha256":"d"*64,"note":"Synthetic independent paired-round design."},
       "rounds":planned}
    rows=[]
    for r,value in zip(planned,ratios,strict=True):
        vv={"C":sample(name,value),"A":sample(name,"1.00")}
        if with_second:
            vv["B"]=sample(name,"0.80")
        rows.append(dict(r,samples=vv))
    return p,{"schema":gate.REPORT,"plan_sha256":gate.sha(gate.canonical(p)),"rounds":rows}


def run(p,r):
    r["plan_sha256"]=gate.sha(gate.canonical(p))
    return gate.assess(p,r,r["plan_sha256"],"e"*64,"synthetic")


def score(p,r):
    return run(p,r)["metrics"][p["metrics"][0]]


@pytest.mark.parametrize(("name","value","expected"),[
    ("wall_p50_ms","1.10","PASS"),
    ("wall_p50_ms","1.100000000001","FAIL"),
    ("throughput_queries_s","0.90","PASS"),
    ("throughput_queries_s","0.899999999999","FAIL"),
])
def test_oriented_tolerance_boundaries_are_inclusive(name,value,expected):
    p,r=fixture(name,[value]*12)
    assert score(p,r)["status"]==expected


def test_crossing_ci_is_indeterminate_even_if_point_inside():
    p,r=fixture(ratios=["1.00"]*9+["1.20"]*3)
    v=score(p,r)
    assert v["status"]=="INDETERMINATE" and v["comparisons"]["A"]["ci_high"]["exact"]=="6/5"


def test_hero_does_not_replace_the_best_comparable_reference():
    p,r=fixture(ratios=["1.05"]*12,with_second=True)
    out=run(p,r)
    v=out["metrics"]["wall_p50_ms"]
    assert out["hero_anchor"]=="A" and out["cases"]["A"]["label"]=="Hero 0.7.4"
    assert out["eligible_references"]==["A","B"] and v["best_observed_reference"]=="B"
    assert v["comparisons"]["A"]["status"]=="PASS" and v["comparisons"]["B"]["status"]=="FAIL"
    assert v["status"]=="FAIL"


def test_noncomparable_reference_cannot_define_best():
    p,r=fixture(ratios=["1.05"]*12,with_second=True)
    p["cases"]["B"]["workload"]=dict(WORK,operation="other route")
    for x in r["rounds"]:
        x["samples"]["B"]["workload_sha256"]=gate.sha(gate.canonical(p["cases"]["B"]["workload"]))
    out=run(p,r)
    assert out["excluded_different_workload"]==["B"]
    assert out["metrics"]["wall_p50_ms"]["status"]=="PASS"


@pytest.mark.parametrize(("change","status","reason"),[
    ("no_hero","NOT RUN","hero_anchor_missing"),
    ("missing_values","NOT RUN","missing_metric_evidence"),
    ("different_work","NOT COMPARABLE","workload_mismatch"),
    ("different_answer","NOT COMPARABLE","answer_mismatch"),
    ("unknown_answer","NOT RUN","answer_digest_missing"),
    ("partial_round","INDETERMINATE","unpaired_or_incomplete_rounds"),
    ("timing_overlap","INDETERMINATE","timing_isolation_not_established"),
    ("independence_not_documented","INDETERMINATE","independence_not_established"),
    ("too_noisy","INDETERMINATE","high_steal"),
])
def test_no_false_verdicts_on_missing_or_unreliable_evidence(change,status,reason):
    p,r=fixture()
    if change=="no_hero":
        p["hero"]=None
    if change=="missing_values":
        for row in r["rounds"]:
            row["samples"]["A"]["values"]={}
    if change=="different_work":
        r["rounds"][0]["samples"]["A"]["workload_sha256"]="f"*64
    if change=="different_answer":
        r["rounds"][0]["samples"]["A"]["answer_sha256"]="f"*64
    if change=="unknown_answer":
        r["rounds"][0]["samples"]["A"]["answer_sha256"]=None
    if change=="partial_round":
        del r["rounds"][3]["samples"]["A"]
    if change=="timing_overlap":
        p["design"]["isolated_timing"]=False
    if change=="independence_not_documented":
        p["design"]["independent_rounds"]=False
    if change=="too_noisy":
        r["rounds"][3]["samples"]["A"]["guest_steal"]="0.050"
    result=score(p,r)
    assert result["status"]==status and reason in result["reasons"]
    assert "comparisons" not in result


def test_decision_is_per_metric_and_never_averaged():
    p,r=fixture()
    p["metrics"].append("peak_rss_mib")
    for row in r["rounds"]:
        for key in ("A","C"):
            row["samples"][key]["values"]["peak_rss_mib"]={"unit":"MiB","value":"1.0" if key=="A" else "1.11"}
    out=run(p,r)["metrics"]
    assert out["wall_p50_ms"]["status"]=="PASS"
    assert out["peak_rss_mib"]["status"]=="FAIL"


def test_unit_and_foreign_supplied_ci_are_rejected():
    p,r=fixture()
    a=r["rounds"][0]["samples"]["C"]["values"]["wall_p50_ms"]
    a["ci95"]=["0","1"]
    with pytest.raises(ValueError,match="schema:metric_value"):
        score(p,r)
    del a["ci95"]
    a["unit"]="s"
    with pytest.raises(ValueError,match="unit:wall_p50_ms"):
        score(p,r)


def test_wrong_report_pin_and_duplicate_round_do_not_pass():
    p,r=fixture()
    with pytest.raises(ValueError,match="report_plan_pin"):
        gate.assess(p,r,"0"*64,"e"*64,"synthetic")
    r["rounds"][2]=copy.deepcopy(r["rounds"][1])
    with pytest.raises(ValueError,match="unexpected_or_duplicate_round"):
        score(p,r)


def test_multiplicity_weakens_interval_not_artificially_helping_pass():
    r=[Fraction(x,10) for x in range(1,13)]
    assert gate.order_ci(r,1)==(Fraction(3,10),Fraction(10,10),3)
    assert gate.order_ci(r,2)==(Fraction(2,10),Fraction(11,10),2)
    assert gate.order_ci([Fraction(1,1)]*6,2) is None


def test_unbalanced_order_invalidates_performance_claim():
    p,r=fixture()
    for row in p["rounds"]+r["rounds"]:
        row["order"]=["A","C"]
    v=score(p,r)
    assert v["status"]=="INDETERMINATE" and "unbalanced_pair_order" in v["reasons"]


def test_hero_pin_and_workload_are_mandatory():
    p,r=fixture()
    p["cases"]["A"]["wheel_sha256"]="5"*64
    with pytest.raises(ValueError,match="hero_anchor_pin"):
        score(p,r)
    p,r=fixture()
    p["cases"]["A"]["workload"]=dict(WORK,region="a different measured region")
    v=score(p,r)
    assert v["status"]=="NOT COMPARABLE" and "hero_workload_mismatch" in v["reasons"]

def test_cli_checks_provenance_record_before_using_rounds(tmp_path, capsys):
    p,r=fixture()
    method=tmp_path/"method.md"
    method.write_bytes(b"synthetic documented protocol")
    p["design"]["method_record_sha256"]=gate.sha(method.read_bytes())
    plan=tmp_path/"plan.json"
    plan.write_bytes(gate.canonical(p))
    r["plan_sha256"]=gate.sha(plan.read_bytes())
    report=tmp_path/"report.json"
    report.write_bytes(gate.canonical(r))
    args=[str(report),"--plan",str(plan),"--method-record",str(method)]
    assert gate.main(args)==0
    assert "method_record_sha256_verified" in capsys.readouterr().out
    method.write_bytes(b"changed")
    assert gate.main(args)==2
    assert "method_record_pin" in capsys.readouterr().out


def test_duplicate_json_keys_and_nonfinite_constants_are_rejected(tmp_path):
    p=tmp_path/"input.json"
    p.write_text('{"a":1,"a":2}')
    with pytest.raises(ValueError,match="duplicate_json_key"):
        gate.load_json(p)
    p.write_text('{"ratio":NaN}')
    with pytest.raises(ValueError,match="nonfinite_json"):
        gate.load_json(p)
