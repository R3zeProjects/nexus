"""Full-stack showcase of nexus_simple capabilities:
1. RAM/SSD Storage Compression (SQLite vector compression + RNC BPCN core + RNC weight codec)
2. Giant Context Processing (IDF prefilter on 150K+ chars + parallel Tree Map-Reduce)
3. Compute Acceleration (Sparse CSR BPCN gate + vectorized NumPy retrieval + NeuralRouter)
4. Distributed Numeric Experts (NexusEngine.predict_experts with local/remote-ready Expert routing)
"""
from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import time

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np

from nexus_simple import (
    BPCNSettings,
    DistributedConfig,
    NetworkSettings,
    NexusConfig,
    NexusEngine,
    NexusMemory,
    RetrievalSettings,
    StorageSettings,
    compress_weights,
    restore_weights,
)
from nexus_simple.distributed.expert import Expert


def demo_storage_compression(root: Path) -> dict:
    """Compare uncompressed vs compressed SQLite vector DB and RNC BPCN core compression."""
    texts = [f"Telemetry packet #{i}: sensor_id=S-{i % 17}, temp={20 + (i % 15)}C, status=NOMINAL." for i in range(120)]

    plain_dir = root / "plain_db"
    comp_dir = root / "comp_db"
    with NexusMemory(save_dir=plain_dir, embed_provider="hash_offline", vector_sqlite_compression=False, use_bpcn=False) as m1:
        m1.ingest_many(texts)
    with NexusMemory(save_dir=comp_dir, embed_provider="hash_offline", vector_sqlite_compression=True, use_bpcn=False) as m2:
        m2.ingest_many(texts)

    plain_bytes = (plain_dir / "vectors_default.db").stat().st_size
    comp_bytes = (comp_dir / "vectors_default.db").stat().st_size

    # RNC BPCN core compression
    bpcn_zip = root / "bpcn_core_rnc.zip"
    bpcn_metrics = NexusEngine.compress_core(bpcn_zip, seed=11, bits=4)

    # Arbitrary 2D weight matrix RNC compression
    w_src = root / "dense_layer.npz"
    w_rnc = root / "dense_layer.rnc"
    w_restored = root / "dense_layer_restored.npz"
    rng = np.random.default_rng(7)
    np.savez(w_src, fc1=rng.normal(size=(64, 128)).astype(np.float32))
    rnc_metrics = compress_weights(w_src, w_rnc, bpw=4.0, mode="auto", refine=1)
    shapes = restore_weights(w_rnc, w_restored)

    return {
        "sqlite_vector_db_plain_bytes": plain_bytes,
        "sqlite_vector_db_compressed_bytes": comp_bytes,
        "sqlite_ratio": round(plain_bytes / max(1, comp_bytes), 2),
        "bpcn_rnc_archive_bytes": bpcn_zip.stat().st_size,
        "bpcn_rnc_metrics": {k: v for k, v in bpcn_metrics.items() if isinstance(v, (int, float, str))},
        "weight_rnc_bytes": w_rnc.stat().st_size,
        "weight_raw_npz_bytes": w_src.stat().st_size,
        "weight_restored_shape": shapes,
        "weight_rnc_metrics": {k: v for k, v in rnc_metrics.items() if isinstance(v, (int, float, str))},
    }


def demo_giant_context(root: Path) -> dict:
    """Run IDF prefilter on a 150K+ char haystack and parallel Tree Map-Reduce."""
    filler = "Routine diagnostic heartbeat OK. Subsystem nominal without anomalies. " * 2200  # ~151K chars
    needle = " CRITICAL ALERT: Reactor AURORA-731 coolant pressure dropped to 42 bar. "
    haystack = filler[:75000] + needle + filler[75000:] + "\n\nQuestion: What is the coolant pressure of AURORA-731?"

    def mock_llm(_sys: str, user: str) -> str:
        if "42 bar" in user or "AURORA-731" in user:
            return "AURORA-731 coolant pressure is 42 bar."
        return "Routine nominal status."

    with NexusMemory(save_dir=root / "giant_mem", embed_provider="hash_offline", use_bpcn=False) as mem:
        t0 = time.perf_counter()
        prefilter_res = mem.process_giant_query(haystack, mock_llm, max_prompt_chars=4000, pre_filter_top_k=3, mode="prefilter")
        prefilter_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        t1 = time.perf_counter()
        mr_res = mem.map_reduce_query(haystack[:45000], mock_llm, max_prompt_chars=6000, max_workers=2)
        mr_ms = round((time.perf_counter() - t1) * 1000.0, 2)

    return {
        "haystack_chars": len(haystack),
        "prefilter_strategy": prefilter_res["strategy"],
        "prefilter_ms": prefilter_ms,
        "prefilter_answer": prefilter_res["answer"],
        "map_reduce_chunks": mr_res["chunks"],
        "map_reduce_levels": mr_res["reduce_levels"],
        "map_reduce_ms": mr_ms,
    }


def demo_bpcn_and_distributed_experts(root: Path, bpcn_zip: Path) -> dict:
    """Run NexusEngine with compressed compact BPCN + distributed numeric experts."""
    expert_paths = {}
    rng = np.random.default_rng(123)
    for eid in (0, 1):
        exp = Expert([rng.normal(size=(12, 16)), np.zeros(16), rng.normal(size=16), np.zeros(1)])
        p = root / f"expert_{eid}.npz"
        exp.save(p)
        expert_paths[eid] = str(p)

    cfg = NexusConfig(
        storage=StorageSettings(save_dir=root / "engine_mem", namespace="prod"),
        retrieval=RetrievalSettings(embed_provider="hash_offline"),
        bpcn=BPCNSettings(use_bpcn=True, bpcn_compressed_path=bpcn_zip, bpcn_compact_recurrence=True),
        distributed=DistributedConfig(
            mode="local",
            models=expert_paths,
            network=NetworkSettings(workers=2, max_rows=256),
        ),
    )

    with NexusEngine(config=cfg) as engine:
        engine.memory.ingest("The target frequency of Beacon-9 is 144MHz.")
        dyn = engine.memory.ask_context_dynamic("What is the target frequency of Beacon-9?", model_ctx_tokens=4096)

        features = rng.normal(size=(8, 12)).astype(np.float32)
        tasks = np.array([0, 1, 0, 1, 0, 1, 0, 1], dtype=np.int64)
        preds = engine.predict_experts(features, tasks)

        return {
            "bpcn_mode": dyn["context"].mode,
            "bpcn_value": dyn["context"].retrieved_value,
            "bpcn_gate": dyn["bpcn_gate"],
            "bpcn_telemetry": engine.memory.bpcn_status(),
            "expert_predictions_shape": list(np.asarray(preds).shape),
            "expert_predictions_sample": [round(float(x), 4) for x in np.asarray(preds)[:4]],
            "expert_stats": engine.expert_stats(),
        }


def main() -> int:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        comp = demo_storage_compression(root)
        giant = demo_giant_context(root)
        bpcn_dist = demo_bpcn_and_distributed_experts(root, root / "bpcn_core_rnc.zip")
        report = {
            "1_storage_and_weight_compression": comp,
            "2_giant_context_and_map_reduce": giant,
            "3_bpcn_acceleration_and_distributed_experts": bpcn_dist,
        }
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
