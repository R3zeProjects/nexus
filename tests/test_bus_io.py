"""Tests for zero-copy SSD <-> RAM <-> VRAM bus transfer engine (NXSB slabs & PinnedBusStreamer)."""
from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from nexus_simple import (
    EmbedderConfig,
    MappedSlab,
    PinnedBusStreamer,
    VectorDBConfig,
    VectorMemoryIndex,
    benchmark_bus_paths,
    detect_bus_topology,
    write_aligned_slab,
)
from nexus_simple.bpcn.legacy import load_continuous
from nexus_simple.runtimes.packed_layers import pack_module


class BusIOTests(unittest.TestCase):
    def test_aligned_slab_roundtrip_and_zero_copy_views(self):
        rng = np.random.default_rng(7)
        a = rng.standard_normal((128, 64), dtype=np.float32)
        b = rng.integers(0, 255, size=(64, 32), dtype=np.uint8)
        with tempfile.TemporaryDirectory() as tmp:
            slab_path = Path(tmp) / "test.nxsb"
            meta = write_aligned_slab(slab_path, {"float_w": a, "packed_u8": b})
            self.assertEqual(meta["entries"], 2)
            self.assertEqual(meta["total_bytes"] % 4096, 0)

            with MappedSlab(slab_path, prefetch=True) as slab:
                self.assertEqual(slab.keys(), ["float_w", "packed_u8"])
                va = slab.view_numpy("float_w", copy=False)
                vb = slab.view_numpy("packed_u8", copy=False)
                np.testing.assert_array_equal(va, a)
                np.testing.assert_array_equal(vb, b)
                del va, vb
                ta = slab.view_torch("float_w", copy=True)
                self.assertEqual(tuple(ta.shape), (128, 64))
                self.assertEqual(ta.dtype, torch.float32)

    def test_pinned_bus_streamer_slab_and_packed_module(self):
        rng = np.random.default_rng(11)
        w1 = rng.standard_normal((64, 32), dtype=np.float32)
        with tempfile.TemporaryDirectory() as tmp:
            slab_path = Path(tmp) / "stream.nxsb"
            write_aligned_slab(slab_path, {"w1": w1})
            streamer = PinnedBusStreamer("cpu")
            loaded = list(streamer.iter_slab_to_device(slab_path, num_io_workers=2))
            self.assertEqual(len(loaded), 1)
            name, tensor, stats = loaded[0]
            self.assertEqual(name, "w1")
            np.testing.assert_allclose(tensor.numpy(), w1, atol=1e-6)
            self.assertEqual(stats["bytes"], w1.nbytes)

            core = load_continuous(seed=11)
            pack_module(core, bits=4)
            move_info = streamer.move_packed_module(core, target_device="cpu")
            self.assertGreater(move_info["transferred_bytes"], 0)
            self.assertGreaterEqual(move_info["wall_ms"], 0.0)

    def test_vector_matrix_slab_export_load_and_sqlite_mmap(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = str(Path(tmp) / "vec.db")
            slab_path = Path(tmp) / "vec.nxsb"
            idx = VectorMemoryIndex(VectorDBConfig(db_path=db_path), EmbedderConfig(provider="hash_offline", dim=64))
            idx.add_many([(i, f"turn_{i}", f"sensor {i} metric {i*2}") for i in range(1, 50)])
            cache_sz = idx.conn.execute("PRAGMA cache_size").fetchone()[0]
            self.assertEqual(cache_sz, -65536)
            res = idx.export_matrix_slab(slab_path)
            self.assertGreater(res["total_bytes"], 0)
            idx._mat = None
            shape = idx.load_matrix_slab(slab_path)
            self.assertEqual(shape, (49, 64))
            hits = idx.search("sensor 10 metric 20", top_k=3)
            self.assertTrue(any("sensor 10" in h.text for h in hits))
            idx.close()

    def test_detect_topology_and_benchmark_smoke(self):
        with tempfile.TemporaryDirectory() as tmp:
            topo = detect_bus_topology(tmp)
            self.assertIn("page_size_bytes", topo)
            bench = benchmark_bus_paths(tmp, payload_mb=4)
            self.assertGreater(bench["ssd_write_gb_per_sec"], 0.0)
            self.assertGreater(bench["ssd_to_ram_mmap_gb_per_sec"], 0.0)
            self.assertGreater(bench["ssd_to_ram_parallel_pread_gb_per_sec"], 0.0)


if __name__ == "__main__":
    unittest.main()
