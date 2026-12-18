"""Проверка экспорта и повторной загрузки небольших 3D-сеток."""

import json
import struct
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from nexus_studio.config import StudioConfig
from nexus_studio.engines.asset_store import AssetStore
from nexus_studio.engines.model3d_engine import Model3DStudioEngine


def read_glb(path):
    raw = path.read_bytes()
    magic, version, length = struct.unpack_from("<III", raw)
    assert (magic, version, length) == (0x46546C67, 2, len(raw))
    json_size, json_type = struct.unpack_from("<II", raw, 12)
    assert json_type == 0x4E4F534A
    doc = json.loads(raw[20:20 + json_size])
    offset = 20 + json_size
    bin_size, bin_type = struct.unpack_from("<II", raw, offset)
    assert bin_type == 0x004E4942 and offset + 8 + bin_size == len(raw)
    binary = raw[offset + 8:]
    primitive = doc["meshes"][0]["primitives"][0]

    def array(accessor_id, dtype, width):
        acc = doc["accessors"][accessor_id]
        view = doc["bufferViews"][acc["bufferView"]]
        start = view.get("byteOffset", 0) + acc.get("byteOffset", 0)
        count = acc["count"] if acc["type"] == "SCALAR" else acc["count"] * width
        return np.frombuffer(binary, dtype=dtype, count=count, offset=start).reshape(-1, width)

    return array(primitive["attributes"]["POSITION"], "<f4", 3), array(primitive["indices"], "<u4", 3)


def read_obj(path):
    vertices, faces = [], []
    for line in path.read_text(encoding="utf-8").splitlines():
        fields = line.split()
        if fields and fields[0] == "v":
            vertices.append([float(x) for x in fields[1:4]])
        elif fields and fields[0] == "f":
            faces.append([int(x.split("/")[0]) - 1 for x in fields[1:4]])
    return np.asarray(vertices), np.asarray(faces)


class Model3DLodQa(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.store = AssetStore(Path(self.tmp.name))
        self.engine = Model3DStudioEngine(StudioConfig(), self.store)

    def generate(self):
        return self.engine.generate({"generation_mode": "parametric", "preset": "tree"})["asset"]

    def assert_pair(self, asset):
        glb = self.store.resolve_path(asset["id"])
        self.assertIsNotNone(glb)
        obj = glb.with_suffix(".obj")
        self.assertTrue(obj.is_file())
        gv, gf = read_glb(glb)
        ov, of = read_obj(obj)
        np.testing.assert_allclose(gv, ov, atol=0.000006, rtol=0)
        np.testing.assert_array_equal(gf, of)
        self.assertEqual(len(gv), asset["meta"]["vertices"])
        self.assertEqual(len(gf), asset["meta"]["triangles"])

    def test_export_lods_and_validate_after_cache_clear(self):
        original = self.generate()
        self.assert_pair(original)
        lods = self.engine.generate_lods({"asset_id": original["id"]})["lods"]
        self.assertEqual(set(lods), {"lod0", "lod1", "lod2"})
        for asset in lods.values():
            with self.subTest(lod=asset["meta"]["lod"]):
                self.assert_pair(asset)
                self.engine._mesh_cache.clear()
                result = self.engine.validate_mesh({"asset_id": asset["id"]})
                self.assertTrue(result["ok"])
                self.assertEqual(result["vertices"], asset["meta"]["vertices"])
                self.assertEqual(result["triangles"], asset["meta"]["triangles"])

    def test_missing_export_is_not_reported_as_success(self):
        for exporter in ("_export_glb", "_export_obj"):
            with self.subTest(exporter=exporter):
                with patch("nexus_studio.engines.model3d_engine." + exporter):
                    with self.assertRaises((FileNotFoundError, OSError)):
                        self.generate()
                self.assertEqual(self.store.list(), [])

    def test_missing_companion_after_cache_clear_fails_validation(self):
        asset = self.generate()
        self.store.resolve_path(asset["id"]).with_suffix(".obj").unlink()
        self.engine._mesh_cache.clear()
        with self.assertRaises(FileNotFoundError):
            self.engine.validate_mesh({"asset_id": asset["id"]})

    def test_missing_lod_export_is_not_reported_as_success(self):
        asset = self.generate()
        for exporter in ("_export_glb", "_export_obj"):
            with self.subTest(exporter=exporter):
                before = len(self.store.list())
                with patch("nexus_studio.engines.model3d_engine." + exporter):
                    with self.assertRaises(FileNotFoundError):
                        self.engine.generate_lods({"asset_id": asset["id"]})
                self.assertEqual(len(self.store.list()), before)


if __name__ == "__main__":
    unittest.main()
