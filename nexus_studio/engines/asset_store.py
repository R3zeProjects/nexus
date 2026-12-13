"""Unified cross-modal Asset Store for Nexus Code / Nexus Studio."""

from __future__ import annotations

import hashlib
import json
import mimetypes
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


class AssetStore:
    """Tracks all generated and uploaded Images, Videos, Audio, and 3D Models."""

    def __init__(self, assets_dir: Path) -> None:
        self.assets_dir = Path(assets_dir)
        self.assets_dir.mkdir(parents=True, exist_ok=True)
        for sub in ("images", "videos", "audio", "models3d", "uploads"):
            (self.assets_dir / sub).mkdir(parents=True, exist_ok=True)
        self.index_path = self.assets_dir / "index.json"
        self._items: List[Dict[str, Any]] = self._load()

    def _load(self) -> List[Dict[str, Any]]:
        if self.index_path.exists():
            try:
                data = json.loads(self.index_path.read_text(encoding="utf-8"))
                if isinstance(data, list):
                    return data
            except Exception:
                pass
        return []

    def _save(self) -> None:
        self.index_path.write_text(
            json.dumps(self._items, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    def new_path(self, kind: str, ext: str, prefix: str = "") -> Path:
        folder_map = {
            "image": "images",
            "video": "videos",
            "audio": "audio",
            "model3d": "models3d",
            "upload": "uploads",
        }
        sub = folder_map.get(kind, "uploads")
        uid = uuid.uuid4().hex[:10]
        stem = f"{prefix}_{uid}" if prefix else uid
        ext = ext.lstrip(".")
        return self.assets_dir / sub / f"{stem}.{ext}"

    def register(
        self,
        kind: str,
        path: Path,
        title: str,
        prompt: str = "",
        meta: Optional[Dict[str, Any]] = None,
        parent_ids: Optional[List[str]] = None,
        policy_hash: str = "",
        quality_tier: str = "standard",
    ) -> Dict[str, Any]:
        p = Path(path).resolve()
        rel = p.relative_to(self.assets_dir.resolve()).as_posix()
        meta_d = dict(meta or {})
        inferred_parents = list(parent_ids or [])
        for pk in ("source_id", "source_3d_id"):
            if meta_d.get(pk) and meta_d[pk] not in inferred_parents:
                inferred_parents.append(str(meta_d[pk]))
        mime, _ = mimetypes.guess_type(str(p))
        item: Dict[str, Any] = {
            "id": uuid.uuid4().hex[:12],
            "schema_version": "1.0",
            "kind": kind,
            "title": title,
            "prompt": prompt,
            "filename": p.name,
            "rel_path": rel,
            "url": f"/assets/{rel}",
            "mime": mime or "application/octet-stream",
            "content_hash": _sha256_file(p) if p.exists() else "",
            "size_bytes": p.stat().st_size if p.exists() else 0,
            "parent_ids": inferred_parents,
            "policy_hash": policy_hash,
            "quality_tier": quality_tier,
            "status": "active",
            "created_at": time.time(),
            "meta": meta_d,
        }
        self._items.insert(0, item)
        self._items = self._items[:500]
        self._save()
        return item

    def verify_integrity(self, asset_id: str) -> Dict[str, Any]:
        item = self.get(asset_id)
        if not item:
            return {"ok": False, "error": "Asset not found"}
        full = self.assets_dir / item["rel_path"]
        if not full.exists():
            return {"ok": False, "error": "Backing file missing"}
        expected = item.get("content_hash", "")
        actual = _sha256_file(full)
        ok = (not expected) or (actual == expected)
        return {"ok": ok, "asset_id": asset_id, "expected_sha256": expected, "actual_sha256": actual}

    def lineage(self, asset_id: str) -> List[Dict[str, Any]]:
        """Walk parent_ids provenance graph back to original source assets."""
        chain: List[Dict[str, Any]] = []
        seen = set()
        queue = [asset_id]
        while queue:
            cid = queue.pop(0)
            if cid in seen:
                continue
            seen.add(cid)
            it = self.get(cid)
            if not it:
                continue
            chain.append({"id": it["id"], "kind": it["kind"], "title": it["title"], "content_hash": it.get("content_hash", "")[:12]})
            for pid in it.get("parent_ids") or []:
                if pid not in seen:
                    queue.append(pid)
        return chain

    def export_bundle_zip(self) -> Path:
        """Package all active assets + manifest.json (SHA-256 hashes & lineage) into a single ZIP."""
        import zipfile

        out_zip = self.assets_dir / "uploads" / f"nexus_project_bundle_{int(time.time())}.zip"
        items = self.list(limit=200)
        with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("manifest.json", json.dumps({"schema_version": "1.0", "assets": items}, indent=2))
            for it in items:
                full = self.assets_dir / it["rel_path"]
                if full.exists() and full != out_zip:
                    zf.write(full, arcname=f"assets/{it['rel_path']}")
        return out_zip

    def list(self, kind: Optional[str] = None, limit: int = 100) -> List[Dict[str, Any]]:
        out = []
        for it in self._items:
            if kind and it.get("kind") != kind:
                continue
            full = self.assets_dir / it["rel_path"]
            if full.exists():
                out.append(it)
            if len(out) >= limit:
                break
        return out

    def get(self, asset_id: str) -> Optional[Dict[str, Any]]:
        for it in self._items:
            if it["id"] == asset_id:
                return it
        return None

    def resolve_path(self, asset_id_or_rel: str) -> Optional[Path]:
        item = self.get(asset_id_or_rel)
        rel = item["rel_path"] if item else asset_id_or_rel.lstrip("/")
        if rel.startswith("assets/"):
            rel = rel[len("assets/"):]
        full = (self.assets_dir / rel).resolve()
        try:
            full.relative_to(self.assets_dir.resolve())
        except ValueError:
            return None
        return full if full.exists() else None

    def delete(self, asset_id: str) -> bool:
        for i, it in enumerate(self._items):
            if it["id"] == asset_id:
                full = self.assets_dir / it["rel_path"]
                try:
                    if full.exists():
                        full.unlink()
                except Exception:
                    pass
                self._items.pop(i)
                self._save()
                return True
        return False
