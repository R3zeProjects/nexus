"""Unified cross-modal Asset Store for Nexus Code / Nexus Studio."""

from __future__ import annotations

import json
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional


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
    ) -> Dict[str, Any]:
        p = Path(path).resolve()
        rel = p.relative_to(self.assets_dir.resolve()).as_posix()
        item: Dict[str, Any] = {
            "id": uuid.uuid4().hex[:12],
            "kind": kind,
            "title": title,
            "prompt": prompt,
            "filename": p.name,
            "rel_path": rel,
            "url": f"/assets/{rel}",
            "size_bytes": p.stat().st_size if p.exists() else 0,
            "created_at": time.time(),
            "meta": meta or {},
        }
        self._items.insert(0, item)
        self._items = self._items[:500]
        self._save()
        return item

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
