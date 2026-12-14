from __future__ import annotations

from pathlib import Path

from .io import read_json, write_json
from .schema import CompiledView, MemoryRegion


class JsonCompiledViewStore:
    """Content-addressed compiled-view store."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def path_for(self, compiler: str, version: str, cache_key: str) -> Path:
        namespace = f"{compiler}__{version}".replace("/", "_")
        return self.root / namespace / f"{cache_key}.json"

    def get(
        self,
        compiler: str,
        version: str,
        region: MemoryRegion,
        *,
        cache_key: str | None = None,
    ) -> CompiledView | None:
        path = self.path_for(
            compiler, version, cache_key or region.region_hash
        )
        if not path.exists():
            return None
        view = CompiledView.from_dict(read_json(path))
        if view.region_hash != region.region_hash:
            raise ValueError(f"compiled-view hash mismatch: {path}")
        return view

    def put(self, view: CompiledView, *, cache_key: str | None = None) -> Path:
        path = self.path_for(
            view.compiler_name,
            view.compiler_version,
            cache_key or view.region_hash,
        )
        write_json(path, view.to_dict())
        return path
