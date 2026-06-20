import hashlib
import json
from pathlib import Path
from typing import List, Optional


class DiskCache:
    def __init__(self, cache_dir: Path):
        self.dir = Path(cache_dir)
        self.dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _hash_images(image_entries: List[dict]) -> str:
        h = hashlib.sha256()
        for entry in image_entries:
            h.update(str(entry["path"]).encode())
            if entry["path"].exists():
                h.update(str(entry["path"].stat().st_mtime_ns).encode())
        return h.hexdigest()[:16]

    def key(self, *, provider: str, model: str, prompt_version: str,
            user_prompt: str, image_entries: List[dict]) -> str:
        h = hashlib.sha256()
        h.update(provider.encode())
        h.update(model.encode())
        h.update(prompt_version.encode())
        h.update(user_prompt.encode())
        h.update(self._hash_images(image_entries).encode())
        return h.hexdigest()

    def get(self, key: str) -> Optional[dict]:
        path = self.dir / f"{key}.json"
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
        return None

    def set(self, key: str, value: dict) -> None:
        path = self.dir / f"{key}.json"
        path.write_text(json.dumps(value), encoding="utf-8")
