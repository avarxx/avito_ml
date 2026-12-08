import hashlib
import json
from pathlib import Path

def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(4 << 20), b''):
            h.update(chunk)
    return h.hexdigest()

def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')

def source_digest():
    root = Path(__file__).parent
    return {str(p.relative_to(root)): sha256(p) for p in sorted(root.rglob('*')) if p.suffix in ['.py', '.json']}

def validate_cache_data(cache, data_dir):
    """Reject accidentally mixing a cache with different source data."""
    manifest_path = Path(cache) / 'manifest.json'
    manifest = json.loads(manifest_path.read_text())
    for name, expected in manifest['identity']['inputs'].items():
        if sha256(Path(data_dir) / name) != expected:
            raise ValueError(f'Input changed since preparation: {name}; use a fresh cache')
    return manifest
