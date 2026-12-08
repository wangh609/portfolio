"""Verify the distributed files without importing ML dependencies."""
from pathlib import Path
import hashlib

root=Path(__file__).resolve().parents[1]
count=0
for row in (root/'MANIFEST.sha256').read_text(encoding='utf-8').splitlines():
    checksum,name=row.split(None,1)
    path=(root/name).resolve()
    if root not in path.parents:raise RuntimeError('Unsafe manifest path')
    if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest()!=checksum:
        raise RuntimeError('File missing or changed: '+name)
    count+=1
print(f'RELEASE_HASH_PASS files={count}')
