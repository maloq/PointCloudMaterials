"""Verify the binary transfer and expose each complete packet atomically."""
from pathlib import Path
from hashlib import sha256
import sys

for i in map(int,sys.argv[1:]):
    p=Path("liquid/incoming")/f"{i}.npz"
    ready=p.with_suffix(".sha")
    if sha256(p.read_bytes()).hexdigest()!=ready.read_text().strip():
        raise ValueError(f"Hash failure {i}")
    target=Path("liquid/packets")/p.name
    p.replace(target)
    ready.replace(target.with_suffix(".sha"))
