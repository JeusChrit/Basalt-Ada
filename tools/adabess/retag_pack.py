#!/usr/bin/env python3
"""In-place retagger for Adabess .basalt packs (rewrites only the ~1.5 KB experts.layout section)."""
import argparse, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model_file import ModelFile

def retag(path: str, new_type: int):
    assert 10 <= new_type <= 99, "Type id must be 2 digits to preserve exact byte length"
    mf = ModelFile(path)
    off, length = mf.section("experts.layout")
    old_bytes = mf.read("experts.layout")
    old_text = old_bytes.decode("utf-8")
    new_lines, changed = [], 0
    for line in old_text.splitlines(keepends=True):
        if line.strip() and not line.startswith("#"):
            cols = line.split(" ")
            idx = 0
            for i, tok in enumerate(cols):
                if tok != "":
                    if idx in (1, 2, 5) and tok.strip() in ("40", "48", "49"):
                        cols[i] = tok.replace(tok.strip(), str(new_type), 1)
                    idx += 1
            line = " ".join(cols)
            changed += 1
        new_lines.append(line)
    new_bytes = "".join(new_lines).encode("utf-8")
    assert len(new_bytes) == len(old_bytes) == length, f"Length mismatch: {len(new_bytes)} vs {len(old_bytes)}"
    with open(path, "r+b") as f:
        f.seek(off)
        f.write(new_bytes)
    print(f"[RETAGGED] {path}: {changed} layers -> type {new_type} ({length} B written in-place)")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("pack", help="Path to .basalt pack")
    ap.add_argument("--type", type=int, required=True, choices=[40, 48, 49], help="Target type id (48=LM31_ROT, 49=IMMA_U4_G64)")
    a = ap.parse_args()
    retag(a.pack, a.type)
