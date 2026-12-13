"""Ансамбль двох моделей за файлами self-consistency (sc.py): при розбіжності перемагає більша частка голосів,
нічия -> перша модель.

uv run python -m hw4.eval.ensemble results/sft5_sc_test.jsonl results/m5_sc_test.jsonl results/ens_sc_test.jsonl
"""

import json
import sys
from pathlib import Path


def load(path):
    return {r["id"]: r for r in map(json.loads, Path(path).read_text().splitlines())}


def combine(first, second):
    assert first.keys() == second.keys(), "набори id не збігаються"
    return [
        second[i] if second[i]["normalized"] != r["normalized"] and second[i]["share"] > r["share"] else r
        for i, r in first.items()
    ]


if __name__ == "__main__":
    a, b = load(sys.argv[1]), load(sys.argv[2])
    out = combine(a, b)
    Path(sys.argv[3]).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out))
    print(f"розбіжностей {sum(a[i]['normalized'] != b[i]['normalized'] for i in a)}, ", end="")
    print(f"взято з другої моделі {sum(r['normalized'] != a[r['id']]['normalized'] for r in out)} -> {sys.argv[3]}")
