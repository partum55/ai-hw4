"""SFT5 = N-ROUND верифікований PoT (rs_round) + раціоналізація F-REDUCE/F-MIXED/D-MUL10 (rat) + replay старого набору (без N-ROUND)."""

import json
import random
import sys
from collections import Counter

from hw4.common import build_messages, load_val_pool

val_ids = {r["id"] for r in load_val_pool()[0]}
rng, rows = random.Random(0), []


def add(path, skills, per=2):
    for l in open(path):
        r = json.loads(l)
        assert r["id"] not in val_ids
        if r["skill"] not in skills:
            continue
        for t in rng.sample(r["good"], min(per, len(r["good"]))):
            rows.append(
                {
                    "prompt": build_messages(r.get("strategy", "cot"), r, {}),
                    "completion": [{"role": "assistant", "content": t}],
                    "skill": r["skill"],
                }
            )


add("results/rs_round.jsonl", {"N-ROUND"})
add("results/rat_sft2.jsonl", {"F-REDUCE", "F-MIXED", "D-MUL10"})
by = Counter(r["skill"] for r in rows)
old = [r for r in map(json.loads, open("data/sft.jsonl")) if r["skill"] != "N-ROUND"]
rows += rng.sample(old, min(int(sys.argv[1]), len(old)))
rng.shuffle(rows)
open("data/sft5.jsonl", "w").write("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
print(len(rows), "rows; targeted:", dict(by))
