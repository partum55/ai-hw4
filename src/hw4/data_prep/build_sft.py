"""rs_*.jsonl -> data/sft.jsonl (prompt-completion). Вхід простий (cot/pot БЕЗ прикладів), вихід: власні перевірені розв'язки моделі."""

import json
import random
import sys
from collections import Counter, defaultdict

from hw4.common import ARITH, build_messages, load_val_pool

val, _ = load_val_pool()
val_ids = {r["id"] for r in val}
per_problem, cap = 2, int(sys.argv[2]) if len(sys.argv) > 2 else 900  # cap: макс. прикладів на скіл
rng = random.Random(0)
by = defaultdict(list)
for f in sys.argv[1].split(","):
    for l in open(f):
        r = json.loads(l)
        assert r["id"] not in val_ids, "val у SFT!"
        for t in rng.sample(r["good"], min(per_problem, len(r["good"]))):
            by[r["skill"]].append(
                {
                    "prompt": build_messages("pot" if r["skill"] in ARITH else "cot", r, {}),
                    "completion": [{"role": "assistant", "content": t}],
                    "skill": r["skill"],
                }
            )
rows = []
for _s, v in sorted(by.items()):
    rng.shuffle(v)
    rows += v[:cap]
rng.shuffle(rows)
with open("data/sft.jsonl", "w") as f:
    for r in rows:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
print(len(rows), "rows;", dict(Counter(r["skill"] for r in rows)))
