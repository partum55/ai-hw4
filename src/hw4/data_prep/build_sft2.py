"""SFT2 = цілеспрямовані раціоналізовані розв'язки слабких скілів (rat_*.jsonl) + replay попереднього набору (data/sft.jsonl)."""

import json
import random
import sys
from collections import Counter

from hw4.common import build_messages, load_val_pool

val_ids = {r["id"] for r in load_val_pool()[0]}
rng, rows = random.Random(0), []
for l in open(sys.argv[1]):  # rat_*.jsonl
    r = json.loads(l)
    assert r["id"] not in val_ids
    for t in rng.sample(r["good"], min(2, len(r["good"]))):
        rows.append(
            {
                "prompt": build_messages(r.get("strategy", "cot"), r, {}),
                "completion": [{"role": "assistant", "content": t}],
                "skill": r["skill"],
            }
        )
by = Counter(r["skill"] for r in rows)
old = [json.loads(l) for l in open(sys.argv[3] if len(sys.argv) > 3 else "data/sft.jsonl")]
if len(sys.argv) <= 3:
    old = [r for r in old if r["skill"] != "N-ROUND"]  # старі N-ROUND = PoT-вгадування floor/ceil, не повторюємо
rows += rng.sample(old, min(int(sys.argv[2]), len(old)))
rng.shuffle(rows)
with open(sys.argv[4] if len(sys.argv) > 4 else "data/sft2.jsonl", "w") as f:
    for r in rows:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
print(len(rows), "rows; targeted:", dict(by))
