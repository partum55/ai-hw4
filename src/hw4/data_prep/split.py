"""Фіксує val (~1/3 кожного скіла, seed 0) у data/val_ids.txt. Запускати один раз; файл не міняти."""

import random
from collections import defaultdict

from hw4.common import DATA, load_csv

by = defaultdict(list)
for r in load_csv("train.csv"):
    by[r["skill"]].append(r["id"])
val = []
for skill in sorted(by):
    ids = sorted(by[skill])
    random.Random(0).shuffle(ids)
    val += ids[: round(len(ids) / 3)]
(DATA / "val_ids.txt").write_text("\n".join(sorted(val)) + "\n")
print(len(val), "val ids,", len(by), "skills")
