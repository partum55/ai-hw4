"""SFT-набір для MamayLM: data/sft.jsonl без слабких скілів + цільові рядки цих скілів із data/sft5.jsonl.

uv run python -m hw4.data_prep.build_msft5   -> data/msft5.jsonl
"""

import json

WEAK = {"N-ROUND", "F-REDUCE", "F-MIXED", "D-MUL10"}


def rows(path, weak):
    with open(path) as f:
        return [line for line in f if (json.loads(line)["skill"] in WEAK) == weak]


base, target = rows("data/sft.jsonl", False), rows("data/sft5.jsonl", True)
with open("data/msft5.jsonl", "w") as f:
    f.writelines(base + target)
print(f"{len(base)} + {len(target)} = {len(base) + len(target)} рядків -> data/msft5.jsonl")
