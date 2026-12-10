"""Перефразування train-задач WORD-1/WORD-2/MOTION моделлю Qwen3-4B (відкрита, teacher дозволений) з перевіркою:
(1) усі числа збережено, (2) Qwen3 незалежно розв'язує перефраз і відповідь збігається з еталоном train.
Джерело: лише рядки train (val-рядки позначені split=val і йдуть ЛИШЕ в dev-набір, не в навчання)."""

import json
import os
import re
from collections import Counter

from hw4.common import FORMAT, NUM, extract, load_csv, normalize

SKILLS = {"WORD-1", "WORD-2", "MOTION"}
val_ids = set(open("data/val_ids.txt").read().split())
rows = [r for r in load_csv("train.csv") if r["skill"] in SKILLS]
N, K = 10, 4

from vllm import LLM, SamplingParams  # noqa: E402

llm = LLM("Qwen/Qwen3-4B", dtype="float16", max_model_len=3072, gpu_memory_utilization=0.9)
chat = lambda msgs, sp: llm.chat(msgs, sp, chat_template_kwargs={"enable_thinking": False})

P = (
    "Перефразуй математичну задачу українською: зміни сюжет, іменники й формулювання, але збережи ВСІ числа "
    "(кожне число рівно стільки разів, скільки в оригіналі), одиниці виміру за змістом і математичну структуру, "
    "щоб правильна відповідь не змінилась. Не розв'язуй. Виведи лише текст нової задачі.\n\nЗадача: {s}"
)
res = chat(
    [[{"role": "user", "content": P.format(s=r["statement"])}] for r in rows],
    SamplingParams(temperature=0.9, top_p=0.95, n=N, max_tokens=300),
)
nums = lambda s: Counter(re.findall(NUM, s))
cands = []
for r, o in zip(rows, res):
    seen = {r["statement"]}
    for c in o.outputs:
        t = c.text.strip().strip('"')
        if (
            c.finish_reason == "stop"
            and t not in seen
            and nums(t) == nums(r["statement"])
            and t.rstrip().endswith("?")
            and 20 < len(t) < 400
        ):
            seen.add(t)
            cands.append((r, t))
print("paraphrase candidates", len(cands), "from", len(rows), "rows", flush=True)

S = (
    "Розв'яжи задачу, міркуй покроково. "
    + FORMAT
    + "\nОстанній рядок відповіді має бути: Відповідь: <число>\n\nЗадача: {s}"
)
sol = chat(
    [[{"role": "user", "content": S.format(s=t)}] for _, t in cands],
    SamplingParams(temperature=0.6, top_p=0.95, n=K, max_tokens=900),
)
out = []
for (r, t), o in zip(cands, sol):
    votes = Counter(normalize(extract(c.text)) for c in o.outputs if c.finish_reason == "stop")
    if votes and votes.most_common(1)[0][0] == r["answer"] and votes[r["answer"]] >= 3:  # ≥3 з 4 збігаються з еталоном
        out.append(
            {
                "src_id": r["id"],
                "skill": r["skill"],
                "split": "val" if r["id"] in val_ids else "pool",
                "statement": t,
                "answer": r["answer"],
            }
        )
os.makedirs("results", exist_ok=True)
with open("results/para.jsonl", "w") as f:
    for x in out:
        f.write(json.dumps(x, ensure_ascii=False) + "\n")
print("kept", len(out), Counter((x["skill"], x["split"]) for x in out))
