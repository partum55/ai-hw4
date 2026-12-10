"""Раціоналізація (STaR): модель бачить задачу + правильну відповідь і пише розв'язок; у SFT піде БЕЗ підказки.
Лише для слабких скілів (синтетика + реальні pool-рядки). Фільтр: відповідь збігається, підказка не просочилась у текст."""

import argparse
import json
import re
import time

from hw4.common import build_messages, extract, load_val_pool, normalize

HARD = ("N-ROUND", "F-REDUCE", "F-MIXED", "D-MUL10")
LEAK = re.compile(r"(?i)правильн\w* відповід|підказк|відповідь, яку|задана відповідь")
ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--name", required=True)
ap.add_argument("--k", type=int, default=4)
ap.add_argument("--out", default="results")
a = ap.parse_args()

_, pool = load_val_pool()
probs = [json.loads(l) for l in open("data/synth_hard.jsonl")] + [r for s in HARD for r in pool[s]]
HINT = (
    "\n\nВідомо, що правильна відповідь: {ans}. Покажи покрокове розв'язання, яке до неї приводить "
    "(не згадуй, що відповідь була відома), і закінчи рядком: Відповідь: {ans}"
)


def msgs(p):
    m = build_messages("cot", p, {})
    m[0]["content"] += HINT.format(ans=p["answer"])
    return m


from vllm import LLM, SamplingParams  # noqa: E402

llm = LLM(a.model, dtype="bfloat16", max_model_len=4096, gpu_memory_utilization=0.85, limit_mm_per_prompt={"image": 0})
t0 = time.time()
res = llm.chat([msgs(p) for p in probs], SamplingParams(temperature=0.7, top_p=0.95, n=a.k, max_tokens=768))
out = []
for p, o in zip(probs, res):
    good = []
    for c in o.outputs:
        if (
            c.finish_reason == "stop"
            and normalize(extract(c.text)) == p["answer"]
            and not LEAK.search(c.text)
            and c.text not in good
        ):
            good.append(c.text)
    out.append(
        {
            "id": p["id"],
            "skill": p["skill"],
            "statement": p["statement"],
            "answer": p["answer"],
            "strategy": "cot",
            "good": good,
        }
    )
with open(f"{a.out}/rat_{a.name}.jsonl", "w") as f:
    for r in out:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
print(f"problems={len(out)} with>=1={sum(bool(r['good']) for r in out)} time={time.time() - t0:.0f}s")
