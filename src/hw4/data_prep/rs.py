"""Rejection sampling: модель розв'язує задачі (synth + реальний pool), лишаємо розв'язки зі збігом з відповіддю.
Маршрут: ARITH -> pot, решта -> fewshot (з прикладів вчимо конвенції; у SFT входом піде простий промпт)."""

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from hw4.common import ARITH, build_messages, extract, load_val_pool, normalize, run_pot

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--name", required=True)
ap.add_argument("--dtype", default="bfloat16")
ap.add_argument("--problems", default=None, help="jsonl замість synth+pool")
ap.add_argument("--strategy", default=None, help="перекриває маршрут (напр. cot)")
ap.add_argument("--k", type=int, default=6)
ap.add_argument("--temp", type=float, default=0.7)
ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--out", default="results")
a = ap.parse_args()

val, pool = load_val_pool()
probs = (
    [json.loads(l) for l in open(a.problems)]
    if a.problems
    else [json.loads(l) for l in open("data/synth_problems.jsonl")] + [r for v in pool.values() for r in v]
)
if a.limit:
    probs = probs[: a.limit]
strat = lambda p: a.strategy or ("pot" if p["skill"] in ARITH else "fewshot")

from vllm import LLM, SamplingParams  # noqa: E402

llm = LLM(a.model, dtype=a.dtype, max_model_len=4096, gpu_memory_utilization=0.85, limit_mm_per_prompt={"image": 0})
t0 = time.time()
res = llm.chat(
    [build_messages(strat(p), p, pool) for p in probs],
    SamplingParams(temperature=a.temp, top_p=0.95, n=a.k, max_tokens=768),
)
print("generated", time.time() - t0, flush=True)
Path(a.out).mkdir(exist_ok=True)
with open(f"{a.out}/rs_raw_{a.name}.jsonl", "w") as f:  # сирі виходи зберігаємо ДО оцінювання (мало б не пропасти)
    for p, o in zip(probs, res):
        f.write(
            json.dumps(
                {"id": p["id"], "texts": [c.text for c in o.outputs], "fin": [c.finish_reason for c in o.outputs]},
                ensure_ascii=False,
            )
            + "\n"
        )


def judge(args):
    p, o = args
    good, n_ok = [], 0
    for c in o.outputs:
        if c.finish_reason != "stop":
            continue
        try:
            pred = normalize(run_pot(c.text)[1]) if strat(p) == "pot" else normalize(extract(c.text))
        except Exception:  # один збійний семпл не має валити весь прогін
            continue
        if pred == p["answer"]:
            n_ok += 1
            if c.text not in good:
                good.append(c.text)
    return {
        "id": p["id"],
        "skill": p["skill"],
        "statement": p["statement"],
        "answer": p["answer"],
        "strategy": strat(p),
        "k": a.k,
        "n_correct": n_ok,
        "good": good,
    }


with ThreadPoolExecutor(16) as ex:
    out = list(ex.map(judge, zip(probs, res)))
Path(a.out).mkdir(exist_ok=True)
with open(f"{a.out}/rs_{a.name}.jsonl", "w") as f:
    for r in out:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
solved = sum(bool(r["good"]) for r in out)
print(
    f"problems={len(out)} with>=1 correct={solved} ({solved / len(out):.3f}) time={time.time() - t0:.0f}s", flush=True
)
