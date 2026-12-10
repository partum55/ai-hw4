"""Self-consistency однієї моделі: k семплів на рядок за маршрутом (ARITH\\{N-ROUND} -> PoT, решта -> CoT), голосування.
Ничия -> відповідь жадібного прогону. Вихід: results/{tag}_sc_{split}.jsonl (normalized = мажоритарна, share = частка голосів)."""

import argparse
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from hw4.common import ARITH, build_messages, extract, load_csv, load_val_pool, normalize, run_pot

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--tag", required=True)
ap.add_argument("--split", default="val", choices=["val", "test", "dev"])
ap.add_argument("--file", default=None)
ap.add_argument("--k", type=int, default=8)
ap.add_argument("--temp", type=float, default=0.7)
ap.add_argument("--out", default="results")
ap.add_argument("--round_pot", action="store_true", help="N-ROUND теж через PoT (для SFT4)")
a = ap.parse_args()
val, pool = load_val_pool()
rows = {"val": lambda: val, "test": lambda: load_csv("test.csv"), "dev": lambda: [json.loads(l) for l in open(a.file)]}[
    a.split
]()
POT = ARITH if a.round_pot else ARITH - {"N-ROUND"}
strat = lambda r: "pot" if r["skill"] in POT else "cot"
name = Path(a.file).stem if a.file else a.split
greedy = {}
for st in ("cot", "pot"):
    p = (
        Path(a.out) / f"{a.tag}_{st}_{'dev' if a.split == 'dev' else a.split}.jsonl"
    )  # жадібні прогони (для розв'язання нічиїх)
    if p.exists() and a.split != "dev":
        greedy[st] = {x["id"]: x["normalized"] for x in map(json.loads, open(p))}

from vllm import LLM, SamplingParams  # noqa: E402

llm = LLM(a.model, dtype="bfloat16", max_model_len=4096, gpu_memory_utilization=0.85, limit_mm_per_prompt={"image": 0})
res = llm.chat(
    [build_messages(strat(r), r, pool) for r in rows],
    SamplingParams(temperature=a.temp, top_p=0.95, n=a.k, max_tokens=1024),
)


def vote(args):
    r, o = args
    ans = []
    for c in o.outputs:
        if c.finish_reason != "stop":
            continue
        try:
            v = normalize(run_pot(c.text)[1]) if strat(r) == "pot" else normalize(extract(c.text))
        except Exception:
            continue
        if v:
            ans.append(v)
    cnt = Counter(ans)
    g = greedy.get(strat(r), {}).get(r["id"], "")
    if not cnt:
        return {"id": r["id"], "skill": r["skill"], "gold": r.get("answer"), "normalized": g, "share": 0.0}
    top = cnt.most_common()
    best = [v for v, n in top if n == top[0][1]]
    pick = g if g in best else best[0]
    return {"id": r["id"], "skill": r["skill"], "gold": r.get("answer"), "normalized": pick, "share": top[0][1] / a.k}


with ThreadPoolExecutor(16) as ex:
    out = list(ex.map(vote, zip(rows, res)))
f = Path(a.out) / f"{a.tag}_sc_{name}.jsonl"
f.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in out))
if a.split != "test":
    print(
        f"{a.tag} SC {name}: n={len(out)} acc={sum(x['normalized'] == x['gold'] for x in out) / len(out):.3f} -> {f}",
        flush=True,
    )
