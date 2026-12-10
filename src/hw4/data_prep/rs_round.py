"""N-ROUND: rejection sampling PoT з перевіркою УЗАГАЛЬНЕННЯ коду. Код пише модель; розв'язувач (gen.solve) лише порівнює
вихід коду на інших числах (юніт-тести): 'щасливі' math.floor/ceil, що вгадали одну відповідь, відсіюються."""

import argparse
import json
import random
import re
import time
from concurrent.futures import ThreadPoolExecutor

from hw4.common import build_messages, load_csv, load_val_pool, normalize, run_pot
from hw4.gen import gen, solve

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--name", required=True)
ap.add_argument("--n", type=int, default=1200)
ap.add_argument("--k", type=int, default=16)
ap.add_argument("--out", default="results")
ap.add_argument("--hint", action="store_true", help="підказка про метод у промпті ГЕНЕРАЦІЇ (у SFT-вхід не потрапляє)")
a = ap.parse_args()
_, pool = load_val_pool()
seen = {r["statement"] for r in load_csv("train.csv")}
for f in ("data/synth_problems.jsonl", "data/synth_hard.jsonl", "data/dev_synth.jsonl"):
    seen |= {json.loads(l)["statement"] for l in open(f)}
rng = random.Random(11)
probs = []
for i in range(a.n):
    g = gen("N-ROUND", pool["N-ROUND"], rng, seen)
    if g:
        probs.append({"id": f"rnd-{i}", "skill": "N-ROUND", "statement": g[0], "answer": g[1]})
PL = {"десятків": 10, "сотень": 100, "тисяч": 1000}
parse = lambda s: (int(re.search(r"\d+", s).group(0)), s.split("до ")[1].rstrip("."))


def variants(n, word, r):
    p, L = PL[word], len(str(n))
    out = []
    for _ in range(4):  # звичайні числа тієї ж довжини
        out.append(r.randint(10 ** (L - 1), 10**L - 1))
    for _ in range(3):  # точні «половинки»: ...5000 -> вгору
        out.append(r.randint(10 ** (L - 1) // p + 1, 10**L // p - 2) * p + p // 2)
    out.append(r.randint(10 ** (L - 1) // p + 1, 10**L // p - 2) * p + p // 2 - 1)  # ...4999 -> вниз
    return [x for x in out if len(str(x)) == L and x != n]


def verify(args):
    code, n, word, seed = args
    r = random.Random(seed)
    for v in variants(n, word, r):
        code2 = re.sub(rf"(?<!\d){n}(?!\d)", str(v), code)
        if code2 == code:
            return False
        if normalize(run_pot(code2)[1]) != solve("N-ROUND", f"Округли число {v} до {word}."):
            return False
    return True


from vllm import LLM, SamplingParams  # noqa: E402

llm = LLM(a.model, dtype="bfloat16", max_model_len=4096, gpu_memory_utilization=0.85, limit_mm_per_prompt={"image": 0})
t0 = time.time()
HINT = (
    "\n\nПідказка щодо методу: округлення цілого n до розряду p (p = 10, 100 або 1000) дорівнює (n + p // 2) // p * p. "
    "Використай саме цю формулу з цілими числами; не використовуй round(), math.floor, math.ceil."
)


def msgs(p):
    m = build_messages("pot", p, {})
    if a.hint:
        m[0]["content"] += HINT
    return m


res = llm.chat([msgs(p) for p in probs], SamplingParams(temperature=1.0, top_p=0.95, n=a.k, max_tokens=512))
print("generated", time.time() - t0, flush=True)
cache = {}


def judge(args):
    p, o = args
    n, word = parse(p["statement"])
    good, n_ok = [], 0
    for c in o.outputs:
        if c.finish_reason != "stop":
            continue
        code, out, _ = run_pot(c.text)
        if normalize(out) != p["answer"]:
            continue
        key = (code, n)
        if key not in cache:
            cache[key] = verify((code, n, word, hash(p["id"]) % 10**6))
        if cache[key]:
            n_ok += 1
            if c.text not in good:
                good.append(c.text)
    return {
        "id": p["id"],
        "skill": "N-ROUND",
        "statement": p["statement"],
        "answer": p["answer"],
        "strategy": "pot",
        "n_correct": n_ok,
        "good": good,
    }


with ThreadPoolExecutor(16) as ex:
    out = list(ex.map(judge, zip(probs, res)))
with open(f"{a.out}/rs_{a.name}.jsonl", "w") as f:
    for r in out:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
print(f"problems={len(out)} verified>=1={sum(bool(r['good']) for r in out)} time={time.time() - t0:.0f}s", flush=True)
