"""Генерація vLLM для (модель × стратегії) на val або test -> {out}/{tag}_{strategy}_{split}.jsonl.
Існуючі файли пропускаються (resume). Запуск і з Colab, і з Kaggle."""

import argparse
import json
import time
from pathlib import Path

from hw4.common import STRATEGIES, build_messages, extract, load_csv, load_val_pool, normalize, run_pot

MODELS = {"gemma": "google/gemma-3-4b-it", "mamay": "INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0"}

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True, help="gemma | mamay | шлях/HF-id (тоді задай --tag)")
ap.add_argument("--strategies", default=",".join(STRATEGIES))
ap.add_argument("--split", default="val", choices=["val", "test", "dev"])
ap.add_argument("--file", default="data/dev_para.jsonl", help="для --split dev: jsonl (id, skill, statement, answer)")
ap.add_argument("--dtype", default="bfloat16")
ap.add_argument("--tag", default=None, help="префікс файлів, за замовчуванням ім'я моделі (+dtype якщо не bf16)")
ap.add_argument("--out", default="results")
ap.add_argument("--smoke", type=int, default=0, help="N перших рядків для швидкого прогону")
ap.add_argument("--max_tokens", type=int, default=1024)
a = ap.parse_args()

tag = a.tag or (a.model if a.dtype == "bfloat16" else f"{a.model}-{a.dtype}")
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
val, pool = load_val_pool()
rows = {"val": lambda: val, "test": lambda: load_csv("test.csv"), "dev": lambda: [json.loads(l) for l in open(a.file)]}[
    a.split
]()
if a.smoke:
    rows = rows[: a.smoke]
todo = [s for s in a.strategies.split(",") if not (out / f"{tag}_{s}_{a.split}.jsonl").exists() or a.smoke]
if not todo:
    raise SystemExit("нічого робити")

from vllm import LLM, SamplingParams  # noqa: E402  (важкий імпорт лише коли потрібен)

llm = LLM(
    MODELS.get(a.model, a.model),
    dtype=a.dtype,
    max_model_len=4096,
    gpu_memory_utilization=0.85,
    limit_mm_per_prompt={"image": 0},
)
sp = SamplingParams(temperature=0, max_tokens=a.max_tokens)  # явно: перекриває top_k/top_p з generation_config

for s in todo:
    t0 = time.time()
    msgs = [build_messages(s, r, pool) for r in rows]
    res = llm.chat(msgs, sp)
    texts = [o.outputs[0].text for o in res]
    fins = [o.outputs[0].finish_reason for o in res]
    runs = [run_pot(t) for t in texts] if s == "pot" else None
    if s == "pot":  # один раунд самовиправлення: модель бачить помилку виконання й переписує код
        bad = [i for i, (_, out, _) in enumerate(runs) if out == ""]
        fix = [
            msgs[i]
            + [
                {"role": "assistant", "content": texts[i]},
                {
                    "role": "user",
                    "content": f"Код не дав відповіді (помилка: {runs[i][2] or 'нічого не надруковано'}). Виправ код і дай один блок ```python.",
                },
            ]
            for i in bad
        ]
        for i, o in zip(bad, llm.chat(fix, sp) if fix else []):
            texts[i] = texts[i] + "\n\n[ВИПРАВЛЕННЯ]\n" + o.outputs[0].text
            runs[i] = run_pot(o.outputs[0].text)
    recs = []
    for j, r in enumerate(rows):
        text, fin = texts[j], fins[j]
        rec = {"id": r["id"], "skill": r["skill"], "gold": r.get("answer"), "finish": fin, "output": text}
        if s == "pot":
            rec["code"], raw, rec["stderr"] = runs[j]
        else:
            raw = extract(text)
        rec["extracted"], rec["normalized"] = raw, normalize(raw)
        recs.append(rec)
    f = out / f"{tag}_{s}_{a.split}{'_smoke' if a.smoke else ''}.jsonl"
    f.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in recs))
    acc = sum(x["normalized"] == x["gold"] for x in recs) / len(recs) if a.split in ("val", "dev") else float("nan")
    print(f"{tag} {s} {a.split}: n={len(recs)} acc={acc:.3f} {time.time() - t0:.0f}s -> {f}", flush=True)
