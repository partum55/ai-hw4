"""uv run python -m hw4.eval.analyze summary [results_dir]   -> results/summary.md
uv run python -m hw4.eval.analyze hybrid results TAG BASE   -> точність за маршрутом (pot для ARITH, решта BASE)
uv run python -m hw4.eval.analyze submit results/X_test.jsonl out.csv   АБО   submit results:TAG:BASE out.csv"""

import csv
import json
import sys
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path

from hw4.common import ARITH, load_csv, normalize


def num_eq(a, b):
    try:
        return Fraction(a) == Fraction(b)
    except (ValueError, ZeroDivisionError):
        return False


def tag_error(rec, typ):
    p, g = rec["normalized"], rec["gold"]
    if p == g:
        return "ok"
    if rec["finish"] == "length":
        return "trunc"
    if p == "":
        return "noparse"
    if num_eq(p, g):
        return "B-format"
    for e in typ.get(rec["id"], []):
        if normalize(e["value"]) == p:
            return "typical:" + e["id"]
    return "other"


def summary(d):
    d = Path(d)
    typ = {r["id"]: json.loads(r["typical_errors"]) for r in load_csv("train.csv")}
    runs = {}  # (tag, strategy) -> records
    for f in sorted(d.glob("*_val.jsonl")):
        tag, strat = f.stem[:-4].rsplit("_", 1)
        runs[(tag, strat)] = [json.loads(l) for l in f.read_text().splitlines()]
    keys = list(runs)
    acc = lambda rs: sum(r["normalized"] == r["gold"] for r in rs) / len(rs)
    L = [
        "# Val summary",
        "",
        "| run | n | acc | trunc | noparse | B-format | typical | other |",
        "|---|---|---|---|---|---|---|---|",
    ]
    tags = {k: Counter(tag_error(r, typ).split(":")[0] for r in runs[k]) for k in keys}
    for k in keys:
        c = tags[k]
        L.append(
            f"| {k[0]}/{k[1]} | {len(runs[k])} | {acc(runs[k]):.3f} | {c['trunc']} | {c['noparse']} | {c['B-format']} | {c['typical']} | {c['other']} |"
        )
    skills = sorted({r["skill"] for rs in runs.values() for r in rs})
    L += [
        "",
        "## Accuracy per skill",
        "",
        "| skill | n | " + " | ".join(f"{a}/{b}" for a, b in keys) + " |",
        "|---|---|" + "---|" * len(keys),
    ]
    for s in skills:
        cells = [f"{acc([r for r in runs[k] if r['skill'] == s]):.2f}" for k in keys]
        n = sum(r["skill"] == s for r in runs[keys[0]])
        L.append(f"| {s} | {n} | " + " | ".join(cells) + " |")
    if keys:
        best = max(keys, key=lambda k: acc(runs[k]))
        st = {r["id"]: r["statement"] for r in load_csv("train.csv")}
        L += ["", f"## Помилки '{best[0]}/{best[1]}' (до 3 на скіл; статус | gold | pred | statement)", ""]
        bad = defaultdict(list)
        for r in runs[best]:
            t = tag_error(r, typ)
            if t != "ok":
                bad[r["skill"]].append(
                    f"- {r['skill']} | {t} | gold={r['gold']} | pred={r['normalized']!r} | {st[r['id']]}"
                )
        for s in skills:
            L += bad[s][:3]
    (d / "summary.md").write_text("\n".join(L) + "\n")
    print("\n".join(L[: 5 + len(keys)]))


def routed(d, tag, base, split, force_cot=""):
    """{id: запис} за маршрутом: ARITH -> {tag}_pot, решта -> {tag}_{base}; force_cot='S1,S2' виводить скіли з PoT."""
    arith = ARITH - set(force_cot.split(","))
    load = lambda st: {r["id"]: r for r in map(json.loads, open(Path(d) / f"{tag}_{st}_{split}.jsonl"))}
    pot, other = load("pot"), load(base)
    return {i: (pot[i] if pot[i]["skill"] in arith else other[i]) for i in pot}


def hybrid(d, tag, base, force_cot=""):
    recs = routed(d, tag, base, "val", force_cot)
    acc = sum(r["normalized"] == r["gold"] for r in recs.values()) / len(recs)
    bad = Counter(r["skill"] for r in recs.values() if r["normalized"] != r["gold"])
    print(f"{tag} routed(pot|{base}) acc={acc:.3f} n={len(recs)} worst={bad.most_common(8)}")


def dev(spec):
    """hw4.eval.analyze dev tag1,tag2[,file.jsonl...]: точність по скілах на dev; tag -> routed (pot для ARITH\\{N-ROUND}, решта cot) із {tag}_{cot,pot}_dev.jsonl,
    шлях до *.jsonl -> self-consistency файл як є."""
    cols = {}
    for item in spec.split(","):
        if item.endswith(".jsonl"):
            cols[Path(item).stem] = {r["id"]: r for r in map(json.loads, open(item))}
        else:
            tag, arith = (
                (item[:-2], ARITH) if item.endswith("+r") else (item, ARITH - {"N-ROUND"})
            )  # "+r": N-ROUND теж через PoT
            ld = lambda st: {r["id"]: r for r in map(json.loads, open(f"results/{tag}_{st}_dev.jsonl"))}
            cot, pot = ld("cot"), ld("pot")
            cols[item] = {i: (pot[i] if cot[i]["skill"] in arith else cot[i]) for i in cot}
    names = list(cols)
    ids = list(cols[names[0]])
    sk = {i: cols[names[0]][i]["skill"] for i in ids}
    ok = lambda n, i: cols[n][i]["normalized"] == cols[n][i]["gold"]
    print("| skill | n | " + " | ".join(names) + " |")
    print("|---|---|" + "---|" * len(names))
    for s in sorted(set(sk.values())):
        sid = [i for i in ids if sk[i] == s]
        print(
            f"| {s} | {len(sid)} | " + " | ".join(f"{sum(ok(n, i) for i in sid) / len(sid):.3f}" for n in names) + " |"
        )
    print(f"| ALL | {len(ids)} | " + " | ".join(f"{sum(ok(n, i) for i in ids) / len(ids):.4f}" for n in names) + " |")


def submit(src, dst):
    pred = {}
    recs = (
        (lambda d, tag, base, fc="": routed(d, tag, base, "test", fc).values())(*src.split(":"))
        if ":" in src
        else map(json.loads, Path(src).read_text().splitlines())
    )
    for r in recs:
        pred[r["id"]] = r["normalized"] or "0"  # порожня відповідь -> "0" (однаково рахується як промах)
    ids = [r["id"] for r in load_csv("test.csv")]
    assert set(pred) == set(ids) and len(ids) == 3561, "id не збігаються з test.csv"
    with open(dst, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "answer"])
        for i in ids:
            w.writerow([i, pred[i]])
    print("written", dst, len(ids))


if __name__ == "__main__":
    {
        "summary": lambda: summary(sys.argv[2] if len(sys.argv) > 2 else "results"),
        "dev": lambda: dev(sys.argv[2]),
        "hybrid": lambda: hybrid(*sys.argv[2:6]),
        "submit": lambda: submit(sys.argv[2], sys.argv[3]),
    }[sys.argv[1]]()  # submit "results:TAG:BASE" out.csv  АБО  file.jsonl out.csv
