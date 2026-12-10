"""Власні генератори задач для SFT (відповідь рахує код). Лише для тренувальних даних, на test не застосовується.

solve(skill, statement) -> канонічна відповідь або None; перевіряється на всіх мітках train (python -m hw4.gen).
gen(skill, rng)        -> (statement, answer): випадкова умова за шаблонами train + solve().
"""

import random
import re
import sys
from collections import Counter
from fractions import Fraction
from math import gcd, isqrt

from hw4.common import load_csv

NUM = r"\d+(?:,\d+)?"
nums = lambda s: [Fraction(x.replace(",", ".")) for x in re.findall(NUM, s)]
SUP = {"²": 2, "³": 3, "⁴": 4, "⁵": 5}
UNIT = {
    "мм": 1,
    "см": 10,
    "дм": 100,
    "м": 1000,
    "км": 10**6,
    "г": 1,
    "кг": 1000,
    "ц": 10**5,
    "т": 10**6,
    "с": 1,
    "хв": 60,
    "год": 3600,
}
STEM = {
    "міліметр": "мм",
    "сантиметр": "см",
    "дециметр": "дм",
    "кілометр": "км",
    "метр": "м",
    "кілограм": "кг",
    "грам": "г",
    "центнер": "ц",
    "тонн": "т",
    "секунд": "с",
    "хвилин": "хв",
    "годин": "год",
}


def fmt(x, decimal=True):
    """Fraction -> канонічний рядок: ціле; скінченне десяткове з крапкою; інакше a/b."""
    if x.denominator == 1:
        return str(x.numerator)
    d = x.denominator
    for p in (2, 5):
        while d % p == 0:
            d //= p
    if d == 1 and decimal:
        k = 0
        while (x * 10**k).denominator != 1:
            k += 1
        s = str(abs(x.numerator) * 10**k // x.denominator).rjust(k + 1, "0")
        return f"{s[:-k]}.{s[-k:]}"
    return f"{x.numerator}/{x.denominator}"


def solve(skill, s):
    n = nums(s)
    try:
        if skill == "N-ADD-MULTI":
            return fmt(n[0] + n[1])
        if skill in ("N-SUB-MULTI", "D-SUB"):
            return fmt(n[0] - n[1])
        if skill == "N-MUL-MULTI":
            return fmt(n[0] * n[1])
        if skill == "N-DIV-MULTI":
            return fmt(n[0] / n[1])
        if skill == "D-ADD":
            return fmt(n[0] + n[1])
        if skill == "D-MUL10":
            if "×" in s:
                return fmt(n[0] * n[1])
            # ціле ділене на 10^k -> дріб a/b; десяткове ділене -> десяткова
            return fmt(n[0] / n[1], decimal="," in s.split(":")[1] or "," in s.split(":")[0].split()[-1])
        if skill == "EQ-ADD-SUB":
            a, b = n
            if re.search(r"x - ", s):
                return fmt(a + b)
            if re.search(r"[x] \+|\+ x", s):
                return fmt(b - a)
            return fmt(a - b)  # a - x = b
        if skill == "EQ-MUL":
            a, b = n
            if re.search(r"x :", s):
                return fmt(a * b)
            return fmt(b / a) if "x ×" in s or "× x" in s else fmt(a / b)
        if skill == "F-MIXED":
            a, b = n
            return (
                fmt(Fraction(int(a) // int(b)))
                if "цілу частину" in s
                else fmt(Fraction(int(a) % int(b), int(b)), decimal=False)
            )
        if skill == "F-REDUCE":
            f = Fraction(int(n[0]), int(n[1]))
            if "чисельник" in s:
                return str(f.numerator)
            if "знаменник" in s:
                return str(f.denominator)
            return str(gcd(int(n[0]), int(n[1])))
        if skill == "G-AREA":
            r = isqrt(int(n[0]))
            return str(r) if r * r == n[0] else None
        if skill == "G-PERIM":
            return fmt(n[0] / 4)
        if skill == "G-VOL":
            if "куба" in s:
                return fmt(n[0] ** 3)
            if "висоту" in s:
                return fmt(n[0] / n[1])
            return fmt(n[0] * n[1] * n[2])
        if skill == "N-DIVREM":
            return str(int(n[0]) // int(n[1])) if "неповну частку" in s else str(int(n[0]) % int(n[1]))
        if skill == "N-DIVTEST":
            return str(sum(int(x) % int(n[-1]) == 0 for x in n[:-1]))
        if skill == "N-GCD":
            return str(gcd(int(n[0]), int(n[1])))
        if skill == "N-LCM":
            return str(int(n[0]) * int(n[1]) // gcd(int(n[0]), int(n[1])))
        if skill == "N-ORDER":
            a, b, c = n
            return fmt(a - b * c if re.search(r"\d - \d+ ×", s) else a + b * c)
        if skill == "N-POWER":
            m = re.search(r"(\d+)([²³⁴⁵])(?: ([+-]) (\d+))?", s)
            v = Fraction(int(m[1]) ** SUP[m[2]])
            return fmt(v + (1 if m[3] == "+" else -1) * int(m[4]) if m[3] else v)
        if skill == "N-ROUND":
            p = 10 ** {"десятків": 1, "сотень": 2, "тисяч": 3}[s.split("до ")[1].rstrip(".")]
            return str((int(n[0]) + p // 2) // p * p)
        if skill == "AVG":
            return fmt(sum(n) / len(n))
        if skill == "P-PCT":
            a, b = n
            if "Знайди число" in s or "і це" in s:
                return fmt(b * 100 / a)  # a=%, b=частина
            if s.startswith("Знайди"):
                return fmt(a * b / 100)  # a=%, b=число
            return fmt(a * b / 100)  # a=ціле, b=% (порядок у цих шаблонах)
        if skill in ("U-LEN", "U-MASS", "U-TIME"):
            toks = re.findall(r"(\d+)\s*([а-яіїє]+)", s)
            if s.startswith("Запиши в"):
                tgt = STEM[next(k for k in sorted(STEM, key=len, reverse=True) if s.split("в ")[1].startswith(k))]
                return fmt(sum(Fraction(int(v)) * UNIT[u] for v, u in toks) / UNIT[tgt])
            tgt = STEM[next(k for k in sorted(STEM, key=len, reverse=True) if s.split(" у ")[1].startswith(k))]
            return fmt(Fraction(int(toks[0][0])) * UNIT[toks[0][1]] / UNIT[tgt])
    except (ValueError, IndexError, KeyError, StopIteration, ZeroDivisionError):
        return None
    return None  # WORD-*, MOTION: без розв'язувача (перефразування/rejection sampling)


# ---------- генератор ----------
TOK = re.compile(NUM)
NOT_GEN = {"WORD-1", "WORD-2", "MOTION"}


def shapes(stmt):
    return [
        (len(t.split(",")[0]), len(t.split(",")[1]) if "," in t else 0, t.split(",")[0] == "0")
        for t in TOK.findall(stmt)
    ]


def like(sh, rng):
    ip, fp, zero = sh
    i = 0 if zero else rng.randint(1 if ip == 1 else 10 ** (ip - 1), 10**ip - 1)
    if not fp:
        return str(i)
    return (
        f"{i},{rng.randint(10 ** (fp - 1), 10**fp - 1) // 10 * 10 + rng.randint(1, 9)}"
        if fp > 1
        else f"{i},{rng.randint(1, 9)}"
    )


def coprime_pair(rng, lo, hi):
    while True:
        p, q = rng.randint(lo, hi), rng.randint(lo, hi)
        if p != q and gcd(p, q) == 1:
            return p, q


def construct(skill, stmt, sh, rng):
    """Конструктивні значення для скілів, де випадкові числа дають неправильний розподіл/ділимість."""
    L = lambda k: sh[k][0]
    fits = lambda v, k: len(str(v)) == L(k)
    for _ in range(300):
        if skill == "N-DIV-MULTI":
            d = rng.randint(2, 9)
            lo = -(-(10 ** (L(0) - 1)) // d)
            hi = (10 ** L(0) - 1) // d
            if lo <= hi:
                return [str(d * rng.randint(lo, hi)), str(d)]
        if skill in ("N-GCD", "N-LCM"):
            g = rng.randint(1, 40 if skill == "N-GCD" else 12)
            p, q = coprime_pair(rng, 1, 30 if skill == "N-GCD" else 15)
            if fits(g * p, 0) and fits(g * q, 1):
                return [str(g * p), str(g * q)]
        if skill == "F-REDUCE":
            g = rng.randint(2, 30)
            p, q = coprime_pair(rng, 1, 40)
            if fits(g * p, 0) and fits(g * q, 1) and (g * p < g * q or "найбільше" in stmt):
                return [str(g * p), str(g * q)]
        if skill == "F-MIXED":
            b = rng.randint(2, 9 if L(1) == 1 else 40)
            a = b * rng.randint(1, 30) + rng.randint(1, b - 1)
            if fits(a, 0) and fits(b, 1):
                return [str(a), str(b)]
        if skill == "G-AREA":
            r = rng.randint(isqrt(10 ** (L(0) - 1) - 1) + 1, isqrt(10 ** L(0) - 1))
            if fits(r * r, 0):
                return [str(r * r)]
        if skill == "G-VOL" and "висоту" in stmt:
            h, S = rng.randint(2, 30), rng.randint(2, 99)
            if fits(h * S, 0) and fits(S, 1):
                return [str(h * S), str(S)]
        if skill == "EQ-MUL":
            k, m = rng.randint(2, 40), rng.randint(2, 40)
            if "x :" in stmt:
                v = [str(k), str(m)]  # x : k = m, x = k*m
            elif ": x" in stmt:
                v = [str(k * m), str(m)]  # k*m : x = m, x = k
            else:
                v = [str(k), str(k * m)]  # x × k = k*m
            if all(len(a) == b for a, b in zip(v, (L(0), L(1)))):
                return v
        if skill == "D-MUL10":
            return [like(sh[0], rng), str(10 ** rng.randint(1, 3))]
    return None


ANS_OK = {}


def answer_ok(skill, a):
    if a is None or a.startswith("-"):
        return False
    if skill not in ANS_OK:
        ans = [r["answer"] for r in load_csv("train.csv") if r["skill"] == skill]
        kind = lambda x: "frac" if "/" in x else "dec" if "." in x else "int"
        ANS_OK[skill] = ({kind(x) for x in ans}, max(len(x.split(".")[1]) if "." in x else 0 for x in ans))
    kinds, dec = ANS_OK[skill]
    return ("frac" if "/" in a else "dec" if "." in a else "int") in kinds and (
        len(a.split(".")[1]) if "." in a else 0
    ) <= dec


def plausible(stmt):
    """Складена величина: другий доданок менший за одиницю першого (не '2 год 61 хв')."""
    t = re.findall(r"(\d+)\s*([а-яіїє]+)", stmt.split(":")[-1]) if stmt.startswith("Запиши") else []
    return len(t) < 2 or int(t[1][0]) * UNIT[t[1][1]] < UNIT[t[0][1]]


def gen(skill, base_rows, rng, seen):
    """Нова задача за шаблоном випадкового рядка base_rows (лише не-val). -> (statement, answer) або None."""
    for _ in range(300):
        base = rng.choice(base_rows)["statement"]
        sh = shapes(base)
        vals = construct(skill, base, sh, rng) or [like(x, rng) for x in sh]
        it = iter(vals)
        stmt = TOK.sub(lambda m: next(it), base)
        if stmt in seen:
            continue
        a = solve(skill, stmt)
        if answer_ok(skill, a) and plausible(stmt):
            seen.add(stmt)
            return stmt, a
    return None


HARD = ("N-ROUND", "F-REDUCE", "F-MIXED", "D-MUL10")


def build_hard(per_skill=700, seed=1, out="data/synth_hard.jsonl"):
    """Додаткові задачі для слабких скілів (нові statement, без перетину з train і synth_problems)."""
    import json

    from hw4.common import load_val_pool

    _, pool = load_val_pool()
    seen = {r["statement"] for r in load_csv("train.csv")} | {
        json.loads(l)["statement"] for l in open("data/synth_problems.jsonl")
    }
    rng, n = random.Random(seed), 0
    with open(out, "w") as f:
        for skill in HARD:
            for i in range(per_skill):
                g = gen(skill, pool[skill], rng, seen)
                if g:
                    f.write(
                        json.dumps(
                            {"id": f"hard-{skill}-{i}", "skill": skill, "statement": g[0], "answer": g[1]},
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
                    n += 1
    print("written", n, "->", out)


def build_devsynth(per_skill=150, seed=7, out="data/dev_synth.jsonl"):
    """Великий синтетичний dev (нові statement, без перетину з train/synth/hard): відповіді рахує перевірений solve()."""
    import json

    from hw4.common import load_val_pool

    _, pool = load_val_pool()
    seen = {r["statement"] for r in load_csv("train.csv")}
    for f in ("data/synth_problems.jsonl", "data/synth_hard.jsonl"):
        seen |= {json.loads(l)["statement"] for l in open(f)}
    rng, n = random.Random(seed), 0
    with open(out, "w") as f:
        for skill in sorted(pool):
            if skill in NOT_GEN:
                continue
            for i in range(per_skill):
                g = gen(skill, pool[skill], rng, seen)
                if g:
                    f.write(
                        json.dumps(
                            {"id": f"dsyn-{skill}-{i}", "skill": skill, "statement": g[0], "answer": g[1]},
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
                    n += 1
    print("written", n, "->", out)


def build(per_skill=300, seed=0, out="data/synth_problems.jsonl"):
    import json

    from hw4.common import load_val_pool

    val, pool = load_val_pool()
    seen = {r["statement"] for r in load_csv("train.csv")}
    rng, n = random.Random(seed), 0
    with open(out, "w") as f:
        for skill in sorted(pool):
            if skill in NOT_GEN:
                continue
            for i in range(per_skill):
                g = gen(skill, pool[skill], rng, seen)
                if g:
                    f.write(
                        json.dumps(
                            {"id": f"syn-{skill}-{i}", "skill": skill, "statement": g[0], "answer": g[1]},
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
                    n += 1
    print("written", n, "->", out)


def check():
    tr = load_csv("train.csv")
    ok, none, bad = Counter(), Counter(), {}
    tot = Counter(r["skill"] for r in tr)
    for r in tr:
        a = solve(r["skill"], r["statement"])
        if a is None:
            none[r["skill"]] += 1
        elif a == r["answer"]:
            ok[r["skill"]] += 1
        else:
            bad.setdefault(r["skill"], []).append((r["statement"], r["answer"], a))
    for s in sorted(tot):
        print(f"{s:12s} ok {ok[s]:3d}/{tot[s]:3d} unsolved {none[s]:3d} wrong {len(bad.get(s, []))}")
        for b in bad.get(s, [])[:3]:
            print("     ", b)
    return sum(ok.values()), len(tr)


if __name__ == "__main__":
    if sys.argv[1:] == ["build"]:
        build()
    elif sys.argv[1:] == ["hard"]:
        build_hard()
    elif sys.argv[1:] == ["devsynth"]:
        build_devsynth()
    else:
        print("solved correctly: %d / %d" % check())
