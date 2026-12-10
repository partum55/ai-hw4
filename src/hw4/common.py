"""Спільні утиліти: дані, промпти, витягування й нормалізація відповіді, PoT. Лише stdlib."""

import csv
import random
import re
import subprocess
import sys
from math import gcd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]  # корінь репозиторію (src/hw4/common.py)
DATA = ROOT / "data"
STRATEGIES = ("zero", "cot", "fewshot", "pot")


# ---------- дані ----------
def load_csv(name):
    with open(DATA / name, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load_val_pool():
    """val (рядки train з data/val_ids.txt) і pool для few-shot (решта train, по скілах)."""
    ids = set((DATA / "val_ids.txt").read_text().split())
    train = load_csv("train.csv")
    val = [r for r in train if r["id"] in ids]
    pool = {}
    for r in train:
        if r["id"] not in ids:
            pool.setdefault(r["skill"], []).append(r)
    return val, pool


# ---------- маршрут (за природою скіла, не за val) ----------
ARITH = {
    "N-ADD-MULTI",
    "N-SUB-MULTI",
    "N-MUL-MULTI",
    "N-DIV-MULTI",
    "D-ADD",
    "D-SUB",
    "N-GCD",
    "N-LCM",
    "N-DIVTEST",
    "N-DIVREM",
    "N-ORDER",
    "N-POWER",
    "N-ROUND",
    "AVG",
}
route = lambda skill, base="cot": "pot" if skill in ARITH else base  # base: cot (Gemma) / fewshot (MamayLM)


# ---------- промпти ----------
FORMAT = (
    "Формат відповіді: ціле число без пробілів; десяткове число з крапкою без зайвих нулів "
    "(наприклад 17.7); звичайний дріб у вигляді a/b у найпростішому вигляді (наприклад 9/10). "
    "Не додавай одиниць виміру."
)
LAST = "Останній рядок відповіді має бути: Відповідь: <число>"


def build_messages(strategy, row, pool, k=4):
    s = row["statement"]
    if strategy == "zero":
        txt = f"Розв'яжи задачу. Дай лише кінцеву відповідь. {FORMAT}\nФормат: Відповідь: <число>\n\nЗадача: {s}"
    elif strategy == "cot":
        txt = f"Розв'яжи задачу, міркуй покроково. {FORMAT}\n{LAST}\n\nЗадача: {s}"
    elif strategy == "fewshot":
        rng = random.Random(row["id"])
        cand = [e for e in pool[row["skill"]] if e["id"] != row["id"]]
        ex = rng.sample(cand, min(k, len(cand)))
        shots = "\n\n".join(f"Задача: {e['statement']}\nВідповідь: {e['answer']}" for e in ex)
        txt = (
            f"Розв'яжи задачу, міркуй покроково. {FORMAT}\n{LAST}\n\n"
            f"Приклади задач цього типу з правильними відповідями (лише для ознайомлення з форматом):\n\n{shots}\n\n"
            f"Тепер розв'яжи саме цю задачу, міркуй покроково. Не вигадуй нових задач.\n\nЗадача: {s}"
        )
    elif strategy == "pot":
        txt = (
            "Напиши програму на Python, яка розв'язує задачу й друкує лише кінцеву відповідь (print). "
            "Використовуй лише стандартну бібліотеку (math, fractions, decimal). Цілі числа рахуй звичайними int "
            "(//, %, **, math.gcd, math.lcm). Decimal (з рядків, Decimal('1.5')) лише коли в умові десяткові дроби, "
            "Fraction лише коли в умові звичайні дроби; не змішуй їх між собою і не використовуй float. "
            "Друкуй лише число без одиниць виміру: ціле, десяткове з крапкою або дріб a/b. "
            f"Дай один блок ```python.\n\nЗадача: {s}"
        )
    else:
        raise ValueError(strategy)
    return [{"role": "user", "content": txt}]


# ---------- відповідь ----------
NUM = r"\d+(?:[ \u00a0\u202f\u2009]\d{3}(?!\d))*(?:[.,]\d+)?(?:\s*/\s*\d+)?"
MIXED = re.compile(r"\d+\s+\d+\s*/\s*\d+")
SPACES = str.maketrans({"\u00a0": " ", "\u202f": " ", "\u2009": " "})


def normalize(s):
    """Рядок -> канонічний вигляд. '' якщо числа немає. Ніколи не конвертує десяткове<->дріб."""
    s = re.sub(r"\\boxed\{([^}]*)\}", r"\1", str(s)).replace("**", "").replace("$", "").translate(SPACES).strip()
    if MIXED.search(s):  # мішане число: не вгадуємо, лишаємо як є (не збігнеться з еталоном)
        return s
    m = re.search(NUM, s)
    if not m:
        return ""
    t = m.group(0)
    if "/" in t:
        try:
            a, b = (int(x.replace(" ", "")) for x in t.split("/"))
        except ValueError:  # напр. '97.94/3': не канонічне, лишаємо як є (не збігнеться з еталоном)
            return t
        if b == 0:
            return t
        g = gcd(a, b)
        a, b = a // g, b // g
        return str(a) if b == 1 else f"{a}/{b}"
    t = t.replace(" ", "").replace(",", ".")
    if "." in t:
        ip, fp = t.split(".")
        fp = fp.rstrip("0")
        return f"{int(ip)}.{fp}" if fp else str(int(ip))
    return str(int(t))


def extract(text):
    """Остання 'Відповідь: ...' або останнє число у тексті (сирий рядок; далі normalize)."""
    t = re.sub(r"\\boxed\{([^}]*)\}", r"\1", text).replace("**", "").replace("$", "")
    hits = re.findall(r"Відповідь\s*[:\-–—]\s*((?:(?!Відповідь).){0,80})", t, flags=re.S | re.I)
    for h in reversed(hits):
        if re.search(NUM, h.translate(SPACES)):
            return h.strip()
    nums = re.findall(NUM, t.translate(SPACES))
    return nums[-1] if nums else ""


def run_pot(text, timeout=5):
    """Виконує перший ```python блок у підпроцесі. Повертає (код, остання лінія stdout, остання лінія stderr)."""
    m = re.search(r"```(?:python)?\s*\n(.*?)```", text, flags=re.S)
    code = m.group(1) if m else text
    try:
        p = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True, timeout=timeout)
        out, err = p.stdout.strip().splitlines(), p.stderr.strip().splitlines()
        return code, (out[-1] if out else ""), (err[-1] if err else "")
    except subprocess.TimeoutExpired:
        return code, "", "TimeoutExpired"


# ---------- self-check ----------
def _selfcheck():
    for r in load_csv("train.csv"):
        assert normalize(r["answer"]) == r["answer"], (r["id"], r["answer"], normalize(r["answer"]))
    cases = {
        "1 220": "1220",
        "1\u00a0220": "1220",
        "1\u202f220,50": "1220.5",
        "**17,70**": "17.7",
        "600 хв.": "600",
        "18/20": "9/10",
        "10/5": "2",
        "1 1/2": "1 1/2",
        "\\boxed{9/10}": "9/10",
        "$12.0$": "12",
        "0,500": "0.5",
        "97.94/3": "97.94/3",
        "0.5": "0.5",
        "x = 17.": "17",
        "": "",
        "немає": "",
        "007": "7",
        "12 345 678": "12345678",
    }
    for a, b in cases.items():
        assert normalize(a) == b, (a, normalize(a), b)
    assert normalize(extract("міркую 3+4\n**Відповідь:** **7**")) == "7"
    assert normalize(extract("Відповідь:\n\n1 220 км\nПримітка 5")) == "1220"
    assert normalize(extract("ні слова, лише 41 і 52")) == "52"
    assert normalize(extract("Відповідь: 17,7. Відповідь: 18")) == "18"
    code, out, _ = run_pot("```python\nfrom fractions import Fraction\nprint(Fraction(18,20))\n```")
    assert normalize(out) == "9/10", out
    assert run_pot("```python\nwhile True: pass\n```", timeout=1)[1:] == ("", "TimeoutExpired")
    print("common.py self-check OK")


if __name__ == "__main__":
    _selfcheck()
