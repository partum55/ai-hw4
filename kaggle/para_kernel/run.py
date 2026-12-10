"""Kaggle T4: перефразування (Qwen3-4B, fp16). Секрети не потрібні (модель відкрита)."""

import shutil
import subprocess
import sys
from pathlib import Path

W = Path("/kaggle/working/hw4")
(W / "data").mkdir(parents=True, exist_ok=True)
inp = Path("/kaggle/input")
print([str(p) for p in inp.rglob("*")][:30], flush=True)
code = next(inp.rglob("paraphrase.py")).parents[1]  # .../hw4 (пакет)
shutil.copytree(code, W / "src" / "hw4", dirs_exist_ok=True)
shutil.copy(next(inp.rglob("val_ids.txt")), W / "data")
for f in next(inp.rglob("train.csv")).parent.glob("*.csv"):
    shutil.copy(f, W / "data")
sh = lambda c: subprocess.run(c, shell=True, check=True, cwd=W)
sh(f"{sys.executable} -m pip install -q vllm")
sh(f"PYTHONPATH=src {sys.executable} -m hw4.data_prep.paraphrase")
shutil.copytree(W / "results", "/kaggle/working/results", dirs_exist_ok=True)
