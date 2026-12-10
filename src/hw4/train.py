"""LoRA SFT (TRL) на data/sft.jsonl, loss лише на completion; після тренування merge у bf16-модель для vLLM."""

import argparse

import torch
from datasets import load_dataset
from huggingface_hub import snapshot_download
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTConfig, SFTTrainer

ap = argparse.ArgumentParser()
ap.add_argument("--base", default="google/gemma-3-4b-it")
ap.add_argument("--data", default="data/sft.jsonl")
ap.add_argument("--lora_out", default="/content/sft_lora")
ap.add_argument("--merged_out", default="/content/sft_merged")
ap.add_argument("--epochs", type=float, default=2)
ap.add_argument("--lr", type=float, default=2e-4)
ap.add_argument("--r", type=int, default=32)
a = ap.parse_args()

tok = AutoTokenizer.from_pretrained(a.base)
model = AutoModelForCausalLM.from_pretrained(a.base, dtype=torch.bfloat16).to(torch.bfloat16)
ds = load_dataset("json", data_files=a.data, split="train").remove_columns(["skill"])
peft_config = LoraConfig(
    r=a.r,
    lora_alpha=2 * a.r,
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
    target_modules=r"(?!.*vision).*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)",
)
cfg = SFTConfig(
    output_dir=a.lora_out,
    num_train_epochs=a.epochs,
    per_device_train_batch_size=8,
    gradient_accumulation_steps=4,
    learning_rate=a.lr,
    lr_scheduler_type="cosine",
    warmup_steps=25,
    bf16=True,
    gradient_checkpointing=True,
    logging_steps=20,
    save_strategy="no",
    max_length=1024,
    report_to="none",
    seed=0,
)
tr = SFTTrainer(model=model, args=cfg, train_dataset=ds, processing_class=tok, peft_config=peft_config)
tr.train()
tr.model.save_pretrained(a.lora_out)
merged = tr.model.merge_and_unload()
merged.save_pretrained(a.merged_out, safe_serialization=True)
tok.save_pretrained(a.merged_out)
# процесорні файли бази (для vLLM мультимодального Gemma3), без перезапису ваг/конфігу
src = "google/gemma-3-4b-it"  # процесорні файли Gemma3 спільні для всіх варіантів (SFT1-база, MamayLM)
snapshot_download(
    src,
    local_dir=a.merged_out,
    allow_patterns=["preprocessor_config.json", "processor_config.json", "chat_template.json"],
)
print("MERGED_OK", a.merged_out)
