---
title: "Homework 4 -- Ukrainian School Math with Small LLMs"
author: Nazar Mykhailyshchuk
course: Artificial Intelligence · UCU
date: 2026-12-13
---

## 1. Task and setup

The task is to solve Grade 5 math problems written in Ukrainian with a 4B model: Gemma-3-4B-it or MamayLM-Gemma-3-4B-IT. There are 1526 training problems and 3561 test problems across 29 skills.

I held out 508 training problems, about a third of each skill, as a validation set. They were never used for training or as few-shot examples. After fine-tuning, the model made only 3 errors on this set, which was too few to compare versions. I therefore also generated 3750 synthetic problems (dev_synth, 150 for each of 25 skills), used only for evaluation.

## 2. Prompting

I compared four strategies on the same validation set: zero-shot, chain-of-thought (CoT), few-shot CoT with four examples of the same skill, and program-of-thought (PoT). In PoT the model writes a short Python program and my code runs it, so Python does the calculation. If a program fails, the model gets one chance to fix it.

| Strategy | Gemma | MamayLM |
| --- | --- | --- |
| Zero-shot, answer only | 0.661 | 0.679 |
| Chain-of-thought (CoT) | 0.856 | 0.815 |
| Few-shot CoT, 4 examples | 0.846 | **0.888** |
| PoT | 0.882 | 0.860 |
| Routed by skill | **0.933** | **0.919** |

The strategies fail on different skills. PoT is perfect on long addition, where the difficulty is calculation, but weak on mixed numbers, where the difficulty is understanding the question. This led to routing: 14 arithmetic skills use PoT, and the rest use CoT for Gemma or few-shot for MamayLM.

![Validation accuracy of CoT and PoT on seven skills for Gemma and MamayLM](images/cot_vs_pot.png)

*CoT and PoT on seven skills where they differ, 11–20 validation problems per skill.*

**Error analysis.** I found four main types of errors:

- **Arithmetic.** With CoT, the model loses carries in long addition. PoT removes these errors.
- **Answer conventions.** Asked for the fractional part of a mixed number, the model often returns the whole mixed number: `9 1/7` instead of `1/7`.
- **Misreading the question.** Asked for the largest number a fraction can be reduced by, the model finds the GCD but answers with the new denominator.
- **Rounding.** In CoT the model picks the wrong digit, and in PoT it chooses `floor` or `ceil` before checking the next digit.

## 3. Fine-tuning

Prompting did not fix systematic errors such as rounding, so I fine-tuned the model with LoRA. The training set has answers but few worked solutions, so I let the model write the solutions and used code to check the answers. Each stage fixes what the earlier ones could not:

- **SFT1, rejection sampling.** The model solves real and generated problems several times, and only solutions with the correct answer are kept.
- **SFT2, rationalization.** Rejection sampling only keeps what the model can already solve. For weak skills, the model is shown the correct answer and explains how to reach it. The answer is not shown during training.
- **SFT5, verified programs.** A rounding program can give the right answer by luck, for example by always rounding up. I kept a program only if it also worked on other numbers, much like a unit test. The model needed a hint to write such programs, but the hint is not in the training data.

At inference I added self-consistency: 8 answers per problem and a majority vote. It helps with random errors but not with systematic ones.

| Gemma version | Validation | dev_synth |
| --- | --- | --- |
| Best prompting (routed) | 0.933 | – |
| SFT1 | 0.967 | – |
| SFT2 | 0.994 | 0.988 |
| SFT5 | 0.994 | 0.994 |
| SFT5 + self-consistency | **1.000** | **0.998** |

![Gemma validation accuracy on four weak skills after prompting, SFT1, SFT2 and SFT5](images/weak_skills.png)

*Gemma on its weakest skills, 19–20 validation problems each. SFT2 uses CoT for rounding, the other stages use PoT.*

MamayLM, trained on the same kinds of data, reached 0.996 on validation and 0.994 on dev_synth with self-consistency.

**Effect of synthetic data.** With PoT on dev_synth, rounding accuracy rose from 0.600 for SFT2 to 1.000 for SFT5. I did not measure how much of the SFT1 gain came from synthetic problems, because they were mixed with real ones.

Both fine-tuned models are published on Hugging Face in [one collection](https://huggingface.co/collections/partum/hw4-ukrainian-school-math-6b1ecf2f2fdae51d8aa1c834):

- Gemma SFT5: [partum/hw4-gemma3-4b-ukr-math-sft5](https://huggingface.co/partum/hw4-gemma3-4b-ukr-math-sft5)
- MamayLM-SFT: [partum/hw4-mamaylm-4b-ukr-math-sft](https://huggingface.co/partum/hw4-mamaylm-4b-ukr-math-sft)

## 4. Final submissions

| File | Method | Public | Private |
| --- | --- | --- | --- |
| `submission_ens.csv` (**final**) | Gemma SFT5 + MamayLM-SFT | 1.00000 | **0.99959** |
| `submission_sft5sc.csv` (**final**) | Gemma SFT5 + self-consistency | 0.99906 | 0.99839 |
| `submission_sft2.csv` | SFT2, routed | 0.98314 | 0.98876 |
| `submission_sft1.csv` | SFT1, routed | 0.96629 | 0.96309 |

When the two models disagree, the ensemble takes the answer with the larger vote share, and Gemma's answer in a tie. They disagreed on 14 test problems, and MamayLM's answer was used for 4. On the private set the ensemble made 1 error, compared with 4 for Gemma alone.

## 5. What did not work

- **First PoT prompt (0.711 for Gemma).** It forced `Decimal` and `Fraction` everywhere, and 49 programs returned nothing. A simpler prompt with one repair attempt gave 0.882.
- **Paraphrased problems (SFT3).** Training on problems reworded by Qwen3-4B gave 0.990 on validation, compared with 0.994 for SFT2.
- **Rounding programs without a hint (SFT4).** None of the 1200 problems got a program that worked on other numbers.

## 6. Limitations

The validation set has only 5–20 problems per skill, and I chose the rounding route for SFT2 on this same set, so its 0.994 is slightly optimistic. The dev_synth problems come from the same generator as the training data, so those scores are optimistic too.

## 7. How to run

Put the competition CSV files in `data/`. Running the models requires a GPU.

```bash
uv sync --extra gpu
M=partum/hw4-gemma3-4b-ukr-math-sft5
uv run python -m hw4.eval.run_eval --model $M --tag sft5 --strategies cot,pot --split test
uv run python -m hw4.eval.sc --model $M --tag sft5 --split test --k 8 --round_pot
uv run python -m hw4.eval.analyze submit results/sft5_sc_test.jsonl submission_sft5sc.csv
```

For the ensemble, run the same steps for the MamayLM model with `--tag m5`, then:

```bash
uv run python -m hw4.eval.ensemble results/sft5_sc_test.jsonl results/m5_sc_test.jsonl results/ens_sc_test.jsonl
uv run python -m hw4.eval.analyze submit results/ens_sc_test.jsonl submission_ens.csv
```

## 8. Conclusion

The model is better at turning a problem into code than at doing the arithmetic itself: routing skills to PoT raised Gemma from 0.856 to 0.933 without training. Fine-tuning then fixed rounding and fraction reduction, which prompting could not.
