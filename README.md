# llm-eval-harness

A small, reproducible evaluation harness for open-weight LLMs. It runs on a CPU-only machine (2 cores, 2 GB RAM) using llama.cpp GGUF models, and measures three things:

1. **Reasoning accuracy**: zero-shot multiple choice on ARC-Challenge (test subset, first 150 four-option items). The answer is the argmax of next-token logits over the option letters.
2. **Robustness to option order**: every item is asked under all 4 cyclic rotations of its options. Reported: share of items answered with the same option under every rotation, and how answers distribute over letters (position bias).
3. **Instruction following (IFEval-lite)**: 10 programmatically verifiable constraints (lowercase, no commas, exactly 3 bullets, end phrase, word limits, etc.) x 4 topics = 40 prompts, greedy decoding, max 160 tokens. This is my own small set, not the official IFEval.

All intervals are 95% bootstrap CIs over items (2000 resamples).

## Results

| Model (Q4_K_M GGUF) | ARC-C acc, original order (n=150) | Same answer under all 4 option rotations | Answer letter share A/B/C/D (%) | IFEval-lite pass (n=40) |
|---|---|---|---|---|
| Llama-3.2-1B-Instruct-Q4_K_M | 54.0% [45.3, 61.3] | 44.7% [36.7, 52.7] | 31 / 32 / 18 / 19 | 67.5% [52.5, 82.5] |
| Qwen2.5-0.5B-Instruct-Q4_K_M | 50.0% [42.0, 57.3] | 38.7% [30.7, 46.7] | 20 / 35 / 30 / 15 | 52.5% [37.5, 67.5] |
| Qwen2.5-1.5B-Instruct-Q4_K_M | 76.7% [69.3, 83.3] | 70.0% [62.7, 77.3] | 26 / 27 / 24 / 23 | 72.5% [57.5, 85.0] |

Per-item outputs for every model are in `results/*.json`.

## Reading the results

* Qwen2.5-1.5B is clearly better than the two smaller models on ARC-Challenge (CIs do not overlap) and far more stable under option reordering (70% vs 39-45% answering identically across rotations).
* The two smaller models change their answer when only the option order changes more often than not. Qwen2.5-0.5B puts 35% of its answers on B and 15% on D, a position bias.
* IFEval-lite has only 40 prompts, so its intervals are wide (about +-15 points). Differences between models there are not significant. Per-constraint results have n=4 each, so they are anecdotal. All three models scored 0/4 on the exactly-2-paragraphs-with-`***` constraint (see JSON for the rest).

## Limitations

* Small samples (150 ARC items, 40 IFEval-lite prompts). Do not read the point estimates as leaderboard numbers.
* Models are 4-bit quantized, prompts are zero-shot in a plain "Question/Answer:" format (no chat template for multiple choice), so numbers are not comparable to published results.
* One run, greedy decoding, no seeds to vary. Only three models, all under 2B parameters.
* Checkers in IFEval-lite are simple string rules and can disagree with human judgment on edge cases.

## Reproduce

```
pip install numpy scipy pytest llama-cpp-python --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu
# download from Hugging Face (bartowski GGUF builds): Qwen2.5-0.5B-Instruct, Llama-3.2-1B-Instruct, Qwen2.5-1.5B-Instruct, Q4_K_M, into ../models
python -m pytest tests
./run_all.sh
python make_report.py
```

ARC-Challenge data: `allenai/ai2_arc` (subset saved in `data/`).

## Layout

`evalharness/model.py` (GGUF wrapper, letter-logit scoring), `evalharness/tasks.py` (tasks and checkers), `evalharness/stats.py` (bootstrap), `run_eval.py`, `tests/`.
