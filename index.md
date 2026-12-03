---
layout: default
title: llm-precision-study
---

# Two configurations score the same. One in seven answers is different.

A controlled study of weight and KV-cache precision for **Llama-3.1-8B-Instruct**
and **Qwen2.5-7B-Instruct**, served with vLLM on one NVIDIA L40S. Quality
measured **per prompt** with paired confidence intervals, serving performance
measured on the same card, and a noise floor measured per model so that small
effects mean something.

**[Read the technical report (PDF, 17 pages)](report/report.pdf)** ·
**[Code and data on GitHub](https://github.com/mananj23/llm-precision-study)**

---

## Five findings

**The measurement floor is zero on one model and not on the other.** Two
identical Llama runs 17 hours apart produced byte-identical answers on all
1,319 GSM8K prompts. The same check on Qwen, same harness and seed and card,
gives 0.2274% disagreement. A determinism floor is a per-model measurement.

**A stable score hides a large behavioural change.** FP8 weights with an FP8 KV
cache score 70.43% on GSM8K against the baseline's 70.51% — one question in
1,319 — while 15.24% of the answers change. On LongBench, 46% of documents
score differently with every aggregate difference indistinguishable from zero.

**The change lands on the model's near-ties.** The least-confident quarter of
MMLU prompts carries 98.6% of all weight-quantization damage. Above 1.75 nats
of confidence margin — two-thirds of the set — FP8 weights damaged one prompt
in 6,397.

**Two quantizations compose additively, and the analysis that said otherwise
was mine.** On a damage set the combination looks strongly sub-additive. Under
the symmetric interaction contrast it is unresolved on all four tasks.
Conditioning on baseline-correct prompts turns regression to the mean into
apparent structure.

**A one-line runtime flag removes a model, and the check written to catch that
did not.** `kv_cache_dtype=fp8` costs Llama 0.28 pp on MMLU. On Qwen it takes
GSM8K from 80.21% to 0.23%. The verification step measured the collapse,
printed its own broken-checkpoint warning, and returned success.

## This is replication, not discovery

Most of the above is independently established, in several cases by work
published while these measurements were running. Section 5 of the report names
the papers. What this repository adds is narrow: a noise floor treated as an
enforced gate and measured per model, one factorial measured under two framings
that disagree, and released per-prompt outcomes for six configurations across
four benchmarks and two model families — with the failures and the one broken
configuration included rather than dropped.
