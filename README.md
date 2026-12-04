# Value Aggregation

This repository contains the training code for
[*LLM-based Embeddings: Attention Values Encode Sentence Semantics Better Than Hidden States*](https://arxiv.org/abs/2602.01572),
and a standalone evaluation of VA, WVA, and AlignedWVA on the paper's 14-task
MTEB subset. The standalone evaluator runs directly on base LLaMA and Qwen3
checkpoints; it does not need a LoRA or DeepSpeed checkpoint.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements-eval.txt
python -m va_eval.prepare --out assets/mteb14
```

`va_eval/tasks.json` pins the public dataset revisions. STS17 uses the 250
English–English pairs. The asset preparation step records classification
trials, clustering groups, and the original reranking candidate pools.
If those assets are already exported, pass their directory via `--assets`
and skip preparation. `va_eval.prepare --offline` uses an existing Hugging Face cache.

```bash
# Plain VA; use --task-instructions for the instruction-augmented VA setting.
python -m va_eval.evaluate --model Qwen/Qwen3-8B \
  --revision b968826d9c46dd6066d109eabc6255188de91218 \
  --methods va --task-instructions --assets assets/mteb14 --out results/qwen3-va.json

# LLaMA-2 FutureEOL, with the exact prompt used in the updated full evaluation.
python -m va_eval.evaluate --model meta-llama/Llama-2-7b-hf \
  --revision 01c7f73d771dfac7d292323805ebc428287df4f9 \
  --prompt futureeol-means --methods wva alignedwva \
  --assets assets/mteb14 --out results/llama2-future.json

# Qwen3 PromptEOL: the last hidden state, WVA, and AlignedWVA in one pass.
python -m va_eval.evaluate --model Qwen/Qwen3-8B \
  --revision b968826d9c46dd6066d109eabc6255188de91218 \
  --prompt prompteol --methods last-hidden wva alignedwva \
  --assets assets/mteb14 --out results/qwen3-prompt.json
```

You can pass a local model directory instead of a Hub ID; omit `--revision`
and add `--local-files-only`. The official LLaMA-2 checkpoint is gated on the
Hub. Add `--tasks STS17 SciFact` to run a smaller check, or run different task
lists on separate GPUs with separate output paths. With no `--tasks`, all 14
are evaluated. Results are written to JSON after each task. By default the
evaluator uses the available CUDA device or falls back to CPU. It uses BF16
on supported CUDA devices and FP32 otherwise. Override these choices with
`--device` and `--dtype`, for example `--device cpu --dtype float32`.
The evaluator reports native metric values plus a macro average multiplied by 100.

| Method | Readout |
| --- | --- |
| VA | Mean of non-padding token value projections (`v_proj`), then mean across selected layers. |
| WVA | On LLaMA-2, native last-token attention just before `o_proj`; on Qwen3, average the last query's attention probabilities across query heads, then apply those weights to each KV head (1024 dimensions for Qwen3-8B). |
| AlignedWVA | Native last-token output of `o_proj`, before residual addition. The projection uses the native query-head outputs, not the reduced Qwen3 WVA vector. |
| `pre-wo` | Native `o_proj` input without reducing query heads (4096 dimensions for Qwen3-8B). |

The default decoder layers are `[20,21,22,23,24,25,26,27]` for LLaMA-2-7B
and `[26,27,29,30,31]` for Qwen3-8B, counted from zero. Override them with
`--layers`. The EOL inputs are tokenized as whole strings; the 2048-token
default cap preserves the suffix. The last token contains the last ASCII
double quote, with no EOS appended. The preset strings are:

```text
prompteol:        This sentence: "{text}" means in one word:"
futureeol:        Forecasting the subsequent tokens: "{text}" in one word: "
futureeol-means:  Forecasting the subsequent tokens: "{text}" means in one word: "
```

Compute readout means in FP32, then apply L2 normalization once. The
`--no-normalize` switch keeps vector lengths and uses raw dot products for
similarity tasks. Clustering and classification instead consume the vectors
directly. The scorer uses NDCG@10 for retrieval, MAP@1000 on the frozen
reranking pools, Spearman correlations for STS, pair AP for Sprint, V-measure
for clustering, and accuracy for the fixed classification trials. Sprint uses
cosine AP by default, matching the recent reevaluations, rather than MTEB's
maximum over similarity metrics.

The updated Qwen3-8B FutureEOL AlignedWVA reevaluation covers six tasks. To
run that subset, use `--prompt futureeol --methods alignedwva --tasks SciFact
NFCorpus ArguAna STS17 SICK-R STSBenchmark`.

```bash
python -m unittest discover -s tests -v
```

Use a separate environment for the legacy scripts: `requirements-train.txt`
for training and `requirements.txt` for checkpoint evaluation without DeepSpeed.
Training takes one JSONL file or a
directory of JSONL files. Each row has `query`, `positive`, and `negative`
text fields. The DeepSpeed launcher controls device placement and worker
count; the training script derives the global batch size from the per-worker
microbatch and the configuration's gradient accumulation steps. Supply
`--deepspeed` to use a config appropriate for your accelerator and precision.
To pass launcher options, call `deepspeed` directly with those options before
`va_train.py`.

```bash
sh run_va_gather.sh --path data/train.jsonl --save_dir checkpoints/va \
  --micro_batch_size 2 --deepspeed va_deepspeed_stage.json

# The legacy evaluator expects a consolidated checkpoint for its VA model.
python mteb_evaluation.py --checkpoint_path checkpoints/va.pt \
  --test_save_dir results/finetuned_va
```
