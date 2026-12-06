# Value Aggregation

This repository contains the training code and a standalone evaluation of VA,
WVA, and AlignedWVA on the 14-task MTEB subset from
[*LLM-based Embeddings: Attention Values Encode Sentence Semantics Better Than Hidden States*](https://arxiv.org/abs/2602.01572).
The standalone evaluator extracts embeddings from pretrained base models.

## Evaluation setup

Use Python 3.11 and run the commands from the repository root in Bash.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-eval.txt
python -m va_eval.prepare --out assets/mteb14
```

[`va_eval/tasks.json`](va_eval/tasks.json) pins the dataset revisions. STS17 uses
250 English–English pairs. The exported assets include the classification
trials, clustering groups, and reranking candidate pools. Pass an existing
export directory via `--assets` to use those assets. To prepare offline with a
populated Hugging Face dataset cache, run
`python -m va_eval.prepare --offline --out assets/mteb14`.

## Reproduce the revised WVA and AlignedWVA table

The revised comparison uses the same prompts for both backbones. Each backbone
has one plain-input run for WVA (LT), one PromptEOL run, and one FutureEOL run. The
prompted runs extract WVA and AlignedWVA from the same forward pass. Each run
covers all 14 tasks with task instructions disabled by default.

For the Hub commands, request access to the gated LLaMA-2 checkpoint and sign
in with the approved Hugging Face account using `hf auth login`.

```bash
run_mteb14() {
  local name="$1"
  shift

  python -m va_eval.evaluate "$@" --assets assets/mteb14 \
    --prompt plain --methods wva --out "results/${name}-plain.json" &&
  python -m va_eval.evaluate "$@" --assets assets/mteb14 \
    --prompt prompteol --methods wva alignedwva --out "results/${name}-prompteol.json" &&
  python -m va_eval.evaluate "$@" --assets assets/mteb14 \
    --prompt futureeol-means --methods wva alignedwva --out "results/${name}-futureeol-means.json"
}

run_mteb14 llama2 --model meta-llama/Llama-2-7b-hf \
  --revision 01c7f73d771dfac7d292323805ebc428287df4f9
run_mteb14 qwen3 --model Qwen/Qwen3-8B \
  --revision b968826d9c46dd6066d109eabc6255188de91218
```

For a local checkpoint, pass its directory as `--model`, use
`--local-files-only`, and omit `--revision`. For example, after defining the
function above, run
`run_mteb14 llama2 --model models/Llama-2-7b-hf --local-files-only` with the
matching checkpoint in that directory. A cached Hub snapshot can also be
loaded with the Hub ID, its pinned revision, and `--local-files-only`.

The table gives reference macro scores from the revised equal-width experiment,
rounded to two decimal places. FutureEOL uses the shared `futureeol-means`
template.

| Backbone | WVA (LT) | WVA (PromptEOL) | AlignedWVA (PromptEOL) | WVA (FutureEOL) | AlignedWVA (FutureEOL) |
| --- | ---: | ---: | ---: | ---: | ---: |
| LLaMA-2-7B | 31.91 | 55.96 | 56.17 | 54.02 | 54.55 |
| Qwen3-8B | 35.64 | 52.25 | 54.76 | 55.95 | 58.21 |

- Both EOL prompts improve WVA over the plain-input WVA (LT) on all 14 tasks
  for each backbone. PromptEOL gives the higher WVA average on LLaMA-2, and
  FutureEOL gives the higher WVA average on Qwen3.
- The post-projection readout raises the macro average in all four matched
  backbone–prompt comparisons. The gains are 0.22–0.53 points on LLaMA-2 and
  2.27–2.50 points on Qwen3. On Qwen3, 13 of 14 task scores improve with each
  prompt, including all retrieval and STS tasks.
- Qwen3 AlignedWVA with FutureEOL scores 58.21, 5.49 points above the
  same-backbone MetaEOL baseline reported in the revised manuscript table.
  AlignedWVA uses one prompted forward pass per input.

## Readouts and prompts

| `--methods` value | Readout | LLaMA-2-7B dimensions | Qwen3-8B dimensions |
| --- | --- | ---: | ---: |
| `va` | Mean of non-padding token value projections (`v_proj`), then mean across selected layers | 4096 | 1024 |
| `wva` | Native last-token attention vector immediately before `o_proj`, averaged across selected layers | 4096 | 4096 |
| `alignedwva` | Native last-token output of `o_proj` before residual addition, averaged across selected layers | 4096 | 4096 |
| `pre-wo` | Alias for `wva` | 4096 | 4096 |
| `last-hidden` | Last token of the final hidden state | 4096 | 4096 |

At readout position $n$ in layer $l$, WVA takes $z_n^l$, the concatenated
query-head outputs that enter `o_proj`. Each query head applies its own
attention weights to its value vectors. AlignedWVA takes $z_n^l W_O^l$, the
output of the same layer's native projection into residual-stream coordinates.
The paired readouts share the input, token, layers, and 4096-dimensional width.
Both average their layer vectors in FP32 and L2-normalize the result.

Qwen3-8B's 32 query heads share eight key/value heads. With a head dimension
of 128, its raw VA readout has $8 \times 128 = 1024$ dimensions, and its
native WVA concatenation has $32 \times 128 = 4096$. Older Qwen3 results
labeled `wva` used a 1024-dimensional readout based on attention weights
averaged across query heads. Older results labeled `pre-wo` use the current WVA
readout.

The revised comparison uses `plain` for LT, `prompteol` for PromptEOL, and
`futureeol-means` for FutureEOL. The `futureeol` preset is available for the
ablation that omits `means`.

```text
plain:           {text}
prompteol:       This sentence: "{text}" means in one word:"
futureeol-means: Forecasting the subsequent tokens: "{text}" means in one word: "
futureeol:       Forecasting the subsequent tokens: "{text}" in one word: "
```

The evaluator tokenizes each complete EOL input and keeps the suffix when
truncating to `--max-length` (2048 by default). The input ends with the final
ASCII quote, and both methods read the token containing that quote. For plain
input, the readout uses the last token. The zero-based layer defaults are
`[20,21,22,23,24,25,26,27]` for LLaMA-2-7B and `[26,27,29,30,31]` for Qwen3-8B.
Override them with `--layers`.

## Scoring and verification

Embeddings are L2-normalized by default. `--no-normalize` preserves vector
lengths and switches similarity-based scoring to raw dot products. Clustering
and classification consume the vectors directly. Metrics are NDCG@10 for
retrieval, MAP@1000 on
the recorded reranking pools, Spearman correlation for STS, cosine average
precision for SprintDuplicateQuestions, V-measure for clustering, and accuracy
for the fixed classification trials.

The evaluator writes JSON after each task with scores on their native scales.
Each result records the prompt, layers, dimensions, and per-task input counts.
When all selected tasks finish, `macro_x100` gives the equally weighted task
average multiplied by 100, and `macro_tasks` records the number of tasks in
that average. A run with `--tasks` averages the selected subset. Use distinct
`--out` paths for concurrent runs.

The reference runs use BF16 on CUDA. The evaluator selects CUDA when available
and CPU otherwise. It defaults to BF16 on supported CUDA devices and FP32
elsewhere. Specify `--device` and `--dtype` to override runtime selection, for
example `--device cpu --dtype float32`. Use `--batch-size` and `--token-budget`
to control the forward-pass batch size. Increase `--reranking-shards` to
reduce per-shard embedding memory on reranking tasks. Save the evaluation
command, the Python and package versions, and the GPU model with each result.
`python -m pip check` verifies the installed dependency constraints, and
`python -m pip freeze` records the environment.

After a full Qwen3 FutureEOL run, use the command below to check task coverage,
prompt, and dimensions and recompute both macro scores from the per-task
metrics.

```bash
python - results/qwen3-futureeol-means.json <<'PYCODE'
import json
import sys
from math import isclose
from pathlib import Path
from statistics import mean

result = json.loads(Path(sys.argv[1]).read_text())
expected_tasks = json.loads(Path("va_eval/tasks.json").read_text())
tasks = result["tasks"]
assert result["macro_tasks"] == len(tasks) == 14
assert tasks.keys() == expected_tasks.keys()
assert result["prompt"] == 'Forecasting the subsequent tokens: "{text}" means in one word: "'
assert result["dimensions"] == {"wva": 4096, "alignedwva": 4096}
assert result["normalized"] and result["task_instructions"] is False
for method in result["dimensions"]:
    score = 100 * mean(task["scores"][method][task["metric"]] for task in tasks.values())
    assert isclose(score, result["macro_x100"][method], rel_tol=0, abs_tol=1e-9)
    print(f"{method}: {score:.2f}")
PYCODE
```

The unit tests use small initialized models and fixture data. For an end-to-end
smoke test, run the evaluator on STS17 and SciFact after exporting the assets
above.

```bash
python -m unittest discover -s tests -v
python -m va_eval.evaluate --model Qwen/Qwen3-8B \
  --revision b968826d9c46dd6066d109eabc6255188de91218 \
  --prompt futureeol-means --methods wva alignedwva --tasks STS17 SciFact \
  --assets assets/mteb14 --out results/qwen3-smoke.json
```

For the separate instruction-augmented VA setting, use `--methods va` with
`--task-instructions`.

```bash
python -m va_eval.evaluate --model Qwen/Qwen3-8B \
  --revision b968826d9c46dd6066d109eabc6255188de91218 \
  --methods va --task-instructions --assets assets/mteb14 --out results/qwen3-va.json
```

## Training and checkpoint evaluation

Use a separate environment for the legacy scripts. Install
`requirements-train.txt` for training and `requirements.txt` for checkpoint
evaluation without DeepSpeed.

Training accepts a JSONL file or a directory of JSONL files. Each row has
`query`, `positive`, and `negative` text fields. The DeepSpeed launcher controls
device placement and worker count. The training script derives the global
batch size from the per-worker microbatch and the configuration's gradient
accumulation steps. Supply `--deepspeed` to use a configuration appropriate for
your accelerator and precision. To pass launcher options, call `deepspeed`
with those options before `va_train.py`.

```bash
sh run_va_gather.sh --path data/train.jsonl --save_dir checkpoints/va \
  --micro_batch_size 2 --deepspeed va_deepspeed_stage.json

# The legacy evaluator expects a consolidated checkpoint for its VA model.
python mteb_evaluation.py --checkpoint_path checkpoints/va.pt \
  --test_save_dir results/finetuned_va
```
