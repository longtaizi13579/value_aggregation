# Value Aggregation

This repository contains the training code and a standalone evaluation of VA,
WVA, and AlignedWVA on the 14-task MTEB subset from
[*LLM-based Embeddings: Attention Values Encode Sentence Semantics Better Than Hidden States*](https://arxiv.org/abs/2602.01572).
The standalone evaluator extracts embeddings from pretrained base models.

## Evaluation setup

Use Python 3.11 and run the examples from the repository root in Bash.

```bash
python3.11 -m venv .venv/eval
source .venv/eval/bin/activate
python -m pip install -r requirements-eval.txt
```

Export the evaluation assets once. [The task configuration](va_eval/tasks.json)
pins the dataset revisions. The export includes the 250 English–English STS17
pairs, fixed classification trials, clustering groups, and reranking candidate
pools. Set `assets` to an existing export directory to reuse it.

```bash
assets=assets/mteb14
python -m va_eval.prepare --out "$assets"
```

Offline preparation requires the dataset configurations and splits at the
pinned revisions to be available in the Hugging Face cache.

```bash
assets=assets/mteb14
python -m va_eval.prepare --offline --out "$assets"
```

### Model checkpoints

The commands below use these pinned Hugging Face revisions. For LLaMA-2,
request access to the gated model and sign in with the approved Hugging Face
account using `hf auth login`.

```bash
qwen3=(--model Qwen/Qwen3-8B --revision b968826d9c46dd6066d109eabc6255188de91218)
llama2=(--model meta-llama/Llama-2-7b-hf --revision 01c7f73d771dfac7d292323805ebc428287df4f9)
```

To use downloaded copies of the same checkpoints, set the corresponding
model options to the local directory.

```bash
qwen3=(--model models/Qwen3-8B --local-files-only)
llama2=(--model models/Llama-2-7b-hf --local-files-only)
```

For an existing Hub cache, add `--local-files-only` to the model options with
the Hub ID and revision. Keep the `assets` and model variables in the same
shell for the examples below.

## Evaluate individual methods

These examples use Qwen3-8B. Substitute `"${llama2[@]}"` and choose a distinct
output file to run the same method on LLaMA-2-7B. Each example evaluates all
14 tasks unless it passes `--tasks`.

### Value Aggregation (VA)

```bash
# Plain VA.
python -m va_eval.evaluate "${qwen3[@]}" --assets "$assets" \
  --prompt plain --methods va --out results/qwen3-va-plain.json

# VA with MTEB task instructions.
python -m va_eval.evaluate "${qwen3[@]}" --assets "$assets" \
  --prompt plain --methods va --task-instructions --out results/qwen3-va-instructions.json
```

### Weighted Value Aggregation (WVA)

```bash
# WVA (LT) on plain input.
python -m va_eval.evaluate "${qwen3[@]}" --assets "$assets" \
  --prompt plain --methods wva --out results/qwen3-wva-lt.json

# WVA (PromptEOL).
python -m va_eval.evaluate "${qwen3[@]}" --assets "$assets" \
  --prompt prompteol --methods wva --out results/qwen3-wva-prompteol.json

# WVA (FutureEOL).
python -m va_eval.evaluate "${qwen3[@]}" --assets "$assets" \
  --prompt futureeol --methods wva --out results/qwen3-wva-futureeol.json
```

### Aligned Weighted Value Aggregation (AlignedWVA)

```bash
# AlignedWVA (PromptEOL).
python -m va_eval.evaluate "${qwen3[@]}" --assets "$assets" \
  --prompt prompteol --methods alignedwva --out results/qwen3-alignedwva-prompteol.json

# AlignedWVA (FutureEOL).
python -m va_eval.evaluate "${qwen3[@]}" --assets "$assets" \
  --prompt futureeol --methods alignedwva --out results/qwen3-alignedwva-futureeol.json
```

### Matched WVA and AlignedWVA

Pass both readouts to score them from the same forward pass. You can also
include `last-hidden` in `--methods` to score the final hidden state in that
pass. `pre-wo` is an alias for `wva`.

```bash
python -m va_eval.evaluate "${qwen3[@]}" --assets "$assets" \
  --prompt futureeol --methods wva alignedwva --out results/qwen3-paired-futureeol.json
```

## Run the full WVA and AlignedWVA comparison

Each backbone has one plain-input WVA (LT) run and a paired run for each EOL
prompt. All six runs use the 14 tasks with task instructions disabled.

```bash
(
  set -e
  for backbone in llama2 qwen3; do
    if [[ "$backbone" == llama2 ]]; then
      model_args=("${llama2[@]}")
    else
      model_args=("${qwen3[@]}")
    fi

    python -m va_eval.evaluate "${model_args[@]}" --assets "$assets" \
      --prompt plain --methods wva --out "results/${backbone}-plain.json"
    for prompt in prompteol futureeol; do
      python -m va_eval.evaluate "${model_args[@]}" --assets "$assets" \
        --prompt "$prompt" --methods wva alignedwva --out "results/${backbone}-${prompt}.json"
    done
  done
)
```

The table gives our equally weighted 14-task macro averages multiplied by
100, rounded to two decimal places.

| Backbone | WVA (LT) | WVA (PromptEOL) | AlignedWVA (PromptEOL) | WVA (FutureEOL) | AlignedWVA (FutureEOL) |
| --- | ---: | ---: | ---: | ---: | ---: |
| LLaMA-2-7B | 31.91 | 55.96 | 56.17 | 54.02 | 54.55 |
| Qwen3-8B | 35.64 | 52.25 | 54.76 | 55.95 | 58.21 |

- Both EOL prompts improve WVA over the plain-input WVA (LT) on all 14 tasks
  for each backbone. PromptEOL gives the higher WVA average on LLaMA-2, and
  FutureEOL gives the higher WVA average on Qwen3.
- The post-projection readout raises the macro average in all four matched
  comparisons. The gains are 0.22–0.53 points on LLaMA-2 and 2.27–2.50 points on
  Qwen3. On Qwen3, 13 of 14 task scores improve with each prompt, including all
  retrieval and STS tasks.
- Qwen3 AlignedWVA with FutureEOL scores 58.21, 5.49 points above the
  same-backbone MetaEOL baseline in the manuscript table. AlignedWVA uses one
  prompted forward pass per input.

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
of 128, its VA readout has $8 \times 128 = 1024$ dimensions, and its native
WVA concatenation has $32 \times 128 = 4096$.

```text
plain:     {text}
prompteol: This sentence: "{text}" means in one word:"
futureeol: Forecasting the subsequent tokens: "{text}" means in one word: "
```

The evaluator tokenizes each complete EOL input and keeps the suffix when
truncating to `--max-length` (2048 by default). Both methods read the token
containing the final ASCII quote. For plain input, they read the last token.
The zero-based layer defaults are `[20,21,22,23,24,25,26,27]` for LLaMA-2-7B
and `[26,27,29,30,31]` for Qwen3-8B. Override them with `--layers`.

## Embed your own text

Call `ValueEncoder` from Python with the evaluation dependencies installed.
This example returns one NumPy array per requested readout, with one row per
input string.

```python
from va_eval.encoder import ValueEncoder

encoder = ValueEncoder.from_pretrained(
    "Qwen/Qwen3-8B",
    revision="b968826d9c46dd6066d109eabc6255188de91218",
)
texts = ["Attention values encode sentence semantics."]

va = encoder.encode(texts, methods=("va",), prompt="plain")
paired = encoder.encode(texts, methods=("wva", "alignedwva"), prompt="futureeol")

print(va["va"].shape)                       # (1, 1024)
print(paired["wva"].shape)                  # (1, 4096)
print(paired["alignedwva"].shape)           # (1, 4096)
```

## Scoring and verification

Embeddings are L2-normalized by default. `--no-normalize` preserves vector
lengths and switches similarity-based scoring to raw dot products. Clustering
and classification consume the vectors directly. Metrics are NDCG@10 for
retrieval, MAP@1000 on the recorded reranking pools, Spearman correlation for
STS, cosine average precision for SprintDuplicateQuestions, V-measure for
clustering, and accuracy for the fixed classification trials.

The evaluator writes JSON after each task with scores on their native scales.
Each result records the prompt, layers, dimensions, and per-task input counts.
When all selected tasks finish, `macro_x100` gives the equally weighted task
average multiplied by 100, and `macro_tasks` records the number of tasks in
that average. A run with `--tasks` averages the selected subset. Use distinct
`--out` paths for concurrent runs.

Our results use BF16 on CUDA. The evaluator selects CUDA when available and
CPU otherwise. It defaults to BF16 on supported CUDA devices and FP32
elsewhere. Specify `--device` and `--dtype` to override runtime selection, for
example `--device cpu --dtype float32`. Use `--batch-size` and `--token-budget`
to control forward-pass batching. Increase `--reranking-shards` to reduce
per-shard embedding memory on reranking tasks. Save the evaluation command,
Python and package versions, and GPU model with each result. `python -m pip
check` checks installed package constraints, and `python -m pip freeze`
records the installed versions.

### Quick checks

Unit tests run on small initialized models and fixture data. For an end-to-end
check, export just STS17 and SciFact and score the two readouts on those tasks.

```bash
python -m unittest discover -s tests -v
python -m va_eval.prepare --tasks STS17 SciFact --out assets/smoke
python -m va_eval.evaluate "${qwen3[@]}" --assets assets/smoke \
  --prompt futureeol --methods wva alignedwva --tasks STS17 SciFact \
  --out results/qwen3-smoke.json
```

### Check a full result file

The following command checks the task coverage, prompt, and dimensions for
Qwen3 FutureEOL and recomputes the averages from the stored task metrics.

```bash
python - results/qwen3-futureeol.json <<'PYCODE'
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

## Train VAPPT with DeepSpeed

In a separate Bash session, install the training dependencies. The training
entry point accepts a JSONL file or a directory of JSONL files. Each row has
`query`, `positive`, and `negative` text fields. Place your data at
`data/train.jsonl` or pass its path with `--path`. To use every example, pass
`--max_train_samples 0`.

```bash
python3.11 -m venv .venv/train
source .venv/train/bin/activate
python -m pip install -r requirements-train.txt
```

The default backbone is the gated LLaMA-2-7B-Chat checkpoint. Pass its Hub ID
or a local directory with `--model_name`. Launch training through the provided
script or call DeepSpeed directly to set launcher options.

```bash
sh run_va_gather.sh --path data/train.jsonl --save_dir checkpoints/vappt \
  --model_name meta-llama/Llama-2-7b-chat-hf \
  --micro_batch_size 2 --deepspeed va_deepspeed_stage.json
```

```bash
deepspeed --num_gpus 1 va_train.py --path data/train.jsonl \
  --save_dir checkpoints/vappt-single-gpu --model_name meta-llama/Llama-2-7b-chat-hf \
  --micro_batch_size 2 --deepspeed va_deepspeed_stage.json
```

The launcher controls device placement and worker count. The trainer derives
its global batch size from the per-worker microbatch, number of workers, and
configuration's gradient accumulation steps. The supplied configuration uses
BF16 and ZeRO-3 with CPU offload. The trainer writes VAPPT DeepSpeed
checkpoints under `--save_dir` at each epoch end and every 200 loader steps.

To export the `epoch_1` VAPPT checkpoint as an FP32 state dictionary, run the
following in the training environment.

```bash
python - <<'PYCODE'
import torch
from deepspeed.utils.zero_to_fp32 import get_fp32_state_dict_from_zero_checkpoint

state = get_fp32_state_dict_from_zero_checkpoint("checkpoints/vappt", tag="epoch_1")
torch.save(state, "checkpoints/vappt-fp32.pt")
PYCODE
```

## Evaluate a legacy VA checkpoint

In a separate environment, install the dependencies for `mteb_evaluation.py`.
This entry point loads a consolidated PyTorch state dictionary compatible
with `Value_Aggregation_Eval`. Set `--checkpoint_path` to that file and
`--model_name` to the base model used for that VA checkpoint.

```bash
python3.11 -m venv .venv/checkpoint
source .venv/checkpoint/bin/activate
python -m pip install -r requirements.txt
python mteb_evaluation.py --checkpoint_path checkpoints/compatible-va.pt \
  --model_name meta-llama/Llama-2-7b-chat-hf --test_save_dir results/finetuned_va
```
