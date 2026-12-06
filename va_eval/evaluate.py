"""Run VA, WVA and AlignedWVA on the pinned paper subset."""

import argparse
import gzip
import json
from pathlib import Path
from statistics import mean

import numpy as np
import pytrec_eval
from scipy.stats import spearmanr
from sklearn.cluster import MiniBatchKMeans
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, v_measure_score
from threadpoolctl import threadpool_limits
import torch

from .encoder import METHODS, PROMPTS, ValueEncoder
from .prepare import TASKS, strip_instruction
from .runtime import DTYPES


def pair_dot(x, pairs):
    a, b = pairs[:, :2].astype(int).T
    return np.concatenate([np.einsum("nd,nd->n", x[a[i:i+4096]], x[b[i:i+4096]])
                           for i in range(0, len(a), 4096)])


def rank(enc, record, methods, prompt, instructions, qids):
    """Score only the supplied candidate pool for reranking, the whole corpus for IR."""
    name, docs, pools = record["task"], record["docs"], record["pools"]
    ignore_self = record["ignore_self"]
    if pools is None:
        groups, docids = None, sorted(docs, reverse=True)
    else:
        groups = [list(dict.fromkeys(d for d in pools[q] if not (ignore_self and q == d))) for q in qids]
        docids = sorted({d for group in groups for d in group}, reverse=True)
    lookup = {d: i for i, d in enumerate(docids)}
    queries = [record["queries"][q] if instructions else strip_instruction(name, record["queries"][q])
               for q in qids]
    kwargs = {"methods": methods, "prompt": prompt}
    query_vectors = enc.encode(queries, label="queries", **kwargs)
    doc_vectors = enc.encode([docs[d] for d in docids], label="documents", **kwargs)
    scorer = pytrec_eval.RelevanceEvaluator({q: record["qrels"][q] for q in qids},
              {"map_cut.1000"} if groups is not None else {"ndcg_cut.10", "recall.10,100"})
    scores = {}
    for method in methods:
        qx, dx = query_vectors[method], doc_vectors[method]
        run = {}
        if groups is not None:
            for q, u, group in zip(qids, qx, groups, strict=True):
                names = [lookup[d] for d in group]
                run[q] = dict(zip(group, (dx[names] @ u).tolist(), strict=True))
        else:
            for begin in range(0, len(qids), 128):
                scores_batch = qx[begin:begin+128] @ dx.T
                for q, s in zip(qids[begin:begin+128], scores_batch, strict=True):
                    if ignore_self and q in lookup:
                        s[lookup[q]] = -np.inf
                    order = np.argsort(-s, kind="stable")[:100]
                    run[q] = {docids[i]: float(s[i]) for i in order if np.isfinite(s[i])}
        values = scorer.evaluate(run)
        if set(values) != set(qids):
            raise ValueError(f"{name}: some judged queries were not scored")
        scores[method] = {metric: mean(v[metric] for v in values.values())
                          for metric in next(iter(values.values()))}
    return scores


def score_task(enc, data, methods, prompt, *, instructions=False, reranking_shards=4):
    name, kind = data["task"], data["kind"]
    enc.stats = {}
    scores = {}
    if kind == "ir":
        qids = sorted(data["qrels"])
        if not qids:
            raise ValueError(f"{name}: no judged queries")
        shards = min(len(qids), reranking_shards) if data["pools"] is not None else 1
        if shards < 1:
            raise ValueError("Reranking shards must be positive")
        subsets = [qids[i::shards] for i in range(shards)]
        records, counts = [], []
        for i, ids in enumerate(subsets):
            records.append(rank(enc, data, methods, prompt, instructions, ids))
            counts.append(dict(enc.stats))
            print(f"{name}: ranking shard {i+1}/{shards} ({len(ids)} queries)", flush=True)
        for method in methods:
            scores[method] = {metric: sum(z[method][metric] * len(ids) for z, ids in zip(records, subsets, strict=True))
                              / len(qids) for metric in records[0][method]}
        metric = "map_cut_1000" if data["pools"] is not None else "ndcg_cut_10"
    else:
        texts = data["texts"] if instructions else [strip_instruction(name, t) for t in data["texts"]]
        embeddings = enc.encode(texts, methods=methods, prompt=prompt)
        counts = [dict(enc.stats)]
        for method, x in embeddings.items():
            if kind == "pair":
                pairs = np.asarray(data["pairs"])
                if name == "STS17" and len(pairs) != 250:
                    raise ValueError("Expected the 250 English–English STS17 pairs")
                sim, gold = pair_dot(x, pairs), pairs[:, 2]
                if name == "SprintDuplicateQuestions":
                    metric, value = "ap", average_precision_score(gold, sim)
                else:
                    metric, value = "spearman", spearmanr(gold, sim).statistic
            elif kind == "cluster":
                metric = "v_measure"
                value = mean(v_measure_score(labels, MiniBatchKMeans(
                    n_clusters=len(set(labels)), batch_size=500, n_init="auto",
                    random_state=data["seed"]).fit_predict(x[ids])) for ids, labels in data["groups"])
            elif kind == "class":
                metric = "accuracy"
                y, cut = np.asarray(data["labels"]), data["train_size"]
                value = mean(LogisticRegression(max_iter=100).fit(x[ids], y[ids])
                             .score(x[cut:], y[cut:]) for ids in data["trials"])
            else:
                raise ValueError(f"Unsupported task kind: {kind}")
            scores[method] = {metric: float(value)}
    return {"metric": metric, "scores": scores, "inputs": counts}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True, help="Hugging Face model ID or local checkpoint directory")
    p.add_argument("--revision", help="Optional Hugging Face commit or tag")
    p.add_argument("--assets", type=Path, required=True, help="Output from va_eval.prepare")
    p.add_argument("--out", type=Path, required=True, help="JSON destination")
    p.add_argument("--methods", nargs="+", choices=METHODS, default=["va", "wva", "alignedwva"],
                   help="Readouts to score. wva (alias pre-wo) reads the input to o_proj. "
                        "alignedwva reads its output")
    p.add_argument("--prompt", choices=PROMPTS, default="plain",
                   help="Input template. futureeol uses the shared FutureEOL prompt for both backbones")
    p.add_argument("--tasks", nargs="+", choices=tuple(TASKS), default=list(TASKS))
    p.add_argument("--layers", nargs="+", type=int, help="Zero-based decoder indices; see README for defaults")
    p.add_argument("--max-length", default=2048, type=int)
    p.add_argument("--batch-size", default=64, type=int)
    p.add_argument("--token-budget", default=8192, type=int)
    p.add_argument("--device", default="auto", help="PyTorch device (default: available CUDA device or CPU)")
    p.add_argument("--dtype", default="auto", choices=("auto", *DTYPES),
                   help="Default: BF16 on supported CUDA devices, FP32 otherwise")
    p.add_argument("--cpu-threads", default=4, type=int)
    p.add_argument("--reranking-shards", default=4, type=int, help="Reduce per-shard embedding memory")
    p.add_argument("--task-instructions", action="store_true", help="Keep MTEB query/text instructions")
    p.add_argument("--no-normalize", action="store_true", help="Keep vector lengths; score pairs by raw dot product")
    p.add_argument("--local-files-only", action="store_true")
    args = p.parse_args()
    names, methods = list(dict.fromkeys(args.tasks)), tuple(dict.fromkeys(args.methods))
    for name in names:
        if not (args.assets / f"{name}.json.gz").is_file():
            p.error(f"Missing asset for {name}; run python -m va_eval.prepare first")
    torch.set_num_threads(args.cpu_threads)
    enc = ValueEncoder.from_pretrained(args.model, revision=args.revision, device=args.device, dtype=args.dtype,
                                        local_files_only=args.local_files_only, layers=args.layers,
                                        normalize=not args.no_normalize, max_length=args.max_length,
                                        batch_size=args.batch_size, token_budget=args.token_budget)
    prefix, suffix = PROMPTS[args.prompt]
    results = {"model": args.model, "revision": args.revision, "layers": list(enc.layers),
               "prompt": prefix + "{text}" + suffix, "max_length": args.max_length,
               "similarity": "dot" if args.no_normalize else "cosine",
               "normalized": not args.no_normalize, "task_instructions": args.task_instructions,
               "dimensions": {m: enc.widths[m] for m in methods}, "tasks": {}}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=args.cpu_threads):
        for name in names:
            with gzip.open(args.assets / f"{name}.json.gz", "rt", encoding="utf-8") as f:
                data = json.load(f)
            if data["task"] != name:
                raise ValueError(f"Incorrect asset for {name}: found {data['task']}")
            record = score_task(enc, data, methods, args.prompt, instructions=args.task_instructions,
                                reranking_shards=args.reranking_shards)
            results["tasks"][name] = record
            scores = {m: round(100 * v[record["metric"]], 4) for m, v in record["scores"].items()}
            print(name, json.dumps(scores), flush=True)
            if len(results["tasks"]) == len(names):
                results["macro_x100"] = {m: 100 * mean(r["scores"][m][r["metric"]]
                                           for r in results["tasks"].values()) for m in methods}
                results["macro_tasks"] = len(names)
            tmp = args.out.with_suffix(".tmp")
            tmp.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
            tmp.replace(args.out)


if __name__ == "__main__":
    main()
