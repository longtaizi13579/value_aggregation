"""Export the pinned public MTEB test sets and fixed classification trials."""

import argparse
import gzip
import json
import os
from pathlib import Path

TASKS = json.loads(Path(__file__).with_name("tasks.json").read_text())
INSTRUCTIONS = {
    "BiorxivClusteringS2S": "Identify the main category of Biorxiv papers based on the titles:",
    "MedrxivClusteringS2S": "Identify the main category of Medrxiv papers based on the titles:",
    "TwentyNewsgroupsClustering": "Identify the topic or theme of the given news articles:",
    "SciFact": "Given a scientific claim, retrieve documents that support or refute the claim:",
    "NFCorpus": "Given a question, retrieve relevant documents that best answer the question:",
    "ArguAna": "Given a claim, find documents that refute the claim:",
    "Banking77Classification": "Given a online banking query, find the corresponding intents:",
    "EmotionClassification": "Classify the emotion expressed in the given Twitter message into one of the six emotions: anger, fear, joy, sadness, and surprise:",
    "SprintDuplicateQuestions": "Retrieve duplicate questions from Sprint forum:",
    "StackOverflowDupQuestions": "Retrieve duplicate questions from StackOverflow forum:",
    "SciDocsRR": "Given a title of a scientific paper, retrieve the titles of other relevant papers:",
    "STS17": "Retrieve semantically similar text:",
    "SICK-R": "Retrieve semantically similar text:",
    "STSBenchmark": "Retrieve semantically similar text:",
}


def with_instruction(name, text):
    return INSTRUCTIONS[name] + "\n" + (text if text and text.strip() else " ")


def strip_instruction(name, text):
    # The on-disk format matches the frozen inputs used for the modern reevaluations.
    prefix = INSTRUCTIONS[name] + "\n"
    if not text.startswith(prefix):
        raise ValueError(f"{name}: expected the pinned task instruction in the asset")
    return text[len(prefix):]


def export_task(name):
    from mteb import get_task

    spec = TASKS[name]
    task = get_task(name, hf_subsets=[spec["subset"]] if spec["subset"] != "default" else None)
    if (any(task.metadata.dataset[k] != spec[k] for k in ("path", "revision"))
            or task.metadata.type != spec["type"] or task.seed != spec["seed"]):
        raise RuntimeError(f"{name}: expected the task in the pinned version of MTEB")
    task.load_data()
    data = task.dataset.get(spec["subset"], task.dataset)
    test, kind = data["test"], spec["type"]
    record = {"task": name}
    if kind in ("STS", "PairClassification"):
        is_list = "labels" in test.column_names
        table = test[0] if is_list else test
        ids, pairs = {}, []
        for a, b, y in zip(table["sentence1"], table["sentence2"],
                           table["labels" if is_list else "score"], strict=True):
            i = ids.setdefault(with_instruction(name, a), len(ids))
            j = ids.setdefault(with_instruction(name, b), len(ids))
            pairs.append([i, j, float(y)])
        if name == "STS17" and len(pairs) != 250:
            raise ValueError("Expected 250 STS17 English–English pairs")
        record.update(kind="pair", texts=list(ids), pairs=pairs)
    elif kind in ("Retrieval", "Reranking"):
        pools = test.get("top_ranked")
        if kind == "Reranking" and not pools:
            raise ValueError(f"{name}: reranking candidate pools are missing")
        record.update(
            kind="ir", ignore_self=task.ignore_identical_ids,
            queries={r["id"]: with_instruction(name, r["text"]) for r in test["queries"]},
            docs={r["id"]: ((r.get("title") or "") + " " + r["text"]).strip() or " "
                  for r in test["corpus"]},
            qrels=test["relevant_docs"], pools=pools,
        )
    elif kind == "Clustering":
        ids, groups = {}, []
        for g in test:
            idx = [ids.setdefault(with_instruction(name, x), len(ids)) for x in g["sentences"]]
            groups.append([idx, g["labels"]])
        record.update(kind="cluster", texts=list(ids), groups=groups, seed=task.seed)
    elif kind == "Classification":
        train = data["train"]
        trials, shuffled = [], None
        for i in range(task.n_experiments):
            _, shuffled, ids = task._undersample_data(train, i, shuffled)
            trials.append(ids)
        train_ids = sorted(set().union(*trials))
        remap = {i: j for j, i in enumerate(train_ids)}
        subset = train.select(train_ids)
        texts = [with_instruction(name, t) for t in list(subset["text"]) + list(test["text"])]
        record.update(kind="class", texts=texts, train_size=len(train_ids),
                      labels=list(subset["label"]) + list(test["label"]),
                      trials=[[remap[i] for i in ids] for ids in trials])
    else:
        raise ValueError(f"Unsupported task: {name} ({kind})")
    return record


def use_cached_dataset_configs():
    # The offline datasets fallback can omit the top_ranked configuration.
    from huggingface_hub import snapshot_download
    from mteb.abstasks import retrieval_dataset_loaders

    original = retrieval_dataset_loaders.get_dataset_config_names

    def get_configs(repo, revision=None, *args, **kwargs):
        path = snapshot_download(repo, repo_type="dataset", revision=revision, local_files_only=True)
        return original(path, *args, **kwargs)

    retrieval_dataset_loaders.get_dataset_config_names = get_configs


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--tasks", nargs="+", choices=tuple(TASKS), default=list(TASKS))
    p.add_argument("--offline", action="store_true", help="Use populated Hugging Face dataset caches")
    args = p.parse_args()
    if args.offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["HF_DATASETS_OFFLINE"] = "1"
        use_cached_dataset_configs()
    args.out.mkdir(parents=True, exist_ok=True)
    for name in dict.fromkeys(args.tasks):
        record = export_task(name)
        out = args.out / f"{name}.json.gz"
        tmp = out.with_suffix(".tmp")
        with gzip.open(tmp, "wt", encoding="utf-8", compresslevel=2) as f:
            json.dump(record, f, ensure_ascii=False, separators=(",", ":"))
        tmp.replace(out)
        print(out, flush=True)


if __name__ == "__main__":
    main()
