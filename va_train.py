"""Train the legacy VAPPT model with the caller's DeepSpeed launcher."""

import json
import logging
from pathlib import Path
import random

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, DistributedSampler
from transformers import HfArgumentParser
from tqdm import tqdm

from arguments_va import ModelArguments, DataTrainingArguments, TrainingArguments
from loss_utils import mismatched_sizes_all_gather


FIELDS = ("query", "positive", "negative")
LOGGER = logging.getLogger(__name__)


def load_examples(path, max_samples):
    path = Path(path)
    files = sorted(path.glob("*.jsonl")) if path.is_dir() else [path]
    rows = []
    for file in files:
        with file.open(encoding="utf-8") as stream:
            for line in stream:
                if line.strip():
                    record = json.loads(line)
                    rows.append({key: record[key] for key in FIELDS})
    if not rows:
        raise ValueError(f"No JSONL training examples found in {path}")
    if max_samples < 0:
        raise ValueError("max_train_samples must be nonnegative")
    if max_samples:
        rows = random.sample(rows, min(max_samples, len(rows)))
    # Use one fixed ordering shared by all workers before distributed sampling.
    order = np.random.default_rng(42).permutation(len(rows))
    return [rows[i] for i in order]


def collate(rows, tokenizer, max_length):
    batch = {}
    for field in FIELDS:
        encoded = tokenizer([row[field] for row in rows], add_special_tokens=True,
                            truncation=True, padding=True, max_length=max_length, return_tensors="pt")
        for key in ("input_ids", "attention_mask"):
            batch[f"{field}_{key}"] = encoded[key]
    return batch


def batch_config(config, world_size, global_size=None, micro_size=None):
    config = dict(config)
    accumulation = config.get("gradient_accumulation_steps", 1)
    if world_size < 1 or accumulation < 1:
        raise ValueError("Worker count and gradient accumulation must be positive")
    factor = world_size * accumulation
    if global_size is None and micro_size is None:
        global_size = config.get("train_batch_size")
        micro_size = config.get("train_micro_batch_size_per_gpu")
    if global_size is not None:
        if global_size <= 0 or global_size % factor:
            raise ValueError("train_batch_size must be a positive multiple of workers times accumulation")
        derived = global_size // factor
        if micro_size is not None and micro_size != derived:
            raise ValueError("train_batch_size and micro_batch_size are inconsistent")
        micro_size = derived
    elif micro_size is None:
        micro_size = 2
    if micro_size < 1:
        raise ValueError("micro_batch_size must be positive")
    config.update(train_batch_size=micro_size * factor, train_micro_batch_size_per_gpu=micro_size,
                  gradient_accumulation_steps=accumulation)
    return config, micro_size


def main():
    parser = HfArgumentParser((ModelArguments, DataTrainingArguments, TrainingArguments))
    model_args, data_args, train_args = parser.parse_args_into_dataclasses()

    import deepspeed
    from peft import LoraConfig, TaskType, get_peft_model
    from transformers import AutoTokenizer
    from models import VAPPT_Gather

    logging.basicConfig(level=logging.INFO)
    deepspeed.init_distributed()
    rank, world = torch.distributed.get_rank(), torch.distributed.get_world_size()
    config = json.loads(Path(train_args.deepspeed).read_text(encoding="utf-8"))
    config, micro_batch_size = batch_config(config, world, train_args.train_batch_size, train_args.micro_batch_size)
    random.seed(2025)
    np.random.seed(2025)
    torch.manual_seed(2025)

    tokenizer = AutoTokenizer.from_pretrained(model_args.model_name, add_eos_token=True)
    tokenizer.padding_side = "right"
    if tokenizer.pad_token is None:
        if tokenizer.eos_token is None:
            raise ValueError("The tokenizer needs a padding token or an EOS token")
        tokenizer.pad_token = tokenizer.eos_token
    examples = load_examples(data_args.path, data_args.max_train_samples)
    sampler = DistributedSampler(examples, num_replicas=world, rank=rank, shuffle=False)
    loader = DataLoader(examples, batch_size=micro_batch_size, sampler=sampler,
                        collate_fn=lambda rows: collate(rows, tokenizer, data_args.max_length))

    model = VAPPT_Gather(model_name=model_args.model_name)
    model.model = get_peft_model(model.model, LoraConfig(
        r=16, target_modules=["q_proj", "v_proj", "o_proj", "k_proj"],
        task_type=TaskType.FEATURE_EXTRACTION, lora_alpha=32, lora_dropout=0.05,
    ))
    backbone = model.model.get_base_model()
    backbone.soft_prompt.weight.requires_grad_(True)
    for layer in backbone.model.layers:
        layer.input_layernorm.weight.requires_grad_(True)
    model.model_wrapper()

    groups = {"soft_prompt": [], "layernorm": [], "lora": []}
    for name, param in model.named_parameters():
        if param.requires_grad:
            key = "soft_prompt" if "soft_prompt" in name else "layernorm" if "layernorm" in name.lower() else "lora"
            groups[key].append(param)
    optimizer = torch.optim.AdamW([
        {"params": groups[key], "lr": lr, "weight_decay": 0.01}
        for key, lr in (("soft_prompt", 1e-4), ("lora", 3e-5), ("layernorm", 1e-6)) if groups[key]
    ], betas=(0.9, 0.95), eps=1e-6)
    engine, _, _, _ = deepspeed.initialize(args=train_args, config=config, model=model, optimizer=optimizer,
                                            model_parameters=model.parameters())
    save_dir = str(Path(model_args.save_dir))
    engine.train()
    for epoch in range(train_args.train_epoch):
        for step, batch in enumerate(tqdm(loader, desc=f"Epoch {epoch + 1}", disable=rank != 0), start=1):
            batch = {key: value.to(engine.device) for key, value in batch.items()}
            queries, positives, negatives = (
                torch.cat(mismatched_sizes_all_gather(v), dim=0) for v in engine(**batch)
            )
            logits = queries @ torch.cat((positives, negatives), dim=0).T / 0.05
            target = torch.arange(len(queries), device=logits.device)
            loss = F.cross_entropy(logits, target)
            engine.backward(loss)
            engine.step()
            if rank == 0:
                LOGGER.info("epoch=%d step=%d loss=%.6f lr=%g", epoch + 1, step, loss.item(), engine.get_lr()[0])
            if step % 200 == 0:
                engine.save_checkpoint(save_dir, tag=f"epoch_{epoch + 1}_step_{step}")
        engine.save_checkpoint(save_dir, tag=f"epoch_{epoch + 1}")


if __name__ == "__main__":
    main()
