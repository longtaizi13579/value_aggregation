"""Evaluate a consolidated fine-tuned VA checkpoint with the legacy MTEB API."""

from pathlib import Path

import torch
from transformers import AutoTokenizer, HfArgumentParser

from arguments_va_eval import DataTrainingArguments, ModelArguments, TrainingArguments
from va_eval.prepare import INSTRUCTIONS, TASKS
from va_eval.runtime import resolve_runtime


class CheckpointEncoder:
    def __init__(self, model, tokenizer, task, device, batch_size, max_length):
        self.model, self.tokenizer, self.device = model, tokenizer, device
        self.batch_size, self.max_length = batch_size, max_length
        self.instruction = INSTRUCTIONS[task]

    @torch.inference_mode()
    def encode(self, sentences, **kwargs):
        prompt_type = kwargs.get("prompt_type")
        if prompt_type is None or getattr(prompt_type, "value", prompt_type) == "query":
            sentences = [self.instruction + "\n" + text for text in sentences]
        batches = []
        for start in range(0, len(sentences), self.batch_size):
            inputs = self.tokenizer(sentences[start:start + self.batch_size], add_special_tokens=True,
                                    padding=True, truncation=True, max_length=self.max_length,
                                    return_tensors="pt").to(self.device)
            vectors = self.model(inputs["input_ids"], inputs["attention_mask"])
            batches.append(vectors.float().cpu())
        return torch.cat(batches, dim=0).numpy()


def main():
    parser = HfArgumentParser((ModelArguments, DataTrainingArguments, TrainingArguments))
    model_args, data_args, run_args = parser.parse_args_into_dataclasses()
    checkpoint = Path(model_args.checkpoint_path)
    if not checkpoint.is_file():
        parser.error("--checkpoint_path must point to a consolidated PyTorch checkpoint file")

    from mteb import MTEB
    from models import Value_Aggregation_Eval

    device, dtype = resolve_runtime(run_args.device, run_args.dtype)
    tokenizer = AutoTokenizer.from_pretrained(model_args.model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = Value_Aggregation_Eval(model_name=model_args.model_name)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(state.get("module", state), strict=True)
    model.to(device=device, dtype=dtype).eval()

    for task in TASKS:
        wrapper = CheckpointEncoder(model, tokenizer, task, device, data_args.batch_size, data_args.max_length)
        MTEB(tasks=[task]).run(wrapper, output_folder=data_args.test_save_dir, eval_splits=["test"])


if __name__ == "__main__":
    main()
