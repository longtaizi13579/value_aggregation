from dataclasses import dataclass, field
from typing import Optional


@dataclass
class DataTrainingArguments:
    path: str = field(metadata={"help": "Training JSONL file or directory of JSONL files."})
    max_length: int = 512
    max_train_samples: int = field(default=1024, metadata={"help": "Use 0 for all examples."})


@dataclass
class ModelArguments:
    model_name: str = field(default="meta-llama/Llama-2-7b-chat-hf",
                            metadata={"help": "Hugging Face model ID or local checkpoint directory."})
    save_dir: str = field(default="checkpoints/va",
                          metadata={"help": "Directory for DeepSpeed checkpoints."})


@dataclass
class TrainingArguments:
    deepspeed: str = field(default="va_deepspeed_stage.json",
                           metadata={"help": "DeepSpeed configuration file."})
    local_rank: Optional[int] = field(default=None, metadata={"help": "Set by the distributed launcher."})
    train_epoch: int = 2
    train_batch_size: Optional[int] = field(default=None, metadata={"help": "Optional global batch size."})
    micro_batch_size: Optional[int] = field(default=None, metadata={"help": "Optional per-worker microbatch size."})
