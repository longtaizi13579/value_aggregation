from dataclasses import dataclass, field


@dataclass
class DataTrainingArguments:
    max_length: int = 1024
    batch_size: int = 16
    test_save_dir: str = "results/finetuned_va"


@dataclass
class ModelArguments:
    checkpoint_path: str = field(metadata={"help": "Path to a consolidated PyTorch VA checkpoint."})
    model_name: str = field(default="meta-llama/Llama-2-7b-chat-hf",
                            metadata={"help": "Hugging Face model ID or local checkpoint directory."})


@dataclass
class TrainingArguments:
    device: str = "auto"
    dtype: str = "auto"
