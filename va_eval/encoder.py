"""Extract sentence embeddings from the native LLaMA and Qwen3 forward pass."""

from functools import partial
from threading import RLock

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from .runtime import resolve_runtime

PROMPTS = {
    "plain": ("", ""),
    "prompteol": ('This sentence: "', '" means in one word:"'),
    "futureeol": ('Forecasting the subsequent tokens: "', '" in one word: "'),
    "futureeol-means": ('Forecasting the subsequent tokens: "', '" means in one word: "'),
}
MODEL_LAYERS = {
    ("llama", 32): tuple(range(20, 28)),
    ("qwen3", 36): (26, 27, 29, 30, 31),
}
METHODS = ("va", "wva", "alignedwva", "pre-wo", "last-hidden")
_SDPA_LOCK = RLock()


def tokenize(tokenizer, texts, prompt, max_length):
    prefix, suffix = PROMPTS[prompt]
    rows = tokenizer([prefix + t + suffix for t in texts], add_special_tokens=True,
                     return_attention_mask=False, verbose=False)["input_ids"]
    keep, last_id = 0, None
    if suffix:
        last_id = tokenizer.encode(prefix + "sample" + suffix, add_special_tokens=True)[-1]
        if last_id == tokenizer.eos_token_id or not tokenizer.decode([last_id]).endswith('"'):
            raise ValueError("The template must end at the quote, without EOS")
        # Keep any token that straddles the boundary between text and suffix.
        keep = len(tokenizer.encode(suffix, add_special_tokens=False)) + 1
        if max_length <= keep + len(tokenizer.encode(prefix, add_special_tokens=True)):
            raise ValueError("Token budget cannot fit the template")
    truncated = 0
    for i, ids in enumerate(rows):
        if not ids:
            if tokenizer.eos_token_id is None:
                raise ValueError("Cannot encode empty text without an EOS token")
            ids = [tokenizer.eos_token_id]
        if suffix and ids[-1] != last_id:
            raise ValueError("The last token does not contain the final quote")
        if len(ids) > max_length:
            ids = ids[:max_length - keep] + (ids[-keep:] if keep else [])
            if suffix and not tokenizer.decode(ids, clean_up_tokenization_spaces=False).endswith(suffix):
                raise ValueError("Truncation removed part of the prompt suffix")
            truncated += 1
        rows[i] = ids
    return rows, truncated


def gqa_wva(q, k, v, keep, scale):
    """Mean of last-query attention weights over all query heads, then apply to each KV head."""
    b, n_q, _, d = q.shape
    n_kv = k.shape[1]
    q_last = q[:, :, -1].float().reshape(b, n_kv, n_q // n_kv, d)
    logits = (q_last @ k.float().transpose(-1, -2)) * scale
    p = logits.masked_fill(~keep[:, None, None, :], -torch.inf).softmax(-1).mean((1, 2))
    return torch.einsum("bt,bhtd->bhd", p, v.float()).flatten(1)


class ValueEncoder:
    def __init__(self, model, tokenizer, layers=None, *, batch_size=64, token_budget=8192,
                 max_length=2048, normalize=True):
        self.model = model.eval()
        self.tokenizer = tokenizer
        cfg = model.config
        if cfg.model_type not in ("llama", "qwen3") or cfg._attn_implementation != "sdpa":
            raise ValueError("Use a LLaMA or Qwen3 base model with SDPA attention")
        if layers is None:
            layers = MODEL_LAYERS.get((cfg.model_type, len(model.layers)))
            if layers is None:
                raise ValueError("This model has no default layer set; pass --layers explicitly")
        self.layers = tuple(layers)
        if (not self.layers or len(set(self.layers)) != len(self.layers)
                or not all(0 <= i < len(model.layers) for i in self.layers)):
            raise ValueError("Layers must be unique zero-based decoder indices")
        if min(batch_size, token_budget, max_length) < 1:
            raise ValueError("Batch size, token budget, and max length must be positive")
        self.batch_size, self.token_budget = batch_size, token_budget
        self.max_length, self.normalize = max_length, normalize
        self.pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
        if self.pad_id is None:
            raise ValueError("Tokenizer must provide a pad or EOS token")
        sample = model.layers[0].self_attn
        self.gqa = cfg.num_attention_heads != cfg.num_key_value_heads
        self.widths = {
            "va": sample.v_proj.out_features, "wva": sample.v_proj.out_features,
            "alignedwva": sample.o_proj.out_features, "pre-wo": sample.o_proj.in_features,
            "last-hidden": cfg.hidden_size,
        }
        self.stats = {}

    @classmethod
    def from_pretrained(cls, model, *, revision=None, device="auto", dtype=None,
                        local_files_only=False, **kwargs):
        device, dtype = resolve_runtime(device, dtype)
        source = {"revision": revision, "local_files_only": local_files_only}
        tok = AutoTokenizer.from_pretrained(model, **source)
        base = AutoModel.from_pretrained(model, use_safetensors=True, dtype=dtype,
                                         device_map={"": device}, attn_implementation="sdpa", **source)
        return cls(base, tok, **kwargs)

    @torch.inference_mode()
    def forward(self, rows, methods):
        width = max(map(len, rows))
        device = self.model.device
        ids = torch.tensor([[self.pad_id] * (width - len(x)) + x for x in rows], device=device)
        keep = torch.tensor([[False] * (width - len(x)) + [True] * len(x) for x in rows], device=device)
        position = (keep.long().cumsum(-1) - 1).clamp_min_(0)
        features = {}
        handles = []
        attention_layers = {id(self.model.layers[i].self_attn): i for i in self.layers}
        need_gqa = self.gqa and "wva" in methods
        want_pre = "pre-wo" in methods or ("wva" in methods and not self.gqa)

        def values(i, _module, _inputs, z):
            features["va", i] = z.float().masked_fill(~keep[..., None], 0).sum(1) / keep.sum(1, keepdim=True)

        def projection(i, _module, inputs, output):
            if want_pre:
                features["pre-wo", i] = inputs[0][:, -1].float()
            if "alignedwva" in methods:
                features["alignedwva", i] = output[:, -1].float()

        # The registry is global. Restore its original entry even if the model raises.
        with _SDPA_LOCK:
            original = ALL_ATTENTION_FUNCTIONS["sdpa"]

            def observe(module, q, k, v, mask, *args, **kwargs):
                i = attention_layers.get(id(module))
                if i is not None:
                    features["wva", i] = gqa_wva(q, k, v, keep, kwargs["scaling"])
                return original(module, q, k, v, mask, *args, **kwargs)

            try:
                for i in self.layers:
                    attn = self.model.layers[i].self_attn
                    if "va" in methods:
                        handles.append(attn.v_proj.register_forward_hook(partial(values, i)))
                    if want_pre or "alignedwva" in methods:
                        handles.append(attn.o_proj.register_forward_hook(partial(projection, i)))
                if need_gqa:
                    ALL_ATTENTION_FUNCTIONS["sdpa"] = observe
                h = self.model(input_ids=ids, attention_mask=keep.long(), position_ids=position,
                               use_cache=False, return_dict=True).last_hidden_state
            finally:
                if need_gqa:
                    ALL_ATTENTION_FUNCTIONS["sdpa"] = original
                for handle in handles:
                    handle.remove()
        result = {}
        for method in methods:
            key = "pre-wo" if method == "wva" and not self.gqa else method
            result[method] = (h[:, -1].float() if key == "last-hidden"
                              else torch.stack([features[key, i] for i in self.layers]).mean(0))
        return result

    def encode(self, texts, *, methods=("va",), prompt="plain", label="texts"):
        methods = tuple(methods)
        if not methods or not set(methods).issubset(METHODS):
            raise ValueError(f"Choose from {METHODS}")
        unique = list(dict.fromkeys(texts))
        vectors = {m: np.empty((len(unique), self.widths[m]), np.float32) for m in methods}
        if not unique:
            return vectors
        rows, truncated = tokenize(self.tokenizer, unique, prompt, self.max_length)
        order = sorted(range(len(rows)), key=lambda i: len(rows[i]), reverse=True)
        self.stats[label] = {"total": len(texts), "unique": len(unique), "truncated_unique": truncated,
                             "final_token_id": rows[0][-1] if prompt != "plain" else None}
        start = 0
        while start < len(order):
            size = min(self.batch_size, max(1, self.token_budget // len(rows[order[start]])))
            indices = order[start:start + size]
            pooled = self.forward([rows[i] for i in indices], methods)
            for method, z in pooled.items():
                vectors[method][indices] = (F.normalize(z, dim=-1) if self.normalize else z).cpu().numpy()
            start += len(indices)
        if len(unique) == len(texts):
            return vectors
        lookup = {text: i for i, text in enumerate(unique)}
        return {m: x[[lookup[text] for text in texts]] for m, x in vectors.items()}
