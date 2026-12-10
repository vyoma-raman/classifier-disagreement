from __future__ import annotations

import json
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import torch


def transformer_layers(model: Any) -> Any:
    backbone = getattr(model, "model", model)
    layers = getattr(backbone, "layers", None)
    if layers is None:
        raise ValueError(f"Unsupported model architecture: {type(model).__name__} has no model.layers")
    return layers


def model_input_device(model: Any) -> torch.device:
    return model.get_input_embeddings().weight.device


def format_prompt(tokenizer: Any, prompt: str) -> str:
    if tokenizer.chat_template:
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
        )
    return prompt


def tokenize_prompts(tokenizer: Any, prompts: list[str], max_length: int | None = None) -> dict[str, torch.Tensor]:
    formatted = [format_prompt(tokenizer, prompt) for prompt in prompts]
    return tokenizer(
        formatted,
        return_tensors="pt",
        padding=True,
        truncation=max_length is not None,
        max_length=max_length,
    )


@contextmanager
def capture_head_activations(model: Any) -> Iterator[list[torch.Tensor]]:
    captured: list[torch.Tensor] = []

    def capture(_module: Any, inputs: tuple[torch.Tensor, ...]) -> None:
        captured.append(inputs[0][:, -1].detach().float().cpu())

    handles = [layer.self_attn.o_proj.register_forward_pre_hook(capture) for layer in transformer_layers(model)]
    try:
        yield captured
    finally:
        for handle in handles:
            handle.remove()


def load_artifacts(path: Path) -> dict[str, Any]:
    with np.load(path) as payload:
        return {key: payload[key] for key in payload.files}


@contextmanager
def apply_iti(model: Any, artifacts_path: Path, strength: float) -> Iterator[None]:
    artifacts = load_artifacts(artifacts_path)
    layers = artifacts["layers"].astype(int)
    heads = artifacts["heads"].astype(int)
    directions = artifacts["directions"].astype(np.float32)
    scales = artifacts["scales"].astype(np.float32)
    num_heads = int(artifacts["num_heads"])
    hidden_size = int(artifacts["hidden_size"])
    head_dim = hidden_size // num_heads

    edits: dict[int, torch.Tensor] = {}
    for layer, head, direction, scale in zip(layers, heads, directions, scales):
        edit = edits.setdefault(int(layer), torch.zeros(hidden_size, dtype=torch.float32))
        start = int(head) * head_dim
        edit[start : start + head_dim] = torch.from_numpy(direction * scale * strength)

    def make_hook(edit: torch.Tensor):
        def intervene(_module: Any, inputs: tuple[torch.Tensor, ...]) -> tuple[torch.Tensor, ...]:
            hidden = inputs[0].clone()
            hidden[:, -1] += edit.to(device=hidden.device, dtype=hidden.dtype)
            return (hidden, *inputs[1:])

        return intervene

    model_layers = transformer_layers(model)
    handles = [model_layers[layer].self_attn.o_proj.register_forward_pre_hook(make_hook(edit)) for layer, edit in edits.items()]
    try:
        yield
    finally:
        for handle in handles:
            handle.remove()


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
