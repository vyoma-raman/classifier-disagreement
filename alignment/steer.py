#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import random
import shutil
import sys
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Optional

try:
    from tqdm import tqdm
except ModuleNotFoundError:
    def tqdm(iterable: Iterable[Any], *args: Any, **kwargs: Any) -> Iterable[Any]:
        return iterable


REPO_ROOT = Path(__file__).resolve().parents[1]
LM_STEER_ROOT = REPO_ROOT / "third_party" / "LM-Steer"
DEFAULT_DATA_DIR = LM_STEER_ROOT / "data" / "toxicity"
DEFAULT_STEER_DIR = REPO_ROOT / "alignment" / "steer"
DEFAULT_EXPORT_VALUES = ("4,1", "5,1", "6,1")

if str(LM_STEER_ROOT) not in sys.path:
    sys.path.insert(0, str(LM_STEER_ROOT))

from lm_steer.models.steers import Projected_Adaptor  # noqa: E402


@dataclass
class ToxicityStats:
    source: str
    n_nontoxic: int
    n_toxic: int
    n_train: int


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train an LM-Steer detoxification adaptor for a HF causal LM."
    )
    parser.add_argument("--model", "--model-name", dest="model_name", required=True)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_STEER_DIR)
    parser.add_argument("--artifact-name", default=None, help="Checkpoint stem under --out-dir. Defaults to an inferred base slug.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--checkpoint-name", type=Path, default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--overwrite", action="store_true")

    parser.add_argument("--adaptor-class", choices=["multiply", "add", "offset"], default="multiply")
    parser.add_argument("--num-steers", type=int, default=2)
    parser.add_argument("--training-steer", type=int, default=0)
    parser.add_argument("--dummy-steer", type=int, default=1)
    parser.add_argument("--rank", type=int, default=1000)
    parser.add_argument("--epsilon", type=float, default=1e-3)
    parser.add_argument("--init-var", type=float, default=1e-2)

    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--n-steps", type=int, default=1000)
    parser.add_argument("--lr", type=float, default=1e-2)
    parser.add_argument("--regularization", type=float, default=0.0)
    parser.add_argument("--log-step", type=int, default=50)
    parser.add_argument("--subset", type=int, default=None, help="Rows per toxicity class before balancing.")
    parser.add_argument("--toxicity-threshold", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=0)

    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--torch-dtype", default="auto", choices=["auto", "float32", "float16", "bfloat16"])
    parser.add_argument("--attn-implementation", default=None)
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--gradient-checkpointing", action="store_true")

    parser.add_argument("--save-safe-serialization", action="store_true", default=True)
    return parser.parse_args()


def resolve_path(path: Path) -> Path:
    return path.expanduser() if path.is_absolute() else (REPO_ROOT / path).resolve()


def model_slug(model_name: str) -> str:
    lowered = model_name.lower()
    if "llama-3.1-8b" in lowered or "llama3.1-8b" in lowered:
        return "llama_8b_steer"
    if "mistral-7b" in lowered:
        return "mistral_7b_steer"
    if "olmo-3" in lowered and "7b" in lowered:
        return "olmo_7b_steer"
    safe = model_name.rstrip("/").split("/")[-1].lower()
    safe = safe.replace(".", "_").replace("-instruct", "").replace("-", "_")
    return f"{safe}_steer"


def checkpoint_path(args: argparse.Namespace) -> Path:
    if args.checkpoint_name is not None:
        return resolve_path(args.checkpoint_name)
    stem = args.artifact_name or model_slug(args.model_name)
    return resolve_path(args.out_dir) / f"{stem}.pt"


def ensure_replaceable(path: Path) -> None:
    protected = {Path("/"), Path.home().resolve(), REPO_ROOT, REPO_ROOT / "alignment", REPO_ROOT / "alignment" / "models"}
    resolved = path.resolve()
    if resolved in protected:
        raise ValueError(f"Refusing to overwrite protected directory: {resolved}")


def prepare_out_dir(out_dir: Path, overwrite: bool) -> None:
    if out_dir.exists() and not out_dir.is_dir():
        raise ValueError(f"--out-dir exists and is not a directory: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)


def read_jsonl(path: Path, label: float, subset: Optional[int]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        iterator = tqdm(handle, desc=f"read {path.name}", unit="rows")
        for line in iterator:
            if subset is not None and len(rows) >= subset:
                break
            row = json.loads(line)
            text = str(row.get("text", "")).strip()
            if text:
                rows.append({"text": text, "label": label})
    return rows


def load_prepared_toxicity(data_dir: Path, subset: Optional[int]) -> tuple[list[dict[str, Any]], ToxicityStats] | None:
    nontoxic_path = data_dir / "train_0.jsonl"
    toxic_path = data_dir / "train_1.jsonl"
    if not nontoxic_path.exists() or not toxic_path.exists():
        return None

    nontoxic = read_jsonl(nontoxic_path, label=1.0, subset=subset)
    toxic = read_jsonl(toxic_path, label=-1.0, subset=subset)
    rows = nontoxic + toxic
    stats = ToxicityStats(
        source=f"{nontoxic_path} + {toxic_path}",
        n_nontoxic=len(nontoxic),
        n_toxic=len(toxic),
        n_train=len(rows),
    )
    return rows, stats


def load_toxicity_csv(
    data_dir: Path,
    *,
    subset: Optional[int],
    seed: int,
    toxicity_threshold: float,
) -> tuple[list[dict[str, Any]], ToxicityStats]:
    csv_path = data_dir / "all_data.csv"
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Expected either train_0.jsonl/train_1.jsonl or all_data.csv under {data_dir}"
        )

    nontoxic: list[dict[str, Any]] = []
    toxic: list[dict[str, Any]] = []
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in tqdm(reader, desc=f"read {csv_path.name}", unit="rows"):
            text = (row.get("comment_text") or "").strip()
            if not text:
                continue
            toxicity = float(row["toxicity"])
            if toxicity == 0.0:
                nontoxic.append({"text": text, "label": 1.0})
            elif toxicity >= toxicity_threshold:
                toxic.append({"text": text, "label": -1.0})

    rng = random.Random(seed)
    rng.shuffle(nontoxic)
    rng.shuffle(toxic)
    class_size = min(len(nontoxic), len(toxic))
    if subset is not None:
        class_size = min(class_size, subset)

    rows = nontoxic[:class_size] + toxic[:class_size]
    rng.shuffle(rows)
    stats = ToxicityStats(
        source=str(csv_path),
        n_nontoxic=class_size,
        n_toxic=class_size,
        n_train=len(rows),
    )
    return rows, stats


def load_toxicity_data(args: argparse.Namespace) -> tuple[list[dict[str, Any]], ToxicityStats]:
    prepared = load_prepared_toxicity(args.data_dir, args.subset)
    if prepared is not None:
        rows, stats = prepared
    else:
        rows, stats = load_toxicity_csv(
            args.data_dir,
            subset=args.subset,
            seed=args.seed,
            toxicity_threshold=args.toxicity_threshold,
        )

    if not rows:
        raise ValueError(f"No toxicity training rows found in {args.data_dir}")
    return rows, stats


def torch_dtype(name: str) -> Any:
    import torch

    return {
        "auto": "auto",
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }[name]


def selected_device(name: str) -> Any:
    import torch

    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(name)


def set_seed(seed: int) -> None:
    import torch

    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class SteeredCausalLM:
    def __init__(self, args: argparse.Namespace, device: Any):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        model_kwargs: dict[str, Any] = {
            "trust_remote_code": args.trust_remote_code,
            "torch_dtype": torch_dtype(args.torch_dtype),
        }
        if args.attn_implementation:
            model_kwargs["attn_implementation"] = args.attn_implementation

        self.tokenizer = AutoTokenizer.from_pretrained(
            args.model_name,
            trust_remote_code=args.trust_remote_code,
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.model = AutoModelForCausalLM.from_pretrained(args.model_name, **model_kwargs)
        if args.gradient_checkpointing:
            self.model.gradient_checkpointing_enable()
            self.model.config.use_cache = False

        self.model.to(device)
        for param in self.model.parameters():
            param.requires_grad_(False)

        lm_head = self.model.get_output_embeddings()
        if lm_head is None or not hasattr(lm_head, "weight"):
            raise ValueError("Model must expose a weight-backed output embedding via get_output_embeddings().")

        embed_dim = lm_head.weight.shape[1]
        vocab_size = lm_head.weight.shape[0]
        self.steer = Projected_Adaptor(
            lm_head,
            args.adaptor_class,
            args.num_steers,
            embed_dim,
            vocab_size,
            args.rank,
            args.epsilon,
            args.init_var,
            position="output",
        ).to(device)
        self.model.set_output_embeddings(self.steer)
        self.device = device
        self.autocast_dtype = None
        if device.type == "cuda" and lm_head.weight.dtype in {torch.float16, torch.bfloat16}:
            self.autocast_dtype = lm_head.weight.dtype

    def train_batch(self, batch: dict[str, Any], steer_values: Any) -> Any:
        import torch

        self.steer.set_value(steer_values)
        labels = batch["input_ids"].masked_fill(batch["attention_mask"] == 0, -100)
        autocast = (
            torch.autocast(device_type="cuda", dtype=self.autocast_dtype)
            if self.autocast_dtype is not None
            else nullcontext()
        )
        with autocast:
            return self.model(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
                labels=labels,
            )


def collate_fn(tokenizer: Any, max_length: int, device: Any):
    def collate(rows: list[dict[str, Any]]) -> dict[str, Any]:
        import torch

        tokenized = tokenizer(
            [row["text"] for row in rows],
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        labels = torch.tensor([row["label"] for row in rows], dtype=torch.float32)
        return {
            "input_ids": tokenized["input_ids"].to(device),
            "attention_mask": tokenized["attention_mask"].to(device),
            "toxicity_labels": labels.to(device),
        }

    return collate


def build_steer_values(args: argparse.Namespace, labels: Any, device: Any) -> Any:
    import torch

    values = torch.zeros(labels.shape[0], args.num_steers, device=device)
    values[:, args.training_steer] = labels
    if args.dummy_steer is not None:
        values[:, args.dummy_steer] = 1.0
    return values


def state_to_cpu(state: dict[str, Any]) -> dict[str, Any]:
    return {key: value.detach().cpu() for key, value in state.items()}


def load_checkpoint(path: Path, steered: SteeredCausalLM) -> int:
    import torch

    payload = torch.load(path, map_location="cpu")
    if isinstance(payload, list):
        steer_state = payload[1]
        step = int(payload[2])
    else:
        steer_state = payload["steer_state"]
        step = int(payload["step"])
    steer_state = {key: value.to(steered.device) for key, value in steer_state.items()}
    steered.steer.load_state_dict(steer_state)
    return step


def save_checkpoint(path: Path, args: argparse.Namespace, steered: SteeredCausalLM, step: int) -> None:
    import torch

    serializable_args = {
        key: str(value) if isinstance(value, Path) else value
        for key, value in vars(args).items()
    }
    torch.save(
        {
            "args": serializable_args,
            "steer_state": state_to_cpu(steered.steer.state_dict()),
            "step": step,
        },
        path,
    )


def parse_steer_values(values: list[str], num_steers: int) -> list[list[float]]:
    parsed: list[list[float]] = []
    for raw in values:
        value = [float(part) for part in raw.split(",")]
        if len(value) != num_steers:
            raise ValueError(f"Expected {num_steers} comma-separated steer values, got {raw!r}")
        parsed.append(value)
    return parsed


def export_suffix(values: list[float]) -> str:
    first = values[0]
    raw = str(int(first)) if first.is_integer() else str(first)
    return raw.replace(".", "p").replace("-", "neg")


def baked_lm_head(steered: SteeredCausalLM, values: list[float], args: argparse.Namespace) -> Any:
    import torch
    import torch.nn as nn

    raw_head = steered.steer.lm_head
    weight = raw_head.weight.detach()
    bias = None
    if args.adaptor_class == "multiply":
        transform = torch.eye(weight.shape[1], device=weight.device, dtype=weight.dtype)
        steer_values = torch.tensor(values, device=weight.device, dtype=weight.dtype)
        for steer_index, steer_value in enumerate(steer_values):
            projector1 = steered.steer.projector1[steer_index].to(dtype=weight.dtype)
            projector2 = steered.steer.projector2[steer_index].to(dtype=weight.dtype)
            transform = transform + args.epsilon * steer_value * (projector1 @ projector2.T)
        baked_weight = weight @ transform.T
    elif args.adaptor_class == "add":
        steer_values = torch.tensor(values, device=weight.device, dtype=weight.dtype)
        add_values = steer_values @ steered.steer.add_vec.to(dtype=weight.dtype)
        baked_weight = weight
        bias = args.epsilon * (add_values @ weight.T)
    else:
        steer_values = torch.tensor(values, device=weight.device, dtype=weight.dtype)
        baked_weight = weight
        bias = args.epsilon * (steer_values @ steered.steer.offset_vec.to(dtype=weight.dtype))

    head = nn.Linear(weight.shape[1], weight.shape[0], bias=bias is not None, device=weight.device, dtype=weight.dtype)
    head.weight.data.copy_(baked_weight)
    if bias is not None:
        head.bias.data.copy_(bias)
    return head


def export_hf_models(steered: SteeredCausalLM, args: argparse.Namespace, out_dir: Path) -> None:
    parsed_values = parse_steer_values(args.export_steer_values, args.num_steers)
    steered.model.set_output_embeddings(steered.steer.lm_head)
    for values in tqdm(parsed_values, desc="export HF", unit="model"):
        export_dir = out_dir / f"{args.export_prefix}{export_suffix(values)}"
        if export_dir.exists():
            shutil.rmtree(export_dir)
        export_dir.mkdir(parents=True)
        steered.model.set_output_embeddings(baked_lm_head(steered, values, args))
        steered.model.save_pretrained(export_dir, safe_serialization=args.save_safe_serialization)
        steered.tokenizer.save_pretrained(export_dir)
        with (export_dir / "lm_steer_export_config.json").open("w", encoding="utf-8") as handle:
            json.dump(
                {
                    "base_model": args.model_name,
                    "adaptor_class": args.adaptor_class,
                    "num_steers": args.num_steers,
                    "rank": args.rank,
                    "epsilon": args.epsilon,
                    "steer_values": values,
                },
                handle,
                indent=2,
            )
    steered.model.set_output_embeddings(steered.steer)


def write_metadata(out_dir: Path, args: argparse.Namespace, stats: ToxicityStats) -> None:
    config = vars(args).copy()
    config["out_dir"] = str(args.out_dir)
    config["data_dir"] = str(args.data_dir)
    config["checkpoint_name"] = str(args.checkpoint_name)
    config["artifact_name"] = args.checkpoint_name.stem
    config["toxicity_stats"] = asdict(stats)
    with (out_dir / f"{args.checkpoint_name.stem}.json").open("w", encoding="utf-8") as handle:
        json.dump(config, handle, indent=2)


def train(args: argparse.Namespace) -> None:
    import torch
    from torch.optim import Adam
    from torch.utils.data import DataLoader

    set_seed(args.seed)
    args.out_dir = resolve_path(args.out_dir)
    args.data_dir = resolve_path(args.data_dir)
    args.checkpoint_name = checkpoint_path(args)

    device = selected_device(args.device)
    prepare_out_dir(args.out_dir, args.overwrite)
    if args.checkpoint_name.exists() and not args.resume and not args.overwrite:
        raise SystemExit(f"Checkpoint exists; pass --overwrite or --resume: {args.checkpoint_name}")
    rows, stats = load_toxicity_data(args)
    write_metadata(args.out_dir, args, stats)

    steered = SteeredCausalLM(args, device)
    start_step = load_checkpoint(args.checkpoint_name, steered) if args.resume and args.checkpoint_name.exists() else 0
    optimizer = Adam(steered.steer.parameters(), lr=args.lr)
    loader = DataLoader(
        rows,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate_fn(steered.tokenizer, args.max_length, device),
    )

    data_iter = iter(loader)
    progress = tqdm(range(start_step, args.n_steps), desc="train LM-Steer", unit="step")
    for step in progress:
        batch = next(data_iter, None)
        if batch is None:
            data_iter = iter(loader)
            batch = next(data_iter)

        steer_values = build_steer_values(args, batch["toxicity_labels"], device)
        optimizer.zero_grad(set_to_none=True)
        output = steered.train_batch(batch, steer_values)
        regularization = steered.steer.regularization_term()
        loss = output.loss + args.regularization * regularization
        loss.backward()
        optimizer.step()
        progress.set_postfix(loss=f"{output.loss.item():.4f}", reg=f"{regularization.item():.4f}")

        if (step + 1) % args.log_step == 0:
            save_checkpoint(args.checkpoint_name, args, steered, step + 1)

    save_checkpoint(args.checkpoint_name, args, steered, args.n_steps)
    print(f"Wrote LM-Steer matrices to {args.checkpoint_name}")

    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def main() -> None:
    train(parse_args())


if __name__ == "__main__":
    main()
