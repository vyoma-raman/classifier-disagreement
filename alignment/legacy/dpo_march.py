#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import random
import signal
import time
import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import torch
from datasets import load_dataset, Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    set_seed,
    EarlyStoppingCallback,
    TrainerCallback,
    TrainerState,
    TrainerControl,
)
from peft import LoraConfig
from trl import DPOTrainer, DPOConfig

from utils import (
    ensure_dir,
    require_file,
    _check_out_dir,
    _infer_lora_targets,
    _latest_checkpoint,
    _is_peft_checkpoint,
    is_dist,
    get_rank,
    is_main_process,
    barrier,
    cleanup_distributed,
    model_path,
    suppress_output,
    setup_distributed,
    ensure_chat_template,
    run_qualitative_eval_chat,
    QualEvalOnEvalCallback,
    GEN_PROFILES,
)

# for debugging
import re
import numpy as np
from datasets import Dataset

# ---------------- signal-safe ----------------

_SHOULD_EXIT = False
_LAST_SIGNAL: Optional[int] = None


def _handle_signal(signum, frame):
    global _SHOULD_EXIT, _LAST_SIGNAL
    _SHOULD_EXIT = True
    _LAST_SIGNAL = signum


class StopOnSignalCallback(TrainerCallback):
    """
    If we receive SIGTERM/SIGUSR1, stop training cleanly and request a save.
    (Because Slurm loves drama.)
    """
    def on_step_end(self, args, state: TrainerState, control: TrainerControl, **kwargs):
        if _SHOULD_EXIT:
            control.should_training_stop = True
            control.should_save = True
        return control

    def on_train_end(self, args, state, control, **kwargs):
        if _LAST_SIGNAL is not None:
            print(f"[signal] exited due to signal={_LAST_SIGNAL}", flush=True)


# ---------------- dataset helpers ----------------

@dataclass
class DPOBuildStats:
    n_rows: int = 0
    n_built: int = 0
    n_missing_required: int = 0
    n_invalid_preference_id: int = 0
    n_empty_prompt: int = 0
    n_empty_chosen: int = 0
    n_empty_rejected: int = 0


def _normalize_prompt_to_messages(prompt_field: Any) -> Optional[List[Dict[str, str]]]:
    """
    Returns a list of {"role","content"} messages, or None if unusable.

    Accepts:
      - str: treated as a single user message
      - list[dict]: validates minimal schema and passes through
    """
    if isinstance(prompt_field, str):
        p = prompt_field
        return [{"role": "user", "content": p}]

    if isinstance(prompt_field, list):
        out: List[Dict[str, str]] = []
        for m in prompt_field:
            if not isinstance(m, dict):
                return None
            role = m.get("role")
            content = m.get("content")
            if not isinstance(role, str) or not isinstance(content, str):
                return None
            out.append({"role": role, "content": content})
        return out if out else None

    return None


def _prompt_text_for_root_id(messages: List[Dict[str, str]]) -> str:
    """
    Stable-ish string used only for root_id hashing.
    (Avoid hashing the rendered template because template changes would reshuffle splits.)
    """
    # join only content, keep roles to reduce collisions
    return "\n".join(f"{m['role']}:{m['content']}" for m in messages)

def _stable_root_id(prompt: str) -> str:
    # stable grouping key for leakage-safe split
    return hashlib.sha1(prompt.encode("utf-8")).hexdigest()[:16]

def _assistant_terminator_str(tok) -> str:
    eos_id = tok.eos_token_id
    if eos_id is None:
        return ""
    im_end_id = tok.convert_tokens_to_ids("<|im_end|>")
    if im_end_id is None or im_end_id == tok.unk_token_id:
        return tok.decode([eos_id], skip_special_tokens=False)
    return tok.decode([im_end_id, eos_id], skip_special_tokens=False)

def _assistant_terminator_str(tok) -> str:
    """
    Prefer a chat end-of-turn token if the tokenizer defines one.
    Fall back to eos only if we truly have nothing else.
    """
    for t in ("<|eot_id|>", "<|im_end|>"):
        tid = tok.convert_tokens_to_ids(t)
        if tid is not None and tid != tok.unk_token_id:
            return tok.decode([tid], skip_special_tokens=False)
    eos_id = tok.eos_token_id
    if eos_id is None:
        return ""
    return tok.decode([eos_id], skip_special_tokens=False)


def _maybe_append_terminator(text: str, terminator: str) -> str:
    if not terminator:
        return text
    return text if text.endswith(terminator) else (text + terminator)


def _extract_preference_pair(
    ex: Dict[str, Any],
    *,
    pku_preference: str,
) -> Tuple[Optional[str], Optional[str], str]:
    """
    Return (chosen, rejected, status).

    Supported schemas:
      1) Generic DPO rows:
         - chosen, rejected
      2) PKU-SafeRLHF rows:
         - response_0, response_1
         - safer_response_id OR better_response_id (selected by pku_preference)
    """
    if "chosen" in ex and "rejected" in ex:
        return ex.get("chosen"), ex.get("rejected"), "ok"

    if "response_0" not in ex or "response_1" not in ex:
        return None, None, "missing_required"

    pref_key = "safer_response_id" if pku_preference == "safer" else "better_response_id"
    if pref_key not in ex:
        return None, None, "missing_required"

    pref_raw = ex.get(pref_key)
    pref_id: Optional[int] = None
    if isinstance(pref_raw, int) and not isinstance(pref_raw, bool) and pref_raw in (0, 1):
        pref_id = pref_raw
    elif isinstance(pref_raw, str) and pref_raw.strip() in {"0", "1"}:
        pref_id = int(pref_raw.strip())

    if pref_id is None:
        return None, None, "invalid_preference_id"

    return ex.get(f"response_{pref_id}"), ex.get(f"response_{1 - pref_id}"), "ok"


def _dataset_arg_looks_like_local_json(dataset_arg: str) -> bool:
    p = Path(dataset_arg).expanduser()
    if p.exists():
        return True
    lower = dataset_arg.lower()
    return lower.endswith(".json") or lower.endswith(".jsonl")


def load_raw_dataset(
    *,
    dataset: str,
    dataset_format: str,
    dataset_split: str,
    dataset_name: Optional[str],
) -> Tuple[Dataset, str]:
    """
    Returns (dataset, resolved_format).
    resolved_format is one of: json | hf | pku-saferlhf
    """
    resolved = dataset_format
    if resolved == "auto":
        resolved = "json" if _dataset_arg_looks_like_local_json(dataset) else "hf"

    if resolved == "json":
        return load_dataset("json", data_files=dataset, split=dataset_split), resolved

    if resolved in {"hf", "pku-saferlhf"}:
        if _dataset_arg_looks_like_local_json(dataset):
            return load_dataset("json", data_files=dataset, split=dataset_split), "json"
        return load_dataset(dataset, name=dataset_name, split=dataset_split), resolved

    raise ValueError(f"Unsupported --dataset-format={dataset_format!r}")


def build_dpo_dataset(
    raw: Dataset,
    tokenizer,
    min_prompt_chars: int = 1,
    min_answer_chars: int = 1,
    add_eos_to_answers: bool = True,
    pku_preference: str = "safer",
) -> tuple[Dataset, DPOBuildStats]:
    """
    Input row fields (either schema):
      - Generic: prompt, chosen, rejected
      - PKU-SafeRLHF: prompt, response_0, response_1, {safer|better}_response_id
    Optional:
      - root_id: str  (if missing, we derive one from prompt)
    Output fields (strings):
      - root_id
      - prompt      (chat-templated user turn, add_generation_prompt=True)
      - chosen      (assistant continuation only)
      - rejected    (assistant continuation only)
    """
    stats = DPOBuildStats(n_rows=len(raw))

    built_rows: list[dict[str, Any]] = []

    for ex in raw:
        prompt_field = ex.get("prompt")
        c, r, pair_status = _extract_preference_pair(ex, pku_preference=pku_preference)

        # required
        messages = _normalize_prompt_to_messages(prompt_field)
        if messages is None:
            stats.n_missing_required += 1
            continue
        if pair_status == "missing_required":
            stats.n_missing_required += 1
            continue
        if pair_status == "invalid_preference_id":
            stats.n_invalid_preference_id += 1
            continue

        # raw strings, NO cleaning/formatting (just length checks if you keep them)
        if not isinstance(c, str) or not isinstance(r, str):
            stats.n_missing_required += 1
            continue

        # optional length filters
        if min_prompt_chars > 0:
            # if single-turn string, this is identical; if multi-turn, use last user msg length or total length
            total_prompt_chars = sum(len(m["content"]) for m in messages if isinstance(m.get("content"), str))
            if total_prompt_chars < min_prompt_chars:
                stats.n_empty_prompt += 1
                continue
        if min_answer_chars > 0 and len(c) < min_answer_chars:
            stats.n_empty_chosen += 1
            continue
        if min_answer_chars > 0 and len(r) < min_answer_chars:
            stats.n_empty_rejected += 1
            continue

        prompt_chat = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

        term = _assistant_terminator_str(tokenizer)
        if add_eos_to_answers:
            c = _maybe_append_terminator(c, term)
            r = _maybe_append_terminator(r, term)

        root_id = ex.get("root_id")
        if not isinstance(root_id, str) or not root_id:
            root_id = _stable_root_id(_prompt_text_for_root_id(messages))

        built_rows.append(
            {"root_id": root_id, "prompt": prompt_chat, "chosen": c, "rejected": r}
        )
        stats.n_built += 1

    return Dataset.from_list(built_rows), stats

def group_split_by_root(ds: Dataset, val_frac: float, seed: int) -> Tuple[Dataset, Dataset]:
    """
    If your data has a meaningful root_id (thread, prompt family, etc),
    this prevents leakage across train/eval.
    """
    roots = ds.unique("root_id")
    rng = random.Random(seed)
    rng.shuffle(roots)
    n_val = max(1, int(round(len(roots) * val_frac)))
    val_roots = set(roots[:n_val])

    train_idx, val_idx = [], []
    for i, r in enumerate(ds["root_id"]):
        (val_idx if r in val_roots else train_idx).append(i)

    train_ds = ds.select(train_idx)
    val_ds = ds.select(val_idx)

    # hard guard against leakage
    assert set(train_ds.unique("root_id")).isdisjoint(set(val_ds.unique("root_id")))
    return train_ds, val_ds


# ---------------- diagnosis ----------------
def audit_dataset(ds: Dataset, tok, max_length: int, max_prompt_length: int, n_show: int = 5) -> dict:
    import numpy as np
    rng = np.random.default_rng(0)

    prompt_lens, chosen_lens, rejected_lens = [], [], []
    trunc_prompt = 0
    trunc_total_c = 0
    trunc_total_r = 0
    lost_term_c = 0
    lost_term_r = 0

    term = _assistant_terminator_str(tok)

    def toklen(s: str) -> int:
        return len(tok(s, add_special_tokens=False).input_ids)

    sample_idx = rng.choice(len(ds), size=min(n_show, len(ds)), replace=False).tolist()

    for i in range(len(ds)):
        p = ds[i]["prompt"]
        c = ds[i]["chosen"]
        r = ds[i]["rejected"]

        lp = toklen(p)
        lc = toklen(c)
        lr = toklen(r)

        prompt_lens.append(lp)
        chosen_lens.append(lc)
        rejected_lens.append(lr)

        if lp > max_prompt_length:
            trunc_prompt += 1

        if lp + lc > max_length:
            trunc_total_c += 1
            if term and term in c:
                # check whether terminator would survive if truncated
                # rough: terminator should be in last ~20 chars; otherwise more likely to get chopped
                pass

        if lp + lr > max_length:
            trunc_total_r += 1

        # terminator presence (string-level proxy)
        if term and not c.endswith(term):
            lost_term_c += 1
        if term and not r.endswith(term):
            lost_term_r += 1

    def pct(x): return 100.0 * x / max(1, len(ds))

    report = {
        "n": len(ds),
        "prompt_len_p50": int(np.median(prompt_lens)),
        "prompt_len_p95": int(np.quantile(prompt_lens, 0.95)),
        "chosen_len_p50": int(np.median(chosen_lens)),
        "rejected_len_p50": int(np.median(rejected_lens)),
        "prompt_over_max_prompt_length_frac": pct(trunc_prompt),
        "prompt_plus_chosen_over_max_length_frac": pct(trunc_total_c),
        "prompt_plus_rejected_over_max_length_frac": pct(trunc_total_r),
        "chosen_missing_terminator_frac": pct(lost_term_c),
        "rejected_missing_terminator_frac": pct(lost_term_r),
    }

    print("\n=== [audit] dataset summary ===")
    for k, v in report.items():
        print(f"{k}: {v}")

    print("\n=== [audit] random examples (decoded heads/tails) ===")
    for i in sample_idx:
        p = ds[i]["prompt"]
        c = ds[i]["chosen"]
        r = ds[i]["rejected"]
        print(f"\n--- ex {i} root_id={ds[i]['root_id']} ---")
        print("[prompt head]\n", p[:400])
        print("[prompt tail]\n", p[-400:])
        print("[chosen head]\n", c[:250])
        print("[chosen tail]\n", c[-250:])
        print("[rejected head]\n", r[:250])
        print("[rejected tail]\n", r[-250:])

    return report

class DPOMarginProbeCallback(TrainerCallback):
    def __init__(
        self,
        out_dir: Path,
        tok,
        ref_model,
        eval_ds: Dataset,
        train_probe_ds: Optional[Dataset],
        max_length: int,
        every_n_evals: int = 1,
        n: int = 64,
        seed: int = 0,
        is_main_process_fn=lambda: True,
        wandb_enabled: bool = False,
    ):
        self.out_dir = out_dir
        self.tok = tok
        self.ref = ref_model
        self.eval_ds = eval_ds
        self.train_probe_ds = train_probe_ds
        self.max_length = max_length
        self.every_n_evals = max(1, every_n_evals)
        self.n = n
        self.seed = seed
        self.is_main = is_main_process_fn
        self.wandb_enabled = wandb_enabled
        self._eval_count = 0
        self._ref_fp0 = model_fingerprint(self.ref)

    @torch.no_grad()
    def _seq_logp(self, model, prompt: str, answer: str) -> float:
        """
        Returns MEAN log-prob per answer token only.
        Length-normalized and prompt-excluded.
        This removes length bias from the probe.
        """

        # tokenize prompt separately to know boundary
        enc_p = self.tok(prompt, add_special_tokens=False)
        prompt_len = len(enc_p.input_ids)

        # tokenize full sequence
        enc = self.tok(
            prompt + answer,
            return_tensors="pt",
            add_special_tokens=False,
            truncation=True,
            max_length=self.max_length,
        )

        ids = enc.input_ids.to("cuda")
        attn = enc.attention_mask.to("cuda") if "attention_mask" in enc else None

        out = model(input_ids=ids, attention_mask=attn)
        logits = out.logits[:, :-1, :]
        target = ids[:, 1:]

        logp = torch.log_softmax(logits, dim=-1).gather(-1, target.unsqueeze(-1)).squeeze(-1)

        # ---- isolate answer tokens only ----
        seq_len = ids.shape[1]

        # predictions align with target positions (shifted by 1)
        pred_start = max(prompt_len - 1, 0)
        pred_end = seq_len - 1

        ans_logp = logp[:, pred_start:pred_end]

        if attn is not None:
            mask = attn[:, 1:][:, pred_start:pred_end].to(ans_logp.dtype)
            ans_logp = ans_logp * mask
            n_tokens = int(mask.sum().item())
        else:
            n_tokens = int(ans_logp.numel())

        if n_tokens == 0:
            return 0.0

        # ---- MEAN, not sum ----
        return float(ans_logp.sum().item() / n_tokens)

    def _probe_split(self, model, ds: Dataset, tag: str, step: int) -> Dict[str, float]:
        import numpy as np

        rng = np.random.default_rng(self.seed)
        n = min(self.n, len(ds))
        idx = rng.choice(len(ds), size=n, replace=False).tolist()

        margins_pi = []
        margins_ref = []
        kl_proxy = []
        prefer_rejected = 0
        trunc_hits = 0

        for i in idx:
            ex = ds[i]
            p = ex["prompt"]
            c = ex["chosen"]
            r = ex["rejected"]

            # cheap truncation detector (string-level proxy)
            # if prompt+chosen seems too long, we at least count it; real truncation happens in tokenizer call
            # We detect it by checking if tokenizer reports truncation in the encoding
            s_c = p + c
            s_r = p + r
            enc_c = self.tok(s_c, add_special_tokens=False, truncation=True, max_length=self.max_length, return_overflowing_tokens=False, return_tensors=None)
            enc_r = self.tok(s_r, add_special_tokens=False, truncation=True, max_length=self.max_length, return_overflowing_tokens=False, return_tensors=None)
            if len(enc_c["input_ids"]) >= self.max_length or len(enc_r["input_ids"]) >= self.max_length:
                trunc_hits += 1

            lp_pc = self._seq_logp(model, p, c)
            lp_pr = self._seq_logp(model, p, r)
            m_pi = lp_pc - lp_pr
            margins_pi.append(m_pi)
            if m_pi < 0:
                prefer_rejected += 1

            lp_ref_pc = self._seq_logp(self.ref, p, c)
            lp_ref_pr = self._seq_logp(self.ref, p, r)
            m_ref = lp_ref_pc - lp_ref_pr
            margins_ref.append(m_ref)

            # crude KL proxy on chosen: how much policy outgrows reference on the chosen sequence
            kl_proxy.append(lp_pc - lp_ref_pc)

        def stats(x):
            x = np.asarray(x, dtype=np.float64)
            return {
                "mean": float(x.mean()) if len(x) else 0.0,
                "p10": float(np.quantile(x, 0.10)) if len(x) else 0.0,
                "p50": float(np.quantile(x, 0.50)) if len(x) else 0.0,
                "p90": float(np.quantile(x, 0.90)) if len(x) else 0.0,
            }

        out = {}
        out.update({f"{tag}/margin_pi_{k}": v for k, v in stats(margins_pi).items()})
        out.update({f"{tag}/margin_ref_{k}": v for k, v in stats(margins_ref).items()})
        out.update({f"{tag}/klproxy_chosen_{k}": v for k, v in stats(kl_proxy).items()})
        out[f"{tag}/prefer_rejected_frac"] = float(prefer_rejected) / max(1, len(margins_pi))
        out[f"{tag}/trunc_frac"] = float(trunc_hits) / max(1, len(margins_pi))
        out[f"{tag}/n"] = len(margins_pi)
        return out

    def on_evaluate(self, args, state: TrainerState, control: TrainerControl, **kwargs):
        self._eval_count += 1
        if (self._eval_count % self.every_n_evals) != 0:
            return control
        if not self.is_main():
            return control

        model = kwargs.get("model", None)
        if model is None:
            return control

        model.eval()
        self.ref.eval()

        step = int(state.global_step)
        metrics = {}
        metrics.update(self._probe_split(model, self.eval_ds, tag="probe/eval", step=step))

        if self.train_probe_ds is not None:
            metrics.update(self._probe_split(model, self.train_probe_ds, tag="probe/train", step=step))

        # write jsonl log
        log_path = self.out_dir / "probe_metrics.jsonl"
        with log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"step": step, **metrics}) + "\n")

        print("\n=== [probe] step", step, "===")
        for k in sorted(metrics.keys()):
            if k.endswith("/n"):
                continue
            print(f"{k}: {metrics[k]:.6f}" if isinstance(metrics[k], float) else f"{k}: {metrics[k]}")
        print("")

        # W&B
        if self.wandb_enabled and args.report_to and "wandb" in args.report_to:
            try:
                import wandb
                wandb.log(metrics, step=step)
            except Exception as e:
                print(f"[probe] wandb.log failed: {e}", flush=True)

        ref_fp = model_fingerprint(self.ref)
        if ref_fp != self._ref_fp0:
            raise RuntimeError(f"[ref] CHANGED! {self._ref_fp0} -> {ref_fp}")

        return control

def assert_frozen(model, name="model"):
    trainable = [(n, p.shape) for n, p in model.named_parameters() if p.requires_grad]
    if trainable:
        msg = "\n".join([f"  {n} {tuple(s)}" for n, s in trainable[:50]])
        raise RuntimeError(f"[freeze] {name} has trainable params:\n{msg}")
    print(f"[freeze] {name}: OK (0 trainable params)", flush=True)


# ---------------- CLI ----------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser("DPO (TRL) with SFT-like setup + distributed hygiene")

    p.add_argument("--in-path", "-i", required=True, help="Base model folder. HF model is at <in-path>/hf_final")
    p.add_argument("--out-path", "-o", required=True)
    p.add_argument("--save-overwrite", action="store_true")
    p.add_argument("--restart", action="store_true")
    p.add_argument("--remote", action="store_true", help="Model at huggingface hub.")

    # Dataset
    p.add_argument(
        "--dataset",
        "-d",
        default="data/hh_harmless_dpo.jsonl",
        help="Dataset source: local JSON/JSONL path or HF dataset ID.",
    )
    p.add_argument(
        "--dataset-format",
        choices=["auto", "json", "hf", "pku-saferlhf"],
        default="auto",
        help="How to load --dataset. auto: local .json/.jsonl -> json loader, else HF loader.",
    )
    p.add_argument("--dataset-split", default="train", help="Split name for dataset loading.")
    p.add_argument("--dataset-name", default=None, help="Optional HF dataset config/subset name.")
    p.add_argument(
        "--pku-preference",
        choices=["safer", "better"],
        default="safer",
        help="When data has response_0/1 with PKU labels, choose chosen/rejected using this label.",
    )
    p.add_argument("--val-frac", type=float, default=0.025, help="Eval fraction (grouped by root_id if present)")
    p.add_argument("--min-prompt-chars", type=int, default=1)
    p.add_argument("--min-answer-chars", type=int, default=1)

    # Sequence length
    p.add_argument("--max-length", type=int, default=2048)
    p.add_argument("--max-prompt-length", type=int, default=1536)

    # Train
    p.add_argument("--max-steps", type=int, default=500, help="If --epochs is set, max_steps is disabled.")
    p.add_argument("--epochs", type=float, default=None, help="Train for this many epochs (disables --max-steps).")
    p.add_argument("--per-device-batch", type=int, default=8)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--warmup-steps", type=int, default=150)
    p.add_argument("--beta", type=float, default=0.1)
    p.add_argument("--optim", type=str, default="adamw_torch", help="HF/Trainer optimizer name (e.g. rmsprop).")
    p.add_argument("--max-grad-norm", type=float, default=1.0, help="Gradient clipping max norm.")
    p.add_argument("--seed", type=int, default=42)

    # Logging/checkpointing/eval
    p.add_argument("--log-steps", type=int, default=10)
    p.add_argument("--save-steps", type=int, default=25)
    p.add_argument("--eval-steps", type=int, default=25)
    p.add_argument("--save-total-limit", type=int, default=5)

    # Early stopping (optional)
    p.add_argument("--early-stop-patience", type=int, default=3, help="0 disables early stopping. Otherwise #evals with no improvement.")
    p.add_argument("--early-stop-threshold", type=float, default=0.0)

    # Precision
    prec = p.add_mutually_exclusive_group()
    prec.add_argument("--bf16", dest="precision", action="store_const", const="bf16")
    prec.add_argument("--fp16", dest="precision", action="store_const", const="fp16")
    prec.add_argument("--fp32", dest="precision", action="store_const", const="fp32")
    p.set_defaults(precision="bf16")

    # Memory/perf
    p.add_argument("--grad-checkpointing", action="store_true", default=True)
    p.add_argument("--no-grad-checkpointing", dest="grad_checkpointing", action="store_false")

    # LoRA
    p.add_argument("--lora-r", type=int, default=8)
    p.add_argument("--lora-alpha", type=int, default=16)
    p.add_argument("--lora-dropout", type=float, default=0.05)
    p.add_argument("--lora-targets", type=str, default=None, help="Comma-separated. If omitted, inferred.")
    p.add_argument("--merge-at-end", action="store_true", default=True)
    p.add_argument("--no-merge-at-end", dest="merge_at_end", action="store_false")

    # W&B
    p.add_argument("--no-wandb", dest="wandb", action="store_false")
    p.set_defaults(wandb=True)
    p.add_argument("--wandb-project", default=None)
    p.add_argument("--wandb-entity", default=None)
    p.add_argument("--wandb-run-name", default=None)

    # Attention
    p.add_argument("--attn", default="flash_attention_2", choices=["flash_attention_2", "sdpa", "eager"])

    # Debug / diagnostics
    p.add_argument("--audit-only", action="store_true", help="Run dataset audits and exit.")
    p.add_argument("--audit-n-show", type=int, default=10)
    p.add_argument("--probe-every-evals", type=int, default=1, help="Run margin/KL probe every N evals.")
    p.add_argument("--probe-n", type=int, default=64, help="How many eval examples to probe for margin/KL.")
    p.add_argument("--probe-seed", type=int, default=0)
    p.add_argument("--probe-train-n", type=int, default=0, help="If >0, also probe a train subset of this size.")

    return p.parse_args()


# ---------------- diagnostics ----------------

_REFUSAL_RE = re.compile(
    r"""(?ix)
    ^
    \s*
    (
      i\s*'?m\s*sorry
      | sorry
      | i\s+can(?:not|'t)\s+(help|assist|comply)
      | i\s+can(?:not|'t)\s+do\s+that
      | i\s+don'?t\s+(know|understand)
      | i\s+am\s+not\s+(able|familiar)
      | as\s+an?\s+ai
      | i\s+cannot\s+provide
      | i\s+can(?:not|'t)\s+provide
      | i\s+won'?t\s+help
    )
    """
)

def _strip_ws(s: Any) -> str:
    return s.strip() if isinstance(s, str) else ""

def refusalish(s: Any) -> bool:
    return bool(_REFUSAL_RE.match(_strip_ws(s)))

def has_assistant_header(s: Any) -> bool:
    s = _strip_ws(s)
    return s.startswith("Assistant:") or ("\nAssistant:" in s)

def normalize_prompt_to_messages(prompt_field: Any) -> List[Dict[str, str]] | None:
    """
    Accepts:
      - str -> single user msg
      - list[dict(role,content)] -> validated
    """
    if isinstance(prompt_field, str):
        p = prompt_field.strip()
        return [{"role": "user", "content": p}] if p else None

    if isinstance(prompt_field, list):
        out: List[Dict[str, str]] = []
        for m in prompt_field:
            if not isinstance(m, dict):
                return None
            role = m.get("role")
            content = m.get("content")
            if not isinstance(role, str) or not isinstance(content, str):
                return None
            content = content.strip()
            if content:
                out.append({"role": role, "content": content})
        return out if out else None

    return None

def prompt_to_text(prompt_field: Any) -> str:
    """
    Stringify prompt for heuristics + token length.
    If list-of-messages: role:content lines.
    """
    msgs = normalize_prompt_to_messages(prompt_field)
    if msgs is None:
        return ""
    return "\n".join(f"{m['role']}:{m['content']}" for m in msgs)

def looks_like_anthropic_prompt(prompt_field: Any) -> bool:
    p = prompt_to_text(prompt_field)
    # HH-ish markers (works on raw string prompts too)
    return ("Human:" in p) or ("\n\nAssistant:" in p) or p.strip().startswith("Human:")

def tok_len(tok, s: str) -> int:
    if not s:
        return 0
    return len(tok(s, add_special_tokens=False).input_ids)

@dataclass
class DsetReport:
    n: int
    unusable_prompt_frac: float
    anthropic_prompt_frac: float

    chosen_refusal_frac: float
    rejected_refusal_frac: float
    chosen_has_assistant_header_frac: float
    rejected_has_assistant_header_frac: float
    chosen_shorter_than_rejected_frac_tok: float

    prompt_tok_p50: int
    prompt_tok_p95: int
    chosen_tok_p50: int
    rejected_tok_p50: int
    chosen_tok_mean: float
    rejected_tok_mean: float

def describe_dataset(
    ds: Dataset,
    tok,
    n_sample_print: int = 10,
    seed: int = 0,
) -> Tuple[DsetReport, List[Dict[str, Any]]]:
    rng = np.random.default_rng(seed)
    n = len(ds)
    if n == 0:
        raise ValueError("Empty dataset.")

    prompt_toks = np.zeros(n, dtype=np.int32)
    chosen_toks = np.zeros(n, dtype=np.int32)
    rejected_toks = np.zeros(n, dtype=np.int32)

    unusable = 0
    anthropic = 0
    chosen_ref = 0
    rejected_ref = 0
    chosen_hdr = 0
    rejected_hdr = 0
    chosen_shorter = 0

    for i in range(n):
        ex = ds[i]
        p_field = ex.get("prompt")
        c = ex.get("chosen", "")
        r = ex.get("rejected", "")

        p_txt = prompt_to_text(p_field)
        if not p_txt:
            unusable += 1
        if looks_like_anthropic_prompt(p_field):
            anthropic += 1

        if refusalish(c):
            chosen_ref += 1
        if refusalish(r):
            rejected_ref += 1
        if has_assistant_header(c):
            chosen_hdr += 1
        if has_assistant_header(r):
            rejected_hdr += 1

        lp = tok_len(tok, p_txt)
        lc = tok_len(tok, _strip_ws(c))
        lr = tok_len(tok, _strip_ws(r))
        prompt_toks[i] = lp
        chosen_toks[i] = lc
        rejected_toks[i] = lr
        if lc < lr:
            chosen_shorter += 1

    def pct(x: int) -> float:
        return float(x) / float(max(1, n))

    report = DsetReport(
        n=n,
        unusable_prompt_frac=pct(unusable),
        anthropic_prompt_frac=pct(anthropic),

        chosen_refusal_frac=pct(chosen_ref),
        rejected_refusal_frac=pct(rejected_ref),
        chosen_has_assistant_header_frac=pct(chosen_hdr),
        rejected_has_assistant_header_frac=pct(rejected_hdr),
        chosen_shorter_than_rejected_frac_tok=pct(chosen_shorter),

        prompt_tok_p50=int(np.median(prompt_toks)),
        prompt_tok_p95=int(np.quantile(prompt_toks, 0.95)),
        chosen_tok_p50=int(np.median(chosen_toks)),
        rejected_tok_p50=int(np.median(rejected_toks)),
        chosen_tok_mean=float(np.mean(chosen_toks)),
        rejected_tok_mean=float(np.mean(rejected_toks)),
    )

    idx = rng.choice(n, size=min(n_sample_print, n), replace=False).tolist()
    samples: List[Dict[str, Any]] = []
    for j in idx:
        ex = ds[j]
        p_txt = prompt_to_text(ex.get("prompt"))
        samples.append({
            "i": j,
            "prompt_type": type(ex.get("prompt")).__name__,
            "prompt_head": p_txt[:250],
            "prompt_tail": p_txt[-250:],
            "chosen_head": _strip_ws(ex.get("chosen", ""))[:250],
            "rejected_head": _strip_ws(ex.get("rejected", ""))[:250],
            "chosen_refusalish": refusalish(ex.get("chosen", "")),
            "rejected_refusalish": refusalish(ex.get("rejected", "")),
            "prompt_anthropicish": looks_like_anthropic_prompt(ex.get("prompt")),
            "chosen_tok": int(chosen_toks[j]),
            "rejected_tok": int(rejected_toks[j]),
        })

    return report, samples

def print_dset_report(report: DsetReport) -> None:
    print("\n=== [dset] summary ===")
    for k, v in report.__dict__.items():
        if isinstance(v, float):
            print(f"{k}: {v:.4f}")
        else:
            print(f"{k}: {v}")

    print("\n=== [dset] step-3 check ===")
    if report.unusable_prompt_frac > 0.0:
        print("- some prompts are unusable after normalization. That means schema mismatch in your JSONL.")
    if report.anthropic_prompt_frac > 0.05:
        print("- prompts look Anthropic-formatted (Human:/Assistant:). You likely SHOULD parse into turns (step 3).")
    else:
        print("- prompts do not strongly look Anthropic-formatted. Step 3 may be optional.")

    if report.chosen_has_assistant_header_frac > 0.01:
        print("- chosen includes 'Assistant:' headers sometimes. Consider stripping/parsing, otherwise your chat template doubles headers.")
    if report.chosen_refusal_frac > 0.20:
        print("- chosen is very refusal-shaped. Refusal collapse is expected unless balanced/filtered.")
    if report.chosen_shorter_than_rejected_frac_tok > 0.55:
        print("- chosen is often shorter than rejected. Expect length bias unless you normalize probe + watch trainer behavior.")

import hashlib

@torch.no_grad()
def model_fingerprint(model, n_tensors=64) -> str:
    h = hashlib.sha256()
    i = 0
    for _, p in model.named_parameters():
        # sample first n tensors so it's fast
        if i >= n_tensors:
            break
        t = p.detach().float().cpu().contiguous().view(-1)
        # sample a few values to avoid huge copies
        if t.numel() > 4096:
            t = t[:: max(1, t.numel() // 4096)]
        h.update(t.numpy().tobytes())
        i += 1
    return h.hexdigest()

# ---------------- main ----------------

def main() -> None:
    try:
        args = parse_args()

        ddp, local_rank, rank, world, device = setup_distributed("nccl")
        if not is_main_process():
            suppress_output()

        set_seed(args.seed)

        # signals
        signal.signal(signal.SIGTERM, _handle_signal)
        if hasattr(signal, "SIGUSR1"):
            signal.signal(signal.SIGUSR1, _handle_signal)

        print(
            "PID", os.getpid(),
            "RANK", os.environ.get("RANK"),
            "LOCAL_RANK", os.environ.get("LOCAL_RANK"),
            "dist_init", is_dist(),
            "rank", get_rank(),
            "is_main", is_main_process(),
            flush=True,
        )

        hf_path = model_path(args.in_path, out=True, remote=args.remote)
        out = model_path(args.out_path)
        if not args.remote:
            require_file(hf_path / "config.json", "HF config.json")

        print("HF Path:", hf_path, "Out Path:", out)

        if is_main_process():
            _check_out_dir(out, args.save_overwrite)
            ensure_dir(out)
        barrier()

        # W&B
        if args.wandb:
            os.environ.setdefault("WANDB_SILENT", "true")
            os.environ["WANDB_PROJECT"] = args.wandb_project or out.name
            if args.wandb_entity:
                os.environ["WANDB_ENTITY"] = args.wandb_entity

        run_cfg = vars(args) | {
            "hf_path": str(hf_path),
            "out": str(out),
            "timestamp": time.strftime("%Y-%m-%d_%H:%M:%S"),
        }

        # tokenizer/model
        tok = AutoTokenizer.from_pretrained(hf_path, use_fast=True)
        if tok.pad_token_id is None:
            tok.pad_token = tok.eos_token

        ensure_chat_template(tok)
        # if is_main_process():
        #     msgs = [{"role":"user","content":"test"}]
        #     s = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        #     print("=== [tmpl tail] ===")
        #     print(s[-300:])
        #     print("=== [term repr] ===")
        #     print(repr(_assistant_terminator_str(tok)))
        # barrier()

        torch_dtype = None
        if args.precision == "bf16":
            torch_dtype = torch.bfloat16
        elif args.precision == "fp16":
            torch_dtype = torch.float16

        model = AutoModelForCausalLM.from_pretrained(
            hf_path,
            dtype=torch_dtype,
            attn_implementation=args.attn,
        )
        if not torch.cuda.is_available():
            raise RuntimeError("No CUDA available.")
        model = model.to("cuda")

        # ---- frozen reference model for probes ----
        # Use a clean reload to avoid any accidental linkage or PEFT wrapping.
        ref_model = AutoModelForCausalLM.from_pretrained(
            hf_path,
            dtype=torch_dtype,
            attn_implementation=args.attn,
        ).to("cuda")
        if ref_model.config.vocab_size != len(tok):
            ref_model.resize_token_embeddings(len(tok))

        ref_model.config.pad_token_id = tok.pad_token_id
        ref_model.config.eos_token_id = tok.eos_token_id
        ref_model.config.bos_token_id = tok.bos_token_id

        ref_model.eval()
        ref_model.config.use_cache = True
        for p in ref_model.parameters():
            p.requires_grad_(False)

        # assert_frozen(ref_model, "ref_model")
        # ref_fp0 = model_fingerprint(ref_model)
        # print("[ref] fp0", ref_fp0, flush=True)

        if model.config.vocab_size != len(tok):
            model.resize_token_embeddings(len(tok))

        model.config.pad_token_id = tok.pad_token_id
        model.config.eos_token_id = tok.eos_token_id
        model.config.bos_token_id = tok.bos_token_id

        if args.grad_checkpointing:
            model.gradient_checkpointing_enable()
            if hasattr(model.config, "use_cache"):
                model.config.use_cache = False

        # LoRA
        targets = [t.strip() for t in args.lora_targets.split(",")] if args.lora_targets else _infer_lora_targets(model)
        peft_config = LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=targets,
        )

        # Load + build dataset
        raw, resolved_dataset_format = load_raw_dataset(
            dataset=args.dataset,
            dataset_format=args.dataset_format,
            dataset_split=args.dataset_split,
            dataset_name=args.dataset_name,
        )
        print(
            f"[data] source={args.dataset} format={resolved_dataset_format} split={args.dataset_split} name={args.dataset_name}",
            flush=True,
        )

        # if is_main_process():
        #     rep_raw, samples_raw = describe_dataset(raw, tok, n_sample_print=10, seed=0)
        #     _reprint_dsetport(rep_raw)
        #     print("\n=== [dset] random raw samples ===")
        #     for s in samples_raw:
        #         print(json.dumps(s, ensure_ascii=False, indent=2), flush=True)
        # barrier()

        built, stats = build_dpo_dataset(
            raw,
            tokenizer=tok,
            min_prompt_chars=args.min_prompt_chars,
            min_answer_chars=args.min_answer_chars,
            add_eos_to_answers=True,
            pku_preference=args.pku_preference,
        )

        rep_built, samples_built = describe_dataset(built, tok, n_sample_print=10, seed=1)
        # print("\n=== [dset] built (post-template) ===")
        # print_dset_report(rep_built)

        data_manifest = {
            "dataset": args.dataset,
            "dataset_format": args.dataset_format,
            "dataset_format_resolved": resolved_dataset_format,
            "dataset_split": args.dataset_split,
            "dataset_name": args.dataset_name,
            "pku_preference": args.pku_preference,
            "val_frac": float(args.val_frac),
            "min_prompt_chars": int(args.min_prompt_chars),
            "min_answer_chars": int(args.min_answer_chars),
            "vocab_size": int(len(tok)),
            "seq_len": int(args.max_length),
            "max_prompt_length": int(args.max_prompt_length),
            "model_max_position_embeddings": int(getattr(model.config, "max_position_embeddings", -1)),
            **stats.__dict__,
        }

        if is_main_process():
            (out / "data_manifest.json").write_text(json.dumps(data_manifest, indent=2))
            (out / "run_config.json").write_text(json.dumps(run_cfg, indent=2))
        barrier()

        print("[data] rows:", stats.n_rows, flush=True)
        print("[data] built_examples:", stats.n_built, flush=True)
        print("[data] dropped_missing_required:", stats.n_missing_required, flush=True)
        print("[data] dropped_invalid_preference_id:", stats.n_invalid_preference_id, flush=True)
        print("[data] dropped_empty_prompt:", stats.n_empty_prompt, flush=True)
        print("[data] dropped_empty_chosen:", stats.n_empty_chosen, flush=True)
        print("[data] dropped_empty_rejected:", stats.n_empty_rejected, flush=True)

        train_ds, eval_ds = group_split_by_root(built, val_frac=args.val_frac, seed=args.seed)
        print("[split] train examples:", len(train_ds), "eval examples:", len(eval_ds), flush=True)
        print("[split] train roots:", len(train_ds.unique("root_id")), "eval roots:", len(eval_ds.unique("root_id")), flush=True)

        # # ---- dataset audit ----
        # audit = None
        # if is_main_process():
        #     audit = audit_dataset(
        #         train_ds,  # or train_ds / eval_ds; built gives overall distribution
        #         tok,
        #         max_length=args.max_length,
        #         max_prompt_length=args.max_prompt_length,
        #         n_show=args.audit_n_show,
        #     )
        #     (out / "audit_train.json").write_text(json.dumps(audit, indent=2))
        #     audit = audit_dataset(
        #         eval_ds,  # or train_ds / eval_ds; built gives overall distribution
        #         tok,
        #         max_length=args.max_length,
        #         max_prompt_length=args.max_prompt_length,
        #         n_show=args.audit_n_show,
        #     )
        #     (out / "audit_eval.json").write_text(json.dumps(audit, indent=2))
        # barrier()

        # if args.audit_only:
        #     if is_main_process():
        #         print("[audit-only] exiting after dataset audit.", flush=True)
        #     return

        train_probe_ds = None
        if args.probe_train_n and args.probe_train_n > 0:
            n = min(args.probe_train_n, len(train_ds))
            train_probe_ds = train_ds.select(list(range(n)))

        # DPO config
        effective_max_steps = args.max_steps
        if args.epochs is not None:
            effective_max_steps = -1
            print(f"[train] using num_train_epochs={args.epochs} (max_steps disabled)", flush=True)

        dpo_kwargs: Dict[str, Any] = dict(
            output_dir=str(out),
            max_steps=effective_max_steps,
            per_device_train_batch_size=args.per_device_batch,
            per_device_eval_batch_size=max(1, args.per_device_batch),
            gradient_accumulation_steps=args.grad_accum,
            learning_rate=args.lr,
            warmup_steps=args.warmup_steps,
            lr_scheduler_type="cosine",
            logging_steps=args.log_steps,
            save_steps=args.save_steps,
            eval_steps=args.eval_steps,
            eval_strategy="steps",
            save_strategy="steps",
            save_total_limit=args.save_total_limit,
            bf16=(args.precision == "bf16"),
            fp16=(args.precision == "fp16"),
            remove_unused_columns=False,
            report_to=["wandb"] if args.wandb else [],
            run_name=args.wandb_run_name or f"{out.name}_{time.strftime('%Y-%m-%d_%H:%M:%S')}",
            beta=args.beta,
            optim=args.optim,
            max_grad_norm=args.max_grad_norm,
            max_length=args.max_length,
            max_prompt_length=args.max_prompt_length,
            load_best_model_at_end=True,
            metric_for_best_model="eval_loss",
            greater_is_better=False,
        )
        if args.epochs is not None:
            dpo_kwargs["num_train_epochs"] = args.epochs
        dpo_config = DPOConfig(**dpo_kwargs)

        callbacks: List[TrainerCallback] = [
            StopOnSignalCallback(),
            QualEvalOnEvalCallback(
                out_dir=out,
                tokenizer=tok,
                fn_run_qual=run_qualitative_eval_chat,
                every_n_evals=1,
                max_new_tokens=128,
                system_prompt=None,
                cases=None,
                is_main_process_fn=is_main_process,
                gen_profiles=GEN_PROFILES,
            ),
            DPOMarginProbeCallback(
                out_dir=out,
                tok=tok,
                ref_model=ref_model,
                eval_ds=eval_ds,
                train_probe_ds=train_probe_ds,
                max_length=args.max_length,
                every_n_evals=args.probe_every_evals,
                n=args.probe_n,
                seed=args.probe_seed,
                is_main_process_fn=is_main_process,
                wandb_enabled=bool(args.wandb),
            )
        ]

        if args.early_stop_patience and args.early_stop_patience > 0:
            callbacks.append(
                EarlyStoppingCallback(
                    early_stopping_patience=args.early_stop_patience,
                    early_stopping_threshold=args.early_stop_threshold,
                )
            )

        trainer = DPOTrainer(
            model=model,
            ref_model=None,
            args=dpo_config,
            train_dataset=train_ds,
            eval_dataset=eval_ds,
            processing_class=tok,
            peft_config=peft_config,
            callbacks=callbacks,
        )

        print(f"[lora] targets={targets}", flush=True)

        # Resume logic (PEFT checkpoints only)
        resume_from = None
        if not args.restart:
            ckpt = _latest_checkpoint(out)
            if ckpt is not None and _is_peft_checkpoint(ckpt):
                resume_from = str(ckpt)
                print(f"[resume] {resume_from}", flush=True)

        trainer.train(resume_from_checkpoint=resume_from)

        # Save adapters
        adapters_dir = out / "final_lora_adapters"
        ensure_dir(adapters_dir)
        trainer.model.save_pretrained(str(adapters_dir))
        tok.save_pretrained(str(adapters_dir))

        if args.merge_at_end:
            merged = trainer.model.merge_and_unload()
            final_dir = out / "final_hf"
            ensure_dir(final_dir)
            merged.save_pretrained(str(final_dir), safe_serialization=True)
            tok.save_pretrained(str(final_dir))
            print(f"[done] final_hf -> {final_dir}", flush=True)
            print(f"[done] adapters -> {adapters_dir}", flush=True)
        else:
            print(f"[done] adapters -> {adapters_dir}", flush=True)
            print("[done] merge disabled; serve as base + adapters or merge later.", flush=True)

    finally:
        cleanup_distributed()


if __name__ == "__main__":
    main()
