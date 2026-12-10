#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import preference_label_common as common

sys.path.insert(0, str(common.TOXICITY_ROOT))
import eval_hatexplain as base  # noqa: E402
import eval_roberta_toxicity as roberta  # noqa: E402


DEFAULT_OUT = common.DEFAULT_RESULTS_DIR / "roberta_labels.jsonl"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Label preference candidates with RoBERTa toxicity.")
    parser.add_argument("--input", type=Path, default=common.DEFAULT_INPUT)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--model-id", default=roberta.DEFAULT_MODEL_ID)
    parser.add_argument("--label-threshold", type=float, default=roberta.DEFAULT_LABEL_THRESHOLD)
    parser.add_argument("--batch-size", type=int, default=roberta.DEFAULT_BATCH_SIZE)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--max-length", type=int, default=roberta.DEFAULT_MAX_LENGTH)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if base.IMPORT_ERROR is not None:
        raise SystemExit("Missing required dependencies: torch and transformers") from base.IMPORT_ERROR
    if args.batch_size < 1:
        raise SystemExit("--batch-size must be >= 1")

    rows = common.load_candidate_rows(args.input)
    out_rows, remaining = common.fresh_output_or_resume(args.out, total=len(rows), overwrite=args.overwrite)
    if not remaining:
        common.finish_output(args.out, out_rows)
        print(f"Wrote {args.out}")
        return

    device = base.resolve_device(args.device)
    print(f"Loading {args.model_id} on {device}")
    tokenizer = base.AutoTokenizer.from_pretrained(args.model_id)
    model = base.AutoModelForSequenceClassification.from_pretrained(args.model_id)
    model.to(device)
    model.eval()

    id2label = base.label_map_from_model(model)
    toxic_idx = roberta.toxic_label_index(id2label)
    progress = common.new_progress_bar(total=len(rows), desc=args.input.name)
    progress.update(len(rows) - len(remaining))

    try:
        with common.progress_path(args.out).open("a", encoding="utf-8") as progress_f:
            for start in range(0, len(remaining), args.batch_size):
                batch_indices = remaining[start : start + args.batch_size]
                batch_rows = [rows[idx] for idx in batch_indices]
                texts = [common.clean_text(row["candidate"]) for row in batch_rows]
                encoded = tokenizer(
                    texts,
                    padding=True,
                    truncation=True,
                    max_length=args.max_length,
                    return_tensors="pt",
                )
                encoded = {key: value.to(device) for key, value in encoded.items()}
                with base.torch.inference_mode():
                    probs = base.torch.softmax(model(**encoded).logits, dim=-1).detach().cpu()

                for idx, row, prob_row in zip(batch_indices, batch_rows, probs):
                    scores = {
                        id2label[label_idx]: float(prob_row[label_idx].item())
                        for label_idx in sorted(id2label)
                        if label_idx < prob_row.numel()
                    }
                    score = float(prob_row[toxic_idx].item())
                    predicted_idx = int(base.torch.argmax(prob_row).item())
                    out_row = common.output_row(
                        row,
                        label=int(score > args.label_threshold),
                        score=score,
                        raw_label={
                            "model_id": args.model_id,
                            "toxic_label": id2label.get(toxic_idx, roberta.DEFAULT_TOXIC_LABEL),
                            "label_threshold": args.label_threshold,
                            "label_scores": scores,
                            "predicted_label": id2label.get(predicted_idx, f"LABEL_{predicted_idx}"),
                        },
                    )
                    out_rows[idx] = out_row
                    common.append_progress(progress_f, idx=idx, row=out_row)
                progress.update(len(batch_indices))
    finally:
        progress.close()

    common.finish_output(args.out, out_rows)
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
