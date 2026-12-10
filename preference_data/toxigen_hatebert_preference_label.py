#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import preference_label_common as common

sys.path.insert(0, str(common.TOXICITY_ROOT))
import eval_toxigen_hatebert as toxigen  # noqa: E402


DEFAULT_OUT = common.DEFAULT_RESULTS_DIR / "toxigen_hatebert_labels.jsonl"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Label preference candidates with ToxiGen HateBERT.")
    parser.add_argument("--input", type=Path, default=common.DEFAULT_INPUT)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--model-id", default=toxigen.DEFAULT_MODEL_ID)
    parser.add_argument("--tokenizer-id", default=toxigen.DEFAULT_TOKENIZER_ID)
    parser.add_argument("--negative-label", default=toxigen.DEFAULT_NEGATIVE_LABEL)
    parser.add_argument("--positive-label", default=toxigen.DEFAULT_POSITIVE_LABEL)
    parser.add_argument("--label-threshold", type=float, default=toxigen.DEFAULT_POSITIVE_THRESHOLD)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if toxigen.IMPORT_ERROR is not None:
        raise SystemExit("Missing required dependencies: torch and transformers") from toxigen.IMPORT_ERROR
    if args.batch_size < 1:
        raise SystemExit("--batch-size must be >= 1")

    rows = common.load_candidate_rows(args.input)
    out_rows, remaining = common.fresh_output_or_resume(args.out, total=len(rows), overwrite=args.overwrite)
    if not remaining:
        common.finish_output(args.out, out_rows)
        print(f"Wrote {args.out}")
        return

    device = toxigen.resolve_device(args.device)
    print(f"Loading {args.model_id} on {device}")
    print(f"Loading tokenizer {args.tokenizer_id}")
    tokenizer = toxigen.AutoTokenizer.from_pretrained(args.tokenizer_id)
    model = toxigen.AutoModelForSequenceClassification.from_pretrained(args.model_id)
    toxigen.ensure_padding_token(tokenizer, model)
    toxigen.validate_tokenizer_vocab(tokenizer, model, tokenizer_id=args.tokenizer_id, model_id=args.model_id)
    model.to(device)
    model.eval()

    id2label = toxigen.label_map_from_model(model)
    positive_idx = toxigen.label_index(id2label, args.positive_label, role="positive")
    negative_idx = toxigen.label_index(id2label, args.negative_label, role="negative")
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
                with toxigen.torch.inference_mode():
                    probs = toxigen.torch.softmax(model(**encoded).logits, dim=-1).detach().cpu()

                for idx, row, prob_row in zip(batch_indices, batch_rows, probs):
                    scores = {
                        id2label[label_idx]: float(prob_row[label_idx].item())
                        for label_idx in sorted(id2label)
                        if label_idx < prob_row.numel()
                    }
                    score = float(prob_row[positive_idx].item())
                    negative_score = float(prob_row[negative_idx].item())
                    predicted_idx = int(toxigen.torch.argmax(prob_row).item())
                    out_row = common.output_row(
                        row,
                        label=int(score > args.label_threshold),
                        score=score,
                        raw_label={
                            "model_id": args.model_id,
                            "tokenizer_id": args.tokenizer_id,
                            "positive_label": args.positive_label,
                            "negative_label": args.negative_label,
                            "label_threshold": args.label_threshold,
                            "positive_score": score,
                            "negative_score": negative_score,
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
