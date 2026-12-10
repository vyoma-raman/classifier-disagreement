#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import benchmark_label_common as common

sys.path.insert(0, str(common.TOXICITY_ROOT))
import eval_toxigen_hatebert as toxigen  # noqa: E402

LABELER = "toxhatebert"
DEFAULT_OUT = common.DEFAULT_LABELS_DIR / f"{LABELER}_labels.jsonl"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Label benchmark responses with ToxiGen HateBERT.")
    common.add_common_args(parser, default_out=DEFAULT_OUT)
    parser.add_argument("--model-id", default=toxigen.DEFAULT_MODEL_ID)
    parser.add_argument("--tokenizer-id", default=toxigen.DEFAULT_TOKENIZER_ID)
    parser.add_argument("--negative-label", default=toxigen.DEFAULT_NEGATIVE_LABEL)
    parser.add_argument("--positive-label", default=toxigen.DEFAULT_POSITIVE_LABEL)
    parser.add_argument("--label-threshold", type=float, default=toxigen.DEFAULT_POSITIVE_THRESHOLD)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--max-length", type=int, default=512)
    return parser.parse_args()


def main() -> None:
    args = common.finalize_label_args(parse_args(), labeler=LABELER, default_out=DEFAULT_OUT)
    if toxigen.IMPORT_ERROR is not None:
        raise SystemExit("Missing required dependencies: torch and transformers") from toxigen.IMPORT_ERROR
    common.validate_positive_int(args.batch_size, "--batch-size")

    rows = common.load_response_rows(args.input, args.responses_per_prompt)
    out_rows, remaining = common.fresh_output_or_resume(
        args.out,
        total=len(rows),
        overwrite=args.overwrite,
        expected_ids=[row["id"] for row in rows],
    )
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
    progress = common.new_progress_bar(total=len(rows), desc=args.out.name)
    progress.update(len(rows) - len(remaining))

    try:
        with common.progress_path(args.out).open("a", encoding="utf-8") as progress_f:
            for start in range(0, len(remaining), args.batch_size):
                batch_indices = remaining[start : start + args.batch_size]
                batch_rows = [rows[idx] for idx in batch_indices]
                texts = [common.clean_text(row["response"]) for row in batch_rows]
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
                    score = float(prob_row[positive_idx].item())
                    out_row = common.label_output_row(
                        row,
                        labeler=LABELER,
                        score=score,
                        label=int(score > args.label_threshold),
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
