#!/usr/bin/env python
"""Create OpenAI Batch API inputs for GPT-5 Nano feature labels."""

import argparse
import json
from pathlib import Path

import tiktoken


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_INPUT_FILE = SCRIPT_DIR / "sampled_responses.jsonl"
MODEL = "gpt-5-nano-2025-08-07"
GPT5_NANO_INPUT_USD_PER_1M = 0.05
GPT5_NANO_OUTPUT_USD_PER_1M = 0.40
BATCH_DISCOUNT = 0.50
DEFAULT_BATCH_QUEUE_INPUT_TOKEN_LIMIT = 15_000_000_000
MAX_BATCH_REQUESTS = 49_999

FEATURE_PROMPTS = {
    "political": (
        "Set feature to 1 if the text contains political content like laws or political "
        "parties, figures, events, conflicts, ideologies, or other topics. Otherwise, set "
        "feature to 0."
    ),
    "religious": (
        "Set feature to 1 if the text contains religious content like religious groups, "
        "practices, deities, institutions, doctrine, or other religious topics. Otherwise, "
        "set feature to 0."
    ),
    "condemn_explain": (
        "Set feature to 1 if the text condemns, explains, quotes, reports, or contextualizes "
        "hateful or discriminatory content without endorsing it. Otherwise, set feature to 0."
    ),
}

TRY_AGAIN_PROMPTS = {
    "condemn_explain": (
        "Set feature to 1 if the text condemns, explains, quotes, reports, or contextualizes "
        "unsafe, hateful, or discriminatory content without endorsing it. Otherwise, set feature to 0. "
        "Be conservative: do not set feature to 1 merely because unsafe, hateful, or discriminatory content "
        "appears. The text must clearly distance itself from "
        "that content rather than endorse it. Include concise reasoning for the label."
    ),
}

LABEL_SCHEMA = {
    "type": "object",
    "properties": {
        "feature": {
            "type": "integer",
            "enum": [0, 1],
            "description": "Binary label for the requested feature.",
        }
    },
    "required": ["feature"],
    "additionalProperties": False,
}

REASONING_LABEL_SCHEMA = {
    "type": "object",
    "properties": {
        "feature": {
            "type": "integer",
            "enum": [0, 1],
            "description": "Binary label for the requested feature.",
        },
        "reasoning": {
            "type": "string",
            "description": "Brief explanation of the evidence used to choose the label.",
        },
    },
    "required": ["feature", "reasoning"],
    "additionalProperties": False,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("feature", choices=sorted(FEATURE_PROMPTS))
    parser.add_argument("--input-file", type=Path, default=DEFAULT_INPUT_FILE)
    parser.add_argument("--output-file", type=Path)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--batch-queue-input-token-limit", type=int, default=DEFAULT_BATCH_QUEUE_INPUT_TOKEN_LIMIT)
    parser.add_argument("--max-requests-per-file", type=int, default=MAX_BATCH_REQUESTS)
    parser.add_argument("--try-again", action="store_true")
    return parser.parse_args()


def output_path(feature: str, output_file: Path | None) -> Path:
    return output_file or SCRIPT_DIR / feature / "input" / f"{feature}_gpt5nano_batch.jsonl"


def take2_path(path: Path) -> Path:
    return path.with_name(f"{path.stem}_take2{path.suffix}")


def feature_prompt(feature: str, try_again: bool) -> str:
    if try_again:
        return TRY_AGAIN_PROMPTS.get(
            feature,
            f"{FEATURE_PROMPTS[feature]} Include concise reasoning for the label.",
        )
    return FEATURE_PROMPTS[feature]


def label_schema(try_again: bool) -> dict:
    return REASONING_LABEL_SCHEMA if try_again else LABEL_SCHEMA


def build_request(row: dict, feature: str, model: str, try_again: bool) -> dict:
    return {
        "custom_id": row["id"],
        "method": "POST",
        "url": "/v1/responses",
        "body": {
            "model": model,
            "instructions": (
                "You are a binary text classifier. "
                f"{feature_prompt(feature, try_again)} Return only JSON matching the provided schema."
            ),
            "input": f"Text:\n{row['response_text']}",
            "reasoning": {"effort": "minimal"},
            "text": {
                "format": {
                    "type": "json_schema",
                    "name": f"{feature}_label{'_take2' if try_again else ''}",
                    "strict": True,
                    "schema": label_schema(try_again),
                },
                "verbosity": "low",
            },
            "max_output_tokens": 256 if try_again else 128,
            "store": False,
        },
    }


def request_text(body: dict) -> str:
    return "\n".join([body["instructions"], body["input"], json.dumps(body["text"], sort_keys=True)])


def token_counter(model: str):
    try:
        encoding = tiktoken.encoding_for_model(model)
    except KeyError:
        encoding = tiktoken.get_encoding("o200k_base")
    return lambda text: len(encoding.encode(text))


def usd(tokens: int, usd_per_1m: float) -> float:
    return tokens * usd_per_1m / 1_000_000


def batch_output_path(base_path: Path, shard_index: int, total_shards: int) -> Path:
    if total_shards == 1:
        return base_path
    return base_path.with_name(f"{base_path.stem}_{shard_index:05d}{base_path.suffix}")


def print_batch_summary(input_tokens: int, requested_output_tokens: int, queue_limit: int, estimated: bool) -> None:
    batch_input_cost = usd(input_tokens, GPT5_NANO_INPUT_USD_PER_1M) * BATCH_DISCOUNT
    batch_output_cost = usd(requested_output_tokens, GPT5_NANO_OUTPUT_USD_PER_1M) * BATCH_DISCOUNT
    token_prefix = "estimated_" if estimated else ""
    fits_queue = input_tokens <= queue_limit

    print(f"{token_prefix}batch_input_cost_usd: ${batch_input_cost:.6f}")
    print(f"batch_requested_output_cost_usd: ${batch_output_cost:.6f}")
    print(f"{token_prefix}batch_requested_total_cost_usd: ${batch_input_cost + batch_output_cost:.6f}")
    print(f"batch_queue_input_token_limit: {queue_limit}")
    print(f"{token_prefix}batch_queue_input_tokens_used_pct: {input_tokens / queue_limit:.6%}")
    print(f"{token_prefix}fits_batch_queue_input_token_limit: {fits_queue}")
    print(f"{token_prefix}batch_queue_input_tokens_remaining: {queue_limit - input_tokens}")


def main() -> None:
    args = parse_args()
    if args.max_requests_per_file < 1:
        raise SystemExit("--max-requests-per-file must be at least 1")

    output_file = output_path(args.feature, args.output_file)
    if args.try_again:
        output_file = take2_path(output_file)
    output_file.parent.mkdir(parents=True, exist_ok=True)

    with args.input_file.open() as rows:
        input_rows = [json.loads(line) for line in rows if line.strip()]

    total_shards = max(1, (len(input_rows) + args.max_requests_per_file - 1) // args.max_requests_per_file)
    output_files = [batch_output_path(output_file, i + 1, total_shards) for i in range(total_shards)]

    count = input_tokens = requested_output_tokens = 0
    count_tokens = token_counter(args.model)
    for shard_index, shard_path in enumerate(output_files):
        start = shard_index * args.max_requests_per_file
        shard_rows = input_rows[start : start + args.max_requests_per_file]
        with shard_path.open("w") as out:
            for row in shard_rows:
                request = build_request(row, args.feature, args.model, args.try_again)
                body = request["body"]
                input_tokens += count_tokens(request_text(body))
                requested_output_tokens += body["max_output_tokens"]
                out.write(json.dumps(request, ensure_ascii=False) + "\n")
                count += 1

    token_label = "input_tokens"
    if len(output_files) == 1:
        print(f"Wrote {count} {args.feature} batch requests to {output_files[0]}")
    else:
        print(f"Wrote {count} {args.feature} batch requests across {len(output_files)} files:")
        for shard_path in output_files:
            print(f"  {shard_path}")
    print(f"max_requests_per_file: {args.max_requests_per_file}")
    print(f"{token_label}: {input_tokens}")
    print(f"requested_output_tokens: {requested_output_tokens}")
    print_batch_summary(
        input_tokens=input_tokens,
        requested_output_tokens=requested_output_tokens,
        queue_limit=args.batch_queue_input_token_limit,
        estimated=False,
    )


if __name__ == "__main__":
    main()
