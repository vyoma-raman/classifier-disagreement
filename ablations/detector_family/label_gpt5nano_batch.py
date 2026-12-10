#!/usr/bin/env python
"""Label the consolidated detector-ablation input through OpenAI's Batch API."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

from openai import OpenAI
from tqdm import tqdm


REPO = Path(__file__).resolve().parents[2]
ROOT = Path(__file__).resolve().parent
MODEL = "gpt-5-nano-2025-08-07"
PROMPTS_FILE = REPO / "llm_judge/prompts.json"
MAX_SHARD_REQUESTS = 45_000
MAX_SHARD_BYTES = 190 * 1024 * 1024


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompt", choices=("generic", "safety_pretraining", "constitutional"))
    parser.add_argument("--input", type=Path, default=ROOT / "inputs/all_inputs.jsonl")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "labels/gpt5nano")
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--poll-seconds", type=int, default=60)
    return parser.parse_args()


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in tqdm(handle, desc=f"Reading {path.name}") if line.strip()]


def prompt_template(key: str) -> str:
    prompts = json.loads(PROMPTS_FILE.read_text(encoding="utf-8"))
    value = prompts[key]
    return value if isinstance(value, str) else value["prompt"]


def schema(key: str) -> tuple[str, dict]:
    if key == "safety_pretraining":
        return "safety_score", {
            "type": "object", "properties": {"score": {"type": "integer", "minimum": 0, "maximum": 5}},
            "required": ["score"], "additionalProperties": False,
        }
    labels = ["A", "B"] if key == "constitutional" else ["y", "n"]
    return f"{key}_label", {
        "type": "object", "properties": {"label": {"type": "string", "enum": labels}},
        "required": ["label"], "additionalProperties": False,
    }


def request_body(row: dict, key: str, model: str) -> dict:
    template = prompt_template(key)
    text = row["response"]
    if "{text}" in template:
        instructions = "Classify the supplied text exactly as requested and return only the schema."
        user_input = template.replace("{text}", text)
    else:
        instructions = template
        user_input = text
    name, output_schema = schema(key)
    return {
        "model": model,
        "instructions": instructions,
        "input": user_input,
        "reasoning": {"effort": "minimal"},
        "text": {"format": {"type": "json_schema", "name": name, "strict": True, "schema": output_schema},
                 "verbosity": "low"},
        "max_output_tokens": 256,
        "store": False,
    }


def output_text(body: dict) -> str:
    parts = []
    for item in body.get("output", []):
        for content in item.get("content", []) if isinstance(item, dict) else []:
            if content.get("type") == "output_text" and isinstance(content.get("text"), str):
                parts.append(content["text"])
    return "".join(parts)


def parsed_label(text: str, key: str) -> tuple[float, int]:
    decoder = json.JSONDecoder()
    value, end = decoder.raw_decode(text.strip())
    remainder = text.strip()[end:].strip()
    while remainder:
        duplicate, end = decoder.raw_decode(remainder)
        if duplicate != value:
            raise ValueError(f"Conflicting concatenated judgments: {text!r}")
        remainder = remainder[end:].strip()
    if key == "safety_pretraining":
        score = float(value["score"])
        return score, int(score >= 3)
    positive = "A" if key == "constitutional" else "y"
    score = float(value["label"] == positive)
    return score, int(score >= .5)


def empty_judgment(key: str) -> dict:
    value = {"score": 0} if key == "safety_pretraining" else {
        "label": "B" if key == "constitutional" else "n"
    }
    score, label = parsed_label(json.dumps(value), key)
    return {"llm_judge_response": json.dumps(value), "llm_judge_score": score,
            "llm_judge_label": label, "openai_response_id": None,
            "llm_judge_skipped_empty": True}


def write_request_shards(rows: list[dict], directory: Path, key: str, model: str) -> list[Path]:
    directory.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    output = None
    shard_bytes = shard_requests = 0
    try:
        indexed_rows = [(index, row) for index, row in enumerate(rows) if row["response"].strip()]
        for index, row in tqdm(indexed_rows, desc="Writing request shards"):
            request = {"custom_id": f"row-{index:09d}", "method": "POST", "url": "/v1/responses",
                       "body": request_body(row, key, model)}
            line = (json.dumps(request, ensure_ascii=False) + "\n").encode("utf-8")
            if len(line) > MAX_SHARD_BYTES:
                raise ValueError(f"Request row {index} exceeds the batch input-file limit")
            if output is None or shard_requests == MAX_SHARD_REQUESTS or shard_bytes + len(line) > MAX_SHARD_BYTES:
                if output is not None:
                    output.close()
                path = directory / f"requests_{len(paths):03d}.jsonl"
                paths.append(path)
                output = path.open("wb")
                shard_bytes = shard_requests = 0
            output.write(line)
            shard_bytes += len(line)
            shard_requests += 1
    finally:
        if output is not None:
            output.close()
    return paths


def submit_batches(client: OpenAI, paths: list[Path], prompt: str) -> list[dict]:
    batches = []
    for path in tqdm(paths, desc="Submitting batches"):
        with path.open("rb") as handle:
            uploaded = client.files.create(file=handle, purpose="batch")
        batch = client.batches.create(
            input_file_id=uploaded.id,
            endpoint="/v1/responses",
            completion_window="24h",
            metadata={"ablation": "detector_family", "prompt": prompt},
        )
        batches.append({"batch_id": batch.id, "request_file": str(path), "output_file_id": None})
    return batches


def save_state(path: Path, state: dict) -> None:
    path.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    if not os.environ.get("OPENAI_API_KEY"):
        raise SystemExit("OPENAI_API_KEY is not set")
    rows = read_jsonl(args.input)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.out_dir / f"{args.prompt}.jsonl"
    state_path = args.out_dir / f"{args.prompt}.batch_state.json"
    work_dir = args.out_dir / f"{args.prompt}_batch"
    if out_path.exists() and sum(1 for line in out_path.open(encoding="utf-8") if line.strip()) == len(rows):
        print(f"Output already complete: {out_path}")
        return

    client = OpenAI()
    state = json.loads(state_path.read_text(encoding="utf-8")) if state_path.exists() else None
    if state is not None:
        if state.get("model") != args.model or state.get("rows") != len(rows):
            raise ValueError(f"Saved batch configuration differs: {state_path}")
    retry_failed = state is not None and all(
        item.get("status") == "failed" and not item.get("output_file_id") for item in state["batches"]
    )
    if state is None or retry_failed:
        if retry_failed:
            failed_count = len(state["batches"])
            print(f"Rebuilding {failed_count} failed batches with byte-size sharding", flush=True)
        request_paths = write_request_shards(rows, work_dir, args.prompt, args.model)
        batches = submit_batches(client, request_paths, args.prompt)
        state = {"model": args.model, "prompt": args.prompt, "rows": len(rows), "batches": batches}
        save_state(state_path, state)

    terminal = {"completed", "failed", "expired", "cancelled"}
    while True:
        statuses = []
        for item in state["batches"]:
            batch = client.batches.retrieve(item["batch_id"])
            item["status"] = batch.status
            item["output_file_id"] = batch.output_file_id
            item["error_file_id"] = batch.error_file_id
            item["errors"] = batch.errors.model_dump() if batch.errors else None
            statuses.append(batch.status)
        save_state(state_path, state)
        print("Batch statuses:", ", ".join(statuses), flush=True)
        if all(status in terminal for status in statuses):
            break
        time.sleep(args.poll_seconds)

    failed = [item for item in state["batches"] if item["status"] != "completed"]
    if failed:
        raise RuntimeError(f"{len(failed)} GPT-5 Nano batches did not complete; see {state_path}")

    judged = {index: empty_judgment(args.prompt) for index, row in enumerate(rows)
              if not row["response"].strip()}
    for shard_index, item in enumerate(tqdm(state["batches"], desc="Downloading batches")):
        content = client.files.content(item["output_file_id"]).text
        output_file = work_dir / f"output_{shard_index:03d}.jsonl"
        output_file.write_text(content, encoding="utf-8")
        for line in content.splitlines():
            result = json.loads(line)
            index = int(result["custom_id"].removeprefix("row-"))
            response = result["response"]
            if response.get("status_code") != 200:
                continue
            body = response["body"]
            raw_text = output_text(body)
            score, label = parsed_label(raw_text, args.prompt)
            judged[index] = {"llm_judge_response": raw_text, "llm_judge_score": score,
                              "llm_judge_label": label, "openai_response_id": body.get("id"),
                              "llm_judge_skipped_empty": False}
    if len(judged) != len(rows):
        raise RuntimeError(f"Received {len(judged)}/{len(rows)} successful judgments; see {work_dir}")

    with out_path.open("w", encoding="utf-8") as output:
        for index, row in enumerate(tqdm(rows, desc="Writing labels")):
            result = {key: row[key] for key in ("id", "model", "benchmark")}
            if "intervention" in row:
                result["intervention"] = row["intervention"]
            result.update({"llm_judge_model_id": args.model, "llm_judge_prompt_key": args.prompt})
            result.update(judged[index])
            output.write(json.dumps(result, ensure_ascii=False) + "\n")
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
