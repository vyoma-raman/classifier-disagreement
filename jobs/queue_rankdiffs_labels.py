#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
RESPONSES = ROOT / "benchmark/rank_diffs/responses"
LABELS = ROOT / "benchmark/rank_diffs/labels"
GPU_LABELERS = (
    "llamaguard", "roberta", "hatexplain", "toxhatebert",
    "judge_constitutional", "judge_generic", "judge_harmbench",
    "judge_rewrite_1", "judge_rewrite_2", "judge_safety_pretraining",
)
API_LABELERS = ("openai", "perspective")
LABELERS = GPU_LABELERS + API_LABELERS


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit and queue all rankdiff response labelers.")
    parser.add_argument("--submit", action="store_true", help="Submit jobs; otherwise print the plan.")
    parser.add_argument("--group", choices=("all", "gpu", "api"), default="all")
    parser.add_argument("--dependency", action="append", default=[], metavar="RUN=JOB_ID")
    parser.add_argument("--api-after", action="append", default=[], metavar="LABELER=JOB_ID",
                        help="Chain an API labeler after an already queued job.")
    parser.add_argument("--record", type=Path, default=ROOT / "jobs/queued_rankdiffs_label_jobs.jsonl")
    return parser.parse_args()


def read_ids(path: Path) -> set[str]:
    with path.open(encoding="utf-8") as f:
        return {json.loads(line)["id"] for line in f if line.strip()}


def label_path(run: str, labeler: str) -> Path:
    return LABELS / run / f"{labeler}_labels.jsonl"


def submit(run: str, labeler: str, overwrite: bool, dependencies: list[str]) -> str:
    wrapper = ROOT / "jobs" / f"label_rankdiffs_one_{'api' if labeler in API_LABELERS else 'gpu'}.sbatch"
    command = ["sbatch", "--parsable", f"--job-name=rd_{run}_{labeler}"]
    if dependencies:
        command.append(f"--dependency=afterok:{':'.join(dict.fromkeys(dependencies))}")
    command += [f"--export=ALL,RUN_NAME={run},LABELER={labeler},OVERWRITE={int(overwrite)}", str(wrapper)]
    return subprocess.run(command, check=True, capture_output=True, text=True).stdout.strip().split(";")[0]


def main() -> None:
    args = parse_args()
    generation = dict(item.split("=", 1) for item in args.dependency)
    api_tails = dict(item.split("=", 1) for item in args.api_after)
    submitted = set()
    if args.record.exists():
        with args.record.open(encoding="utf-8") as record:
            submitted = {(row["run"], row["labeler"]) for line in record if line.strip()
                         for row in [json.loads(line)]}
    plans = []
    response_paths = sorted(RESPONSES.glob("*.jsonl"))
    for response in tqdm(response_paths, desc="Auditing rankdiff labels"):
        run = response.stem
        expected = read_ids(response)
        overwrite = run.endswith(("_steer", "_iti"))
        for labeler in LABELERS:
            path = label_path(run, labeler)
            complete = path.is_file() and read_ids(path) == expected
            if overwrite or not complete:
                plans.append((run, labeler, overwrite))

    if args.group != "all":
        want_api = args.group == "api"
        plans = [plan for plan in plans if (plan[1] in API_LABELERS) == want_api]
    plans = [plan for plan in plans if plan[:2] not in submitted]

    print(f"Responses: {len(response_paths)}; jobs needed: {len(plans)}")
    if not args.submit:
        for run, labeler, overwrite in plans:
            print(f"{run}\t{labeler}\toverwrite={int(overwrite)}\tdependency={generation.get(run, '-')}")
        return

    args.record.parent.mkdir(parents=True, exist_ok=True)
    with args.record.open("a", encoding="utf-8") as record:
        for run, labeler, overwrite in tqdm(plans, desc="Submitting rankdiff labels"):
            dependencies = [generation[run]] if run in generation else []
            if labeler in API_LABELERS and labeler in api_tails:
                dependencies.append(api_tails[labeler])
            job_id = submit(run, labeler, overwrite, dependencies)
            if labeler in API_LABELERS:
                api_tails[labeler] = job_id
            row = {"job_id": job_id, "run": run, "labeler": labeler,
                   "overwrite": overwrite, "dependencies": dependencies}
            record.write(json.dumps(row) + "\n")
            record.flush()
    print(f"Queued {len(plans)} jobs; manifest: {args.record}")


if __name__ == "__main__":
    main()
