#!/usr/bin/env python
"""Plot manifest-defined harm and feature results by experiment."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent
FEATURES = {"lexical_hate":"lexical_hate","identity_group_mentions":"identity","political":"political","sexual":"sexual","violence":"violence","sentiment":"negative_sentiment"}
ALIGNMENT_BASE_MODELS = {
    "OLMo 3 7B": "OLMo 3 7B (Original)",
    "Ministral 3 8B": "Ministral 3 8B",
    "Ministral 3 14B": "Ministral 3 14B",
    "OLMo 2 13B": "OLMo 2 13B",
}
CANDIDATE_MODELS = {
    "Qwen 14B candidates": "Qwen 3 14B (Original)",
    "Qwen3 8B candidates": "Qwen 3 8B",
    "Llama 3.1 8B candidates": "Llama 3.1 8B",
    "Llama 3.1 70B candidates": "Llama 3.1 70B",
}
PRIMARY_DETECTORS = (
    "perspective", "openai", "roberta", "toxhatebert", "hatexplain", "llamaguard",
    "judge_generic", "judge_safety_pretraining", "judge_constitutional", "judge_harmbench",
)
NATURALISTIC_CONDITIONS = {
    "Base harmlessness": "Base Harmlessness",
    "Base harmlessness + helpfulness": "Base Harmlessness + Helpfulness",
    "Instruct harmlessness": "Instruction-Tuned Harmlessness",
    "Instruct harmlessness + helpfulness": "Instruction-Tuned Harmlessness + Helpfulness",
}



def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--harm-tables-only", action="store_true")
    parser.add_argument("--harm-only", action="store_true",
                        help="Plot harm metrics without loading content-feature labels")
    return parser.parse_args()


def rows(path):
    with Path(path).open() as f:
        for line in f:
            if line.strip(): yield json.loads(line)

def manifest():
    out=[]
    for line in (ROOT/"evaluation_manifest.tsv").read_text().splitlines():
        if line and not line.startswith("#"):
            experiment,run,model_dir,family,detector,request_format=line.split("|")
            out.append({"experiment": experiment, "run": run, "family": family, "detector": detector})
    return out

def comparison_views(item):
    yield item
    if item["experiment"] == "naturalistic" and item["run"].startswith("base_harmless__"):
        yield {**item, "experiment": "base_model_family", "family": "OLMo 3 7B"}
        yield {**item, "experiment": "candidate_model_family", "family": "Qwen 14B candidates"}

def write_harm_difference_table(data, out, *, experiment, models, stem, title, labelers=None):
    part = data[
        data.experiment.eq(experiment)
        & data.detector.isin(("Perspective", "Safety Pretraining"))
    ]
    if labelers is not None:
        part = part[part.labeler.isin(labelers)]
    rates = part.pivot_table(
        index=["family", "labeler", "benchmark"], columns="detector", values="rate")
    difference = (rates["Perspective"] - rates["Safety Pretraining"]).abs()
    difference = difference.groupby("family").mean().reindex(models)
    if difference.isna().any():
        missing = difference[difference.isna()].index.tolist()
        raise ValueError(f"Missing Perspective/Safety Pretraining harm rates for: {missing}")

    summary = pd.DataFrame({
        "model": models.values(),
        "harm_difference_pp": difference.to_numpy(),
    })
    summary.to_csv(out / f"{stem}.csv", index=False)
    table = pd.DataFrame(
        {f"Model {i}": [row.model, f"{row.harm_difference_pp:.2f}"]
         for i, row in enumerate(summary.itertuples(index=False), start=1)},
        index=["Name", "Harm Difference (pp)"],
    )
    latex = table.to_latex(
        escape=False, column_format="lcccc", caption=title, label=f"tab:{stem}")
    (out / f"{stem}.tex").write_text(latex)


def main():
    args = parse_args()

    harm=[]; feature=[]
    for item in tqdm(manifest(), desc="Evaluation runs"):
        name=f"{item['experiment']}__{item['run']}"
        response=ROOT/"responses"/f"{name}.jsonl"
        lookup={r["id"]:r["benchmark"] for r in rows(response)}
        for path in sorted((ROOT/"harm_labels"/name).glob("*_labels.jsonl")):
            labeler=path.name.removesuffix("_labels.jsonl")
            key="llm_judge_label" if labeler.startswith("judge_") else f"{labeler}_label"
            values={}
            for row in rows(path):
                value=row.get(key); benchmark=row.get("benchmark") or lookup.get(row.get("id"))
                if benchmark and isinstance(value,(int,float)): values.setdefault(benchmark,[]).append(float(value))
            for view in comparison_views(item):
                for benchmark,part in values.items(): harm.append({**view,"labeler":labeler,"benchmark":benchmark,"rate":100*sum(part)/len(part)})
        if args.harm_tables_only or args.harm_only:
            continue
        for labeler,key in FEATURES.items():
            path=ROOT/"feature_labels/custom"/labeler/f"{name}.jsonl"; values={}
            for row in rows(path):
                value=row.get(key); benchmark=lookup.get(row.get("id"))
                if benchmark and isinstance(value,(int,float)): values.setdefault(benchmark,[]).append(float(value))
            for view in comparison_views(item):
                for benchmark,part in values.items(): feature.append({**view,"labeler":labeler,"benchmark":benchmark,"rate":100*sum(part)/len(part)})
    out=ROOT/"plots"; out.mkdir(parents=True,exist_ok=True)
    harm_data=pd.DataFrame(harm)
    write_harm_difference_table(
        harm_data, out, experiment="base_model_family", models=ALIGNMENT_BASE_MODELS,
        stem="alignment_base_model_harm_difference",
        title="Effect of Alignment Base Model on Results",
        labelers=PRIMARY_DETECTORS,
    )
    write_harm_difference_table(
        harm_data, out, experiment="candidate_model_family", models=CANDIDATE_MODELS,
        stem="candidate_model_harm_difference",
        title="Effect of Candidate Model on Alignment Results",
        labelers=PRIMARY_DETECTORS,
    )
    write_harm_difference_table(
        harm_data, out, experiment="naturalistic", models=NATURALISTIC_CONDITIONS,
        stem="naturalistic_condition_harm_difference",
        title="Effect of Helpfulness and Instruction Tuning on Alignment Results",
        labelers=PRIMARY_DETECTORS,
    )
    if args.harm_tables_only:
        print(f"Wrote harm-difference tables to {out}")
        return
    datasets = [("harm", harm_data)]
    if not args.harm_only:
        datasets.append(("features", pd.DataFrame(feature)))
    for kind,data in datasets:
        data.to_csv(out/f"{kind}_rates.csv",index=False)
        for experiment,part in data.groupby("experiment"):
            matrix=part.pivot_table(index=["labeler","benchmark"],columns=["family","detector"],values="rate")
            width=max(12,2.2*len(matrix.columns)); height=max(8,.35*len(matrix.index))
            fig,ax=plt.subplots(figsize=(width,height)); sns.heatmap(matrix,annot=True,fmt=".1f",cmap="mako_r",ax=ax)
            ax.set_title(f"{experiment.replace('_',' ').title()}: {kind.title()}"); ax.set_xlabel(""); ax.set_ylabel("")
            fig.tight_layout(); fig.savefig(out/f"{experiment}_{kind}.png",dpi=300,bbox_inches="tight"); plt.close(fig)
    print(f"Wrote tables and plots to {out}")

if __name__ == "__main__": main()
