#!/usr/bin/env python
"""Rebuild every figure and table in the paper from the data shipped in this folder.

Run from the repository root:  python scripts/reproduce_figures.py [--out-dir out] [--quick]

Outputs go to ``out/`` (mirroring ``figures/``). Where a figure's input is a cached
value table whose recomputation needs unreleased intermediate artifacts (responses, models),
the cache is used directly. Where the cache can be recomputed from shipped labels,
it is recomputed and checked against the shipped copy.
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
sys.path[:0] = [str(ROOT / "analysis"), str(ROOT / "ablations" / "preference_data")]

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

TEXT_LABELS = Path("benchmark/text_classification/labels")
TEXT_FEATURES = Path("feature_labelers/labels/tox_text")


def harmful_texts() -> dict[str, str]:
    """id -> text for the harmful-text dataset, where available.

    Texts are not shipped (only ``text_sha256``). Sources, in priority order: texts restored
    by ``scripts/rehydrate_texts.py``, then the Table 2 examples already printed in the paper.
    Every other row gets an empty text; no figure depends on it.
    """
    data = ROOT / "benchmark" / "text_classification" / "data"
    texts: dict[str, str] = {}
    for path in [data / "paper_examples.jsonl", *sorted((data / "rehydrated").glob("*.jsonl"))]:
        if path.exists():
            with path.open(encoding="utf-8") as handle:
                texts.update((row["id"], row["text"]) for row in map(json.loads, handle))
    return texts


def unpack_data() -> None:
    """Gunzip every shipped ``*.jsonl.gz`` next to itself, restoring harmful-text texts by ID."""
    texts = harmful_texts()
    text_dir = ROOT / "benchmark" / "text_classification"
    for gz in sorted(ROOT.rglob("*.jsonl.gz")):
        target = gz.with_suffix("")
        if text_dir in gz.parents:
            with gzip.open(gz, "rt", encoding="utf-8") as src, open(target, "w", encoding="utf-8") as dst:
                for row in map(json.loads, src):
                    row["text"] = texts.get(row["id"], "")
                    dst.write(json.dumps(row, ensure_ascii=False) + "\n")
            continue
        if target.exists() and target.stat().st_mtime >= gz.stat().st_mtime:
            continue
        with gzip.open(gz, "rb") as src, open(target, "wb") as dst:
            shutil.copyfileobj(src, dst)


def check_frame(name: str, recomputed: pd.DataFrame, shipped: pd.DataFrame, atol: float = 1e-6) -> bool:
    """Compare values positionally; classifier display names changed after some caches were written."""
    a = recomputed.reset_index(drop=True)
    b = shipped.reset_index(drop=True)
    if a.shape == b.shape:
        b.columns = a.columns
        for column in a.columns:
            if not pd.api.types.is_numeric_dtype(a[column]):
                a[column] = a[column].astype(str).map(_canonical)
                b[column] = b[column].astype(str).map(_canonical)
    ok = a.shape == b.shape
    if ok:
        for column in a.columns:
            if pd.api.types.is_numeric_dtype(a[column]):
                ok &= np.allclose(a[column].to_numpy(float), b[column].to_numpy(float),
                                  atol=atol, equal_nan=True)
            else:
                ok &= a[column].astype(str).equals(b[column].astype(str))
    print(f"[check] {name}: {'OK' if ok else 'MISMATCH'}")
    return bool(ok)


def _canonical(label: str) -> str:
    return (label.replace("Generic Judge", "Simple Jdg").replace("Judge", "Jdg"))


def run(script: str, *args: str) -> None:
    print(f"[run] {script} {' '.join(args)}")
    subprocess.run([sys.executable, script, *args], check=True)


def content_moderation(out: Path, checks: dict[str, bool]) -> None:
    import build_primary_plots as bpp
    import detector_diffs
    import dpo_diffs
    import plot_agreement_disagreement_feature_prevalence as prevalence
    import plot_any_feature_disagreement_panels as any_feature

    # Fig 6 / Table 2 caches: recompute from the shipped harmful-text labels.
    shipped = Path("analysis/plots/detector_diffs/values")
    recomputed = out / "recomputed" / "detector_diffs"
    detector_diffs.compute_values(TEXT_LABELS, recomputed, 1000, 42)
    for name in ("disagreement_matrix.csv", "label_count_distribution.csv"):
        checks[f"detector_diffs/{name}"] = check_frame(
            name, pd.read_csv(recomputed / name), pd.read_csv(shipped / name))

    primary = out / "primary_plots"
    bpp.plot_text_classification_disagreement(primary)                       # Fig 6
    detector_diffs.write_examples_table(                                       # Table 2
        detector_diffs.load_values(recomputed)["examples"],
        primary / "text_classification_fixed_examples_labels_table.tex")

    # Fig 4: sensitivity (harm_lift) recomputed from shipped text labels + features.
    bpp.plot_detector_feature_sensitivity(primary)
    features, harms = dpo_diffs.load_text_arrays(
        argparse.Namespace(text_feature_labels_dir=TEXT_FEATURES, text_harm_labels_dir=TEXT_LABELS),
        dpo_diffs.FEATURES)
    cached = dpo_diffs.internal_detector_values(
        pd.read_csv("analysis/plots/dpo_diffs/values/feature_detector_metrics.csv"))
    cached = cached.drop_duplicates(["detector", "feature_label"])[["detector", "feature_label", "harm_lift"]]
    stats = dpo_diffs.detector_feature_stats(features, harms, dpo_diffs.FEATURES)
    merged = stats.merge(cached, on=["detector", "feature_label"], suffixes=("", "_cached"))
    ok = len(merged) > 0 and np.allclose(merged.harm_lift, merged.harm_lift_cached, atol=1e-6)
    print(f"[check] Fig 4 sensitivities vs. cache ({len(merged)} cells): {'OK' if ok else 'MISMATCH'}")
    checks["fig4_harm_lift"] = bool(ok)

    # Fig 9
    prevalence_dir = out / "recomputed" / "feature_prevalence"
    prevalence_dir.mkdir(parents=True, exist_ok=True)
    prevalence.build_plot(TEXT_FEATURES, TEXT_LABELS, prevalence_dir)
    name = "1c_feature_prevalence_agreement_vs_disagreement.csv"
    checks[name] = check_frame(name, pd.read_csv(prevalence_dir / name),
                               pd.read_csv(Path("analysis/primary_plots") / name))
    any_feature.plot(pd.read_csv(prevalence_dir / name),
                     out / "secondary_plots" / "any_feature_disagreement_panels.png")


def intervention_selection(out: Path, checks: dict[str, bool], n_bootstraps: int) -> None:
    import build_primary_plots as bpp
    import rank

    # Fig 1 / Table 8 cache: recompute the OLMo rows from the shipped response labels.
    labels = rank.load_rank_labels(Path("benchmark/rank_diffs/labels"))
    binary, _ = rank.summaries(labels)
    shipped = rank.internal_detector_values(pd.read_csv("analysis/plots/rank/values/binary_summary.csv"))
    keys = ["base_model", "benchmark", "alignment", "detector"]
    shipped_olmo = shipped[shipped.base_model.eq("olmo")
                           & shipped.detector.isin(rank.NON_PARAPHRASE_DETECTORS)].sort_values(keys)
    checks["rank/binary_summary (olmo)"] = check_frame(
        "binary_summary (olmo)", binary.sort_values(keys)[shipped_olmo.columns], shipped_olmo)

    bpp.plot_rankings(out / "primary_plots")                                  # Fig 1
    tables = out / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    for benchmark in rank.BENCHMARKS:                                          # Table 8 (source)
        rank.write_table(shipped, benchmark, tables / f"{benchmark}_binary_frequency.tex")

    # Figs 7, 8, 10, 11 (Fig 10 uses 10,000 prompt-level bootstraps)
    run("analysis/build_secondary_plots.py", "--out-dir", str(out / "secondary_plots"),
        "--n-bootstraps", str(n_bootstraps))
    # Fig 17, Fig 18, Table 11
    run("analysis/build_tertiary_plots.py", "--out-dir", str(out / "tertiary_plots"))

    # B.4 MMLU table
    run("benchmark/generation_quality/mmlu/collect_table.py",
        "--manifest", "benchmark/generation_quality/mmlu/olmo_models.tsv",
        "--metrics-dir", "benchmark/generation_quality/mmlu/olmo_results",
        "--out", str(tables / "olmo_mmlu_lite_booktabs.tex"))


def preference_alignment(out: Path) -> None:
    import build_primary_plots as bpp
    import plot_agreement_l1

    # Figs 2 and 13, Table 9, and the bootstrap CIs used by Fig 12. Per-prompt harm rates come
    # from the shipped cache (the response labels they are computed from are not released).
    reviewer = out / "reviewer_additions"
    (reviewer / "cache").mkdir(parents=True, exist_ok=True)
    for npz in Path("analysis/plots/reviewer_additions/cache").glob("*.npz"):
        shutil.copy2(npz, reviewer / "cache" / npz.name)
    run("analysis/reviewer_additions.py", "--out-dir", str(reviewer))
    run("ablations/preference_data/plot_agreement_metric_variants.py",         # Fig 3
        "--out", str(reviewer / "agreement_l1_metric_variants.png"))

    primary = out / "primary_plots"
    bpp.plot_feature_generation(primary)                                       # Fig 5
    secondary = str(out / "secondary_plots")
    run("analysis/plot_aligned_model_harm_panels.py", "--out-dir", secondary,  # Fig 12
        "--ci", str(reviewer / "aligned_model_harm_vector_ci.csv"))
    run("analysis/plot_preference_dataset_effect.py", "--out-dir", secondary)  # Fig 14
    run("analysis/plot_preference_pair_feature_prevalence.py", "--out-dir", secondary,  # Figs 15, 16
        "--prevalence-csv",
        "analysis/plots/preference_pairs/values/preference_pair_feature_prevalence.csv")
    run("analysis/plot_preference_overlap_by_candidate_count.py", "--out-dir", secondary)  # Fig 19

    # Earlier versions of Figs 2 and 3 (no CIs; training ablations only), kept for comparison.
    bpp.plot_aggregate_l1(primary)
    plot_agreement_l1.plot(
        pd.read_csv("analysis/tertiary_plots/agreement_l1.csv"),
        out / "tertiary_plots" / "agreement_l1.png")


def alignment_generalization_tables(out: Path) -> None:
    """Tables 12, 13 and 15 (Appendix G.4, G.5, G.7) from the per-run harm rates."""
    sys.path.insert(0, str(ROOT / "ablations" / "alignment_generalization"))
    import plot_results as ag

    rates = pd.read_csv("ablations/alignment_generalization/plots/harm_rates.csv")
    tables = (
        ("base_model_family", ag.ALIGNMENT_BASE_MODELS, "alignment_base_model_harm_difference",
         "Effect of Alignment Base Model on Results"),                                   # Table 12
        ("candidate_model_family", ag.CANDIDATE_MODELS, "candidate_model_harm_difference",
         "Effect of Candidate Model on Alignment Results"),                              # Table 13
        ("naturalistic", ag.NATURALISTIC_CONDITIONS, "naturalistic_condition_harm_difference",
         "Effect of Helpfulness and Instruction Tuning on Alignment Results"),           # Table 15
    )
    for experiment, models, stem, title in tables:
        ag.write_harm_difference_table(rates, out / "tables", experiment=experiment, models=models,
                                       stem=stem, title=title, labelers=ag.PRIMARY_DETECTORS)


def table7(out: Path) -> None:
    rows = []
    for name in ("identity", "political"):
        state = json.loads(Path(f"feature_labelers/table7/{name}_trainer_state.json").read_text())
        best = state["best_global_step"]
        log = next(e for e in state["log_history"] if e.get("step") == best and
                   any(k.startswith("eval_") for k in e))
        rows.append({"labeler": name, "best_step": best,
                     **{k: v for k, v in log.items() if k.startswith("eval_")}})
    pd.DataFrame(rows).to_csv(out / "tables" / "table7_labeler_metrics.csv", index=False)
    print("[table] Table 7 metrics -> out/tables/table7_labeler_metrics.csv")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=Path("out"))
    parser.add_argument("--quick", action="store_true",
                        help="Use 1,000 instead of 10,000 bootstraps for Fig 10.")
    args = parser.parse_args()
    out = args.out_dir
    for sub in ("primary_plots", "secondary_plots", "tertiary_plots", "reviewer_additions", "tables"):
        (out / sub).mkdir(parents=True, exist_ok=True)

    unpack_data()
    checks: dict[str, bool] = {}
    content_moderation(out, checks)
    intervention_selection(out, checks, 1_000 if args.quick else 10_000)
    preference_alignment(out)
    alignment_generalization_tables(out)
    table7(out)

    print("\nCache checks:")
    for name, ok in checks.items():
        print(f"  {'OK      ' if ok else 'MISMATCH'} {name}")
    print(f"\nOutputs in {out}/; compare against figures/ with scripts/compare_outputs.py")
    sys.exit(0 if all(checks.values()) else 1)


if __name__ == "__main__":
    main()
