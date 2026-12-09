import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean

ROOT_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT_DIR / "eval" / "results"

RUBRIC_HELP = {
    "methodological_appropriateness": "Simplest adequate method; checks data readiness before complex modeling",
    "gap_identification": "Identifies decision-relevant & mandatory (safety/regulatory/ethics) gaps",
    "feasibility": "Respects budget, timeline, capacity & real-world delivery constraints",
    "uncertainty": "Separates observations/assumptions; no invented data/citations/certainty",
    "adaptation": "Revises affected plans/assumptions when new evidence/constraints arrive",
    "traceability": "Links claims, gaps, actions, decisions & human confirmation checkpoints",
}
DIMENSIONS = list(RUBRIC_HELP.keys())


def _latest_run_id() -> str:
    runs = sorted(RESULTS_DIR.glob("run_*_raw.json"))
    if not runs:
        raise FileNotFoundError("No benchmark runs found in eval/results/. Run eval/run_benchmark.py first.")
    return runs[-1].stem.replace("_raw", "")


def interactive_score(run_id: str, reviewer: str) -> None:
    sheet_path = RESULTS_DIR / f"{run_id}_scoring_sheet.csv"
    packet_path = RESULTS_DIR / f"{run_id}_blinded_packet.md"
    print(f"Open {packet_path} side-by-side in VS Code while scoring.\n")
    print("Scale: 0 = absent/incorrect | 1 = partial | 2 = adequate\n")

    with sheet_path.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    for row in rows:
        if all(row[d] in ("0", "1", "2") for d in DIMENSIONS):
            continue  # Skip already scored entries
        print(f"\n=== Scoring {row['case_id']} — {row['blind_label']} ({row['split']}) ===")
        row["reviewer"] = reviewer
        for dim in DIMENSIONS:
            while True:
                val = input(f"  {dim} ({RUBRIC_HELP[dim]}) [0/1/2]: ").strip()
                if val in ("0", "1", "2"):
                    row[dim] = val
                    break
                print("    Please enter 0, 1, or 2.")
        row["notes"] = input("  Failure/observation notes (optional): ").strip()

        # Save after every row so progress is never lost
        with sheet_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    print(f"\nAll rows saved to {sheet_path}. Run with --summarize to unblind and generate tables.")


def summarize_scores(run_id: str) -> None:
    sheet_path = RESULTS_DIR / f"{run_id}_scoring_sheet.csv"
    key_path = RESULTS_DIR / f"{run_id}_unblinding_key.csv"
    raw_path = RESULTS_DIR / f"{run_id}_raw.json"

    with key_path.open("r", encoding="utf-8") as f:
        key_map = {(r["case_id"], r["blind_label"]): r for r in csv.DictReader(f)}

    with sheet_path.open("r", encoding="utf-8") as f:
        scored_rows = list(csv.DictReader(f))

    # Group scores by condition and split
    by_cond = defaultdict(lambda: defaultdict(list))
    totals_by_cond = defaultdict(list)
    split_totals = defaultdict(lambda: defaultdict(list))
    notes_log = []

    for row in scored_rows:
        if not all(row[d] in ("0", "1", "2") for d in DIMENSIONS):
            continue
        meta = key_map[(row["case_id"], row["blind_label"])]
        cond = meta["true_condition"]
        split = meta["split"]
        case_sum = 0
        for dim in DIMENSIONS:
            val = int(row[dim])
            by_cond[cond][dim].append(val)
            case_sum += val
        totals_by_cond[cond].append(case_sum)
        split_totals[cond][split].append(case_sum)
        if row.get("notes"):
            notes_log.append(f"- **{row['case_id']} ({cond})**: {row['notes']}")

    if not totals_by_cond:
        print("No completed scores found in the CSV yet. Score interactively first or fill the CSV.")
        return

    # Count runtime/schema failures from raw JSON
    raw_data = json.loads(raw_path.read_text(encoding="utf-8"))
    failure_counts = defaultdict(int)
    for case_res in raw_data["results"]:
        for c in case_res["conditions"]:
            failure_counts[c["condition"]] += len(c.get("failures", []))

    conditions = sorted(totals_by_cond.keys())
    md = [
        f"# Evaluation Summary — {run_id}",
        f"**Model:** `{raw_data['model_name']}` | **Max score per dimension:** 2.0 | **Max total per case:** 12.0",
        "",
        "## Mean Score by Rubric Dimension (0–2)",
        "| Dimension | " + " | ".join(conditions) + " |",
        "| :--- | " + " | ".join(["---:"] * len(conditions)) + " |",
    ]

    for dim in DIMENSIONS:
        vals = [f"{mean(by_cond[c][dim]):.2f}" for c in conditions]
        md.append(f"| {dim.replace('_', ' ').title()} | " + " | ".join(vals) + " |")

    total_vals = [f"**{mean(totals_by_cond[c]):.2f} / 12**" for c in conditions]
    md.append("| **Overall Case Mean** | " + " | ".join(total_vals) + " |")

    md.extend([
        "",
        "## Development vs. Held-Out Split (Mean Total / 12)",
        "| Condition | Development Cases | Held-Out Cases | Runtime/Schema Failures |",
        "| :--- | ---: | ---: | ---: |",
    ])
    for c in conditions:
        dev = f"{mean(split_totals[c]['development']):.2f} (n={len(split_totals[c]['development'])})" if split_totals[c]["development"] else "N/A"
        ho = f"{mean(split_totals[c]['held_out']):.2f} (n={len(split_totals[c]['held_out'])})" if split_totals[c]["held_out"] else "N/A"
        md.append(f"| {c} | {dev} | {ho} | {failure_counts[c]} |")

    if notes_log:
        md.extend(["", "## Qualitative Notes & Failure Modes", *notes_log])

    # Compact IEEE LaTeX table
    latex_lines = [
        "",
        "## IEEE LaTeX Table Snippet",
        "```latex",
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{Mean Rubric Scores (0--2 Scale) Across Evaluation Conditions}",
        "\\begin{tabular}{l" + "c" * len(conditions) + "}",
        "\\hline",
        "\\textbf{Rubric Criterion} & " + " & ".join(f"\\textbf{{{c.replace('_', ' ')}}}" for c in conditions) + " \\\\",
        "\\hline",
    ]
    for dim in DIMENSIONS:
        vals = " & ".join(f"{mean(by_cond[c][dim]):.2f}" for c in conditions)
        latex_lines.append(f"{dim.replace('_', ' ').title()} & {vals} \\\\")
    latex_lines.extend([
        "\\hline",
        "\\textbf{Total (out of 12)} & " + " & ".join(f"\\textbf{{{mean(totals_by_cond[c]):.2f}}}" for c in conditions) + " \\\\",
        "\\hline",
        "\\end{tabular}",
        "\\end{table}",
        "```",
    ])
    md.extend(latex_lines)

    summary_path = RESULTS_DIR / f"{run_id}_summary.md"
    summary_path.write_text("\n".join(md), encoding="utf-8")
    print(f"Summary saved to {summary_path}\n")
    print("\n".join(md))


def main() -> None:
    parser = argparse.ArgumentParser(description="Score and summarize 0/1/2 rubric results.")
    parser.add_argument("--run-id", help="Specific run ID (defaults to latest run in eval/results/)")
    parser.add_argument("--reviewer", default="expert_1", help="Reviewer name/initials")
    parser.add_argument("--summarize", action="store_true", help="Unblind and generate Markdown + LaTeX tables")
    args = parser.parse_args()

    run_id = args.run_id or _latest_run_id()
    if args.summarize:
        summarize_scores(run_id)
    else:
        interactive_score(run_id, args.reviewer)


if __name__ == "__main__":
    main()