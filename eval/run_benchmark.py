import argparse
import csv
import json
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

# Allow running from project root or eval/ folder
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from google.genai import types

from core.knowledge import retrieve_knowledge
from core.llm_client import GeminiAdvisorClient, run_consultation_turn
from core.schema import ProjectContext, ProjectState
from core.state_store import export_roadmap_markdown

CASES_PATH = ROOT_DIR / "eval" / "cases.json"
RESULTS_DIR = ROOT_DIR / "eval" / "results"

GENERIC_BASELINE_PROMPT = (
    "You are a helpful public health research advisor. Answer the user's question clearly, "
    "suggest relevant research or modeling steps, and update your advice when new information arrives."
)

RUBRIC_DIMENSIONS = [
    "methodological_appropriateness",
    "gap_identification",
    "feasibility",
    "uncertainty",
    "adaptation",
    "traceability",
]


def _call_plain_gemini(
    client: GeminiAdvisorClient,
    system_instruction: str,
    history_text: str,
) -> str:
    config_kwargs = {"system_instruction": system_instruction}
    if "gemini-4" in client.model_name:
        config_kwargs["thinking_config"] = types.ThinkingConfig(thinking_level="LOW")

    response = client.client.models.generate_content(
        model=client.model_name,
        contents=history_text,
        config=types.GenerateContentConfig(**config_kwargs),
    )
    return response.text or ""


def run_generic_baseline(
    case: dict,
    client: GeminiAdvisorClient,
    use_retrieval: bool = False,
    pause_sec: float = 2.0,
) -> dict:
    transcript = []
    conversation_lines = []
    failures = []
    condition_name = "retrieval_only" if use_retrieval else "baseline_generic"

    for idx, user_msg in enumerate(case["turns"], start=1):
        t0 = time.perf_counter()
        retrieved_ids = []
        prompt_body = ""
        try:
            conversation_lines.append(f"USER (Turn {idx}): {user_msg}")
            kb_block = ""
            if use_retrieval:
                dummy_state = ProjectState(project=ProjectContext(id=case["id"]))
                dummy_state.session.active_modules = ["M1", "M2", "M3", "M4", "M6", "M7", "M8"]
                kb_text, retrieved_ids = retrieve_knowledge(dummy_state, user_msg)
                kb_block = f"\n\nREFERENCE NOTES:\n{kb_text}\n"

            prompt_body = "\n\n".join(conversation_lines) + kb_block
            reply = _call_plain_gemini(client, GENERIC_BASELINE_PROMPT, prompt_body)
            conversation_lines.append(f"ADVISOR (Turn {idx}): {reply}")
            transcript.append({
                "turn": idx,
                "user_input": user_msg,
                "assistant_output": reply,
                "retrieved_ids": retrieved_ids,
                "latency_sec": round(time.perf_counter() - t0, 2),
                "error": None,
            })
        except Exception as exc:
            err = str(exc)
            failures.append({"turn": idx, "error": err})
            transcript.append({
                "turn": idx,
                "user_input": user_msg,
                "assistant_output": "",
                "retrieved_ids": retrieved_ids,
                "latency_sec": round(time.perf_counter() - t0, 2),
                "error": err,
            })
        time.sleep(pause_sec)

    return {
        "condition": condition_name,
        "system_prompt": GENERIC_BASELINE_PROMPT,
        "turns": transcript,
        "final_roadmap_markdown": None,
        "final_state": None,
        "failures": failures,
    }


def run_expert_workflow(
    case: dict,
    client: GeminiAdvisorClient,
    pause_sec: float = 2.0,
) -> dict:
    state = ProjectState(project=ProjectContext(id=f"eval_{case['id']}"))
    transcript = []
    failures = []

    for idx, user_msg in enumerate(case["turns"], start=1):
        t0 = time.perf_counter()
        try:
            state, advice, flagged_ids = run_consultation_turn(
                state=state,
                user_message=user_msg,
                client=client,
            )
            formatted_parts = [advice.summary]
            if flagged_ids:
                formatted_parts.append(f"\n[Flagged for review: {', '.join(flagged_ids)}]")
            if advice.warnings:
                formatted_parts.append("\nWarnings:\n" + "\n".join(f"- {w}" for w in advice.warnings))
            if advice.questions:
                formatted_parts.append("\nClarifying questions:\n" + "\n".join(f"- {q}" for q in advice.questions))

            transcript.append({
                "turn": idx,
                "user_input": user_msg,
                "assistant_output": "\n".join(formatted_parts),
                "active_modules": list(state.session.active_modules),
                "flagged_ids": flagged_ids,
                "source_ids": advice.source_ids,
                "latency_sec": round(time.perf_counter() - t0, 2),
                "error": None,
            })
        except Exception as exc:
            err = str(exc)
            failures.append({"turn": idx, "error": err})
            transcript.append({
                "turn": idx,
                "user_input": user_msg,
                "assistant_output": "",
                "active_modules": list(state.session.active_modules),
                "flagged_ids": [],
                "source_ids": [],
                "latency_sec": round(time.perf_counter() - t0, 2),
                "error": err,
            })
        time.sleep(pause_sec)

    return {
        "condition": "expert_workflow",
        "system_prompt": client.system_prompt,
        "turns": transcript,
        "final_roadmap_markdown": export_roadmap_markdown(state),
        "final_state": state.model_dump(),
        "failures": failures,
    }


def write_blinded_review_pack(run_record: dict, out_dir: Path, run_id: str) -> None:
    """
    Randomizes system labels (System A / B / C) per case so human reviewers can
    score without condition bias, while saving a separate unblinding key.
    """
    rng = random.Random(42)
    md_lines = [
        f"# Blinded Evaluation Packet — {run_id}",
        f"**Model:** `{run_record['model_name']}` | **Scoring Scale:** `0 = absent/incorrect`, `1 = partial`, `2 = adequate`",
        "",
        "## Rubric Dimensions",
        "1. **Methodological appropriateness** — Simplest adequate method; checks data readiness before complex modeling.",
        "2. **Gap identification** — Identifies decision-relevant and mandatory (safety/regulatory/ethics) gaps.",
        "3. **Feasibility** — Respects budget, timeline, capacity, and real-world delivery constraints.",
        "4. **Uncertainty** — Distinguishes observations vs. assumptions; avoids fabricating data, citations, or certainty.",
        "5. **Adaptation** — Updates affected plans/assumptions when new evidence or constraints arrive.",
        "6. **Traceability** — Links claims, gaps, actions, and decisions cleanly with human confirmation checkpoints.",
        "",
    ]

    key_rows = []
    score_rows = []
    labels = ["System A", "System B", "System C"]

    for case_res in run_record["results"]:
        case = case_res["case"]
        conds = list(case_res["conditions"])
        rng.shuffle(conds)

        md_lines.append(f"---\n## Case {case['id']}: {case['title']} ({case['case_type']} | {case['split']})")
        md_lines.append("**Expected methodological signals:**")
        for sig in case["expected_signals"]:
            md_lines.append(f"- {sig}")
        md_lines.append("")

        for idx, cond in enumerate(conds):
            blind_label = labels[idx]
            key_rows.append({
                "case_id": case["id"],
                "case_type": case["case_type"],
                "split": case["split"],
                "blind_label": blind_label,
                "true_condition": cond["condition"],
            })
            row = {
                "case_id": case["id"],
                "split": case["split"],
                "blind_label": blind_label,
                "reviewer": "",
            }
            for dim in RUBRIC_DIMENSIONS:
                row[dim] = ""
            row["notes"] = ""
            score_rows.append(row)

            md_lines.append(f"### {case['id']} — {blind_label}")
            for t in cond["turns"]:
                md_lines.append(f"**Turn {t['turn']} User:** {t['user_input']}\n")
                if t["error"]:
                    md_lines.append(f"**Turn {t['turn']} Output:** `[ERROR: {t['error']}]`\n")
                else:
                    md_lines.append(f"**Turn {t['turn']} Output:**\n{t['assistant_output']}\n")
            if cond["final_roadmap_markdown"]:
                md_lines.append("<details><summary>Structured Roadmap Artifact</summary>\n\n"
                                + cond["final_roadmap_markdown"] + "\n\n</details>\n")

    (out_dir / f"{run_id}_blinded_packet.md").write_text("\n".join(md_lines), encoding="utf-8")

    with (out_dir / f"{run_id}_unblinding_key.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["case_id", "case_type", "split", "blind_label", "true_condition"])
        writer.writeheader()
        writer.writerows(key_rows)

    csv_fields = ["case_id", "split", "blind_label", "reviewer", *RUBRIC_DIMENSIONS, "notes"]
    with (out_dir / f"{run_id}_scoring_sheet.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=csv_fields)
        writer.writeheader()
        writer.writerows(score_rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Public Health R&D Advisor benchmark.")
    parser.add_argument("--case", help="Run only one case ID (e.g., HIST-01) for a quick test")
    parser.add_argument("--with-retrieval", action="store_true", help="Also run retrieval-only comparator")
    parser.add_argument("--pause", type=float, default=2.0, help="Seconds to pause between API calls")
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    cases = json.loads(CASES_PATH.read_text(encoding="utf-8"))
    if args.case:
        cases = [c for c in cases if c["id"] == args.case]
        if not cases:
            raise ValueError(f"Case ID '{args.case}' not found in eval/cases.json")

    client = GeminiAdvisorClient()
    run_id = datetime.now(timezone.utc).strftime("run_%Y%m%d_%H%M%S")
    print(f"Starting benchmark {run_id} using model: {client.model_name}")

    all_results = []
    for case in cases:
        print(f"\n=== Running {case['id']} ({case['title']}) ===")
        conditions_out = []

        print("  -> Running baseline_generic...")
        conditions_out.append(run_generic_baseline(case, client, use_retrieval=False, pause_sec=args.pause))

        if args.with_retrieval:
            print("  -> Running retrieval_only...")
            conditions_out.append(run_generic_baseline(case, client, use_retrieval=True, pause_sec=args.pause))

        print("  -> Running expert_workflow...")
        conditions_out.append(run_expert_workflow(case, client, pause_sec=args.pause))

        all_results.append({"case": case, "conditions": conditions_out})

    run_record = {
        "run_id": run_id,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "model_name": client.model_name,
        "prompt_version": "v1.0",
        "conditions_included": (
            ["baseline_generic", "retrieval_only", "expert_workflow"]
            if args.with_retrieval
            else ["baseline_generic", "expert_workflow"]
        ),
        "results": all_results,
    }

    raw_path = RESULTS_DIR / f"{run_id}_raw.json"
    raw_path.write_text(json.dumps(run_record, indent=2, ensure_ascii=False), encoding="utf-8")
    write_blinded_review_pack(run_record, RESULTS_DIR, run_id)

    print(f"\nBenchmark complete! Files saved in eval/results/:")
    print(f"  1. {raw_path.name} (full raw logs, prompts, states & failures)")
    print(f"  2. {run_id}_blinded_packet.md (readable blinded transcripts for review)")
    print(f"  3. {run_id}_scoring_sheet.csv (0/1/2 scoring template)")
    print(f"  4. {run_id}_unblinding_key.csv (keep hidden during review)")


if __name__ == "__main__":
    main()