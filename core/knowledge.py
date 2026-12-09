from __future__ import annotations
import json
from pathlib import Path
from typing import List

from core.schema import ProjectState

KNOWLEDGE_DIR = Path("knowledge")
RULES_PATH = KNOWLEDGE_DIR / "rules.json"
CASES_PATH = KNOWLEDGE_DIR / "cases.json"


def _load_json(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return json.loads(path.read_text(encoding="utf-8"))


def retrieve_knowledge(
    state: ProjectState,
    user_message: str = "",
    max_rules: int = 4,
    max_cases: int = 2,
) -> tuple[str, list[str]]:
    """
    Deterministically selects relevant methodological rules and reference cases
    based on active modules and keyword overlap. Returns (formatted_context, source_ids).
    """
    rules = _load_json(RULES_PATH)
    cases = _load_json(CASES_PATH)

    active_mods = set(state.session.active_modules)
    searchable_text = " ".join(
        filter(
            None,
            [
                user_message,
                state.project.objective or "",
                state.project.intervention_type or "",
                state.project.population or "",
                state.project.setting or "",
                " ".join(f"{k} {v}" for k, v in state.project.constraints.items()),
            ],
        )
    ).lower()

    def score_record(rec: dict) -> int:
        mod_overlap = len(active_mods & set(rec.get("modules", [])))
        kw_hits = sum(1 for kw in rec.get("keywords", []) if kw.lower() in searchable_text)
        return (mod_overlap * 2) + (kw_hits * 3)

    ranked_rules = sorted(
        [(score_record(r), r) for r in rules],
        key=lambda x: x[0],
        reverse=True,
    )
    selected_rules = [r for s, r in ranked_rules if s > 0][:max_rules] or rules[:2]

    ranked_cases = sorted(
        [(score_record(c), c) for c in cases],
        key=lambda x: x[0],
        reverse=True,
    )
    # Only include reference cases when there is genuine module/keyword relevance
    selected_cases = [c for s, c in ranked_cases if s >= 3][:max_cases]

    blocks: List[str] = []
    used_ids: List[str] = []

    for rec in selected_rules + selected_cases:
        used_ids.append(rec["id"])
        status_note = (
            "PROVISIONAL REASONING STUB (do not cite as verified published evidence)"
            if "provisional" in rec.get("review_status", "")
            else rec.get("review_status", "approved")
        )
        blocks.append(
            f"[{rec['id']}] {rec['title']} (Status: {status_note})\n"
            f"- Decision question: {rec['decision_question']}\n"
            f"- Reasoning: {rec['conditional_reasoning']}\n"
            f"- Recommended methods: {', '.join(rec.get('recommended_methods', []))}\n"
            f"- Limitations: {rec.get('limitations', 'None listed')}"
        )

    return "\n\n".join(blocks), used_ids