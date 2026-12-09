from __future__ import annotations
import json
from datetime import datetime, timezone
from pathlib import Path
from core.schema import ProjectState

DATA_DIR = Path("data")
DATA_DIR.mkdir(exist_ok=True)


def save_state(state: ProjectState, change_summary: str) -> Path:
    state.session.revision += 1
    state.session.updated_at = datetime.now(timezone.utc).isoformat()
    state.history.append({
        "revision": state.session.revision,
        "timestamp": state.session.updated_at,
        "event": "state_saved",
        "summary": change_summary,
    })
    path = DATA_DIR / f"{state.project.id}.json"
    path.write_text(state.model_dump_json(indent=2), encoding="utf-8")
    return path


def load_state(project_id: str) -> ProjectState:
    path = DATA_DIR / f"{project_id}.json"
    if not path.exists():
        return ProjectState(project={"id": project_id})
    return ProjectState.model_validate_json(path.read_text(encoding="utf-8"))


def export_roadmap_markdown(state: ProjectState) -> str:
    p = state.project
    lines = [
        f"# Public Health R&D Roadmap — {p.id}",
        f"**Revision:** {state.session.revision} | **Active Modules:** {', '.join(state.session.active_modules)}",
        f"**Objective:** {p.objective or 'TBD'}",
        f"**Intervention:** {p.intervention_type or 'TBD'} ({p.stage})",
        f"**Population & Setting:** {p.population or 'TBD'} — {p.setting or 'TBD'}",
        "",
        "## Evidence Inventory",
        *(
            [f"- **{e.id}** [{e.status}]: {e.claim} *(source: {e.source_id or 'user-supplied'})*" for e in state.evidence]
            or ["- None recorded yet."]
        ),
        "",
        "## Key Assumptions",
        *(
            [f"- **{a.id}** [{a.uncertainty} uncertainty, {a.sensitivity_status}]: {a.statement}" for a in state.assumptions]
            or ["- None recorded yet."]
        ),
        "",
        "## Prioritized Evidence Gaps",
        *(
            [f"- **{g.id}** [{g.priority}{' | MANDATORY' if g.mandatory else ''} | {g.status}]: {g.question}" for g in state.gaps]
            or ["- None recorded yet."]
        ),
        "",
        "## Proposed Actions",
        *(
            [f"- **{act.id}** [{act.status}]: {act.method} (Owner: {act.owner_role or 'TBD'}, Est: {act.time_estimate or 'TBD'}) — addresses {', '.join(act.gap_ids) or 'general'}" for act in state.actions]
            or ["- None recorded yet."]
        ),
        "",
        "## Decisions",
        *(
            [f"- **{d.id}** [{d.human_status}]: {d.recommendation or 'Pending'} — {d.rationale or ''}" for d in state.decisions]
            or ["- None recorded yet."]
        ),
    ]
    return "\n".join(lines)