from __future__ import annotations
from datetime import datetime, timezone
from typing import List, Set, Tuple
from core.schema import ModuleID, ProjectState


def route_modules(
    state: ProjectState,
    changed_ids: Set[str] | None = None,
    constraints_changed: bool = False,
) -> List[ModuleID]:
    """Deterministic implementation of Section 3 routing triggers."""
    p = state.project
    active: List[ModuleID] = []

    def add(*mods: ModuleID) -> None:
        for m in mods:
            if m not in active:
                active.append(m)

    # 1. No clear decision or outcome -> M1 first
    if not p.objective or not p.success_metrics:
        add("M1")

    # 2. No product or unclear unmet need -> M2
    if not p.intervention_type or p.stage == "discovery":
        add("M2")

    # 3. Candidate exists; performance uncertain -> M3 + M6
    if p.intervention_type and p.stage in ("preclinical_or_design", "clinical_or_pilot"):
        add("M3", "M6")

    # 4. Product exists; deployment unclear -> M4 + M5
    if p.intervention_type and p.stage == "deployment_planning":
        add("M4", "M5")

    # 5. Data incomplete or poorly understood -> M6 + M7
    if p.data_readiness in ("poor", "partial") or (
        p.data_readiness == "unknown" and p.objective is not None
    ):
        add("M6", "M7")

    # 6. Impact target or product requirements requested -> M8 + M3/M4
    if p.impact_assessment_mode is not None:
        add("M8", "M3", "M4")

    # 7. Implementation or post-rollout question -> M9 / M10
    if p.stage == "post_rollout":
        add("M9", "M10")

    # 8. New evidence or changed constraints -> reopen affected review modules
    if changed_ids or constraints_changed:
        add("M6", "M7")
        if p.stage in ("deployment_planning", "post_rollout"):
            add("M4", "M8")

    return active or ["M1"]


def invalidate_downstream(
    state: ProjectState, changed_ids: Set[str], reason: str
) -> Tuple[ProjectState, List[str]]:
    """
    Propagate changes from updated evidence/assumptions to linked gaps,
    actions, and decisions. Never silently overwrites confirmed decisions;
    flags them as 'needs_review' and logs the event.
    """
    if not changed_ids:
        return state, []

    flagged: List[str] = []

    # Step 1: Flag dependent gaps
    flagged_gap_ids: Set[str] = set()
    for gap in state.gaps:
        if any(dep in changed_ids for dep in gap.dependencies):
            gap.status = "needs_review"
            flagged_gap_ids.add(gap.id)
            flagged.append(gap.id)

    # Step 2: Flag actions tied to affected gaps
    for action in state.actions:
        if any(gid in flagged_gap_ids for gid in action.gap_ids):
            if action.status != "completed":
                action.status = "needs_review"
                flagged.append(action.id)

    # Step 3: Flag decisions citing changed evidence or assumptions
    for dec in state.decisions:
        linked = set(dec.evidence_ids) | set(dec.assumption_ids)
        if linked & changed_ids:
            dec.human_status = "needs_review"
            flagged.append(dec.id)

    if flagged:
        state.history.append({
            "revision": state.session.revision,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "event": "dependency_invalidation",
            "changed_ids": sorted(changed_ids),
            "flagged_ids": flagged,
            "reason": reason,
        })

    return state, flagged