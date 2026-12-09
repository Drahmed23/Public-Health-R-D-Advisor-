from pathlib import Path
from core.schema import (
    ProjectState, ProjectContext, EvidenceItem,
    AssumptionItem, GapItem, ActionItem, DecisionItem
)
from core.engine import route_modules, invalidate_downstream
from core.state_store import save_state, load_state, export_roadmap_markdown

state = ProjectState(
    project=ProjectContext(
        id="seasonal_test",
        objective="Decide whether to fund deployment of a seasonal preventive product",
        success_metrics=["seasonal cases averted", "feasibility within 6-month funding window"],
        intervention_type="seasonal preventive product",
        stage="clinical_or_pilot",
        population="high-risk seasonal population",
        setting="limited cold-chain region",
        data_readiness="partial",
        constraints={"funding_deadline": "6 months"},
    ),
    evidence=[
        EvidenceItem(id="EV-001", claim="Early clinical efficacy demonstrated", status="observed")
    ],
    assumptions=[
        AssumptionItem(id="AS-001", statement="Protection lasts across the full transmission season", uncertainty="high")
    ],
    gaps=[
        GapItem(
            id="GAP-001",
            question="What is the real-world protection duration?",
            decision_relevance="Determines dosing schedule and delivery touchpoints",
            priority="high",
            dependencies=["AS-001"],
        )
    ],
    actions=[
        ActionItem(
            id="ACT-001",
            gap_ids=["GAP-001"],
            method="Scenario analysis across plausible protection durations",
            owner_role="Modeling team",
            time_estimate="3 weeks",
        )
    ],
    decisions=[
        DecisionItem(
            id="DEC-001",
            options=["Single pre-season campaign", "Targeted multi-dose rollout", "Defer funding"],
            recommendation="Prepare single pre-season campaign",
            rationale="Assumes full-season protection",
            evidence_ids=["EV-001"],
            assumption_ids=["AS-001"],
            human_status="confirmed",
        )
    ],
)

state.session.active_modules = route_modules(state)
print("Initial routed modules:", state.session.active_modules)
save_state(state, "Initial consultation state")

reloaded = load_state("seasonal_test")
reloaded.evidence.append(
    EvidenceItem(id="EV-002", claim="Protection may last only 3 months", status="observed")
)
reloaded.assumptions[0].sensitivity_status = "invalidated"

reloaded, flagged = invalidate_downstream(
    reloaded,
    changed_ids={"AS-001"},
    reason="New data indicates protection lasts only 3 months",
)
reloaded.session.active_modules = route_modules(reloaded, changed_ids={"AS-001"})

print("Flagged for review:", flagged)
print("Updated decision status:", reloaded.decisions[0].human_status)
print("Re-routed modules:", reloaded.session.active_modules)

save_state(reloaded, "Invalidated protection-duration assumption after new evidence")
roadmap_md = export_roadmap_markdown(reloaded)
Path("data/seasonal_test_roadmap.md").write_text(roadmap_md, encoding="utf-8")
print("Saved JSON + Markdown roadmap inside /data/")
