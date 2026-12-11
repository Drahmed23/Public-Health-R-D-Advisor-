import json
from pathlib import Path

import streamlit as st

from core.engine import invalidate_downstream, route_modules
from core.llm_client import GeminiAdvisorClient, run_consultation_turn
from core.schema import ProjectState
from core.state_store import DATA_DIR, export_roadmap_markdown, load_state, save_state
from core.ui_branding import (
    inject_evida_styles,
    render_compact_header,
    render_welcome_footer,
    render_welcome_top,
)

st.set_page_config(
    page_title="EVIDA — Evidence-driven Development Advisor",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="collapsed",
)
inject_evida_styles()

MODULE_LABELS = {
    "M1": "M1 • Decision & Context",
    "M2": "M2 • Needs Assessment",
    "M3": "M3 • Product Performance",
    "M4": "M4 • Use Cases",
    "M5": "M5 • Stakeholders",
    "M6": "M6 • Evidence Gaps",
    "M7": "M7 • Methods",
    "M8": "M8 • Impact & Optimization",
    "M9": "M9 • Translation",
    "M10": "M10 • Evaluation",
}

STAGE_OPTIONS = [
    "unknown",
    "discovery",
    "preclinical_or_design",
    "clinical_or_pilot",
    "deployment_planning",
    "post_rollout",
]

DATA_READINESS_OPTIONS = ["unknown", "poor", "partial", "ready"]
GAP_STATUS_OPTIONS = ["open", "in_progress", "resolved", "deferred", "needs_review"]
ACTION_STATUS_OPTIONS = ["proposed", "approved", "completed", "deferred", "needs_review"]

SUMMARY_TRIGGER_TEXT = (
    "Summarize everything we have established so far and conclude this consultation."
)
SUMMARY_PHRASES = (
    "summarize everything",
    "full summary",
    "final summary",
    "executive summary",
    "wrap up",
    "conclude this consultation",
    "conclude the consultation",
)


# ---------- Local Chat Transcript Persistence ----------

def _chat_path(project_id: str) -> Path:
    return DATA_DIR / f"{project_id}_chat.json"


def load_chat_history(project_id: str) -> list[dict]:
    path = _chat_path(project_id)
    if not path.exists():
        return []
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return []


def save_chat_history(project_id: str, messages: list[dict]) -> None:
    _chat_path(project_id).write_text(
        json.dumps(messages, indent=2, ensure_ascii=False), encoding="utf-8"
    )


def list_projects() -> list[str]:
    DATA_DIR.mkdir(exist_ok=True)
    ids = [
        p.stem
        for p in sorted(DATA_DIR.glob("*.json"))
        if not p.stem.endswith("_chat")
    ]
    return ids or ["new_project"]


def _reset_status_widget_keys() -> None:
    """Clear cached selectbox keys so backend invalidations persist across reruns."""
    for key in list(st.session_state.keys()):
        if key.startswith(("gap_status_", "act_status_")):
            del st.session_state[key]


def _is_summary_request(text: str, button_clicked: bool = False) -> bool:
    if button_clicked:
        return True
    lowered = text.lower()
    return any(phrase in lowered for phrase in SUMMARY_PHRASES)


@st.cache_resource
def get_client() -> GeminiAdvisorClient:
    return GeminiAdvisorClient()


def switch_project(project_id: str) -> None:
    st.session_state.project_id = project_id
    st.session_state.state = load_state(project_id)
    st.session_state.messages = load_chat_history(project_id)
    _reset_status_widget_keys()


# ---------- Initialize Session State ----------

if "project_id" not in st.session_state:
    initial_id = list_projects()[0]
    switch_project(initial_id)

state: ProjectState = st.session_state.state


# ---------- Sidebar: Project Management, Status & Export ----------

with st.sidebar:
    st.title("EVIDA")
    st.caption("Evidence-driven Development Advisor • Human-in-the-loop")

    st.subheader("Project Workspace")
    existing_projects = list_projects()
    if st.session_state.project_id not in existing_projects:
        existing_projects.append(st.session_state.project_id)

    selected_id = st.selectbox(
        "Load existing project",
        options=existing_projects,
        index=existing_projects.index(st.session_state.project_id),
    )
    if selected_id != st.session_state.project_id:
        switch_project(selected_id)
        st.rerun()

    with st.form("new_project_form", clear_on_submit=True):
        new_id = st.text_input("Create new project ID", placeholder="e.g., water_filter_pilot")
        if st.form_submit_button("Start New Project", use_container_width=True):
            clean_id = "".join(c if c.isalnum() or c in "_-" else "_" for c in new_id.strip())
            if clean_id:
                switch_project(clean_id)
                save_state(st.session_state.state, "Created new project")
                st.rerun()

    st.divider()
    st.subheader("Routing & Revision")
    st.write(f"**Revision:** `v{state.session.revision}`")
    st.write(f"**Model:** `{state.session.model_version}`")
    st.write("**Active Modules:**")
    for mod in state.session.active_modules:
        st.markdown(f"- `{MODULE_LABELS.get(mod, mod)}`")

    st.divider()
    st.subheader("Export Consultation Record")
    roadmap_md = export_roadmap_markdown(state)
    st.download_button(
        label="Download Roadmap (.md)",
        data=roadmap_md,
        file_name=f"{state.project.id}_roadmap.md",
        mime="text/markdown",
        use_container_width=True,
    )
    st.download_button(
        label="Download Full State (.json)",
        data=state.model_dump_json(indent=2),
        file_name=f"{state.project.id}_state.json",
        mime="application/json",
        use_container_width=True,
    )


# ---------- Compact Header (Shown Once Consultation Starts) ----------

if st.session_state.messages:
    render_compact_header()


# ---------- Main Two-Column Layout (Enlarged Chat Panel) ----------

chat_col, roadmap_col = st.columns([1.55, 1.0], gap="medium")


# ========== LEFT PANEL: CONSULTATION CHAT ==========

with chat_col:
    user_input = None
    conclude_clicked = False

    if not st.session_state.messages:
        with st.container(border=True):
            render_welcome_top()
            user_input = st.chat_input(
                "Tell me about your public health project...",
                key="welcome_chat_input",
            )
            render_welcome_footer()
    else:
        hdr_left, hdr_right = st.columns([2.2, 1.0], vertical_alignment="center")
        with hdr_left:
            st.caption(f"Active project: `{state.project.id}`")
        with hdr_right:
            conclude_clicked = st.button(
                "Summarize & Conclude",
                key="btn_summarize_conclude",
                use_container_width=True,
                help="Synthesize the full project state and wrap up without further clarifying questions.",
            )

        chat_container = st.container(height=640, border=True)
        with chat_container:
            for msg in st.session_state.messages:
                with st.chat_message(msg["role"]):
                    if msg.get("is_conclusion"):
                        st.markdown("**Consultation Summary & Conclusion**")
                    st.markdown(msg["content"])
                    if msg.get("flagged_ids"):
                        st.warning(
                            "Flagged for review due to updated evidence/assumptions: "
                            + ", ".join(f"`{fid}`" for fid in msg["flagged_ids"])
                        )
                    if msg.get("warnings"):
                        for w in msg["warnings"]:
                            st.warning(f"Governance / Readiness Note: {w}")
                    if msg.get("questions"):
                        st.markdown("**Next clarifying questions:**")
                        for q in msg["questions"]:
                            st.markdown(f"- {q}")

        typed_input = st.chat_input(
            "Share updates, new evidence, or type 'summarize everything' to conclude...",
            key="active_chat_input",
        )
        if conclude_clicked:
            user_input = SUMMARY_TRIGGER_TEXT
        elif typed_input:
            user_input = typed_input

    if user_input:
        summary_mode = _is_summary_request(user_input, button_clicked=conclude_clicked)
        st.session_state.messages.append({"role": "user", "content": user_input})
        try:
            client = get_client()
            spinner_label = (
                "Synthesizing complete project summary and conclusion..."
                if summary_mode
                else "Extracting updates, routing modules, and preparing advice..."
            )
            with st.spinner(spinner_label):
                updated_state, advice, flagged_ids = run_consultation_turn(
                    state=state,
                    user_message=user_input,
                    client=client,
                )

            questions_out = [] if summary_mode else list(advice.questions)
            if summary_mode:
                updated_state.session.pending_questions = []

            log_label = (
                "Consultation summary & conclusion"
                if summary_mode
                else f"Consultation turn: {user_input[:60]}"
            )
            save_state(updated_state, log_label)
            st.session_state.state = updated_state
            _reset_status_widget_keys()
            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": advice.summary,
                    "questions": questions_out,
                    "warnings": advice.warnings,
                    "flagged_ids": flagged_ids,
                    "source_ids": advice.source_ids,
                    "is_conclusion": summary_mode,
                }
            )
            save_chat_history(updated_state.project.id, st.session_state.messages)
            st.rerun()
        except Exception as exc:
            # Remove unsaved user message on failure so state stays untouched
            st.session_state.messages.pop()
            st.error(f"Turn failed without changing project state: {exc}")


# ========== RIGHT PANEL: LIVE EDITABLE ROADMAP ==========

with roadmap_col:
    st.subheader("Live R&D Roadmap & Project Memory")

    tab_ctx, tab_ev, tab_gaps, tab_dec, tab_hist = st.tabs(
        [
            "Context",
            f"Evidence & Assumptions ({len(state.evidence) + len(state.assumptions)})",
            f"Gaps & Actions ({len(state.gaps) + len(state.actions)})",
            f"Decisions ({len(state.decisions)})",
            "History",
        ]
    )

    # --- Tab 1: Editable Project Context ---
    with tab_ctx:
        p = state.project
        with st.form("edit_context_form"):
            obj = st.text_area("Decision Objective", value=p.objective or "", height=70)
            c1, c2 = st.columns(2)
            with c1:
                intervention = st.text_input("Intervention Type", value=p.intervention_type or "")
                stage = st.selectbox(
                    "R&D Stage",
                    options=STAGE_OPTIONS,
                    index=STAGE_OPTIONS.index(p.stage) if p.stage in STAGE_OPTIONS else 0,
                )
                population = st.text_input("Target Population", value=p.population or "")
            with c2:
                setting = st.text_input("Setting / Geography", value=p.setting or "")
                data_readiness = st.selectbox(
                    "Data Readiness",
                    options=DATA_READINESS_OPTIONS,
                    index=DATA_READINESS_OPTIONS.index(p.data_readiness),
                )
                metrics_str = st.text_input(
                    "Success Metrics (comma-separated)",
                    value=", ".join(p.success_metrics),
                )

            roles_str = st.text_input(
                "Stakeholder Roles (comma-separated)",
                value=", ".join(p.stakeholder_roles),
            )
            constraints_str = st.text_area(
                "Constraints (one per line as key: value)",
                value="\n".join(f"{k}: {v}" for k, v in p.constraints.items()),
                height=80,
            )

            if st.form_submit_button("Save Context & Re-Route Modules", use_container_width=True):
                old_constraints = dict(p.constraints)
                p.objective = obj.strip() or None
                p.intervention_type = intervention.strip() or None
                p.stage = stage
                p.population = population.strip() or None
                p.setting = setting.strip() or None
                p.data_readiness = data_readiness
                p.success_metrics = [m.strip() for m in metrics_str.split(",") if m.strip()]
                p.stakeholder_roles = [r.strip() for r in roles_str.split(",") if r.strip()]

                parsed_constraints = {}
                for line in constraints_str.splitlines():
                    if ":" in line:
                        k, v = line.split(":", 1)
                        if k.strip():
                            parsed_constraints[k.strip()] = v.strip()
                p.constraints = parsed_constraints

                state.session.active_modules = route_modules(
                    state, constraints_changed=(parsed_constraints != old_constraints)
                )
                save_state(state, "Manual edit of project context")
                st.success("Context saved and modules updated.")
                st.rerun()

    # --- Tab 2: Evidence & Assumptions (with Manual Invalidation Trigger) ---
    with tab_ev:
        st.markdown("#### Evidence Inventory")
        if not state.evidence:
            st.caption("No evidence recorded yet.")
        for ev in state.evidence:
            with st.expander(f"{ev.id} • [{ev.status}] {ev.claim[:70]}"):
                st.write(f"**Claim:** {ev.claim}")
                st.write(f"**Source:** `{ev.source_id or 'user_supplied'}`")
                if ev.quality_note:
                    st.write(f"**Quality note:** {ev.quality_note}")
                if ev.limitations:
                    st.write(f"**Limitations:** {ev.limitations}")
                if ev.status != "superseded":
                    if st.button(f"Mark {ev.id} Superseded & Flag Downstream", key=f"inv_{ev.id}"):
                        ev.status = "superseded"
                        _, flagged = invalidate_downstream(
                            state, {ev.id}, f"User marked {ev.id} superseded in UI"
                        )
                        state.session.active_modules = route_modules(state, changed_ids={ev.id})
                        save_state(state, f"Manually superseded {ev.id} (flagged: {flagged})")
                        _reset_status_widget_keys()
                        st.rerun()

        st.divider()
        st.markdown("#### Key Assumptions")
        if not state.assumptions:
            st.caption("No assumptions recorded yet.")
        for asm in state.assumptions:
            with st.expander(
                f"{asm.id} • [{asm.uncertainty} uncertainty | {asm.sensitivity_status}] {asm.statement[:65]}"
            ):
                st.write(f"**Statement:** {asm.statement}")
                if asm.rationale:
                    st.write(f"**Rationale:** {asm.rationale}")
                if asm.plausible_range:
                    st.write(f"**Plausible range:** {asm.plausible_range}")
                if asm.sensitivity_status != "invalidated":
                    if st.button(
                        f"Invalidate {asm.id} & Flag Downstream", key=f"inv_{asm.id}"
                    ):
                        asm.sensitivity_status = "invalidated"
                        _, flagged = invalidate_downstream(
                            state, {asm.id}, f"User invalidated {asm.id} in UI"
                        )
                        state.session.active_modules = route_modules(state, changed_ids={asm.id})
                        save_state(state, f"Manually invalidated {asm.id} (flagged: {flagged})")
                        _reset_status_widget_keys()
                        st.rerun()

    # --- Tab 3: Gaps & Actions (Editable Statuses) ---
    with tab_gaps:
        st.markdown("#### Prioritized Evidence Gaps")
        if not state.gaps:
            st.caption("No gaps logged yet.")
        for gap in state.gaps:
            tag = "MANDATORY | " if gap.mandatory else ""
            with st.expander(f"{gap.id} • [{tag}{gap.priority} | {gap.status}] {gap.question[:65]}"):
                st.write(f"**Question:** {gap.question}")
                st.write(f"**Decision relevance:** {gap.decision_relevance}")
                if gap.rationale:
                    st.write(f"**Rationale:** {gap.rationale}")
                if gap.dependencies:
                    st.write("**Dependencies:** " + ", ".join(f"`{d}`" for d in gap.dependencies))
                new_status = st.selectbox(
                    "Status",
                    options=GAP_STATUS_OPTIONS,
                    index=GAP_STATUS_OPTIONS.index(gap.status),
                    key=f"gap_status_{gap.id}",
                )
                if new_status != gap.status:
                    gap.status = new_status
                    save_state(state, f"Updated {gap.id} status to {new_status}")
                    st.rerun()

        st.divider()
        st.markdown("#### Proposed Research & Operational Actions")
        if not state.actions:
            st.caption("No actions proposed yet.")
        for act in state.actions:
            with st.expander(f"{act.id} • [{act.status}] {act.method[:70]}"):
                st.write(f"**Method:** {act.method}")
                st.write(f"**Owner:** {act.owner_role or 'TBD'} | **Estimate:** {act.time_estimate or 'TBD'}")
                if act.gap_ids:
                    st.write("**Addresses gaps:** " + ", ".join(f"`{g}`" for g in act.gap_ids))
                if act.required_inputs:
                    st.write("**Required inputs:** " + ", ".join(act.required_inputs))
                if act.expected_output:
                    st.write(f"**Expected output:** {act.expected_output}")
                new_act_status = st.selectbox(
                    "Action status",
                    options=ACTION_STATUS_OPTIONS,
                    index=ACTION_STATUS_OPTIONS.index(act.status),
                    key=f"act_status_{act.id}",
                )
                if new_act_status != act.status:
                    act.status = new_act_status
                    save_state(state, f"Updated {act.id} status to {new_act_status}")
                    st.rerun()

    # --- Tab 4: Decisions (Human Confirmation Gate) ---
    with tab_dec:
        st.markdown("#### Decision Checkpoints (Human Confirmation Required)")
        if not state.decisions:
            st.caption("No decision checkpoints proposed yet.")
        for dec in state.decisions:
            with st.container(border=True):
                st.markdown(f"**{dec.id}** — Status: `{dec.human_status}`")
                st.write(f"**Recommendation:** {dec.recommendation or 'Pending'}")
                if dec.options:
                    st.write("**Options:** " + " | ".join(dec.options))
                if dec.rationale:
                    st.write(f"**Rationale:** {dec.rationale}")
                refs = [f"`{x}`" for x in (dec.evidence_ids + dec.assumption_ids)]
                if refs:
                    st.write("**Linked records:** " + ", ".join(refs))
                if dec.revisit_triggers:
                    st.write("**Revisit triggers:** " + "; ".join(dec.revisit_triggers))

                b1, b2, b3 = st.columns(3)
                if b1.button("Confirm", key=f"conf_{dec.id}", use_container_width=True):
                    dec.human_status = "confirmed"
                    save_state(state, f"Human confirmed {dec.id}")
                    st.rerun()
                if b2.button("Needs Review", key=f"rev_{dec.id}", use_container_width=True):
                    dec.human_status = "needs_review"
                    save_state(state, f"Marked {dec.id} needs_review")
                    st.rerun()
                if b3.button("Reject", key=f"rej_{dec.id}", use_container_width=True):
                    dec.human_status = "rejected"
                    save_state(state, f"Human rejected {dec.id}")
                    st.rerun()

    # --- Tab 5: Immutable Revision History ---
    with tab_hist:
        st.markdown("#### Audit & Revision Log")
        if not state.history:
            st.caption("No saved revisions yet.")
        for entry in reversed(state.history):
            st.json(entry)