from core.llm_client import GeminiAdvisorClient, run_consultation_turn
from core.schema import ProjectContext, ProjectState
from core.state_store import export_roadmap_markdown, save_state

client = GeminiAdvisorClient()
state = ProjectState(project=ProjectContext(id="gemini_seasonal_demo"))

turn_1 = (
    "We are a developer with a preventive product for a seasonal infectious disease. "
    "Early clinical efficacy data exist, but protection duration and achievable coverage "
    "are unknown. We have a funding decision due in six months and assume protection "
    "covers the full transmission season."
)

print("--- TURN 1 ---")
state, advice_1, flagged_1 = run_consultation_turn(state, turn_1, client)
print("Active modules:", state.session.active_modules)
print("Summary:\n", advice_1.summary)
print("Questions:", advice_1.questions)
save_state(state, "Turn 1 initial intake")

turn_2 = (
    "New update: follow-up data suggests protection may last only three months, "
    "and cold-chain capacity in our target region is limited."
)

print("\n--- TURN 2 ---")
state, advice_2, flagged_2 = run_consultation_turn(state, turn_2, client)
print("Flagged IDs:", flagged_2)
print("Active modules:", state.session.active_modules)
print("Summary:\n", advice_2.summary)
print("Warnings:", advice_2.warnings)
save_state(state, "Turn 2 evidence and constraint update")

print("\n--- EXPORTED ROADMAP PREVIEW ---")
print(export_roadmap_markdown(state))