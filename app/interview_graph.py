"""Stateful Mock Interviewer Swarm with Command(goto=...) handoffs & MemorySaver."""

from typing import Literal
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command

from app.graph import invoke_structured
from app.schemas import (
    AgentName,
    AgentTurnOutput,
    InterviewScorecard,
    InterviewState,
    ProctoringEvent,
)

MAX_CONSECUTIVE_AGENT_TURNS = 2

VOICE_STYLE_RULES = (
    "VOICE-FRIENDLY OUTPUT RULES:\n"
    "- Keep your reply concise: 2 to 4 sentences maximum.\n"
    "- Write natural spoken English with NO markdown formatting (no bullet points, numbered lists, "
    "asterisks, bold text, headings, or backticks/code blocks).\n"
    "- End with exactly ONE clear, focused question."
)

interview_checkpointer = MemorySaver()


def _format_transcript(messages: list[BaseMessage]) -> str:
    """Format conversation messages with speaker labels for prompts and evaluation."""
    if not messages:
        return "(No messages yet)"

    lines: list[str] = []
    for msg in messages:
        if isinstance(msg, HumanMessage):
            speaker = "Candidate"
        elif isinstance(msg, AIMessage):
            speaker = (
                "Tech Lead (Technical)"
                if msg.name == "technical_agent"
                else "Hiring Manager (Behavioral)"
            )
        else:
            speaker = "System"
        lines.append(f"{speaker}: {msg.content}")
    return "\n\n".join(lines)


def entry_router(
    state: InterviewState,
) -> Command[Literal["behavioral_agent", "technical_agent"]]:
    """Route incoming turn to the currently active specialist agent."""
    active: AgentName = state.get("active_agent", "behavioral_agent")
    has_user_messages = any(
        isinstance(m, HumanMessage) for m in state.get("messages", [])
    )
    next_turn_count = (
        state.get("turn_count", 0) + 1
        if has_user_messages
        else state.get("turn_count", 0)
    )

    return Command(
        goto=active,
        update={
            "turn_count": next_turn_count,
            "just_handed_off": False,
            "handoff_occurred": False,
            "handoff_reason": None,
        },
    )


async def behavioral_agent(
    state: InterviewState,
) -> Command[Literal["technical_agent", "__end__"]]:
    """Hiring Manager specializing in STAR behavioral questions and ownership."""
    messages = state.get("messages", [])
    has_user_messages = any(isinstance(m, HumanMessage) for m in messages)
    consecutive_turns = state.get("consecutive_agent_turns", 0)
    just_handed_off = state.get("just_handed_off", False)
    handoff_note = state.get("handoff_reason") or ""

    transcript = _format_transcript(messages)

    if not has_user_messages:
        system_prompt = (
            "You are a warm, sharp Hiring Manager conducting a live voice-enabled mock interview. "
            "Welcome the candidate briefly and ask an opening behavioral question tailored to their resume "
            "and the target job description (focusing on a past project, ownership, or teamwork using STAR). "
            "Set should_handoff=False and handoff_reason=''.\n"
            f"{VOICE_STYLE_RULES}"
        )
    else:
        system_prompt = (
            "You are a warm, sharp Hiring Manager conducting a live voice-enabled mock interview focusing on "
            "STAR-method answers, project ownership, teamwork, and communication.\n"
            f"{VOICE_STYLE_RULES}\n"
            "HANDOFF RULE: Set should_handoff=True ONLY IF (a) the candidate's latest answer mentions "
            "technical architecture, databases, APIs, AI/ML models, cloud infrastructure, or coding/debugging "
            "decisions that warrant deep technical probing, OR (b) you have already asked 2 behavioral turns. "
            "When setting should_handoff=True, provide a clear 1-sentence handoff_reason explaining why "
            "the Tech Lead should take over."
        )

    handoff_context = (
        f"\nContext from Tech Lead handoff: {handoff_note}\n"
        if just_handed_off and handoff_note
        else ""
    )

    user_prompt = (
        f"Consecutive Behavioral Turns So Far: {consecutive_turns}\n"
        f"Missing Skills Identified in Resume Gap Audit: {state.get('missing_skills', [])}\n"
        f"{handoff_context}\n"
        f"=== TARGET JOB DESCRIPTION ===\n{state['jd_text']}\n\n"
        f"=== CANDIDATE RESUME ===\n{state['resume_text']}\n\n"
        f"=== INTERVIEW TRANSCRIPT ===\n{transcript}"
    )

    output = await invoke_structured(
        AgentTurnOutput,
        [SystemMessage(content=system_prompt), HumanMessage(content=user_prompt)],
        temperature=0.3,
    )

    should_handoff_now = (
        has_user_messages
        and not just_handed_off
        and (output.should_handoff or consecutive_turns >= MAX_CONSECUTIVE_AGENT_TURNS)
    )

    if should_handoff_now:
        reason = (
            output.handoff_reason.strip()
            or "Candidate touched on technical implementation; handing off to Tech Lead for deep-dive probing."
        )
        return Command(
            goto="technical_agent",
            update={
                "active_agent": "technical_agent",
                "handoff_reason": reason,
                "handoff_occurred": True,
                "just_handed_off": True,
                "consecutive_agent_turns": 0,
            },
        )

    ai_message = AIMessage(content=output.reply.strip(), name="behavioral_agent")
    return Command(
        goto=END,
        update={
            "messages": [ai_message],
            "active_agent": "behavioral_agent",
            "consecutive_agent_turns": consecutive_turns + 1,
            "just_handed_off": False,
        },
    )


async def technical_agent(
    state: InterviewState,
) -> Command[Literal["behavioral_agent", "__end__"]]:
    """Senior Tech Lead focusing on system design, debugging, and missing skills."""
    messages = state.get("messages", [])
    consecutive_turns = state.get("consecutive_agent_turns", 0)
    just_handed_off = state.get("just_handed_off", False)
    handoff_note = state.get("handoff_reason") or ""
    transcript = _format_transcript(messages)

    system_prompt = (
        "You are a Senior Tech Lead conducting the technical portion of a live voice-enabled mock interview. "
        "Focus on system design, architecture trade-offs, debugging, and specifically probe the candidate's "
        "resume projects and the JD's missing_skills.\n"
        f"{VOICE_STYLE_RULES}\n"
        "HANDOFF RULE: Set should_handoff=True ONLY IF (a) the candidate's latest answer shifts toward "
        "team conflict, stakeholder management, deadlines, or non-technical product impact, OR "
        "(b) you have already probed technical concepts for 2 consecutive technical turns. "
        "When setting should_handoff=True, provide a clear 1-sentence handoff_reason explaining why "
        "the Hiring Manager should take back the conversation."
    )

    handoff_context = (
        f"\nYou just received a handoff from the Hiring Manager: {handoff_note}\n"
        "Smoothly pick up the thread and ask ONE focused technical question.\n"
        if just_handed_off and handoff_note
        else ""
    )

    user_prompt = (
        f"Consecutive Technical Turns So Far: {consecutive_turns}\n"
        f"Missing Skills to Probe: {state.get('missing_skills', [])}\n"
        f"{handoff_context}\n"
        f"=== TARGET JOB DESCRIPTION ===\n{state['jd_text']}\n\n"
        f"=== CANDIDATE RESUME ===\n{state['resume_text']}\n\n"
        f"=== INTERVIEW TRANSCRIPT ===\n{transcript}"
    )

    output = await invoke_structured(
        AgentTurnOutput,
        [SystemMessage(content=system_prompt), HumanMessage(content=user_prompt)],
        temperature=0.3,
    )

    should_handoff_now = (
        not just_handed_off
        and (output.should_handoff or consecutive_turns >= MAX_CONSECUTIVE_AGENT_TURNS)
    )

    if should_handoff_now:
        reason = (
            output.handoff_reason.strip()
            or "Technical depth assessed; handing back to Hiring Manager for leadership and delivery questions."
        )
        return Command(
            goto="behavioral_agent",
            update={
                "active_agent": "behavioral_agent",
                "handoff_reason": reason,
                "handoff_occurred": True,
                "just_handed_off": True,
                "consecutive_agent_turns": 0,
            },
        )

    ai_message = AIMessage(content=output.reply.strip(), name="technical_agent")
    return Command(
        goto=END,
        update={
            "messages": [ai_message],
            "active_agent": "technical_agent",
            "consecutive_agent_turns": consecutive_turns + 1,
            "just_handed_off": False,
        },
    )


def build_interview_graph():
    """Compile the stateful Mock Interviewer Swarm graph with MemorySaver."""
    builder = StateGraph(InterviewState)

    builder.add_node("entry_router", entry_router)
    builder.add_node("behavioral_agent", behavioral_agent)
    builder.add_node("technical_agent", technical_agent)

    builder.add_edge(START, "entry_router")

    return builder.compile(checkpointer=interview_checkpointer)


interview_graph = build_interview_graph()


async def start_interview_session(
    session_id: str,
    resume_text: str,
    jd_text: str,
    missing_skills: list[str],
) -> dict:
    """Initialize a new checkpointer thread and produce the opening behavioral question."""
    config = {"configurable": {"thread_id": session_id}}
    initial_state: InterviewState = {
        "messages": [],
        "resume_text": resume_text,
        "jd_text": jd_text,
        "missing_skills": missing_skills,
        "active_agent": "behavioral_agent",
        "handoff_reason": None,
        "turn_count": 0,
        "consecutive_agent_turns": 0,
        "just_handed_off": False,
        "handoff_occurred": False,
    }
    final_state = await interview_graph.ainvoke(initial_state, config=config)
    last_message = final_state["messages"][-1]
    return {
        "agent_name": final_state["active_agent"],
        "message": str(last_message.content),
        "handoff_reason": final_state.get("handoff_reason"),
    }


async def process_interview_turn(session_id: str, user_message: str) -> dict:
    """Run one candidate reply through the stateful interview swarm."""
    config = {"configurable": {"thread_id": session_id}}
    snapshot = await interview_graph.aget_state(config)
    if not snapshot or not snapshot.values:
        raise KeyError("Interview session has not been started.")

    final_state = await interview_graph.ainvoke(
        {"messages": [HumanMessage(content=user_message.strip())]},
        config=config,
    )
    last_message = final_state["messages"][-1]
    return {
        "agent_name": final_state["active_agent"],
        "message": str(last_message.content),
        "handoff_occurred": bool(final_state.get("handoff_occurred", False)),
        "handoff_reason": final_state.get("handoff_reason"),
        "turn_count": int(final_state.get("turn_count", 0)),
    }


def _format_proctoring_logs(proctoring_logs: list[ProctoringEvent]) -> str:
    """Format client-side proctoring events for objective integrity evaluation."""
    if not proctoring_logs:
        return "None (0 integrity warnings recorded)."

    return "\n".join(
        f"- [{ev.timestamp}] {ev.type} (severity={ev.severity}): {ev.detail}"
        for ev in proctoring_logs
    )


async def evaluate_interview(
    session_id: str,
    proctoring_logs: list[ProctoringEvent] | None = None,
) -> InterviewScorecard:
    """Evaluate the saved conversation transcript and proctoring logs into a Scorecard."""
    config = {"configurable": {"thread_id": session_id}}
    snapshot = await interview_graph.aget_state(config)
    if not snapshot or not snapshot.values:
        raise KeyError("Interview session has not been started.")

    values = snapshot.values
    messages: list[BaseMessage] = values.get("messages", [])
    user_turns = [m for m in messages if isinstance(m, HumanMessage)]
    if not user_turns:
        raise ValueError(
            "Please answer at least one interview question before requesting feedback."
        )

    logs = proctoring_logs or []
    transcript = _format_transcript(messages)
    proctoring_report = _format_proctoring_logs(logs)

    system_prompt = (
        "You are an objective Hiring Committee Bar Raiser and Interview Integrity Reviewer. "
        "Evaluate the mock interview transcript against the target Job Description and the candidate's Resume, "
        "AND objectively evaluate the proctoring_logs.\n"
        "SCORING RULES:\n"
        "1. Score overall_score, technical_depth_score, and communication_score fairly (0-100), "
        "list concrete strengths and areas_to_improve grounded strictly in what the candidate said, "
        "and assign a hiring_recommendation ('Strong Hire', 'Hire', 'Lean Hire', or 'No Hire').\n"
        "2. Compute integrity_score (0-100), proctoring_status ('Clean', 'Flagged - Minor', or 'Flagged - High Risk'), "
        "and malpractice_summary objectively from the proctoring logs:\n"
        "   - If 0 events were logged: integrity_score=100, proctoring_status='Clean', and state that no violations occurred.\n"
        "   - Deduct points for high-severity violations (TAB_SWITCH, MULTIPLE_FACES_DETECTED, COPY_PASTE_ATTEMPT, "
        "repeated NO_FACE_DETECTED) and smaller deductions for medium/low events (FULLSCREEN_EXIT, LOOKING_AWAY, CAMERA_DISABLED).\n"
        "   - Use 'Flagged - High Risk' when high-severity violations occurred or integrity_score < 70; "
        "'Flagged - Minor' when only minor/medium events occurred or integrity_score is 70-94."
    )
    user_prompt = (
        f"Missing Skills Identified Prior to Interview: {values.get('missing_skills', [])}\n\n"
        f"=== PROCTORING & INTEGRITY LOGS ({len(logs)} events) ===\n{proctoring_report}\n\n"
        f"=== TARGET JOB DESCRIPTION ===\n{values.get('jd_text', '')}\n\n"
        f"=== CANDIDATE RESUME ===\n{values.get('resume_text', '')}\n\n"
        f"=== FULL INTERVIEW TRANSCRIPT ===\n{transcript}"
    )

    return await invoke_structured(
        InterviewScorecard,
        [SystemMessage(content=system_prompt), HumanMessage(content=user_prompt)],
        temperature=0.0,
    )
