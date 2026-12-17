"""4-node LangGraph workflow with a Truthfulness Verifier self-correction loop."""

import os
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal, TypeVar

from dotenv import load_dotenv
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel

from app.schemas import (
    AgentState,
    ExtractedProfile,
    FitScoreResult,
    RewriteResult,
    VerificationResult,
)

ENV_PATH = Path(__file__).resolve().parent.parent / ".env"
load_dotenv(dotenv_path=ENV_PATH)

DEFAULT_MODEL_NAME = "gemini-3.5-flash-lite"
MAX_REVISIONS = 2

TModel = TypeVar("TModel", bound=BaseModel)
_resolved_model_override: str | None = None


@lru_cache(maxsize=8)
def get_llm(
    temperature: float = 0.0,
    model_name: str | None = None,
) -> ChatGoogleGenerativeAI:
    """Create and cache a Gemini chat model instance."""
    load_dotenv(dotenv_path=ENV_PATH, override=False)
    api_key = (
        (os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY") or "")
        .strip()
        .strip('"')
        .strip("'")
    )
    if not api_key or api_key == "your_google_gemini_api_key_here":
        raise RuntimeError(
            "GOOGLE_API_KEY environment variable is not configured. "
            "Create a .env file in resume-gap-agent/ (copied from .env.example) with your GOOGLE_API_KEY."
        )
    selected_model = (
        model_name
        or _resolved_model_override
        or os.getenv("GEMINI_MODEL")
        or DEFAULT_MODEL_NAME
    ).strip()
    return ChatGoogleGenerativeAI(
        model=selected_model,
        temperature=temperature,
        google_api_key=api_key,
    )


async def invoke_structured(
    schema: type[TModel],
    messages: list[BaseMessage],
    temperature: float = 0.0,
) -> TModel:
    """Invoke Gemini structured output, falling back to gemini-3.5-flash-lite on 404 NOT_FOUND."""
    global _resolved_model_override

    llm = get_llm(temperature=temperature)
    try:
        return await llm.with_structured_output(schema).ainvoke(messages)
    except Exception as exc:
        err_text = str(exc)
        is_not_found = "NOT_FOUND" in err_text or "404" in err_text
        if is_not_found and getattr(llm, "model", "") != DEFAULT_MODEL_NAME:
            _resolved_model_override = DEFAULT_MODEL_NAME
            fallback_llm = get_llm(
                temperature=temperature, model_name=DEFAULT_MODEL_NAME
            )
            return await fallback_llm.with_structured_output(schema).ainvoke(
                messages
            )
        raise


async def extract_node(state: AgentState) -> dict[str, Any]:
    """Extract required JD skills and current resume skills + bullet points."""
    system_prompt = (
        "You are an expert technical recruiter and resume parser. "
        "Extract structured skills from the Job Description and from the Resume accurately. "
        "For resume_bullets, extract distinct experience or project achievement bullets verbatim "
        "or near-verbatim from the resume without adding or embellishing anything."
    )
    user_prompt = (
        f"=== JOB DESCRIPTION ===\n{state['job_description']}\n\n"
        f"=== RESUME ===\n{state['resume_text']}"
    )

    extracted = await invoke_structured(
        ExtractedProfile,
        [SystemMessage(content=system_prompt), HumanMessage(content=user_prompt)],
        temperature=0.0,
    )
    return {"extracted": extracted}


async def score_node(state: AgentState) -> dict[str, Any]:
    """Compute a 0-100 match score, matched/missing skills, and a 2-sentence fit summary."""
    extracted = state["extracted"]
    if extracted is None:
        raise ValueError("ExtractedProfile is missing before score_node.")

    system_prompt = (
        "You are a calibrated hiring evaluator. Compare the candidate's resume skills and experience "
        "against the job description's required skills. "
        "Compute an honest 0-100 match_score, list matched_skills and missing_skills (preserving clear "
        "skill names from the JD), and write fit_summary as EXACTLY 2 concise sentences."
    )
    user_prompt = (
        f"Required JD Skills: {extracted.required_skills}\n"
        f"Candidate Resume Skills: {extracted.resume_skills}\n\n"
        f"=== JOB DESCRIPTION ===\n{state['job_description']}\n\n"
        f"=== RESUME ===\n{state['resume_text']}"
    )

    score_result = await invoke_structured(
        FitScoreResult,
        [SystemMessage(content=system_prompt), HumanMessage(content=user_prompt)],
        temperature=0.0,
    )
    return {"score_result": score_result}


async def rewrite_node(state: AgentState) -> dict[str, Any]:
    """Rewrite 3 existing resume bullets to align with the JD without fabricating facts."""
    extracted = state["extracted"]
    score_result = state["score_result"]
    verification = state.get("verification")
    next_revision = state.get("revision_count", 0) + 1

    bullets_text = (
        "\n".join(f"- {b}" for b in extracted.resume_bullets)
        if extracted and extracted.resume_bullets
        else "Extract and use 3 concrete experience statements directly from the resume text."
    )

    feedback_block = ""
    if verification is not None and not verification.is_truthful:
        previous_attempts = "\n".join(
            f"- Original: {b.original_bullet}\n  Rejected Tailored: {b.tailored_bullet}"
            for b in state.get("rewritten_bullets", [])
        )
        claims_text = (
            "\n".join(f"- {c}" for c in verification.hallucinated_claims)
            or "None listed"
        )
        feedback_block = (
            "\n\n=== PREVIOUS VERIFICATION FAILED — FIX THESE ERRORS ===\n"
            f"Previous Rewrites:\n{previous_attempts}\n\n"
            f"Hallucinated Claims Flagged:\n{claims_text}\n\n"
            f"Verifier Feedback:\n{verification.feedback}\n"
            "You MUST remove all flagged claims and stick strictly to facts present in the original resume."
        )

    matched = score_result.matched_skills if score_result else []
    missing = score_result.missing_skills if score_result else []

    system_prompt = (
        "You are a truthful executive resume editor. Select 3 existing resume bullets and rewrite them "
        "to emphasize alignment with the target Job Description (e.g., clearer action verbs, stronger framing, "
        "highlighting relevant overlapping technologies already present in the resume). "
        "STRICT TRUTHFULNESS RULES:\n"
        "1. NEVER invent metrics, percentages, dollar amounts, scale numbers, or timeframes not in the resume.\n"
        "2. NEVER add tools, languages, frameworks, certifications, or responsibilities the candidate did not state.\n"
        "3. NEVER copy missing JD skills into the bullet unless the original resume already demonstrates them.\n"
        "4. Preserve the exact original_bullet text alongside each tailored_bullet."
    )
    user_prompt = (
        f"Matched Skills to Emphasize: {matched}\n"
        f"Missing Skills (DO NOT fabricate these): {missing}\n\n"
        f"Extracted Resume Bullets:\n{bullets_text}\n\n"
        f"=== FULL ORIGINAL RESUME ===\n{state['resume_text']}\n\n"
        f"=== TARGET JOB DESCRIPTION ===\n{state['job_description']}"
        f"{feedback_block}"
    )

    rewrite_result = await invoke_structured(
        RewriteResult,
        [SystemMessage(content=system_prompt), HumanMessage(content=user_prompt)],
        temperature=0.2,
    )
    return {
        "rewritten_bullets": rewrite_result.bullets[:3],
        "revision_count": next_revision,
    }


async def verify_node(state: AgentState) -> dict[str, Any]:
    """Strictly audit rewritten bullets against the original resume for hallucinations."""
    rewritten_pairs = "\n\n".join(
        f"Bullet {idx + 1}:\n"
        f"  Original: {item.original_bullet}\n"
        f"  Tailored: {item.tailored_bullet}"
        for idx, item in enumerate(state.get("rewritten_bullets", []))
    )

    system_prompt = (
        "You are a strict Truthfulness Auditor for resume rewrites. "
        "Compare EVERY rewritten bullet against the Full Original Resume. "
        "Flag ANY claim in a tailored bullet that is not directly supported by the original resume, including:\n"
        "- Invented or altered numbers, metrics, percentages, latencies, or team sizes\n"
        "- Added tools, frameworks, cloud services, or methodologies not mentioned in the resume\n"
        "- Inflated scope, seniority, ownership, or business outcomes not evidenced in the resume\n"
        "Set is_truthful=True ONLY if all rewritten bullets are 100% factually faithful to the original resume. "
        "If anything is fabricated or extrapolated, set is_truthful=False, list every issue in hallucinated_claims, "
        "and provide concrete correction instructions in feedback."
    )
    user_prompt = (
        f"=== FULL ORIGINAL RESUME ===\n{state['resume_text']}\n\n"
        f"=== REWRITTEN BULLETS TO AUDIT ===\n{rewritten_pairs}"
    )

    verification = await invoke_structured(
        VerificationResult,
        [SystemMessage(content=system_prompt), HumanMessage(content=user_prompt)],
        temperature=0.0,
    )
    return {"verification": verification}


def should_continue(state: AgentState) -> Literal["rewrite_node", "__end__"]:
    """Route to END if verified truthful or max revisions reached; otherwise retry rewrite."""
    verification = state.get("verification")
    revision_count = state.get("revision_count", 0)

    if verification is not None and verification.is_truthful:
        return END
    if revision_count >= MAX_REVISIONS:
        return END
    return "rewrite_node"


def build_graph():
    """Compile and return the 4-node LangGraph workflow."""
    builder = StateGraph(AgentState)

    builder.add_node("extract_node", extract_node)
    builder.add_node("score_node", score_node)
    builder.add_node("rewrite_node", rewrite_node)
    builder.add_node("verify_node", verify_node)

    builder.add_edge(START, "extract_node")
    builder.add_edge("extract_node", "score_node")
    builder.add_edge("score_node", "rewrite_node")
    builder.add_edge("rewrite_node", "verify_node")
    builder.add_conditional_edges(
        "verify_node",
        should_continue,
        {
            "rewrite_node": "rewrite_node",
            END: END,
        },
    )

    return builder.compile()


agent_graph = build_graph()
