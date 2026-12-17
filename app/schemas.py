"""Strict Pydantic v2 models for Resume Gap Audit and Mock Interview Swarm graphs."""

from typing import Annotated, Literal, Optional, TypedDict
from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Module 1: Resume Gap & Truthfulness Verifier Schemas
# ---------------------------------------------------------------------------

class ExtractedProfile(BaseModel):
    """Structured extraction of JD requirements and resume contents."""

    required_skills: list[str] = Field(
        default_factory=list,
        description="Core technical and soft skills explicitly required or strongly preferred in the job description.",
    )
    resume_skills: list[str] = Field(
        default_factory=list,
        description="Skills, tools, languages, and frameworks clearly evidenced in the resume.",
    )
    resume_bullets: list[str] = Field(
        default_factory=list,
        description="Distinct experience or project bullet points extracted verbatim or near-verbatim from the resume.",
    )


class FitScoreResult(BaseModel):
    """Job-fit evaluation comparing extracted resume skills against JD requirements."""

    match_score: int = Field(
        ...,
        ge=0,
        le=100,
        description="Overall job-fit match percentage from 0 to 100.",
    )
    matched_skills: list[str] = Field(
        default_factory=list,
        description="Required JD skills that are supported by the candidate's resume.",
    )
    missing_skills: list[str] = Field(
        default_factory=list,
        description="Required JD skills missing or not clearly demonstrated in the resume.",
    )
    fit_summary: str = Field(
        ...,
        description="A concise, objective 2-sentence summary of the candidate's fit and primary gaps.",
    )


class RewrittenBullet(BaseModel):
    """Pair of an original resume bullet and its JD-tailored version."""

    original_bullet: str = Field(
        ...,
        description="The exact original bullet point from the candidate's resume.",
    )
    tailored_bullet: str = Field(
        ...,
        description="The rewritten bullet point emphasizing JD-relevant framing without adding any unverified facts.",
    )


class RewriteResult(BaseModel):
    """Output of the bullet rewriting node."""

    bullets: list[RewrittenBullet] = Field(
        ...,
        min_length=1,
        max_length=3,
        description="Exactly 3 tailored resume bullets (or fewer only if the resume contains fewer than 3 bullets).",
    )


class VerificationResult(BaseModel):
    """Audit result produced by the Truthfulness Verifier node."""

    is_truthful: bool = Field(
        ...,
        description="True only if every claim, metric, tool, and outcome in all rewritten bullets is grounded in the original resume.",
    )
    hallucinated_claims: list[str] = Field(
        default_factory=list,
        description="Specific fabricated metrics, tools, titles, or claims found in the rewritten bullets. Empty if truthful.",
    )
    feedback: str = Field(
        default="",
        description="Actionable correction instructions for the rewriter if any claims were flagged; brief confirmation otherwise.",
    )


class AgentState(TypedDict):
    """Shared state passed across the 4-node Resume Audit LangGraph workflow."""

    resume_text: str
    job_description: str
    extracted: Optional[ExtractedProfile]
    score_result: Optional[FitScoreResult]
    rewritten_bullets: list[RewrittenBullet]
    verification: Optional[VerificationResult]
    revision_count: int


# ---------------------------------------------------------------------------
# Module 2: Mock Interviewer Swarm Schemas
# ---------------------------------------------------------------------------

AgentName = Literal["behavioral_agent", "technical_agent"]


class AgentTurnOutput(BaseModel):
    """Structured turn response returned by Behavioral and Technical agents."""

    reply: str = Field(
        ...,
        description="A single, focused interview question (optionally preceded by a brief 1-sentence acknowledgement).",
    )
    should_handoff: bool = Field(
        default=False,
        description="True if the conversation should immediately hand off to the other specialist agent.",
    )
    handoff_reason: str = Field(
        default="",
        description="Clear, concise reason for handing off to the other specialist agent; empty if not handing off.",
    )


class InterviewState(TypedDict):
    """Shared stateful memory persisted per thread_id in MemorySaver."""

    messages: Annotated[list[BaseMessage], add_messages]
    resume_text: str
    jd_text: str
    missing_skills: list[str]
    active_agent: AgentName
    handoff_reason: Optional[str]
    turn_count: int
    consecutive_agent_turns: int
    just_handed_off: bool
    handoff_occurred: bool


class ProctoringEvent(BaseModel):
    """Single client-side proctoring / integrity event recorded during the interview."""

    timestamp: str
    type: str
    severity: Literal["low", "medium", "high"]
    detail: str


class InterviewScorecard(BaseModel):
    """Structured final evaluation generated from the interview transcript and proctoring logs."""

    overall_score: int = Field(..., ge=0, le=100)
    technical_depth_score: int = Field(..., ge=0, le=100)
    communication_score: int = Field(..., ge=0, le=100)
    integrity_score: int = Field(..., ge=0, le=100)
    proctoring_status: Literal["Clean", "Flagged - Minor", "Flagged - High Risk"]
    malpractice_summary: str
    strengths: list[str] = Field(default_factory=list)
    areas_to_improve: list[str] = Field(default_factory=list)
    hiring_recommendation: Literal["Strong Hire", "Hire", "Lean Hire", "No Hire"]


# ---------------------------------------------------------------------------
# FastAPI Request / Response Models
# ---------------------------------------------------------------------------

class AnalyzeResponse(BaseModel):
    """API response schema returned by POST /analyze."""

    session_id: str
    match_score: int = Field(..., ge=0, le=100)
    fit_summary: str
    matched_skills: list[str]
    missing_skills: list[str]
    required_skills: list[str]
    resume_skills: list[str]
    tailored_bullets: list[RewrittenBullet]
    is_truthful: bool
    hallucinated_claims: list[str]
    verification_feedback: str
    revision_count: int


class InterviewStartRequest(BaseModel):
    """Request payload for POST /interview/start."""

    session_id: str = Field(..., min_length=1)


class InterviewStartResponse(BaseModel):
    """Response payload for POST /interview/start."""

    session_id: str
    agent_name: AgentName
    message: str
    handoff_reason: Optional[str] = None


class InterviewChatRequest(BaseModel):
    """Request payload for POST /interview/chat."""

    session_id: str = Field(..., min_length=1)
    user_message: str = Field(..., min_length=1)


class InterviewChatResponse(BaseModel):
    """Response payload for POST /interview/chat."""

    session_id: str
    agent_name: AgentName
    message: str
    handoff_occurred: bool
    handoff_reason: Optional[str] = None
    turn_count: int


class InterviewFeedbackRequest(BaseModel):
    """Request payload for POST /interview/feedback."""

    session_id: str = Field(..., min_length=1)
    proctoring_logs: list[ProctoringEvent] = Field(default_factory=list)
