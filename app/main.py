"""FastAPI application serving Resume Gap Audit and Mock Interview Swarm APIs + UI."""

import uuid
from pathlib import Path
from typing import Any, Optional

from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse

from app.graph import agent_graph
from app.interview_graph import (
    evaluate_interview,
    interview_graph,
    process_interview_turn,
    start_interview_session,
)
from app.pdf_utils import PDFValidationError, extract_text_from_upload
from app.schemas import (
    AgentState,
    AnalyzeResponse,
    InterviewChatRequest,
    InterviewChatResponse,
    InterviewFeedbackRequest,
    InterviewScorecard,
    InterviewStartRequest,
    InterviewStartResponse,
)

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent
INDEX_HTML_PATH = BASE_DIR / "static" / "index.html"
MAX_TEXT_CHARS = 50_000

# In-memory session registry mapping session_id -> analyzed resume/JD context
SESSION_STORE: dict[str, dict[str, Any]] = {}

app = FastAPI(
    title="AI Job-Fit, Resume Gap & Mock Interview Agent",
    description="LangGraph-powered resume gap auditor with Truthfulness Verifier loop and stateful Mock Interviewer Swarm.",
    version="1.1.0",
)


@app.get("/", include_in_schema=False)
async def serve_index() -> FileResponse:
    """Serve the single-page Tailwind + Vanilla JS 2-tab dashboard."""
    if not INDEX_HTML_PATH.exists():
        raise HTTPException(status_code=404, detail="Frontend index.html not found.")
    return FileResponse(INDEX_HTML_PATH, media_type="text/html")


@app.get("/health")
async def health_check() -> dict[str, str]:
    """Health check endpoint for Render and local monitoring."""
    return {"status": "ok"}


@app.post("/analyze", response_model=AnalyzeResponse)
async def analyze_fit(
    job_description: Optional[str] = Form(None, description="Target job description text"),
    jd_text: Optional[str] = Form(None, description="Alias for job_description"),
    resume_text: Optional[str] = Form(None, description="Pasted plain-text resume"),
    resume_file: Optional[UploadFile] = File(None, description="Resume PDF (max 2MB)"),
) -> AnalyzeResponse:
    """Analyze resume-to-JD fit, rewrite 3 bullets, verify truthfulness, and initialize an interview session."""
    cleaned_jd = (job_description or jd_text or "").strip()
    if len(cleaned_jd) < 20:
        raise HTTPException(
            status_code=400,
            detail="Please provide a meaningful job description (at least 20 characters).",
        )
    if len(cleaned_jd) > MAX_TEXT_CHARS:
        raise HTTPException(
            status_code=400,
            detail=f"Job description exceeds {MAX_TEXT_CHARS:,} characters.",
        )

    extracted_resume = ""
    has_uploaded_file = (
        resume_file is not None and bool((resume_file.filename or "").strip())
    )

    if has_uploaded_file and resume_file is not None:
        try:
            extracted_resume = await extract_text_from_upload(resume_file)
        except PDFValidationError as exc:
            raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc
        finally:
            await resume_file.close()
    elif resume_text and resume_text.strip():
        extracted_resume = resume_text.strip()
    else:
        raise HTTPException(
            status_code=400,
            detail="Please upload a resume PDF (max 2 MB) or paste your resume text.",
        )

    if len(extracted_resume) < 30:
        raise HTTPException(
            status_code=400,
            detail="Resume content is too short to analyze (at least 30 characters required).",
        )
    if len(extracted_resume) > MAX_TEXT_CHARS:
        raise HTTPException(
            status_code=400,
            detail=f"Resume text exceeds {MAX_TEXT_CHARS:,} characters.",
        )

    initial_state: AgentState = {
        "resume_text": extracted_resume,
        "job_description": cleaned_jd,
        "extracted": None,
        "score_result": None,
        "rewritten_bullets": [],
        "verification": None,
        "revision_count": 0,
    }

    try:
        final_state = await agent_graph.ainvoke(initial_state)
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Analysis failed while running the AI workflow: {exc}",
        ) from exc

    extracted = final_state.get("extracted")
    score_result = final_state.get("score_result")
    verification = final_state.get("verification")
    bullets = final_state.get("rewritten_bullets", [])
    revision_count = final_state.get("revision_count", 1)

    if extracted is None or score_result is None or verification is None:
        raise HTTPException(
            status_code=500,
            detail="Workflow completed with incomplete output.",
        )

    session_id = str(uuid.uuid4())
    SESSION_STORE[session_id] = {
        "resume_text": extracted_resume,
        "jd_text": cleaned_jd,
        "missing_skills": score_result.missing_skills,
        "interview_started": False,
    }

    return AnalyzeResponse(
        session_id=session_id,
        match_score=score_result.match_score,
        fit_summary=score_result.fit_summary,
        matched_skills=score_result.matched_skills,
        missing_skills=score_result.missing_skills,
        required_skills=extracted.required_skills,
        resume_skills=extracted.resume_skills,
        tailored_bullets=bullets,
        is_truthful=verification.is_truthful,
        hallucinated_claims=verification.hallucinated_claims,
        verification_feedback=verification.feedback,
        revision_count=revision_count,
    )


def _get_session_or_404(session_id: str) -> dict[str, Any]:
    """Fetch stored session context or raise HTTP 404."""
    session = SESSION_STORE.get(session_id.strip())
    if session is None:
        raise HTTPException(
            status_code=404,
            detail="Unknown or expired session_id. Please run a Resume Audit first.",
        )
    return session


@app.post("/interview/start", response_model=InterviewStartResponse)
async def interview_start(payload: InterviewStartRequest) -> InterviewStartResponse:
    """Start the mock interview with behavioral_agent asking a tailored opening question."""
    session = _get_session_or_404(payload.session_id)

    if session.get("interview_started"):
        snapshot = await interview_graph.aget_state(
            {"configurable": {"thread_id": payload.session_id}}
        )
        if snapshot and snapshot.values and snapshot.values.get("messages"):
            first_msg = snapshot.values["messages"][0]
            return InterviewStartResponse(
                session_id=payload.session_id,
                agent_name="behavioral_agent",
                message=str(first_msg.content),
                handoff_reason=None,
            )

    try:
        result = await start_interview_session(
            session_id=payload.session_id,
            resume_text=session["resume_text"],
            jd_text=session["jd_text"],
            missing_skills=session["missing_skills"],
        )
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Failed to start mock interview: {exc}",
        ) from exc

    session["interview_started"] = True
    return InterviewStartResponse(
        session_id=payload.session_id,
        agent_name=result["agent_name"],
        message=result["message"],
        handoff_reason=result["handoff_reason"],
    )


@app.post("/interview/chat", response_model=InterviewChatResponse)
async def interview_chat(payload: InterviewChatRequest) -> InterviewChatResponse:
    """Submit a candidate answer and receive the next specialist question."""
    session = _get_session_or_404(payload.session_id)
    if not session.get("interview_started"):
        raise HTTPException(
            status_code=400,
            detail="Interview has not been started for this session_id. Call /interview/start first.",
        )

    cleaned_msg = payload.user_message.strip()
    if not cleaned_msg:
        raise HTTPException(status_code=400, detail="user_message cannot be empty.")
    if len(cleaned_msg) > 10_000:
        raise HTTPException(
            status_code=400,
            detail="user_message exceeds 10,000 characters.",
        )

    try:
        result = await process_interview_turn(payload.session_id, cleaned_msg)
    except KeyError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Failed to process interview turn: {exc}",
        ) from exc

    return InterviewChatResponse(
        session_id=payload.session_id,
        agent_name=result["agent_name"],
        message=result["message"],
        handoff_occurred=result["handoff_occurred"],
        handoff_reason=result["handoff_reason"],
        turn_count=result["turn_count"],
    )


@app.post("/interview/feedback", response_model=InterviewScorecard)
async def interview_feedback(payload: InterviewFeedbackRequest) -> InterviewScorecard:
    """Evaluate the saved interview transcript and return a structured InterviewScorecard."""
    session = _get_session_or_404(payload.session_id)
    if not session.get("interview_started"):
        raise HTTPException(
            status_code=400,
            detail="Interview has not been started for this session_id.",
        )

    try:
        return await evaluate_interview(payload.session_id, payload.proctoring_logs)
    except KeyError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Failed to generate interview scorecard: {exc}",
        ) from exc
