# AI Job-Fit, Resume Gap & Mock Interview Agent

A minimal, single-service **FastAPI + LangGraph + Gemini** application combining:
1. **Resume Gap & Truthfulness Verifier Loop (`app/graph.py`)** — Extracts skills & bullets, scores job fit, rewrites 3 bullets aligned to the JD, and audits every rewrite against the original resume (up to 2 self-correction passes).
2. **Stateful Mock Interviewer Swarm (`app/interview_graph.py`)** — Uses `langgraph.types.Command(goto=...)` and `MemorySaver` (`thread_id = session_id`) to dynamically hand off between a **Hiring Manager (Behavioral)** and **Tech Lead (Technical)** before generating a structured `InterviewScorecard`.

## Architecture

```text
POST /analyze (PDF <= 2MB or text + job_description)
  └─► Graph 1 (extract -> score -> rewrite <-> verify) ──► returns Gap Audit + session_id

POST /interview/start    (session_id)              ──► MemorySaver[thread_id=session_id]
POST /interview/chat     (session_id, user_message) ──► entry_router -> behavioral_agent <-> technical_agent (Command)
POST /interview/feedback (session_id)              ──► evaluate_interview -> InterviewScorecard
```

## Project Structure

```text
resume-gap-agent/
├── app/
│   ├── __init__.py
│   ├── main.py              # FastAPI endpoints (/analyze, /interview/start, /interview/chat, /interview/feedback, GET /)
│   ├── schemas.py           # Strict Pydantic v2 models for both graphs
│   ├── graph.py             # Graph 1: 4-node Resume Gap & Truthfulness Verifier loop
│   ├── interview_graph.py   # Graph 2: Stateful Mock Interviewer Swarm with Command(goto=...) handoffs
│   └── pdf_utils.py         # Safe PDF text extraction with 2MB limit check
├── static/
│   └── index.html           # Clean 2-tab UI (Tab 1: Resume Audit, Tab 2: Live Mock Interview)
├── requirements.txt
├── .env.example
└── README.md
```

## Run Locally

1. Navigate to the project directory:
   ```powershell
   cd c:\chaos\resume-gap-agent
   ```

2. Create and activate a Python 3.11+ virtual environment:
   ```powershell
   python -m venv .venv
   .venv\Scripts\Activate.ps1
   # macOS / Linux: source .venv/bin/activate
   ```

3. Install dependencies:
   ```powershell
   pip install -r requirements.txt
   ```

4. Configure your Gemini API key:
   ```powershell
   copy .env.example .env
   # Edit .env and set GOOGLE_API_KEY=<your-gemini-api-key>
   ```

5. Start the FastAPI server:
   ```powershell
   uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
   ```

6. Open `http://localhost:8000` in your browser (Swagger API docs at `http://localhost:8000/docs`).

## Deploy on Render (Single Web Service)

1. Push `resume-gap-agent` to GitHub/GitLab.
2. In the **Render Dashboard**, click **New +** → **Web Service** and connect your repository.
3. Configure:
   - **Root Directory**: `resume-gap-agent` (leave blank if `resume-gap-agent` is the repo root)
   - **Runtime**: `Python 3`
   - **Build Command**: `pip install -r requirements.txt`
   - **Start Command**: `uvicorn app.main:app --host 0.0.0.0 --port $PORT`
   - **Health Check Path**: `/health`
4. Add Environment Variables:
   - `GOOGLE_API_KEY` = your Google Gemini API key
   - `GEMINI_MODEL` = `gemini-3.5-flash-lite` (optional)
5. Click **Create Web Service**.
