# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

A RAG (Retrieval-Augmented Generation) chatbot that answers questions about course materials. Users ask questions via a web chat UI, the system searches course content using semantic similarity, and Claude synthesizes answers from the retrieved context.

## Package Management

Always use `uv` to manage dependencies, run the server, and execute Python files (e.g., `uv run python script.py`). Never use `pip` or bare `python` directly.

## Commands

```bash
# Install dependencies
uv sync

# Run the application (from repo root)
./run.sh
# Or manually:
cd backend && uv run uvicorn app:app --reload --port 8000

# App available at http://localhost:8000
# API docs at http://localhost:8000/docs
```

## Environment Setup

Requires a `.env` file in the repo root with `ANTHROPIC_API_KEY=<key>`. Copy from `.env.example`.

## Architecture

**Two-call agentic pattern**: User queries go through two Claude API calls. The first call provides Claude with a `search_course_content` tool — Claude decides whether to search or answer directly. If the tool is called, search results are fed back in a second call (without tools) for Claude to synthesize a final answer.

**Key data flow**: `app.py` (FastAPI endpoint) → `rag_system.py` (orchestrator) → `ai_generator.py` (Claude API with tool loop) → `search_tools.py` (tool execution) → `vector_store.py` (ChromaDB queries)

**Two ChromaDB collections**:
- `course_catalog` — one entry per course (title as document text + metadata). Used for fuzzy course name resolution via semantic search.
- `course_content` — chunked course text with metadata (course_title, lesson_number, chunk_index). This is what gets searched for actual content retrieval.

**Document format**: Course `.txt` files in `docs/` follow a structured format: first 3 lines are metadata (Course Title/Link/Instructor), then `Lesson N: Title` markers separate content sections. Documents are loaded into ChromaDB on server startup.

**Frontend**: Vanilla HTML/CSS/JS served as static files by FastAPI. Uses `marked.js` for markdown rendering. Session ID is obtained from the first API response and sent with subsequent requests.

**Session management**: In-memory only (no persistence). Conversation history is formatted as text and appended to the system prompt, limited to `MAX_HISTORY` (2) exchanges.

## API Endpoints

- `POST /api/query` — `{ query, session_id? }` → `{ answer, sources, session_id }`
- `GET /api/courses` — returns `{ total_courses, course_titles }`

## Key Configuration (backend/config.py)

- Model: `claude-sonnet-4-20250514`
- Embeddings: `all-MiniLM-L6-v2` via sentence-transformers
- Chunk size: 800 chars, overlap: 100 chars
- Max search results: 5
