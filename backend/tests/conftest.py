import sys
import os
from unittest.mock import MagicMock, patch

import pytest

# Add backend directory to path so imports work
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


@pytest.fixture
def mock_config():
    """Shared mock config matching the real Config dataclass fields."""
    cfg = MagicMock()
    cfg.CHUNK_SIZE = 800
    cfg.CHUNK_OVERLAP = 100
    cfg.CHROMA_PATH = "./test_chroma"
    cfg.EMBEDDING_MODEL = "all-MiniLM-L6-v2"
    cfg.MAX_RESULTS = 5
    cfg.ANTHROPIC_API_KEY = "test-key"
    cfg.ANTHROPIC_MODEL = "test-model"
    cfg.MAX_HISTORY = 2
    return cfg


@pytest.fixture
def mock_rag_system():
    """A MagicMock standing in for RAGSystem with common return values preset."""
    rag = MagicMock()
    rag.query.return_value = ("This is a test answer.", ["Source A"])
    rag.session_manager.create_session.return_value = "session_1"
    rag.get_course_analytics.return_value = {
        "total_courses": 2,
        "course_titles": ["Intro to AI", "Advanced ML"],
    }
    return rag


@pytest.fixture
def test_app(mock_rag_system):
    """Create a minimal FastAPI app that mirrors production routes but skips
    static-file mounting (which requires the frontend directory to exist)."""
    from fastapi import FastAPI, HTTPException
    from pydantic import BaseModel
    from typing import List, Optional

    app = FastAPI()

    class QueryRequest(BaseModel):
        query: str
        session_id: Optional[str] = None

    class QueryResponse(BaseModel):
        answer: str
        sources: List[str]
        session_id: str

    class CourseStats(BaseModel):
        total_courses: int
        course_titles: List[str]

    rag_system = mock_rag_system

    @app.post("/api/query", response_model=QueryResponse)
    async def query_documents(request: QueryRequest):
        try:
            session_id = request.session_id
            if not session_id:
                session_id = rag_system.session_manager.create_session()
            answer, sources = rag_system.query(request.query, session_id)
            return QueryResponse(answer=answer, sources=sources, session_id=session_id)
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))

    @app.post("/api/reset")
    async def reset_session(request: QueryRequest):
        if request.session_id:
            rag_system.session_manager.clear_session(request.session_id)
        return {"status": "ok"}

    @app.get("/api/courses", response_model=CourseStats)
    async def get_course_stats():
        try:
            analytics = rag_system.get_course_analytics()
            return CourseStats(
                total_courses=analytics["total_courses"],
                course_titles=analytics["course_titles"],
            )
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))

    return app


@pytest.fixture
def client(test_app):
    """HTTPX-based TestClient for the test FastAPI app."""
    from starlette.testclient import TestClient

    return TestClient(test_app)
