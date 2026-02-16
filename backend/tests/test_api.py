"""Tests for FastAPI API endpoints.

Uses the test_app and client fixtures from conftest.py which create a minimal
FastAPI app with the same route logic as production, but without static-file
mounting (avoids needing the frontend directory in the test environment).
"""
import pytest


class TestQueryEndpoint:
    """Tests for POST /api/query"""

    def test_query_returns_answer_and_sources(self, client, mock_rag_system):
        """A valid query should return answer, sources, and session_id."""
        response = client.post("/api/query", json={"query": "What is RAG?"})

        assert response.status_code == 200
        data = response.json()
        assert data["answer"] == "This is a test answer."
        assert data["sources"] == ["Source A"]
        assert data["session_id"] == "session_1"

    def test_query_creates_session_when_none_provided(self, client, mock_rag_system):
        """When no session_id is sent, the server should create one."""
        client.post("/api/query", json={"query": "Hello"})

        mock_rag_system.session_manager.create_session.assert_called_once()

    def test_query_uses_provided_session_id(self, client, mock_rag_system):
        """When a session_id is provided, it should be used instead of creating one."""
        response = client.post(
            "/api/query",
            json={"query": "Follow up", "session_id": "existing_session"},
        )

        mock_rag_system.session_manager.create_session.assert_not_called()
        mock_rag_system.query.assert_called_once_with("Follow up", "existing_session")
        assert response.json()["session_id"] == "existing_session"

    def test_query_forwards_query_to_rag_system(self, client, mock_rag_system):
        """The user query should be forwarded to rag_system.query."""
        client.post("/api/query", json={"query": "Explain transformers"})

        mock_rag_system.query.assert_called_once()
        args = mock_rag_system.query.call_args[0]
        assert args[0] == "Explain transformers"

    def test_query_returns_500_on_rag_error(self, client, mock_rag_system):
        """If the RAG system raises, the endpoint should return 500."""
        mock_rag_system.query.side_effect = RuntimeError("model unavailable")

        response = client.post("/api/query", json={"query": "fail"})

        assert response.status_code == 500
        assert "model unavailable" in response.json()["detail"]

    def test_query_missing_body_returns_422(self, client):
        """A request with no JSON body should return 422 (validation error)."""
        response = client.post("/api/query")
        assert response.status_code == 422

    def test_query_empty_query_string_returns_200(self, client, mock_rag_system):
        """An empty query string is technically valid per the schema."""
        response = client.post("/api/query", json={"query": ""})
        assert response.status_code == 200


class TestCoursesEndpoint:
    """Tests for GET /api/courses"""

    def test_courses_returns_stats(self, client, mock_rag_system):
        """Should return total_courses and course_titles."""
        response = client.get("/api/courses")

        assert response.status_code == 200
        data = response.json()
        assert data["total_courses"] == 2
        assert "Intro to AI" in data["course_titles"]
        assert "Advanced ML" in data["course_titles"]

    def test_courses_returns_500_on_error(self, client, mock_rag_system):
        """If get_course_analytics raises, the endpoint should return 500."""
        mock_rag_system.get_course_analytics.side_effect = RuntimeError("db down")

        response = client.get("/api/courses")

        assert response.status_code == 500
        assert "db down" in response.json()["detail"]

    def test_courses_returns_empty_list_when_no_courses(self, client, mock_rag_system):
        """When there are no courses, should still return valid JSON."""
        mock_rag_system.get_course_analytics.return_value = {
            "total_courses": 0,
            "course_titles": [],
        }

        response = client.get("/api/courses")

        assert response.status_code == 200
        data = response.json()
        assert data["total_courses"] == 0
        assert data["course_titles"] == []


class TestResetEndpoint:
    """Tests for POST /api/reset"""

    def test_reset_with_session_id_clears_session(self, client, mock_rag_system):
        """Sending a session_id should call clear_session on the session manager."""
        response = client.post(
            "/api/reset",
            json={"query": "", "session_id": "session_1"},
        )

        assert response.status_code == 200
        assert response.json()["status"] == "ok"
        mock_rag_system.session_manager.clear_session.assert_called_once_with(
            "session_1"
        )

    def test_reset_without_session_id_does_not_clear(self, client, mock_rag_system):
        """Without a session_id, clear_session should not be called."""
        response = client.post("/api/reset", json={"query": ""})

        assert response.status_code == 200
        mock_rag_system.session_manager.clear_session.assert_not_called()


class TestResponseFormat:
    """Tests that validate response shape and content-type."""

    def test_query_response_is_json(self, client):
        """Responses should be application/json."""
        response = client.post("/api/query", json={"query": "test"})
        assert response.headers["content-type"] == "application/json"

    def test_courses_response_is_json(self, client):
        """GET /api/courses should also return JSON."""
        response = client.get("/api/courses")
        assert response.headers["content-type"] == "application/json"

    def test_query_response_has_all_required_fields(self, client):
        """QueryResponse must contain answer, sources, session_id."""
        response = client.post("/api/query", json={"query": "test"})
        data = response.json()
        assert "answer" in data
        assert "sources" in data
        assert "session_id" in data

    def test_courses_response_has_all_required_fields(self, client):
        """CourseStats must contain total_courses and course_titles."""
        response = client.get("/api/courses")
        data = response.json()
        assert "total_courses" in data
        assert "course_titles" in data
