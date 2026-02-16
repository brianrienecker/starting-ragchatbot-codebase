"""Tests for RAGSystem - end-to-end query handling for content questions"""
import pytest
from unittest.mock import MagicMock, patch, PropertyMock
from vector_store import SearchResults


class TestRAGSystemQuery:
    """Test the RAG system's query method - the full pipeline"""

    def setup_method(self):
        """Set up RAG system with mocked components"""
        # We need to mock the config and all sub-components
        self.mock_config = MagicMock()
        self.mock_config.CHUNK_SIZE = 800
        self.mock_config.CHUNK_OVERLAP = 100
        self.mock_config.CHROMA_PATH = "./test_chroma"
        self.mock_config.EMBEDDING_MODEL = "all-MiniLM-L6-v2"
        self.mock_config.MAX_RESULTS = 5
        self.mock_config.ANTHROPIC_API_KEY = "test-key"
        self.mock_config.ANTHROPIC_MODEL = "test-model"
        self.mock_config.MAX_HISTORY = 2

    @patch("rag_system.VectorStore")
    @patch("rag_system.AIGenerator")
    @patch("rag_system.DocumentProcessor")
    @patch("rag_system.SessionManager")
    def test_query_passes_tools_to_ai_generator(
        self, MockSession, MockDocProc, MockAI, MockVectorStore
    ):
        """The query method should pass tool definitions to the AI generator"""
        from rag_system import RAGSystem

        mock_ai_instance = MockAI.return_value
        mock_ai_instance.generate_response.return_value = "Test answer"

        mock_session_instance = MockSession.return_value
        mock_session_instance.get_conversation_history.return_value = None

        rag = RAGSystem(self.mock_config)
        rag.query("What is RAG?", session_id=None)

        # Verify generate_response was called with tools
        call_kwargs = mock_ai_instance.generate_response.call_args[1]
        assert "tools" in call_kwargs
        assert call_kwargs["tools"] is not None
        assert len(call_kwargs["tools"]) > 0

    @patch("rag_system.VectorStore")
    @patch("rag_system.AIGenerator")
    @patch("rag_system.DocumentProcessor")
    @patch("rag_system.SessionManager")
    def test_query_passes_tool_manager(
        self, MockSession, MockDocProc, MockAI, MockVectorStore
    ):
        """The query method should pass the tool_manager to AI generator"""
        from rag_system import RAGSystem

        mock_ai_instance = MockAI.return_value
        mock_ai_instance.generate_response.return_value = "answer"

        mock_session_instance = MockSession.return_value
        mock_session_instance.get_conversation_history.return_value = None

        rag = RAGSystem(self.mock_config)
        rag.query("test question")

        call_kwargs = mock_ai_instance.generate_response.call_args[1]
        assert "tool_manager" in call_kwargs
        assert call_kwargs["tool_manager"] is not None

    @patch("rag_system.VectorStore")
    @patch("rag_system.AIGenerator")
    @patch("rag_system.DocumentProcessor")
    @patch("rag_system.SessionManager")
    def test_query_returns_response_and_sources(
        self, MockSession, MockDocProc, MockAI, MockVectorStore
    ):
        """query() should return a (response, sources) tuple"""
        from rag_system import RAGSystem

        mock_ai_instance = MockAI.return_value
        mock_ai_instance.generate_response.return_value = "Here is your answer"

        mock_session_instance = MockSession.return_value
        mock_session_instance.get_conversation_history.return_value = None

        rag = RAGSystem(self.mock_config)
        response, sources = rag.query("test")

        assert response == "Here is your answer"
        assert isinstance(sources, list)

    @patch("rag_system.VectorStore")
    @patch("rag_system.AIGenerator")
    @patch("rag_system.DocumentProcessor")
    @patch("rag_system.SessionManager")
    def test_query_includes_session_history(
        self, MockSession, MockDocProc, MockAI, MockVectorStore
    ):
        """If session_id is provided, conversation history should be passed to AI"""
        from rag_system import RAGSystem

        mock_ai_instance = MockAI.return_value
        mock_ai_instance.generate_response.return_value = "answer"

        mock_session_instance = MockSession.return_value
        mock_session_instance.get_conversation_history.return_value = (
            "User: previous question\nAssistant: previous answer"
        )

        rag = RAGSystem(self.mock_config)
        rag.query("follow up question", session_id="session_1")

        call_kwargs = mock_ai_instance.generate_response.call_args[1]
        assert call_kwargs["conversation_history"] is not None
        assert "previous question" in call_kwargs["conversation_history"]

    @patch("rag_system.VectorStore")
    @patch("rag_system.AIGenerator")
    @patch("rag_system.DocumentProcessor")
    @patch("rag_system.SessionManager")
    def test_query_updates_session_after_response(
        self, MockSession, MockDocProc, MockAI, MockVectorStore
    ):
        """After getting a response, the exchange should be saved to session"""
        from rag_system import RAGSystem

        mock_ai_instance = MockAI.return_value
        mock_ai_instance.generate_response.return_value = "the answer"

        mock_session_instance = MockSession.return_value
        mock_session_instance.get_conversation_history.return_value = None

        rag = RAGSystem(self.mock_config)
        rag.query("my question", session_id="session_1")

        mock_session_instance.add_exchange.assert_called_once()
        args = mock_session_instance.add_exchange.call_args[0]
        assert args[0] == "session_1"
        assert "my question" in args[1]
        assert args[2] == "the answer"

    @patch("rag_system.VectorStore")
    @patch("rag_system.AIGenerator")
    @patch("rag_system.DocumentProcessor")
    @patch("rag_system.SessionManager")
    def test_query_resets_sources_after_retrieval(
        self, MockSession, MockDocProc, MockAI, MockVectorStore
    ):
        """Sources should be reset after each query to avoid stale data"""
        from rag_system import RAGSystem

        mock_ai_instance = MockAI.return_value
        mock_ai_instance.generate_response.return_value = "answer"

        mock_session_instance = MockSession.return_value
        mock_session_instance.get_conversation_history.return_value = None

        rag = RAGSystem(self.mock_config)

        # Manually set sources on the search tool to simulate a search
        rag.search_tool.last_sources = ["Source A"]

        response, sources = rag.query("test")

        # Sources should have been returned
        assert sources == ["Source A"]
        # And then reset
        assert rag.search_tool.last_sources == []

    @patch("rag_system.VectorStore")
    @patch("rag_system.AIGenerator")
    @patch("rag_system.DocumentProcessor")
    @patch("rag_system.SessionManager")
    def test_query_wraps_user_query_in_prompt(
        self, MockSession, MockDocProc, MockAI, MockVectorStore
    ):
        """The user's query should be wrapped in a prompt for the AI"""
        from rag_system import RAGSystem

        mock_ai_instance = MockAI.return_value
        mock_ai_instance.generate_response.return_value = "answer"

        mock_session_instance = MockSession.return_value
        mock_session_instance.get_conversation_history.return_value = None

        rag = RAGSystem(self.mock_config)
        rag.query("What is MCP?")

        call_kwargs = mock_ai_instance.generate_response.call_args[1]
        # The query should contain the original question
        assert "What is MCP?" in call_kwargs["query"]

    @patch("rag_system.VectorStore")
    @patch("rag_system.AIGenerator")
    @patch("rag_system.DocumentProcessor")
    @patch("rag_system.SessionManager")
    def test_tool_definitions_include_search_and_outline(
        self, MockSession, MockDocProc, MockAI, MockVectorStore
    ):
        """Both search and outline tools should be registered and available"""
        from rag_system import RAGSystem

        mock_ai_instance = MockAI.return_value
        mock_ai_instance.generate_response.return_value = "answer"

        mock_session_instance = MockSession.return_value
        mock_session_instance.get_conversation_history.return_value = None

        rag = RAGSystem(self.mock_config)
        rag.query("test")

        call_kwargs = mock_ai_instance.generate_response.call_args[1]
        tool_names = [t["name"] for t in call_kwargs["tools"]]
        assert "search_course_content" in tool_names
        assert "get_course_outline" in tool_names
