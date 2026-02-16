"""Tests for CourseSearchTool.execute method"""
import pytest
from unittest.mock import MagicMock, patch
from vector_store import SearchResults
from search_tools import CourseSearchTool, ToolManager, CourseOutlineTool


class TestCourseSearchToolExecute:
    """Test the execute method of CourseSearchTool"""

    def setup_method(self):
        self.mock_store = MagicMock()
        self.tool = CourseSearchTool(self.mock_store)

    def test_basic_search_returns_formatted_results(self):
        """Execute with a query should return formatted content from the vector store"""
        self.mock_store.search.return_value = SearchResults(
            documents=["Chunk about Python basics"],
            metadata=[{"course_title": "Intro to Python", "lesson_number": 1}],
            distances=[0.3],
        )
        self.mock_store.get_lesson_link.return_value = "http://example.com/lesson1"
        self.mock_store.get_course_link.return_value = "http://example.com/course"

        result = self.tool.execute(query="Python basics")

        self.mock_store.search.assert_called_once_with(
            query="Python basics", course_name=None, lesson_number=None
        )
        assert "Intro to Python" in result
        assert "Chunk about Python basics" in result

    def test_search_with_course_filter(self):
        """Execute with course_name should pass it to vector store search"""
        self.mock_store.search.return_value = SearchResults(
            documents=["MCP content here"],
            metadata=[{"course_title": "MCP Course", "lesson_number": 2}],
            distances=[0.2],
        )
        self.mock_store.get_lesson_link.return_value = None
        self.mock_store.get_course_link.return_value = None

        result = self.tool.execute(query="what is MCP", course_name="MCP")

        self.mock_store.search.assert_called_once_with(
            query="what is MCP", course_name="MCP", lesson_number=None
        )
        assert "MCP content here" in result

    def test_search_with_lesson_filter(self):
        """Execute with lesson_number should pass it to vector store search"""
        self.mock_store.search.return_value = SearchResults(
            documents=["Lesson 3 content"],
            metadata=[{"course_title": "AI Course", "lesson_number": 3}],
            distances=[0.1],
        )
        self.mock_store.get_lesson_link.return_value = None
        self.mock_store.get_course_link.return_value = None

        self.tool.execute(query="deep learning", lesson_number=3)

        self.mock_store.search.assert_called_once_with(
            query="deep learning", course_name=None, lesson_number=3
        )

    def test_empty_results_returns_no_content_message(self):
        """Execute should return a clear message when no results are found"""
        self.mock_store.search.return_value = SearchResults(
            documents=[], metadata=[], distances=[]
        )

        result = self.tool.execute(query="nonexistent topic")
        assert "No relevant content found" in result

    def test_empty_results_with_filters_includes_filter_info(self):
        """Empty result message should mention active filters"""
        self.mock_store.search.return_value = SearchResults(
            documents=[], metadata=[], distances=[]
        )

        result = self.tool.execute(
            query="nonexistent", course_name="MCP", lesson_number=2
        )
        assert "MCP" in result
        assert "lesson 2" in result

    def test_error_from_store_is_returned(self):
        """Execute should return the error message from SearchResults"""
        self.mock_store.search.return_value = SearchResults(
            documents=[], metadata=[], distances=[], error="Search error: something broke"
        )

        result = self.tool.execute(query="test")
        assert "Search error" in result

    def test_sources_are_tracked(self):
        """Execute should populate last_sources for the UI"""
        self.mock_store.search.return_value = SearchResults(
            documents=["Some content"],
            metadata=[{"course_title": "Course A", "lesson_number": 1}],
            distances=[0.2],
        )
        self.mock_store.get_lesson_link.return_value = "http://example.com/l1"
        self.mock_store.get_course_link.return_value = None

        self.tool.execute(query="test")

        assert len(self.tool.last_sources) == 1
        assert "Course A" in self.tool.last_sources[0]

    def test_multiple_results_all_formatted(self):
        """Execute should format all returned documents"""
        self.mock_store.search.return_value = SearchResults(
            documents=["Doc 1 content", "Doc 2 content"],
            metadata=[
                {"course_title": "Course A", "lesson_number": 1},
                {"course_title": "Course B", "lesson_number": 2},
            ],
            distances=[0.1, 0.3],
        )
        self.mock_store.get_lesson_link.return_value = None
        self.mock_store.get_course_link.return_value = None

        result = self.tool.execute(query="test")
        assert "Doc 1 content" in result
        assert "Doc 2 content" in result
        assert "Course A" in result
        assert "Course B" in result

    def test_tool_definition_has_required_fields(self):
        """Tool definition should contain name, description, and input_schema"""
        defn = self.tool.get_tool_definition()
        assert defn["name"] == "search_course_content"
        assert "description" in defn
        assert "input_schema" in defn
        assert "query" in defn["input_schema"]["properties"]


class TestToolManager:
    """Test the ToolManager that dispatches tool calls"""

    def setup_method(self):
        self.mock_store = MagicMock()
        self.manager = ToolManager()
        self.search_tool = CourseSearchTool(self.mock_store)
        self.manager.register_tool(self.search_tool)

    def test_execute_tool_dispatches_correctly(self):
        """execute_tool should call the right tool's execute method"""
        self.mock_store.search.return_value = SearchResults(
            documents=["result"], metadata=[{"course_title": "C", "lesson_number": 1}],
            distances=[0.1],
        )
        self.mock_store.get_lesson_link.return_value = None
        self.mock_store.get_course_link.return_value = None

        result = self.manager.execute_tool("search_course_content", query="test")
        assert "result" in result

    def test_execute_unknown_tool_returns_error(self):
        """execute_tool with unknown name should return error string"""
        result = self.manager.execute_tool("nonexistent_tool", query="test")
        assert "not found" in result

    def test_get_last_sources_returns_tool_sources(self):
        """get_last_sources should return sources from the tool that has them"""
        self.search_tool.last_sources = ["Source A", "Source B"]
        sources = self.manager.get_last_sources()
        assert sources == ["Source A", "Source B"]

    def test_reset_sources_clears_all(self):
        """reset_sources should clear last_sources on all tools"""
        self.search_tool.last_sources = ["Source A"]
        self.manager.reset_sources()
        assert self.search_tool.last_sources == []
