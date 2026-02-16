"""Tests for AIGenerator - verifying it correctly invokes tools via the Claude API"""
import pytest
from unittest.mock import MagicMock, patch, PropertyMock
from ai_generator import AIGenerator


def _make_text_block(text):
    """Helper: create a mock text content block"""
    block = MagicMock()
    block.type = "text"
    block.text = text
    return block


def _make_tool_use_block(tool_name, tool_input, tool_id="tool_1"):
    """Helper: create a mock tool_use content block"""
    block = MagicMock()
    block.type = "tool_use"
    block.name = tool_name
    block.input = tool_input
    block.id = tool_id
    return block


class TestAIGeneratorDirectResponse:
    """Test that direct (non-tool) responses work"""

    def setup_method(self):
        self.generator = AIGenerator(api_key="test-key", model="test-model")
        self.mock_client = MagicMock()
        self.generator.client = self.mock_client

    def test_direct_response_returns_text(self):
        """When Claude responds without tools, return the text directly"""
        response = MagicMock()
        response.stop_reason = "end_turn"
        response.content = [_make_text_block("Hello! Here is your answer.")]
        self.mock_client.messages.create.return_value = response

        result = self.generator.generate_response(query="What is Python?")
        assert result == "Hello! Here is your answer."

    def test_tools_are_passed_to_api(self):
        """When tools are provided, they should be included in the API call"""
        response = MagicMock()
        response.stop_reason = "end_turn"
        response.content = [_make_text_block("answer")]
        self.mock_client.messages.create.return_value = response

        tools = [{"name": "search_course_content", "description": "Search", "input_schema": {}}]
        self.generator.generate_response(query="test", tools=tools)

        call_kwargs = self.mock_client.messages.create.call_args[1]
        assert "tools" in call_kwargs
        assert call_kwargs["tools"] == tools
        assert call_kwargs["tool_choice"] == {"type": "auto"}

    def test_conversation_history_included_in_system(self):
        """Conversation history should be appended to system prompt"""
        response = MagicMock()
        response.stop_reason = "end_turn"
        response.content = [_make_text_block("answer")]
        self.mock_client.messages.create.return_value = response

        self.generator.generate_response(
            query="test", conversation_history="User: hi\nAssistant: hello"
        )

        call_kwargs = self.mock_client.messages.create.call_args[1]
        assert "Previous conversation" in call_kwargs["system"]
        assert "User: hi" in call_kwargs["system"]


class TestAIGeneratorToolExecution:
    """Test the tool execution flow - the critical path for RAG"""

    def setup_method(self):
        self.generator = AIGenerator(api_key="test-key", model="test-model")
        self.mock_client = MagicMock()
        self.generator.client = self.mock_client

    def test_tool_use_triggers_execution_and_followup(self):
        """When Claude requests a tool, it should be executed and a follow-up call made"""
        # First API call: Claude wants to use the search tool
        tool_block = _make_tool_use_block(
            "search_course_content",
            {"query": "what is RAG"},
        )
        first_response = MagicMock()
        first_response.stop_reason = "tool_use"
        first_response.content = [tool_block]

        # Second API call: Claude synthesizes the answer
        final_response = MagicMock()
        final_response.stop_reason = "end_turn"
        final_response.content = [_make_text_block("RAG stands for Retrieval-Augmented Generation.")]

        self.mock_client.messages.create.side_effect = [first_response, final_response]

        # Mock tool manager
        tool_manager = MagicMock()
        tool_manager.execute_tool.return_value = "[Course A]\nRAG is a technique..."

        tools = [{"name": "search_course_content", "description": "Search", "input_schema": {}}]

        result = self.generator.generate_response(
            query="What is RAG?", tools=tools, tool_manager=tool_manager
        )

        # Verify tool was called correctly
        tool_manager.execute_tool.assert_called_once_with(
            "search_course_content", query="what is RAG"
        )

        # Verify follow-up API call was made
        assert self.mock_client.messages.create.call_count == 2

        # Verify the final result is the synthesized answer
        assert result == "RAG stands for Retrieval-Augmented Generation."

    def test_tool_results_are_sent_back_to_claude(self):
        """The tool results should be included in the follow-up messages"""
        tool_block = _make_tool_use_block(
            "search_course_content", {"query": "MCP"}, tool_id="tool_abc"
        )
        first_response = MagicMock()
        first_response.stop_reason = "tool_use"
        first_response.content = [tool_block]

        final_response = MagicMock()
        final_response.stop_reason = "end_turn"
        final_response.content = [_make_text_block("MCP answer")]

        self.mock_client.messages.create.side_effect = [first_response, final_response]

        tool_manager = MagicMock()
        tool_manager.execute_tool.return_value = "MCP search results here"

        self.generator.generate_response(
            query="What is MCP?",
            tools=[{"name": "search_course_content"}],
            tool_manager=tool_manager,
        )

        # Check the second API call's messages
        second_call_kwargs = self.mock_client.messages.create.call_args_list[1][1]
        messages = second_call_kwargs["messages"]

        # Should have: user message, assistant tool_use, user tool_result
        assert len(messages) == 3
        assert messages[0]["role"] == "user"
        assert messages[1]["role"] == "assistant"

        # The tool result message
        tool_result_msg = messages[2]
        assert tool_result_msg["role"] == "user"
        tool_results = tool_result_msg["content"]
        assert tool_results[0]["type"] == "tool_result"
        assert tool_results[0]["tool_use_id"] == "tool_abc"
        assert tool_results[0]["content"] == "MCP search results here"

    def test_no_tool_execution_without_tool_manager(self):
        """If tool_manager is None, tool_use responses should not trigger execution"""
        tool_block = _make_tool_use_block("search_course_content", {"query": "test"})
        response = MagicMock()
        response.stop_reason = "tool_use"
        response.content = [tool_block]
        self.mock_client.messages.create.return_value = response

        # Without tool_manager, it should try to return content[0].text
        # which will be the mock's default return - this tests the fallback path
        result = self.generator.generate_response(query="test", tools=[{}])
        # Only one API call should have been made (no follow-up)
        assert self.mock_client.messages.create.call_count == 1

    def test_follow_up_call_excludes_tools(self):
        """The second API call (after tool execution) should NOT include tools"""
        tool_block = _make_tool_use_block("search_course_content", {"query": "test"})
        first_response = MagicMock()
        first_response.stop_reason = "tool_use"
        first_response.content = [tool_block]

        final_response = MagicMock()
        final_response.stop_reason = "end_turn"
        final_response.content = [_make_text_block("final answer")]

        self.mock_client.messages.create.side_effect = [first_response, final_response]

        tool_manager = MagicMock()
        tool_manager.execute_tool.return_value = "search results"

        self.generator.generate_response(
            query="test",
            tools=[{"name": "search_course_content"}],
            tool_manager=tool_manager,
        )

        second_call_kwargs = self.mock_client.messages.create.call_args_list[1][1]
        assert "tools" not in second_call_kwargs
