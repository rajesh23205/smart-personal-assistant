from datetime import date, timedelta
from datetime import datetime as RealDateTime
from unittest.mock import patch

import agent
import pytest
from agent import IntentResponse, ReminderDetails, graph
from pydantic import ValidationError


def test_graph_starts_reminder_workflow():

    with patch("agent.structured_llm") as mock_llm:
        mock_llm.invoke.return_value = IntentResponse(intent="create_reminder")

        initial_state = {
            "user_message": "I want to create a reminder.",
            "conversation_history": [],
            "pending_action": None,
            "reminder_details": None,
        }

        config = {"configurable": {"thread_id": "test_reminder_001"}}

        result = graph.invoke(initial_state, config=config)

        assert result["intent"] == "create_reminder"

        assert result["response"] == ("What would you like me to remind you about?")

        assert result["pending_action"] == "create_reminder"

        assert result["reminder_details"] is None

        mock_llm.invoke.assert_called_once()


def test_graph_continues_reminder_workflow():
    with (
        patch("agent.structured_llm") as mock_intent_llm,
        patch("agent.reminder_llm") as mock_reminder_llm,
    ):
        # Mock the intent classification response
        mock_intent_llm.invoke.return_value = IntentResponse(intent="create_reminder")

        # Mock the reminder details extraction response
        mock_reminder_llm.invoke.return_value = ReminderDetails(
            task="Submit my project"
        )

        config = {"configurable": {"thread_id": "test_reminder_002"}}

        # First message
        first_result = graph.invoke(
            {
                "user_message": "I want to create a reminder.",
                "conversation_history": [],
                "pending_action": None,
                "reminder_details": None,
            },
            config=config,
        )

        assert first_result["pending_action"] == "create_reminder"

        # Second message, using the SAME thread_id
        second_result = graph.invoke(
            {"user_message": "Submit my project."},
            config=config,
        )

        assert second_result["reminder_details"]["task"] == "Submit my project"
        assert "date" in second_result["response"].lower()
        assert "time" in second_result["response"].lower()

        # Intent classifier should run only for the first message
        mock_intent_llm.invoke.assert_called_once()

        # Reminder details extractor should run for the second message
        mock_reminder_llm.invoke.assert_called_once()


def test_graph_completes_reminder_workflow():
    tomorrow = (date.today() + timedelta(days=1)).strftime("%Y-%m-%d")
    with (
        patch("agent.structured_llm") as mock_intent_llm,
        patch("agent.reminder_llm") as mock_reminder_llm,
    ):
        # Mock intent classification
        mock_intent_llm.invoke.return_value = IntentResponse(intent="create_reminder")

        # First reminder extraction: task only
        # Second reminder extraction: task, date and time
        mock_reminder_llm.invoke.side_effect = [
            ReminderDetails(task="Submit my project"),
            ReminderDetails(
                task="Submit my project",
                date=tomorrow,
                time="10:00",
            ),
        ]

        config = {"configurable": {"thread_id": "test_reminder_003"}}

        # Message 1: Start reminder workflow
        first_result = graph.invoke(
            {
                "user_message": "I want to create a reminder.",
                "conversation_history": [],
                "pending_action": None,
                "reminder_details": None,
            },
            config=config,
        )

        assert first_result["pending_action"] == "create_reminder"

        # Message 2: Provide reminder task
        second_result = graph.invoke(
            {"user_message": "Submit my project."},
            config=config,
        )

        assert second_result["reminder_details"]["task"] == "Submit my project"
        assert second_result["pending_action"] == "create_reminder"

        # Message 3: Provide date and time
        third_result = graph.invoke(
            {"user_message": "Tomorrow at 10 AM."},
            config=config,
        )

        # Verify completed reminder
        assert third_result["reminder_details"]["task"] == "Submit my project"
        assert third_result["reminder_details"]["date"] == tomorrow
        assert third_result["reminder_details"]["time"] == "10:00"

        # Reminder workflow should now be complete
        assert third_result["pending_action"] is None

        assert "Submit my project" in third_result["response"]
        assert "2026-12-07" in third_result["response"]
        assert "10:00" in third_result["response"]

        # Intent classifier runs only once
        mock_intent_llm.invoke.assert_called_once()

        # Reminder extraction runs twice
        assert mock_reminder_llm.invoke.call_count == 2


def test_graph_handles_invalid_reminder_time():
    with (
        patch("agent.structured_llm") as mock_intent_llm,
        patch("agent.reminder_llm") as mock_reminder_llm,
    ):
        mock_intent_llm.invoke.return_value = IntentResponse(intent="create_reminder")

        tomorrow = (date.today() + timedelta(days=1)).strftime("%Y-%m-%d")

        # Generate a real Pydantic validation error
        try:
            ReminderDetails(
                task="Submit my project",
                date=tomorrow,
                time="25:00",
            )
        except ValidationError as error:
            invalid_reminder_error = error

        # Make the mocked LLM raise that error when invoked
        mock_reminder_llm.invoke.side_effect = invalid_reminder_error

        config = {"configurable": {"thread_id": "test_reminder_004"}}

        first_result = graph.invoke(
            {
                "user_message": "I want to create a reminder.",
                "conversation_history": [],
                "pending_action": None,
                "reminder_details": None,
            },
            config=config,
        )

        second_result = graph.invoke(
            {"user_message": "Submit my project tomorrow at 25:00."},
            config=config,
        )

        assert "time is invalid" in second_result["response"].lower()
        assert second_result["pending_action"] == "create_reminder"
        assert not second_result["reminder_details"]

        mock_intent_llm.invoke.assert_called_once()
        mock_reminder_llm.invoke.assert_called_once()


def test_graph_recovers_after_invalid_reminder_time():
    with (
        patch("agent.structured_llm") as mock_intent_llm,
        patch("agent.reminder_llm") as mock_reminder_llm,
    ):
        mock_intent_llm.invoke.return_value = IntentResponse(intent="create_reminder")

        tomorrow = (date.today() + timedelta(days=1)).strftime("%Y-%m-%d")

        # Create a real Pydantic validation error
        try:
            ReminderDetails(
                task="Submit my project",
                date=tomorrow,
                time="25:00",
            )
        except ValidationError as error:
            invalid_error = error

        # First call raises an error.
        # Second call returns valid reminder details.
        mock_reminder_llm.invoke.side_effect = [
            invalid_error,
            ReminderDetails(
                task="Submit my project",
                date=tomorrow,
                time="10:00",
            ),
        ]

        config = {"configurable": {"thread_id": "test_reminder_005"}}

        # Message 1: Start reminder workflow
        first_result = graph.invoke(
            {
                "user_message": "I want to create a reminder.",
                "conversation_history": [],
                "pending_action": None,
                "reminder_details": None,
            },
            config=config,
        )

        # Message 2: Provide invalid time
        second_result = graph.invoke(
            {"user_message": "Submit my project tomorrow at 25:00."},
            config=config,
        )

        assert second_result["pending_action"] == "create_reminder"
        assert "time is invalid" in second_result["response"].lower()

        # Message 3: Correct the time
        third_result = graph.invoke(
            {"user_message": "Actually, set it for 10:00."},
            config=config,
        )

        # Verify successful recovery
        assert third_result["reminder_details"]["task"] == "Submit my project"
        assert third_result["reminder_details"]["date"] == tomorrow
        assert third_result["reminder_details"]["time"] == "10:00"

        assert third_result["pending_action"] is None

        assert "Submit my project" in third_result["response"]

        # Intent classification happens only once
        mock_intent_llm.invoke.assert_called_once()

        # Reminder extraction happens twice
        assert mock_reminder_llm.invoke.call_count == 2


def test_graph_handles_past_datetime(monkeypatch):
    # Freeze the current time at noon on December 6, 2026.
    class FrozenDateTime(RealDateTime):
        @classmethod
        def now(cls, tz=None):
            return cls(2026, 12, 6, 12, 0, 0, tzinfo=tz)

    monkeypatch.setattr(agent, "datetime", FrozenDateTime)

    # Create a validation error for a time earlier than noon.
    with pytest.raises(ValidationError) as error:
        ReminderDetails(
            task="Submit my project",
            date="2026-12-06",
            time="10:00",
        )

    # Make the LLM raise that validation error.
    with patch("agent.reminder_llm") as mock_reminder_llm:
        mock_reminder_llm.invoke.side_effect = error.value

        result = agent.handle_pending_reminder(
            {
                "user_message": "At 10 AM",
                "conversation_history": [],
                "reminder_details": {},
            }
        )

    assert result["response"] == (
        "That date and time have already passed. Please provide a future date and time."
    )
    assert result["pending_action"] == "create_reminder"
