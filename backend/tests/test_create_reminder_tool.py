from agent import create_reminder_tool


def test_create_reminder_tool(monkeypatch):

    saved_data = {}

    def fake_save_reminder(task, reminder_date, reminder_time):
        saved_data["task"] = task
        saved_data["date"] = reminder_date
        saved_data["time"] = reminder_time

        return 100

    monkeypatch.setattr("agent.save_reminder", fake_save_reminder)

    result = create_reminder_tool.invoke(
        {
            "task": "Learn LangGraph tools",
            "reminder_date": "2026-12-15",
            "reminder_time": "18:00",
        }
    )

    assert result == "Reminder created successfully. Reminder ID: 100"

    assert saved_data == {
        "task": "Learn LangGraph tools",
        "date": "2026-12-15",
        "time": "18:00",
    }
