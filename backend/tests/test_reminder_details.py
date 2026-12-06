from datetime import datetime, timedelta

import pytest
from agent import ReminderDetails
from pydantic import ValidationError


def test_valid_future_reminder():
    tomorrow = (datetime.now() + timedelta(days=1)).strftime("%Y-%m-%d")

    reminder = ReminderDetails(task="Submit project", date=tomorrow, time="10:00")

    assert reminder.task == "Submit project"
    assert reminder.date == tomorrow
    assert reminder.time == "10:00"


def test_invalid_time_format():
    tomorrow = (datetime.now() + timedelta(days=1)).strftime("%Y-%m-%d")

    with pytest.raises(ValidationError):
        ReminderDetails(task="Submit project", date=tomorrow, time="25:00")


def test_past_date_is_rejected():
    yesterday = (datetime.now() - timedelta(days=1)).strftime("%Y-%m-%d")

    with pytest.raises(ValidationError):
        ReminderDetails(task="Submit project", date=yesterday, time="10:00")


def test_past_time_today_is_rejected():
    today = datetime.now().strftime("%Y-%m-%d")

    past_time = (datetime.now() - timedelta(hours=1)).strftime("%H:%M")

    with pytest.raises(ValidationError):
        ReminderDetails(task="Submit project", date=today, time=past_time)


def test_past_datetime_is_rejected():
    today = datetime.now().strftime("%Y-%m-%d")

    with pytest.raises(ValidationError) as error:
        ReminderDetails(
            task="Submit my project",
            date=today,
            time="00:01",
        )

    print(error.value.errors())

    assert error.value.errors()[0]["loc"] == ()
