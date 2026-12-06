from datetime import datetime, timedelta

from agent import ReminderDetails

tomorrow = (datetime.now() + timedelta(days=1)).strftime("%Y-%m-%d")

# Test 1: Valid future reminder
reminder = ReminderDetails(task="Submit project", date=tomorrow, time="10:00")

print(reminder)

# Test 2: Today's past time
try:
    ReminderDetails(
        task="Submit project", date=datetime.now().strftime("%Y-%m-%d"), time="08:00"
    )
except Exception as error:
    print(error)
