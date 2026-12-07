from database import get_connection

connection = get_connection()

reminders = connection.execute(
    "SELECT * FROM reminders ORDER BY id DESC LIMIT 5"
).fetchall()

for reminder in reminders:
    print(dict(reminder))

connection.close()
