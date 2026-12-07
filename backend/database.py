import sqlite3
from pathlib import Path

# Get the directory where this file exists
BASE_DIR = Path(__file__).resolve().parent

# Database file location
DB_PATH = BASE_DIR / "assistant.db"


def get_connection():
    connection = sqlite3.connect(DB_PATH)

    # Return database rows in dictionary-like format
    connection.row_factory = sqlite3.Row

    return connection


def init_db():
    connection = get_connection()

    connection.execute("""
        CREATE TABLE IF NOT EXISTS reminders (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            task TEXT NOT NULL,
            reminder_date TEXT NOT NULL,
            reminder_time TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'pending',
            created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
        )
    """)

    connection.commit()
    connection.close()


def save_reminder(task, reminder_date, reminder_time):
    connection = get_connection()

    cursor = connection.execute(
        """
        INSERT INTO reminders (task, reminder_date, reminder_time)
        VALUES (?, ?, ?)
        """,
        (task, reminder_date, reminder_time),
    )

    connection.commit()

    reminder_id = cursor.lastrowid

    connection.close()

    return reminder_id
