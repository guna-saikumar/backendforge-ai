import sqlite3
from contextlib import closing
from datetime import UTC, datetime, timedelta
from pathlib import Path
from uuid import uuid4

from config.settings import Settings


class BudgetExceededError(RuntimeError):
    pass


class BudgetManager:

    def __init__(self, settings: Settings, db_path: Path):

        self.settings = settings
        self.db_path = db_path
        self.session_id = str(uuid4())

        self.db_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        self.initialize_database()

    def connect(self):

        return sqlite3.connect(
            self.db_path,
            timeout=10
        )

    def initialize_database(self) -> None:

        with closing(self.connect()) as connection:

            connection.execute("""
                CREATE TABLE IF NOT EXISTS llm_usage (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    usage_date TEXT NOT NULL,
                    model TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'attempted',
                    prompt_tokens INTEGER NOT NULL DEFAULT 0,
                    completion_tokens INTEGER NOT NULL DEFAULT 0,
                    total_tokens INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL
                )
            """)

            connection.execute("""
                CREATE INDEX IF NOT EXISTS idx_usage_date
                ON llm_usage(usage_date)
            """)

            connection.commit()

    @staticmethod
    def next_daily_reset() -> datetime:

        now = datetime.now(UTC)

        return (
            now + timedelta(days=1)
        ).replace(
            hour=0,
            minute=0,
            second=0,
            microsecond=0
        )

    @staticmethod
    def today() -> str:

        return datetime.now(UTC).date().isoformat()

    def get_usage(self) -> dict:

        with closing(self.connect()) as connection:

            daily_calls, daily_tokens = connection.execute("""
                SELECT COUNT(*), COALESCE(SUM(total_tokens), 0)
                FROM llm_usage
                WHERE usage_date = ?
            """, (self.today(),)).fetchone()

            session_calls, session_tokens = connection.execute("""
                SELECT COUNT(*), COALESCE(SUM(total_tokens), 0)
                FROM llm_usage
                WHERE session_id = ?
            """, (self.session_id,)).fetchone()

        return {
            "daily_calls": daily_calls,
            "daily_tokens": daily_tokens,
            "session_calls": session_calls,
            "session_tokens": session_tokens,

            "daily_remaining": max(
                0,
                self.settings.max_daily_llm_calls
                - daily_calls
            ),

            "session_remaining": max(
                0,
                self.settings.max_session_llm_calls
                - session_calls
            )
        }

    def reserve_request(self, model: str) -> int:

        with closing(self.connect()) as connection:

            with connection:

                connection.execute("BEGIN IMMEDIATE")

                daily_calls = connection.execute("""
                    SELECT COUNT(*)
                    FROM llm_usage
                    WHERE usage_date = ?
                """, (self.today(),)).fetchone()[0]

                session_calls = connection.execute("""
                    SELECT COUNT(*)
                    FROM llm_usage
                    WHERE session_id = ?
                """, (self.session_id,)).fetchone()[0]

                if session_calls >= self.settings.max_session_llm_calls:

                    raise BudgetExceededError(
                        f"Session LLM request limit reached. "
                        f"Used: {session_calls}/"
                        f"{self.settings.max_session_llm_calls}. "
                        "Restart BackendForge to start a new session."
                    )

                if daily_calls >= self.settings.max_daily_llm_calls:

                    reset_time = self.next_daily_reset()

                    remaining = reset_time - datetime.now(UTC)

                    hours, remainder = divmod(
                        int(remaining.total_seconds()),
                        3600
                    )

                    minutes = remainder // 60

                    raise BudgetExceededError(
                        f"Daily LLM request limit reached. "
                        f"Used: {daily_calls}/"
                        f"{self.settings.max_daily_llm_calls}. "
                        f"Local budget resets in {hours}h {minutes}m."
                    )

                cursor = connection.execute("""
                    INSERT INTO llm_usage (
                        session_id,
                        usage_date,
                        model,
                        created_at
                    )
                    VALUES (?, ?, ?, ?)
                """, (
                    self.session_id,
                    self.today(),
                    model,
                    datetime.now(UTC).isoformat()
                ))

                return int(cursor.lastrowid)

    def complete_request(self, request_id: int, prompt_tokens: int, completion_tokens: int, total_tokens: int, model: str) -> None:

        with closing(self.connect()) as connection:

            connection.execute("""
                UPDATE llm_usage
                SET status = 'completed',
                    model = ?,
                    prompt_tokens = ?,
                    completion_tokens = ?,
                    total_tokens = ?
                WHERE id = ?
            """, (
                model,
                prompt_tokens,
                completion_tokens,
                total_tokens,
                request_id
            ))

            connection.commit()

    def fail_request(self, request_id: int) -> None:

        with closing(self.connect()) as connection:

            connection.execute("""
                UPDATE llm_usage
                SET status = 'failed'
                WHERE id = ?
            """, (request_id,))

            connection.commit()