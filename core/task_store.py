import fcntl
import sqlite3
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

from core.task_models import JobRecord, PlannedTask, TaskPlan, TaskRecord, TaskReport, TaskStatus, validate_plan


def now() -> str:
    return datetime.now(UTC).isoformat()


class TaskStore:
    def __init__(self, db_path: Path):
        self.db_path = db_path.resolve()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.lock_path = self.db_path.with_suffix(self.db_path.suffix + ".lock")
        with self.connect() as connection:
            connection.executescript("""
                CREATE TABLE IF NOT EXISTS jobs (
                    id TEXT PRIMARY KEY,
                    goal TEXT NOT NULL,
                    workspace TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS tasks (
                    job_id TEXT NOT NULL REFERENCES jobs(id),
                    task_id TEXT NOT NULL,
                    position INTEGER NOT NULL,
                    task_json TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'pending'
                        CHECK(status IN ('pending','running','completed','failed','interrupted')),
                    attempts INTEGER NOT NULL DEFAULT 0,
                    report_json TEXT,
                    error TEXT,
                    PRIMARY KEY (job_id, task_id),
                    UNIQUE (job_id, position)
                );
                CREATE TABLE IF NOT EXISTS task_attempts (
                    job_id TEXT NOT NULL,
                    task_id TEXT NOT NULL,
                    attempt INTEGER NOT NULL,
                    status TEXT NOT NULL,
                    started_at TEXT NOT NULL,
                    finished_at TEXT,
                    report_json TEXT,
                    error TEXT,
                    model TEXT,
                    total_tokens INTEGER,
                    PRIMARY KEY (job_id, task_id, attempt),
                    FOREIGN KEY (job_id, task_id) REFERENCES tasks(job_id, task_id)
                );
            """)

    @contextmanager
    def connect(self):
        connection = sqlite3.connect(self.db_path, timeout=10)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        try:
            with connection:
                yield connection
        finally:
            connection.close()

    @contextmanager
    def execution_lock(self):
        with self.lock_path.open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise RuntimeError("Another planned job is currently executing.") from None
            try:
                yield
            finally:
                fcntl.flock(lock, fcntl.LOCK_UN)

    def create_job(self, goal: str, workspace: Path, plan: TaskPlan) -> str:
        validate_plan(plan, {task.agent_name for task in plan.tasks}, 12)
        job_id = uuid4().hex[:12]
        with self.connect() as connection:
            connection.execute(
                "INSERT INTO jobs VALUES (?, ?, ?, ?)",
                (job_id, goal, str(workspace.resolve()), now())
            )
            connection.executemany(
                """INSERT INTO tasks (job_id,task_id,position,task_json)
                   VALUES (?, ?, ?, ?)""",
                [(job_id, task.id, index, task.model_dump_json())
                 for index, task in enumerate(plan.tasks)]
            )
        return job_id

    def get_job(self, job_id: str) -> JobRecord:
        with self.connect() as connection:
            job = connection.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()
            if job is None:
                raise ValueError(f"Job not found: {job_id}")

            rows = connection.execute(
                "SELECT * FROM tasks WHERE job_id=? ORDER BY position", (job_id,)
            ).fetchall()

        records = [
            TaskRecord(
                task=PlannedTask.model_validate_json(row["task_json"]),
                status=TaskStatus(row["status"]),
                attempts=row["attempts"],
                report=TaskReport.model_validate_json(row["report_json"])
                    if row["report_json"] else None,
                error=row["error"]
            ) for row in rows
        ]
        return JobRecord(
            id=job["id"], goal=job["goal"], workspace=job["workspace"],
            created_at=job["created_at"], tasks=records
        )

    def list_jobs(self, limit: int = 25) -> list[JobRecord]:
        with self.connect() as connection:
            ids = connection.execute(
                "SELECT id FROM jobs ORDER BY created_at DESC LIMIT ?", (limit,)
            ).fetchall()
        return [self.get_job(row["id"]) for row in ids]

    def start_task(self, job_id: str, task_id: str) -> None:
        with self.connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute(
                "SELECT * FROM tasks WHERE job_id=? AND task_id=?", (job_id, task_id)
            ).fetchone()
            if row is None or row["status"] != TaskStatus.PENDING:
                raise RuntimeError("Task is not pending.")
            task = PlannedTask.model_validate_json(row["task_json"])
            states = dict(connection.execute(
                "SELECT task_id,status FROM tasks WHERE job_id=?", (job_id,)
            ).fetchall())
            if any(states.get(dep) != TaskStatus.COMPLETED for dep in task.dependencies):
                raise RuntimeError("Task dependencies are not completed.")

            attempt = row["attempts"] + 1
            connection.execute(
                """UPDATE tasks SET status='running', attempts=?, report_json=NULL, error=NULL
                   WHERE job_id=? AND task_id=?""", (attempt, job_id, task_id)
            )
            connection.execute(
                """INSERT INTO task_attempts
                   (job_id, task_id, attempt, status, started_at) VALUES (?, ?, ?, ?, ?)""",
                (job_id, task_id, attempt, TaskStatus.RUNNING, now())
            )

    def finish_task(self, job_id: str, task_id: str, status: TaskStatus,
                    report: TaskReport | None = None, error: str | None = None,
                    model: str | None = None, total_tokens: int | None = None) -> None:
        if status not in {TaskStatus.COMPLETED, TaskStatus.FAILED, TaskStatus.INTERRUPTED}:
            raise ValueError("Invalid final task status.")
        if status == TaskStatus.COMPLETED and (report is None or not report.success):
            raise ValueError("A successful task report is required.")

        with self.connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute(
                "SELECT status, attempts FROM tasks WHERE job_id=? AND task_id=?",
                (job_id, task_id)
            ).fetchone()
            if row is None or row["status"] != TaskStatus.RUNNING:
                raise RuntimeError("Task is not running.")

            payload = report.model_dump_json() if report else None
            connection.execute(
                """UPDATE tasks SET status=?, report_json=?, error=?
                   WHERE job_id=? AND task_id=?""",
                (status, payload, error, job_id, task_id)
            )
            connection.execute(
                """UPDATE task_attempts
                   SET status=?, finished_at=?, report_json=?, error=?, model=?, total_tokens=?
                   WHERE job_id=? AND task_id=? AND attempt=?""",
                (status, now(), payload, error, model, total_tokens,
                 job_id, task_id, row["attempts"])
            )

    def recover_running(self, job_id: str) -> None:
        # The coordinator calls this only while holding the execution lock.
        for record in self.get_job(job_id).tasks:
            if record.status == TaskStatus.RUNNING:
                self.finish_task(
                    job_id, record.task.id, TaskStatus.INTERRUPTED,
                    error="Previous process stopped before recording task completion."
                )

    def retry_task(self, job_id: str, task_id: str) -> None:
        with self.connect() as connection:
            cursor = connection.execute(
                """UPDATE tasks SET status='pending', report_json=NULL, error=NULL
                   WHERE job_id=? AND task_id=? AND status IN ('failed','interrupted')""",
                (job_id, task_id)
            )
            if cursor.rowcount != 1:
                raise ValueError("Only failed or interrupted tasks may be retried.")
