import json

from datetime import UTC, datetime
from pathlib import Path
from threading import Lock


class AuditLogger:

    def __init__(self, log_path: Path):

        self.log_path = log_path

        self.log_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        self.lock = Lock()

    def log(self, tool_name: str, status: str, duration_ms: float = 0) -> None:

        event = {
            "timestamp": datetime.now(UTC).isoformat(),
            "tool": tool_name,
            "status": status,
            "duration_ms": round(duration_ms, 2)
        }

        with self.lock:

            with self.log_path.open("a", encoding="utf-8") as file:

                file.write(
                    json.dumps(event) + "\n"
                )