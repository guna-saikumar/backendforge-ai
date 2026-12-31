from pathlib import Path

from rich.table import Table
from rich.text import Text

from core.task_executor import TaskExecutor
from core.task_models import JobRecord, TaskRecord, TaskStatus
from core.task_planner import TaskPlanner
from core.task_store import TaskStore
from security.approval import ApprovalManager


class TaskCommands:
    names = {"/plan", "/jobs", "/job", "/run", "/resume", "/retry"}

    def __init__(self, planner: TaskPlanner, store: TaskStore, executor: TaskExecutor,
                 workspace: Path, approval: ApprovalManager):
        self.planner = planner
        self.store = store
        self.executor = executor
        self.workspace = workspace
        self.approval = approval
        self.console = approval.console

    def show_jobs(self) -> None:
        jobs = self.store.list_jobs()
        if not jobs:
            self.console.print("No saved jobs. Use /plan followed by your requirement.")
            return

        table = Table(title="Saved Jobs (latest 25)")
        for name in ["Job ID", "Status", "Completed", "Goal"]:
            table.add_column(name)
        for job in jobs:
            table.add_row(
                job.id, job.status, f"{job.completed_count}/{len(job.tasks)}",
                Text(job.goal[:100])
            )
        self.console.print(table)

    def show_job(self, job: JobRecord) -> None:
        self.console.print(f"Job: {job.id} | {job.status} | "
                           f"{job.completed_count}/{len(job.tasks)} completed")
        self.console.print(Text(job.goal))
        self.console.print(Text(f"Workspace: {job.workspace}"))
        completed = {r.task.id for r in job.tasks if r.status == TaskStatus.COMPLETED}
        table = Table(title="Tasks")
        for name in ["ID", "Task", "Agent", "Dependencies", "Status", "Attempts"]:
            table.add_column(name)
        for record in job.tasks:
            task = record.task
            status = record.status.value
            if record.status == TaskStatus.PENDING and not set(task.dependencies) <= completed:
                status = "waiting"
            table.add_row(
                task.id, Text(task.title), Text(task.agent_name),
                ", ".join(task.dependencies) or "-", status, str(record.attempts)
            )
        self.console.print(table)
        for record in job.tasks:
            self.console.print(Text(f"{record.task.id}: {record.task.description}"))
            if record.report is not None:
                self.console.print(Text(f"  Result: {record.report.summary}"))
                self.console.print(Text(f"  Verification: {record.report.verification}"))
                if record.report.artifacts:
                    self.console.print(Text("  Artifacts: " + ", ".join(record.report.artifacts)))
            if record.error:
                self.console.print(Text(f"  Error: {record.error}", style="yellow"))

    async def handle(self, user_input: str) -> bool:
        parts = user_input.split(maxsplit=1)
        if not parts:
            return False
        command = parts[0]
        arguments = parts[1] if len(parts) == 2 else ""
        if command not in self.names:
            return False

        arguments = arguments.strip()
        if command == "/jobs":
            if arguments:
                raise ValueError("Usage: /jobs")
            self.show_jobs()
            return True

        if command == "/plan":
            if not arguments:
                raise ValueError("Usage: /plan <development requirement>")
            with self.console.status("[cyan]Planning tasks...[/cyan]", spinner="dots"):
                plan = await self.planner.plan(arguments)
                job_id = self.store.create_job(arguments, self.workspace, plan)
            self.show_job(self.store.get_job(job_id))
            self.console.print(f"Review the plan. Execute it with /run {job_id}.")
            return True

        parameters = arguments.split()
        if command == "/retry":
            if len(parameters) != 2:
                raise ValueError("Usage: /retry <job_id> <task_id>")
            self.executor.retry(*parameters)
            self.console.print(
                "[yellow]Task reset to pending. Inspect any partial files before resuming.[/yellow]"
            )
            self.show_job(self.store.get_job(parameters[0]))
            return True

        if len(parameters) != 1:
            raise ValueError(f"Usage: {command} <job_id>")

        job_id = parameters[0]
        if command == "/job":
            self.show_job(self.store.get_job(job_id))
            return True

        status = self.console.status("[cyan]Executing plan...[/cyan]", spinner="dots")
        self.approval.set_status(status)
        try:
            with status:
                job, message = await self.executor.run(
                    job_id, on_task=lambda record: status.update(
                        Text(f"Executing {record.task.id}: {record.task.title}")
                    )
                )
        finally:
            self.approval.set_status(None)
        self.console.print(Text(message))
        self.show_job(job)
        return True
