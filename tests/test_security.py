import json

import pytest

from llm.base import ToolCall

from security.permissions import (
    Permission,
    PermissionManager
)

from security.audit import AuditLogger

from tools.base import Tool
from tools.registry import ToolRegistry
from tools.executor import ToolExecutor


class MockApproval:

    def __init__(self, approved: bool):

        self.approved = approved

    def request(self, tool_name, arguments):

        return self.approved


def make_registry():

    registry = ToolRegistry()

    registry.register(
        Tool(
            name="write_test",
            description="Test write operation",
            parameters={
                "type": "object",
                "properties": {},
                "additionalProperties": False
            },
            handler=lambda: {"written": True},
            permission=Permission.WRITE
        )
    )

    return registry


def test_read_permission():

    manager = PermissionManager()

    assert manager.is_allowed(Permission.READ)

    assert not manager.needs_approval(
        Permission.READ
    )


def test_write_approval_required():

    manager = PermissionManager(
        require_approval=True
    )

    assert manager.needs_approval(
        Permission.WRITE
    )


def test_sandbox_approval_always_required():

    manager = PermissionManager(
        require_approval=False
    )

    assert manager.needs_approval(
        Permission.SANDBOX
    )


@pytest.mark.asyncio
async def test_rejected_operation():

    executor = ToolExecutor(
        registry=make_registry(),
        approval=MockApproval(False)
    )

    result = await executor.execute(
        ToolCall(
            id="call_1",
            name="write_test",
            arguments="{}"
        )
    )

    assert result["success"] is False


@pytest.mark.asyncio
async def test_approved_operation():

    executor = ToolExecutor(
        registry=make_registry(),
        approval=MockApproval(True)
    )

    result = await executor.execute(
        ToolCall(
            id="call_2",
            name="write_test",
            arguments="{}"
        )
    )

    assert result["success"] is True


@pytest.mark.asyncio
async def test_missing_approval_manager():

    executor = ToolExecutor(
        registry=make_registry()
    )

    result = await executor.execute(
        ToolCall(
            id="call_3",
            name="write_test",
            arguments="{}"
        )
    )

    assert result["success"] is False


def test_audit_logger(tmp_path):

    path = tmp_path / "audit.jsonl"

    logger = AuditLogger(path)

    logger.log(
        tool_name="read_file",
        status="success",
        duration_ms=1.5
    )

    event = json.loads(
        path.read_text()
    )

    assert event["tool"] == "read_file"
    assert event["status"] == "success"