from enum import StrEnum


class Permission(StrEnum):

    READ = "read"
    WRITE = "write"
    EXECUTE = "execute"
    SANDBOX = "sandbox"
    DENIED = "denied"


class PermissionManager:

    def __init__(self, require_approval: bool = True):

        self.require_approval = require_approval

    def is_allowed(self,permission: Permission) -> bool:

        return permission != Permission.DENIED

    def needs_approval(self, permission: Permission) -> bool:

        if permission == Permission.SANDBOX:
            return True

        return (
            self.require_approval
            and permission == Permission.WRITE
        )