"""Data contracts for M6 SQLite WAL thermal freeze manifest and version tokens."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

VALID_EMBARGO_ACTIONS: frozenset[str] = frozenset(
    {"HARD_EMBARGO", "TEMP_LOCK", "CONDITIONAL_REEFER", "ALLOW"}
)


class StaleVersionConflictError(RuntimeError):
    """Raised when an optimistic CAS update uses an outdated manifest version (TRAP-26)."""

    def __init__(self, manifest_key: str, expected_version: int, actual_version: int) -> None:
        self.manifest_key = manifest_key
        self.expected_version = expected_version
        self.actual_version = actual_version
        super().__init__(
            f"Optimistic lock conflict on '{manifest_key}': "
            f"expected version {expected_version}, actual version {actual_version}"
        )


@dataclass(frozen=True)
class ThermalEmbargoRule:
    """Single cold-chain thermal restriction rule scoped by route and cellar zone."""

    rule_id: str
    scope_route: str
    scope_zone: str
    action: str
    priority: int
    max_ambient_c: float
    reason: str

    def __post_init__(self) -> None:
        if self.action not in VALID_EMBARGO_ACTIONS:
            raise ValueError(f"Unsupported embargo action: {self.action}")

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ThermalEmbargoRule":
        return cls(
            rule_id=str(data["rule_id"]),
            scope_route=str(data.get("scope_route", "*")),
            scope_zone=str(data.get("scope_zone", "*")),
            action=str(data["action"]).upper(),
            priority=int(data.get("priority", 50)),
            max_ambient_c=float(data.get("max_ambient_c", 26.0)),
            reason=str(data.get("reason", "")),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule_id": self.rule_id,
            "scope_route": self.scope_route,
            "scope_zone": self.scope_zone,
            "action": self.action,
            "priority": self.priority,
            "max_ambient_c": round(self.max_ambient_c, 4),
            "reason": self.reason,
        }


@dataclass(frozen=True)
class FreezeStateToken:
    """Lightweight version and canonical policy hash propagated across M3/M4/M7."""

    manifest_key: str
    version: int
    policy_hash: str

    def cache_key_tuple(self) -> tuple[str, int, str]:
        return (self.manifest_key, self.version, self.policy_hash)

    def to_dict(self) -> dict[str, Any]:
        return {
            "manifest_key": self.manifest_key,
            "version": self.version,
            "policy_hash": self.policy_hash,
        }


@dataclass(frozen=True)
class FreezeManifestSnapshot:
    """Committed thermal embargo manifest loaded from SQLite WAL."""

    manifest_key: str
    version: int
    policy_hash: str
    rules: tuple[ThermalEmbargoRule, ...]
    updated_by: str
    updated_at: str

    def state_token(self) -> FreezeStateToken:
        return FreezeStateToken(
            manifest_key=self.manifest_key,
            version=self.version,
            policy_hash=self.policy_hash,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "manifest_key": self.manifest_key,
            "version": self.version,
            "policy_hash": self.policy_hash,
            "rule_count": len(self.rules),
            "updated_by": self.updated_by,
            "updated_at": self.updated_at,
            "rules": [r.to_dict() for r in self.rules],
        }


@dataclass(frozen=True)
class FreezeCommitRequest:
    """Optimistic CAS commit request for advancing a thermal freeze manifest."""

    manifest_key: str
    expected_version: int
    rules: tuple[ThermalEmbargoRule, ...]
    updated_by: str
    change_reason: str


@dataclass(frozen=True)
class FreezeChangeEntry:
    """Audit record of a committed manifest version transition."""

    manifest_key: str
    prev_version: int
    new_version: int
    policy_hash: str
    change_reason: str
    created_at: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "manifest_key": self.manifest_key,
            "prev_version": self.prev_version,
            "new_version": self.new_version,
            "policy_hash": self.policy_hash,
            "change_reason": self.change_reason,
            "created_at": self.created_at,
        }
