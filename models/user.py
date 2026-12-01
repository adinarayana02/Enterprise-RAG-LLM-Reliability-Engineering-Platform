"""
models/user.py
---------------
User data representation matching database/models.UserModel.
Includes RBAC roles and configurable per-user storage/file quotas.
"""

from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional


@dataclass
class User:
    """Represents an authenticated application user with quota bounds."""

    username: str
    password_hash: str
    display_name: str
    role: str = "user"  # "user" | "admin"
    id: Optional[int] = None
    max_file_size_mb: int = 25
    storage_quota_mb: int = 100
    created_at: str = field(default_factory=lambda: datetime.utcnow().isoformat() + "Z")

    def to_dict(self) -> dict:
        """Public-safe representation (never includes the password hash)."""
        return {
            "id": self.id,
            "username": self.username,
            "display_name": self.display_name,
            "role": self.role,
            "max_file_size_mb": self.max_file_size_mb,
            "storage_quota_mb": self.storage_quota_mb,
            "created_at": self.created_at,
        }
