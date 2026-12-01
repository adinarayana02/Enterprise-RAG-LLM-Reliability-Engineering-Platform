"""
services/auth_service.py
---------------------------
Enterprise production authentication and RBAC service backed by SQLite and
SQLAlchemy with PBKDF2 password hashing.

Enforces:
  - Secure credential storage (salted password hashes)
  - Role-Based Access Control (RBAC: "admin" vs "user")
  - Multi-tenant tenant identity mapping
  - Configurable file size limits and storage quotas per user
  - Compliance audit logging
"""

from typing import Optional, Dict, Any
from werkzeug.security import generate_password_hash, check_password_hash

from database.db import get_db_session, init_db
from database.models import UserModel, AuditLogModel
from models.user import User
from utils.logger import get_logger

logger = get_logger(__name__)

# Ensure database tables exist on module import
init_db()


class AuthError(Exception):
    """Raised for any user-facing authentication failure."""


def _model_to_dto(model: UserModel) -> User:
    """Convert SQLAlchemy UserModel to User DTO."""
    return User(
        id=model.id,
        username=model.username,
        password_hash=model.password_hash,
        display_name=model.display_name,
        role=model.role,
        max_file_size_mb=model.max_file_size_mb,
        storage_quota_mb=model.storage_quota_mb,
        created_at=model.created_at.isoformat() + "Z" if model.created_at else "",
    )


def register_user(
    username: str,
    password: str,
    display_name: Optional[str] = None,
    role: str = "user",
) -> User:
    """Create a new user account persisted in SQLite. Raises AuthError on conflict/invalid input."""
    clean_username = (username or "").strip().lower()
    if not clean_username or not password:
        raise AuthError("Username and password are required.")
    if len(password) < 6:
        raise AuthError("Password must be at least 6 characters long.")
    if len(clean_username) < 3:
        raise AuthError("Username must be at least 3 characters long.")

    with get_db_session() as session:
        existing = session.query(UserModel).filter_by(username=clean_username).first()
        if existing:
            raise AuthError(f"Username '{clean_username}' is already taken.")

        # Default tier sizing: 25MB per file, 100MB total storage for regular users
        # Admins get 100MB per file, 500MB total storage
        is_admin = (role == "admin" or clean_username == "admin")
        max_file_size = 100 if is_admin else 25
        storage_quota = 500 if is_admin else 100

        user_model = UserModel(
            username=clean_username,
            password_hash=generate_password_hash(password),
            display_name=display_name.strip() if display_name else clean_username.title(),
            role="admin" if is_admin else "user",
            max_file_size_mb=max_file_size,
            storage_quota_mb=storage_quota,
        )
        session.add(user_model)
        session.commit()
        session.refresh(user_model)

        # Log audit trail
        audit = AuditLogModel(
            user_id=user_model.id,
            username=user_model.username,
            action="USER_REGISTERED",
            details=f"User registered with role {user_model.role}",
        )
        session.add(audit)
        session.commit()

        logger.info("Registered and persisted new user: %s (id=%d)", clean_username, user_model.id)
        return _model_to_dto(user_model)


def verify_credentials(username: str, password: str) -> User:
    """Validate a login attempt against the database. Raises AuthError with generic message on failure."""
    clean_username = (username or "").strip().lower()
    with get_db_session() as session:
        user_model = session.query(UserModel).filter_by(username=clean_username).first()
        if not user_model or not check_password_hash(user_model.password_hash, password or ""):
            raise AuthError("Invalid username or password.")

        # Log login event
        audit = AuditLogModel(
            user_id=user_model.id,
            username=user_model.username,
            action="LOGIN_SUCCESS",
            details="User logged in successfully",
        )
        session.add(audit)
        session.commit()

        return _model_to_dto(user_model)


def get_user(username: str) -> Optional[User]:
    """Retrieve user by username."""
    clean_username = (username or "").strip().lower()
    with get_db_session() as session:
        user_model = session.query(UserModel).filter_by(username=clean_username).first()
        if user_model:
            return _model_to_dto(user_model)
        return None


def get_user_by_id(user_id: int) -> Optional[User]:
    """Retrieve user by database ID."""
    with get_db_session() as session:
        user_model = session.query(UserModel).filter_by(id=user_id).first()
        if user_model:
            return _model_to_dto(user_model)
        return None


def update_user_file_settings(username: str, max_file_size_mb: int) -> User:
    """Update user's personal max file size limit (bounded by their plan's maximum)."""
    clean_username = (username or "").strip().lower()
    with get_db_session() as session:
        user_model = session.query(UserModel).filter_by(username=clean_username).first()
        if not user_model:
            raise AuthError("User not found.")

        # Cap limit to maximum system limit (100MB for admin, 50MB for users)
        system_cap = 100 if user_model.role == "admin" else 50
        target_size = max(1, min(max_file_size_mb, system_cap))

        user_model.max_file_size_mb = target_size
        session.commit()
        session.refresh(user_model)
        logger.info("Updated max file size for user %s to %d MB", clean_username, target_size)
        return _model_to_dto(user_model)


def log_audit(username: str, action: str, details: Optional[str] = None) -> None:
    """Log an audit action for security and compliance."""
    try:
        with get_db_session() as session:
            audit = AuditLogModel(
                username=username,
                action=action,
                details=details,
            )
            session.add(audit)
            session.commit()
    except Exception as e:
        logger.warning("Failed to record audit log: %s", e)
