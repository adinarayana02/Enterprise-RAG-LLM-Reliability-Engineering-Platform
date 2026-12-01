"""
database/db.py
--------------
SQLAlchemy database engine, session management, and automated migration
for production document and user credential persistence.
"""

import os
import json
from contextlib import contextmanager
from typing import Generator

from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker, Session
from werkzeug.security import generate_password_hash

from config import Config
from database.models import Base, UserModel, DocumentModel, CompanyModel
from utils.logger import get_logger

logger = get_logger(__name__)

# Resolve external DATABASE_URL (Postgres / Neon / Supabase on Vercel) or local/tmp SQLite
Config.ensure_directories()
_ENV_DB_URL = (os.getenv("DATABASE_URL") or "").strip()
if _ENV_DB_URL:
    if _ENV_DB_URL.startswith("postgres://"):
        _ENV_DB_URL = "postgresql://" + _ENV_DB_URL[len("postgres://"):]
    _DB_URL = _ENV_DB_URL
else:
    _DB_PATH = os.path.join(Config.DATABASE_DIR, "enterprise_rag.db")
    _DB_URL = f"sqlite:///{_DB_PATH}"

_IS_SQLITE = _DB_URL.startswith("sqlite:")

engine = create_engine(
    _DB_URL,
    connect_args={"check_same_thread": False} if _IS_SQLITE else {},
    pool_pre_ping=True,
    echo=False,
)

if _IS_SQLITE:
    @event.listens_for(engine, "connect")
    def set_sqlite_pragma(dbapi_connection, connection_record):
        try:
            cursor = dbapi_connection.cursor()
            cursor.execute("PRAGMA journal_mode=WAL")
            cursor.execute("PRAGMA synchronous=NORMAL")
            cursor.execute("PRAGMA busy_timeout=5000")
            cursor.close()
        except Exception as e:
            logger.debug("Failed to set SQLite WAL pragma: %s", e)


SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


def _migrate_erp_columns() -> None:
    """Safely check and add ERP enterprise columns to existing tables."""
    from sqlalchemy import inspect, text
    try:
        insp = inspect(engine)
        user_cols = {c["name"] for c in insp.get_columns("users")}
        doc_cols = {c["name"] for c in insp.get_columns("documents")}

        with engine.begin() as conn:
            if "company_id" not in user_cols:
                conn.execute(text("ALTER TABLE users ADD COLUMN company_id INTEGER REFERENCES companies(id);"))
            if "company_name" not in user_cols:
                conn.execute(text("ALTER TABLE users ADD COLUMN company_name VARCHAR(128) DEFAULT 'Acme Global Inc.';"))
            if "department" not in user_cols:
                conn.execute(text("ALTER TABLE users ADD COLUMN department VARCHAR(64) DEFAULT 'Executive Management';"))

            if "company_id" not in doc_cols:
                conn.execute(text("ALTER TABLE documents ADD COLUMN company_id INTEGER REFERENCES companies(id);"))
            if "company_name" not in doc_cols:
                conn.execute(text("ALTER TABLE documents ADD COLUMN company_name VARCHAR(128) DEFAULT 'Acme Global Inc.';"))
            if "erp_domain" not in doc_cols:
                conn.execute(text("ALTER TABLE documents ADD COLUMN erp_domain VARCHAR(64) DEFAULT 'general';"))
            if "doc_type" not in doc_cols:
                conn.execute(text("ALTER TABLE documents ADD COLUMN doc_type VARCHAR(64) DEFAULT 'General Document';"))
            if "fiscal_period" not in doc_cols:
                conn.execute(text("ALTER TABLE documents ADD COLUMN fiscal_period VARCHAR(32);"))
        logger.info("Verified and migrated ERP schema columns for companies and domains.")
    except Exception as e:
        logger.debug("ERP column migration check: %s", e)


@contextmanager
def get_db_session() -> Generator[Session, None, None]:
    """Provide a transactional database session scope."""
    session = SessionLocal()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def get_db() -> Generator[Session, None, None]:
    """FastAPI dependency for database sessions."""
    with get_db_session() as session:
        yield session


def _migrate_legacy_json_registry(session: Session, default_user_id: int, default_username: str) -> None:
    """Auto-migrate legacy JSON registry documents into SQLite database."""
    json_path = os.path.join(Config.DATABASE_DIR, "documents_registry.json")
    if not os.path.exists(json_path):
        return

    try:
        with open(json_path, "r", encoding="utf-8") as f:
            raw = json.load(f)

        migrated_count = 0
        for doc_id, d in raw.items():
            existing = session.query(DocumentModel).filter_by(doc_id=doc_id).first()
            if not existing:
                doc_record = DocumentModel(
                    doc_id=d["doc_id"],
                    user_id=default_user_id,
                    owner_username=default_username,
                    original_name=d.get("original_name", "document.pdf"),
                    stored_path=os.path.join(Config.UPLOAD_FOLDER, f"{doc_id}.{d.get('extension', 'pdf')}"),
                    extension=d.get("extension", "pdf"),
                    size_bytes=d.get("size_bytes", 1024),
                    status=d.get("status", "processed"),
                    total_pages=d.get("total_pages", 0),
                    total_chunks=d.get("total_chunks", 0),
                    error_message=d.get("error_message"),
                    is_public=False,
                )
                session.add(doc_record)
                migrated_count += 1

        if migrated_count > 0:
            session.commit()
            logger.info("Migrated %d legacy document(s) into SQLite database", migrated_count)
    except Exception as e:
        logger.warning("Could not auto-migrate legacy JSON registry: %s", e)


def init_db() -> None:
    """
    Initialize all database tables, seed initial demo and admin accounts,
    seed enterprise company tenants, and migrate legacy files into the relational schema.
    """
    Base.metadata.create_all(bind=engine)
    _migrate_erp_columns()

    with get_db_session() as session:
        # 0. Seed default company tenant if database is fresh
        default_company = session.query(CompanyModel).filter_by(name="Acme Global Inc.").first()
        if not default_company:
            default_company = CompanyModel(
                name="Acme Global Inc.",
                domain="acme.corp",
                plan="Enterprise",
                industry="Enterprise Technology & Services",
                storage_quota_gb=100,
            )
            session.add(default_company)
            session.commit()
            logger.info("Seeded primary Enterprise Company tenant (Acme Global Inc.)")

        # 1. Seed default accounts if database is fresh
        admin_user = session.query(UserModel).filter_by(username="admin").first()
        if not admin_user:
            admin_user = UserModel(
                username="admin",
                password_hash=generate_password_hash("admin123"),
                display_name="Administrator",
                role="admin",
                company_id=default_company.id,
                company_name=default_company.name,
                department="Executive Management",
                max_file_size_mb=100,  # 100 MB per file for admin
                storage_quota_mb=500,  # 500 MB quota for admin
            )
            session.add(admin_user)
            logger.info("Seeded production Administrator account (admin)")

        demo_user = session.query(UserModel).filter_by(username="demo").first()
        if not demo_user:
            demo_user = UserModel(
                username="demo",
                password_hash=generate_password_hash("demo123"),
                display_name="Demo User",
                role="user",
                company_id=default_company.id,
                company_name=default_company.name,
                department="Finance & Operations",
                max_file_size_mb=25,   # 25 MB per file for standard user
                storage_quota_mb=100,  # 100 MB quota for standard user
            )
            session.add(demo_user)
            logger.info("Seeded production Demo User account (demo)")

        session.commit()

        # 2. Migrate existing documents to the demo user
        _migrate_legacy_json_registry(session, demo_user.id, demo_user.username)

        # 3. Ensure legacy vector store chunks have owner_username populated
        try:
            from services.vector_store import get_collection, _use_chroma
            if _use_chroma:
                col = get_collection()
                if col.count() > 0:
                    data = col.get()
                    ids_to_up = []
                    metas_to_up = []
                    for cid, meta in zip(data.get("ids", []), data.get("metadatas", [])):
                        if meta and ("owner_username" not in meta or not meta["owner_username"]):
                            meta["owner_username"] = "demo"
                            ids_to_up.append(cid)
                            metas_to_up.append(meta)
                    if ids_to_up:
                        col.update(ids=ids_to_up, metadatas=metas_to_up)
                        logger.info("Backfilled owner_username='demo' on %d legacy vector chunks", len(ids_to_up))
        except Exception as e:
            logger.debug("Vector chunk ownership backfill skipped: %s", e)

    logger.info("Database initialized successfully at %s", _DB_PATH)
