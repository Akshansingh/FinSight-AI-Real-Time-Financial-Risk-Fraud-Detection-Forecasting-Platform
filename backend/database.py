from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker, declarative_base
from dotenv import load_dotenv
from pathlib import Path
import os

# Project root path
BASE_DIR = Path(__file__).resolve().parent.parent

# Load .env from project root (if present)
load_dotenv(BASE_DIR / ".env")

# Use PostgreSQL if DATABASE_URL is set, otherwise fall back to a local
# SQLite file so the API runs out-of-the-box with zero setup.
DATABASE_URL = os.getenv("DATABASE_URL")

if DATABASE_URL:
    print("Using PostgreSQL from DATABASE_URL")
    engine = create_engine(DATABASE_URL, pool_pre_ping=True)
else:
    sqlite_path = BASE_DIR / "finsight.db"
    print(f"DATABASE_URL not set -> falling back to SQLite at {sqlite_path}")
    engine = create_engine(
        f"sqlite:///{sqlite_path}",
        connect_args={"check_same_thread": False},
    )

SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

Base = declarative_base()


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
