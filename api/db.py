"""Prediction audit log. PostgreSQL via DATABASE_URL; falls back to local SQLite for dev/tests."""
import logging
import os
import time
from datetime import datetime, timezone

from sqlalchemy import JSON, Boolean, DateTime, Float, Integer, String, create_engine
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, sessionmaker

DATABASE_URL = os.environ.get("DATABASE_URL", "sqlite:///./creditwise_dev.db")
engine = create_engine(DATABASE_URL, pool_pre_ping=True,
                       connect_args={"check_same_thread": False} if DATABASE_URL.startswith("sqlite") else {})
SessionLocal = sessionmaker(bind=engine, expire_on_commit=False)


class Base(DeclarativeBase):
    pass


class PredictionRecord(Base):
    __tablename__ = "predictions"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc), index=True)
    applicant: Mapped[dict] = mapped_column(JSON)
    probability: Mapped[float] = mapped_column(Float)
    risk_band: Mapped[str] = mapped_column(String(10), index=True)
    flagged: Mapped[bool] = mapped_column(Boolean)
    threshold: Mapped[float] = mapped_column(Float)
    factors: Mapped[list] = mapped_column(JSON)
    model_name: Mapped[str] = mapped_column(String(50))
    model_created_at: Mapped[str] = mapped_column(String(40))


def init_db(retries: int = 15, delay: float = 2.0):
    """Create tables, retrying while the database (or Docker DNS) is not ready yet."""
    for attempt in range(1, retries + 1):
        try:
            Base.metadata.create_all(engine)
            return
        except Exception as e:
            if attempt == retries:
                raise
            logging.getLogger("creditwise.api").warning("DB not ready (%s/%s): %s", attempt, retries, str(e).splitlines()[0])
            time.sleep(delay)
