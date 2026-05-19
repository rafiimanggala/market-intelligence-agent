from datetime import datetime, timezone

from sqlalchemy import Boolean, DateTime, Float, Index, Integer, String, Text
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from backend.models.base import Base, TimestampMixin


class Signal(TimestampMixin, Base):
    __tablename__ = "signals"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    ticker: Mapped[str] = mapped_column(String(16), nullable=False, index=True)
    signal_type: Mapped[str] = mapped_column(
        String(8), nullable=False
    )  # BUY / SELL / HOLD
    composite_score: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    whale_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    insider_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    factor_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    pattern_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    ai_reasoning: Mapped[str | None] = mapped_column(Text, nullable=True)
    conviction: Mapped[str] = mapped_column(
        String(8), nullable=False, default="MEDIUM"
    )  # HIGH / MEDIUM / LOW

    __table_args__ = (
        Index("ix_signals_ticker_created", "ticker", "created_at"),
    )


class WhaleHolding(TimestampMixin, Base):
    __tablename__ = "whale_holdings"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    fund_name: Mapped[str] = mapped_column(String(256), nullable=False, index=True)
    ticker: Mapped[str] = mapped_column(String(16), nullable=False, index=True)
    shares: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    value: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    pct_of_portfolio: Mapped[float | None] = mapped_column(Float, nullable=True)
    action: Mapped[str] = mapped_column(
        String(16), nullable=False, default="NEW"
    )  # NEW / INCREASED / DECREASED / CLOSED
    quarter: Mapped[str] = mapped_column(
        String(8), nullable=False
    )  # e.g. "2026Q1"

    __table_args__ = (
        Index("ix_whale_fund_ticker", "fund_name", "ticker"),
        Index("ix_whale_ticker_quarter", "ticker", "quarter"),
    )


class InsiderTransaction(TimestampMixin, Base):
    __tablename__ = "insider_transactions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    ticker: Mapped[str] = mapped_column(String(16), nullable=False, index=True)
    insider_name: Mapped[str] = mapped_column(String(256), nullable=False)
    insider_title: Mapped[str | None] = mapped_column(String(256), nullable=True)
    transaction_type: Mapped[str] = mapped_column(
        String(8), nullable=False
    )  # BUY / SELL
    shares: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    value: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    filed_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False
    )
    signal_strength: Mapped[float | None] = mapped_column(Float, nullable=True)
    is_cluster: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)

    __table_args__ = (
        Index("ix_insider_ticker_filed", "ticker", "filed_at"),
    )


class FactorScore(TimestampMixin, Base):
    __tablename__ = "factor_scores"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    ticker: Mapped[str] = mapped_column(String(16), nullable=False, index=True)
    value_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    momentum_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    quality_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    composite_score: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    quintile: Mapped[int] = mapped_column(
        Integer, nullable=False, default=3
    )  # 1 (worst) to 5 (best)

    __table_args__ = (
        Index("ix_factor_ticker_created", "ticker", "created_at"),
    )


class PatternResult(TimestampMixin, Base):
    __tablename__ = "pattern_results"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    ticker: Mapped[str] = mapped_column(String(16), nullable=False, index=True)
    pattern_name: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    total_return: Mapped[float | None] = mapped_column(Float, nullable=True)
    annualized_return: Mapped[float | None] = mapped_column(Float, nullable=True)
    sharpe_ratio: Mapped[float | None] = mapped_column(Float, nullable=True)
    max_drawdown: Mapped[float | None] = mapped_column(Float, nullable=True)
    win_rate: Mapped[float | None] = mapped_column(Float, nullable=True)
    vs_buyhold: Mapped[float | None] = mapped_column(Float, nullable=True)
    period_start: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    period_end: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )

    __table_args__ = (
        Index("ix_pattern_ticker_name", "ticker", "pattern_name"),
    )


class AgentBriefing(TimestampMixin, Base):
    __tablename__ = "agent_briefings"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    briefing_type: Mapped[str] = mapped_column(
        String(16), nullable=False, index=True
    )  # DAILY / WEEKLY / ON_DEMAND
    content: Mapped[str | None] = mapped_column(Text, nullable=True)
    top_picks: Mapped[dict | None] = mapped_column(JSONB, nullable=True)
    risk_alerts: Mapped[dict | None] = mapped_column(JSONB, nullable=True)
