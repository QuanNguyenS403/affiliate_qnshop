"""SQLAlchemy ORM models matching the PostgreSQL schema specification."""

from __future__ import annotations

from datetime import datetime, timezone
from decimal import Decimal
from typing import Any

from sqlalchemy import (
    BigInteger,
    Boolean,
    DateTime,
    ForeignKey,
    Integer,
    JSON,
    Numeric,
    SmallInteger,
    String,
    Text,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    pass


class Product(Base):
    """1. Kho sản phẩm đã quét từ Shopee."""

    __tablename__ = "products"

    item_id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=False)
    shop_id: Mapped[int] = mapped_column(BigInteger, nullable=False, index=True)
    shop_name: Mapped[str] = mapped_column(Text, nullable=False)
    shop_type: Mapped[int | None] = mapped_column(
        SmallInteger, nullable=True
    )  # 1: Official (Mall), 2: Preferred, 4: Preferred Plus
    product_name: Mapped[str] = mapped_column(Text, nullable=False)
    category_id: Mapped[int | None] = mapped_column(BigInteger, nullable=True, index=True)
    price_min: Mapped[Decimal] = mapped_column(Numeric(14, 2), nullable=False)
    price_max: Mapped[Decimal | None] = mapped_column(Numeric(14, 2), nullable=True)
    discount_rate: Mapped[int] = mapped_column(SmallInteger, default=0)
    rating_star: Mapped[Decimal | None] = mapped_column(Numeric(3, 2), nullable=True)
    sales_count: Mapped[int] = mapped_column(Integer, default=0)
    commission_rate: Mapped[Decimal | None] = mapped_column(Numeric(6, 4), nullable=True)
    seller_commission_rate: Mapped[Decimal | None] = mapped_column(Numeric(6, 4), nullable=True)
    est_commission_vnd: Mapped[Decimal | None] = mapped_column(Numeric(14, 2), nullable=True)
    product_score: Mapped[Decimal | None] = mapped_column(Numeric(6, 3), nullable=True, index=True)
    image_url: Mapped[str | None] = mapped_column(Text, nullable=True)
    product_link: Mapped[str | None] = mapped_column(Text, nullable=True)
    offer_link: Mapped[str | None] = mapped_column(Text, nullable=True)
    is_blacklisted: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    last_synced_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, onupdate=utc_now
    )

    content_items: Mapped[list[ContentItem]] = relationship("ContentItem", back_populates="product")


class ContentItem(Base):
    """2. Nội dung do AI sản xuất & trạng thái kiểm duyệt."""

    __tablename__ = "content_items"

    content_id: Mapped[str] = mapped_column(
        String(64), primary_key=True
    )  # Dùng trực tiếp làm subId4 (vd: cid_20261124_042)
    item_id: Mapped[int | None] = mapped_column(
        BigInteger, ForeignKey("products.item_id"), nullable=True, index=True
    )
    page_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    format: Mapped[str] = mapped_column(String(32), nullable=False)  # 'reel' | 'carousel' | 'photo'
    angle: Mapped[str] = mapped_column(
        String(32), nullable=False
    )  # 'painpoint' | 'compare' | 'review' | 'deal' | 'value'
    caption: Mapped[str] = mapped_column(Text, nullable=False)
    first_comment_text: Mapped[str] = mapped_column(Text, nullable=False)
    short_link: Mapped[str] = mapped_column(Text, nullable=False)
    media_paths: Mapped[dict[str, Any] | list[Any]] = mapped_column(JSON, nullable=False)
    compliance_status: Mapped[str] = mapped_column(
        String(32), nullable=False, default="PENDING", index=True
    )  # 'PENDING' | 'APPROVED' | 'REJECTED' | 'NEEDS_HUMAN'
    compliance_notes: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)

    product: Mapped[Product | None] = relationship("Product", back_populates="content_items")
    published_posts: Mapped[list[PublishedPost]] = relationship(
        "PublishedPost", back_populates="content_item"
    )


class PublishedPost(Base):
    """3. Bài đã xuất bản trên Facebook."""

    __tablename__ = "published_posts"

    fb_post_id: Mapped[str] = mapped_column(String(128), primary_key=True)
    content_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("content_items.content_id"), nullable=False, index=True
    )
    page_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    first_comment_id: Mapped[str | None] = mapped_column(String(128), nullable=True)
    published_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    status: Mapped[str] = mapped_column(
        String(32), default="ACTIVE", nullable=False
    )  # 'ACTIVE' | 'HIDDEN' | 'DELETED'

    content_item: Mapped[ContentItem] = relationship(
        "ContentItem", back_populates="published_posts"
    )
    metrics: Mapped[list[PerformanceMetric]] = relationship(
        "PerformanceMetric", back_populates="published_post"
    )


class PerformanceMetric(Base):
    """4. Chỉ số hiệu suất hợp nhất (Meta Insights + Shopee Conversion)."""

    __tablename__ = "performance_metrics"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    fb_post_id: Mapped[str] = mapped_column(
        String(128), ForeignKey("published_posts.fb_post_id"), nullable=False, index=True
    )
    snapshot_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)
    impressions: Mapped[int] = mapped_column(Integer, default=0)
    reach: Mapped[int] = mapped_column(Integer, default=0)
    engagements: Mapped[int] = mapped_column(Integer, default=0)
    video_avg_watch_sec: Mapped[Decimal | None] = mapped_column(Numeric(6, 2), nullable=True)
    shopee_clicks: Mapped[int] = mapped_column(Integer, default=0)
    shopee_orders: Mapped[int] = mapped_column(Integer, default=0)
    cancelled_orders: Mapped[int] = mapped_column(Integer, default=0)
    net_commission_vnd: Mapped[Decimal] = mapped_column(Numeric(14, 2), default=Decimal("0.00"))
    epc_vnd: Mapped[Decimal] = mapped_column(Numeric(10, 2), default=Decimal("0.00"))

    published_post: Mapped[PublishedPost] = relationship("PublishedPost", back_populates="metrics")

    def compute_epc(self) -> Decimal:
        if self.shopee_clicks and self.shopee_clicks > 0:
            return (Decimal(str(self.net_commission_vnd)) / Decimal(self.shopee_clicks)).quantize(
                Decimal("0.01")
            )
        return Decimal("0.00")


class OptimizationWeight(Base):
    """5. Trọng số tối ưu hóa động cho Agent 1 & Agent 2."""

    __tablename__ = "optimization_weights"

    dimension: Mapped[str] = mapped_column(
        String(64), primary_key=True
    )  # 'category' | 'angle' | 'format' | 'hour_slot'
    dimension_value: Mapped[str] = mapped_column(String(128), primary_key=True)
    weight: Mapped[Decimal] = mapped_column(Numeric(5, 3), default=Decimal("1.000"))
    sample_size: Mapped[int] = mapped_column(Integer, default=0)
    avg_epc_vnd: Mapped[Decimal] = mapped_column(Numeric(10, 2), default=Decimal("0.00"))
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, onupdate=utc_now
    )
