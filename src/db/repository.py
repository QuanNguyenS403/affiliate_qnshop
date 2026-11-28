"""Data access repository for products, content items, posts, metrics, and weights."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from decimal import Decimal
from typing import Any
from zoneinfo import ZoneInfo

from sqlalchemy import column, create_engine, delete, desc, event, func, insert, select, table, text
from sqlalchemy.orm import Session, sessionmaker

from src.db.models import (
    Base,
    ContentItem,
    OptimizationWeight,
    PerformanceMetric,
    Product,
    PublishedPost,
    utc_now,
)


def create_db_session(database_url: str) -> sessionmaker[Session]:
    is_sqlite = database_url.startswith("sqlite")
    connect_args = {"check_same_thread": False} if is_sqlite else {}
    engine = create_engine(database_url, future=True, pool_pre_ping=True, connect_args=connect_args)
    if is_sqlite:
        @event.listens_for(engine, "connect")
        def _set_sqlite_pragmas(dbapi_conn: Any, _connection_record: Any) -> None:
            cursor = dbapi_conn.cursor()
            cursor.execute("PRAGMA journal_mode=WAL")
            cursor.execute("PRAGMA synchronous=NORMAL")
            cursor.execute("PRAGMA temp_store=MEMORY")
            cursor.execute("PRAGMA foreign_keys=ON")
            cursor.close()
    Base.metadata.create_all(bind=engine)
    return sessionmaker(bind=engine, autoflush=False, autocommit=False, expire_on_commit=False)


class AffiliateRepository:
    """Repository providing persistence and analytics queries for all 6 agents."""

    def __init__(self, session_factory: sessionmaker[Session]):
        self.session_factory = session_factory

    # ------------------------------------------------------------------
    # 1. Products
    # ------------------------------------------------------------------
    def upsert_product(self, data: dict[str, Any]) -> Product:
        with self.session_factory() as session:
            item_id = int(data["item_id"])
            product = session.get(Product, item_id)
            if product is None:
                product = Product(item_id=item_id, shop_id=int(data["shop_id"]), shop_name=str(data["shop_name"]), product_name=str(data["product_name"]), price_min=Decimal(str(data["price_min"])))
                session.add(product)

            for field in (
                "shop_id",
                "shop_name",
                "shop_type",
                "product_name",
                "category_id",
                "discount_rate",
                "sales_count",
                "image_url",
                "product_link",
                "offer_link",
            ):
                if field in data and data[field] is not None:
                    setattr(product, field, data[field])

            for dec_field in (
                "price_min",
                "price_max",
                "rating_star",
                "commission_rate",
                "seller_commission_rate",
                "est_commission_vnd",
                "product_score",
            ):
                if dec_field in data and data[dec_field] is not None:
                    setattr(product, dec_field, Decimal(str(data[dec_field])))

            if "is_blacklisted" in data and data["is_blacklisted"] is not None:
                product.is_blacklisted = bool(data["is_blacklisted"])

            product.last_synced_at = utc_now()
            session.commit()
            session.refresh(product)
            return product

    def get_product(self, item_id: int) -> Product | None:
        with self.session_factory() as session:
            return session.get(Product, int(item_id))

    def get_top_products(self, limit: int = 20, min_score: float = 0.0) -> list[Product]:
        with self.session_factory() as session:
            stmt = (
                select(Product)
                .where(
                    Product.is_blacklisted.is_(False),
                    Product.product_score >= Decimal(str(min_score)),
                )
                .order_by(desc(Product.product_score))
                .limit(limit)
            )
            return list(session.scalars(stmt).all())

    def get_recently_posted_item_ids(self, page_id: str, days: int = 21) -> set[int]:
        cutoff = utc_now() - timedelta(days=days)
        with self.session_factory() as session:
            stmt = (
                select(ContentItem.item_id)
                .where(
                    ContentItem.page_id == page_id,
                    ContentItem.item_id.is_not(None),
                    ContentItem.created_at >= cutoff,
                    ContentItem.compliance_status.in_(["APPROVED", "PENDING"]),
                )
                .distinct()
            )
            return {int(row) for row in session.scalars(stmt).all() if row is not None}

    def get_blacklisted_shop_ids(self) -> set[int]:
        with self.session_factory() as session:
            stmt = select(Product.shop_id).where(Product.is_blacklisted.is_(True)).distinct()
            return {int(s) for s in session.scalars(stmt).all()}

    def blacklist_shop(self, shop_id: int) -> int:
        """Marks all products from a high-cancellation shop as blacklisted."""
        with self.session_factory() as session:
            stmt = select(Product).where(Product.shop_id == int(shop_id))
            products = list(session.scalars(stmt).all())
            for p in products:
                p.is_blacklisted = True
            session.commit()
            return len(products)

    # ------------------------------------------------------------------
    # 2. Content Items & Compliance
    # ------------------------------------------------------------------
    def save_content_item(self, item_data: dict[str, Any]) -> ContentItem:
        with self.session_factory() as session:
            content_id = str(item_data["content_id"])
            item = session.get(ContentItem, content_id)
            if item is None:
                item = ContentItem(
                    content_id=content_id,
                    item_id=item_data.get("item_id"),
                    page_id=str(item_data["page_id"]),
                    format=str(item_data["format"]),
                    angle=str(item_data["angle"]),
                    caption=str(item_data["caption"]),
                    first_comment_text=str(item_data["first_comment_text"]),
                    short_link=str(item_data["short_link"]),
                    media_paths=item_data.get("media_paths", []),
                    compliance_status=str(item_data.get("compliance_status", "PENDING")),
                    compliance_notes=item_data.get("compliance_notes"),
                )
                session.add(item)
            else:
                published_row = session.scalar(
                    select(PublishedPost.fb_post_id)
                    .where(PublishedPost.content_id == content_id)
                    .limit(1)
                )
                if published_row is not None:
                    raise ValueError(
                        f"Cannot overwrite already-published content_id={content_id} (fb_post_id={published_row})"
                    )
                scalar_fields = (
                    "item_id",
                    "page_id",
                    "format",
                    "angle",
                    "caption",
                    "first_comment_text",
                    "short_link",
                    "media_paths",
                    "compliance_status",
                    "compliance_notes",
                )
                nullable_fields = {"item_id", "compliance_notes"}
                for k in scalar_fields:
                    if k in item_data and (item_data[k] is not None or k in nullable_fields):
                        setattr(item, k, item_data[k])
            session.commit()
            session.refresh(item)
            return item

    def update_compliance_status(
        self, content_id: str, status: str, notes: str | None = None
    ) -> ContentItem | None:
        with self.session_factory() as session:
            item = session.get(ContentItem, content_id)
            if item is None:
                return None
            item.compliance_status = status
            item.compliance_notes = notes
            session.commit()
            session.refresh(item)
            return item

    def get_recent_captions(
        self,
        page_id: str | None = None,
        exclude_content_id: str | None = None,
        limit: int = 50,
    ) -> list[str]:
        with self.session_factory() as session:
            stmt = (
                select(ContentItem.caption)
                .where(ContentItem.compliance_status != "REJECTED")
                .order_by(desc(ContentItem.created_at))
                .limit(limit)
            )
            if page_id:
                stmt = stmt.where(ContentItem.page_id == page_id)
            if exclude_content_id:
                stmt = stmt.where(ContentItem.content_id != exclude_content_id)
            return list(session.scalars(stmt).all())

    def get_approved_unpublished_content(
        self,
        page_id: str | None = None,
        max_age_hours: int | None = 48,
    ) -> list[ContentItem]:
        with self.session_factory() as session:
            published_cids = select(PublishedPost.content_id)
            stmt = (
                select(ContentItem)
                .where(
                    ContentItem.compliance_status == "APPROVED",
                    ContentItem.content_id.not_in(published_cids),
                    ~(
                        (ContentItem.angle != "value")
                        & ContentItem.short_link.like("https://s.shopee.vn/aff_%")
                    ),
                )
                .order_by(ContentItem.created_at)
            )
            if page_id:
                stmt = stmt.where(ContentItem.page_id == page_id)
            if max_age_hours is not None:
                cutoff = utc_now() - timedelta(hours=max_age_hours)
                stmt = stmt.where(ContentItem.created_at >= cutoff)
            return list(session.scalars(stmt).all())

    def get_content_item(self, content_id: str) -> ContentItem | None:
        with self.session_factory() as session:
            return session.get(ContentItem, content_id)

    # ------------------------------------------------------------------
    # 3. Published Posts & Frequency Checks
    # ------------------------------------------------------------------
    def record_published_post(
        self,
        fb_post_id: str,
        content_id: str,
        page_id: str,
        first_comment_id: str | None = None,
        published_at: datetime | None = None,
        status: str = "ACTIVE",
    ) -> PublishedPost:
        with self.session_factory() as session:
            existing = session.get(PublishedPost, fb_post_id)
            if existing is not None:
                existing.content_id = content_id
                existing.page_id = page_id
                existing.status = status
                if first_comment_id is not None:
                    existing.first_comment_id = first_comment_id
                if published_at is not None:
                    existing.published_at = published_at
                post = existing
            else:
                post = PublishedPost(
                    fb_post_id=fb_post_id,
                    content_id=content_id,
                    page_id=page_id,
                    first_comment_id=first_comment_id,
                    published_at=published_at or utc_now(),
                    status=status,
                )
                session.add(post)
            session.commit()
            session.refresh(post)
            return post

    def update_first_comment_id(
        self, fb_post_id: str, first_comment_id: str | None
    ) -> PublishedPost | None:
        with self.session_factory() as session:
            post = session.get(PublishedPost, fb_post_id)
            if post is None:
                return None
            post.first_comment_id = first_comment_id
            session.commit()
            session.refresh(post)
            return post

    def get_daily_post_counts(
        self, page_id: str, since: datetime | None = None
    ) -> dict[str, Any]:
        cutoff = since or (utc_now() - timedelta(hours=24))
        with self.session_factory() as session:
            stmt = (
                select(PublishedPost, ContentItem)
                .join(ContentItem, PublishedPost.content_id == ContentItem.content_id)
                .where(
                    PublishedPost.page_id == page_id,
                    PublishedPost.published_at >= cutoff,
                    PublishedPost.status == "ACTIVE",
                    ~PublishedPost.fb_post_id.like("ig:%"),
                    ~PublishedPost.fb_post_id.like("threads:%"),
                )
                .order_by(desc(PublishedPost.published_at))
            )
            rows = session.execute(stmt).all()
            total_posts = len(rows)
            reels_count = sum(1 for _, c in rows if c.format == "reel")
            value_posts = sum(1 for _, c in rows if c.angle == "value" or not c.short_link)
            last_published_at = rows[0][0].published_at if rows else None
            return {
                "total_posts_24h": total_posts,
                "reels_24h": reels_count,
                "value_posts_24h": value_posts,
                "last_published_at": last_published_at,
            }

    def get_active_published_posts(self, days: int = 14) -> list[PublishedPost]:
        cutoff = utc_now() - timedelta(days=days)
        with self.session_factory() as session:
            stmt = (
                select(PublishedPost)
                .where(
                    PublishedPost.status == "ACTIVE",
                    PublishedPost.published_at >= cutoff,
                )
                .order_by(desc(PublishedPost.published_at))
            )
            return list(session.scalars(stmt).all())

    # ------------------------------------------------------------------
    # 4. Performance Metrics & Circuit Breaker Analytics
    # ------------------------------------------------------------------
    @staticmethod
    def _build_pg_performance_metric_insert(values: dict[str, Any]) -> Any:
        pg_table = table(
            PerformanceMetric.__tablename__,
            *(
                column(col.name, col.type)
                for col in PerformanceMetric.__table__.columns
                if col.name != "epc_vnd"
            ),
        )
        return insert(pg_table).values(**values).returning(pg_table.c.id)

    def record_performance_metric(self, data: dict[str, Any]) -> PerformanceMetric:
        with self.session_factory() as session:
            dialect = session.bind.dialect.name if session.bind else ""
            values: dict[str, Any] = {
                "fb_post_id": str(data["fb_post_id"]),
                "snapshot_at": data.get("snapshot_at") or utc_now(),
                "impressions": int(data.get("impressions", 0)),
                "reach": int(data.get("reach", 0)),
                "engagements": int(data.get("engagements", 0)),
                "video_avg_watch_sec": (
                    Decimal(str(data["video_avg_watch_sec"]))
                    if data.get("video_avg_watch_sec") is not None
                    else None
                ),
                "shopee_clicks": int(data.get("shopee_clicks", 0)),
                "shopee_orders": int(data.get("shopee_orders", 0)),
                "cancelled_orders": int(data.get("cancelled_orders", 0)),
                "net_commission_vnd": Decimal(str(data.get("net_commission_vnd", "0.00"))),
            }
            if dialect == "postgresql":
                # PostgreSQL schema defines epc_vnd as GENERATED ALWAYS AS (...) STORED.
                stmt = self._build_pg_performance_metric_insert(values)
                new_id = session.execute(stmt).scalar_one()
                session.commit()
                metric = session.get(PerformanceMetric, new_id)
                assert metric is not None
                return metric

            metric = PerformanceMetric(**values)
            metric.epc_vnd = metric.compute_epc()
            session.add(metric)
            session.commit()
            session.refresh(metric)
            return metric

    def get_reach_health(
        self, page_id: str, recent_count: int = 5, baseline_days: int = 30
    ) -> dict[str, float]:
        """Compares average reach of last `recent_count` posts vs `baseline_days` average."""
        cutoff = utc_now() - timedelta(days=baseline_days)
        with self.session_factory() as session:
            stmt = (
                select(PerformanceMetric.reach)
                .join(PublishedPost, PerformanceMetric.fb_post_id == PublishedPost.fb_post_id)
                .where(
                    PublishedPost.page_id == page_id,
                    PublishedPost.published_at >= cutoff,
                )
                .order_by(desc(PublishedPost.published_at))
            )
            reaches = [float(r) for r in session.scalars(stmt).all() if r is not None and r > 0]
            if len(reaches) < recent_count:
                return {"recent_avg": 0.0, "baseline_avg": 0.0, "drop_ratio": 0.0}
            recent_avg = sum(reaches[:recent_count]) / recent_count
            baseline_avg = sum(reaches) / len(reaches)
            drop_ratio = (
                max(0.0, (baseline_avg - recent_avg) / baseline_avg) if baseline_avg > 0 else 0.0
            )
            return {
                "recent_avg": round(recent_avg, 2),
                "baseline_avg": round(baseline_avg, 2),
                "drop_ratio": round(drop_ratio, 4),
            }

    # ------------------------------------------------------------------
    # 5. Optimization Weights (Multi-Armed Bandit)
    # ------------------------------------------------------------------
    def get_weights(self, dimension: str | None = None) -> dict[tuple[str, str], float]:
        with self.session_factory() as session:
            stmt = select(OptimizationWeight)
            if dimension:
                stmt = stmt.where(OptimizationWeight.dimension == dimension)
            rows = session.scalars(stmt).all()
            return {(r.dimension, r.dimension_value): float(r.weight) for r in rows}

    def upsert_weight(
        self,
        dimension: str,
        dimension_value: str,
        weight: float,
        sample_size: int = 0,
        avg_epc_vnd: float = 0.0,
    ) -> OptimizationWeight:
        with self.session_factory() as session:
            obj = session.get(OptimizationWeight, (dimension, dimension_value))
            if obj is None:
                obj = OptimizationWeight(
                    dimension=dimension,
                    dimension_value=dimension_value,
                    weight=Decimal(f"{weight:.3f}"),
                    sample_size=sample_size,
                    avg_epc_vnd=Decimal(f"{avg_epc_vnd:.2f}"),
                )
                session.add(obj)
            else:
                obj.weight = Decimal(f"{weight:.3f}")
                obj.sample_size = sample_size
                obj.avg_epc_vnd = Decimal(f"{avg_epc_vnd:.2f}")
                obj.updated_at = utc_now()
            session.commit()
            session.refresh(obj)
            return obj

    def get_performance_records_for_optimization(self, days: int = 14) -> list[dict[str, Any]]:
        """Fetches joined post + content + product + latest performance metric for Agent 6."""
        cutoff = utc_now() - timedelta(days=days)
        with self.session_factory() as session:
            stmt = (
                select(PerformanceMetric, PublishedPost, ContentItem, Product)
                .join(PublishedPost, PerformanceMetric.fb_post_id == PublishedPost.fb_post_id)
                .join(ContentItem, PublishedPost.content_id == ContentItem.content_id)
                .outerjoin(Product, ContentItem.item_id == Product.item_id)
                .where(PublishedPost.published_at >= cutoff)
                .order_by(desc(PerformanceMetric.snapshot_at))
            )
            results: list[dict[str, Any]] = []
            seen_posts: set[str] = set()
            vn_tz = ZoneInfo("Asia/Ho_Chi_Minh")
            for metric, post, content, product in session.execute(stmt).all():
                if post.fb_post_id in seen_posts:
                    continue
                seen_posts.add(post.fb_post_id)
                pub_dt = post.published_at
                if pub_dt.tzinfo is None:
                    pub_dt = pub_dt.replace(tzinfo=timezone.utc)
                results.append(
                    {
                        "fb_post_id": post.fb_post_id,
                        "content_id": content.content_id,
                        "page_id": content.page_id,
                        "format": content.format,
                        "angle": content.angle,
                        "hour_slot": pub_dt.astimezone(vn_tz).strftime("%H:00"),
                        "category_id": str(product.category_id) if product and product.category_id else "general",
                        "shop_id": int(product.shop_id) if product else None,
                        "reach": metric.reach,
                        "impressions": metric.impressions,
                        "engagements": metric.engagements,
                        "video_avg_watch_sec": float(metric.video_avg_watch_sec or 0.0),
                        "shopee_clicks": metric.shopee_clicks,
                        "shopee_orders": metric.shopee_orders,
                        "cancelled_orders": metric.cancelled_orders,
                        "net_commission_vnd": float(metric.net_commission_vnd or 0.0),
                        "epc_vnd": float(metric.epc_vnd or 0.0),
                    }
                )
            return results

    def cleanup_garbage_and_optimize(self) -> dict[str, int]:
        """Removes demo placeholder posts/metrics/content items and unreferenced demo products, then optimizes SQLite."""
        removed_metrics = 0
        removed_posts = 0
        removed_content_items = 0
        removed_products = 0

        with self.session_factory() as session:
            demo_post_ids = list(
                session.scalars(
                    select(PublishedPost.fb_post_id).where(
                        (PublishedPost.fb_post_id.like("your_facebook_page_id_%"))
                        | (PublishedPost.fb_post_id.like("demo_%"))
                    )
                ).all()
            )
            if demo_post_ids:
                res_m = session.execute(
                    delete(PerformanceMetric).where(PerformanceMetric.fb_post_id.in_(demo_post_ids))
                )
                removed_metrics = int(res_m.rowcount or 0)
                res_p = session.execute(
                    delete(PublishedPost).where(PublishedPost.fb_post_id.in_(demo_post_ids))
                )
                removed_posts = int(res_p.rowcount or 0)

            published_cids = select(PublishedPost.content_id)
            res_ci = session.execute(
                delete(ContentItem).where(
                    ContentItem.content_id.not_in(published_cids),
                    (
                        ContentItem.short_link.like("https://s.shopee.vn/aff_%")
                        | ContentItem.content_id.like("your_facebook_page_id_%")
                        | ContentItem.content_id.like("demo_%")
                    ),
                )
            )
            removed_content_items = int(res_ci.rowcount or 0)

            referenced_item_ids = select(ContentItem.item_id).where(ContentItem.item_id.is_not(None))
            demo_shop_ids = (88001122, 88002233)
            res_prod = session.execute(
                delete(Product).where(
                    Product.shop_id.in_(demo_shop_ids),
                    Product.item_id.not_in(referenced_item_ids),
                )
            )
            removed_products = int(res_prod.rowcount or 0)
            session.commit()

            dialect = session.bind.dialect.name if session.bind else ""
            if dialect == "sqlite":
                session.execute(text("PRAGMA optimize"))
                session.commit()

        return {
            "removed_demo_metrics": removed_metrics,
            "removed_demo_posts": removed_posts,
            "removed_demo_content_items": removed_content_items,
            "removed_demo_products": removed_products,
        }
