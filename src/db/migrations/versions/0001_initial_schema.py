"""Initial PostgreSQL & SQLAlchemy schema for Shopee-to-Facebook AI Affiliate System.

Revision ID: 0001_initial_schema
Revises:
Create Date: 2026-11-24
"""

from __future__ import annotations

from alembic import op
import sqlalchemy as sa

revision = "0001_initial_schema"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    bind = op.get_bind()
    if bind.dialect.name == "postgresql":
        op.execute(
            """
            CREATE TABLE IF NOT EXISTS products (
                item_id BIGINT PRIMARY KEY,
                shop_id BIGINT NOT NULL,
                shop_name TEXT NOT NULL,
                shop_type SMALLINT,
                product_name TEXT NOT NULL,
                category_id BIGINT,
                price_min NUMERIC(14, 2) NOT NULL,
                price_max NUMERIC(14, 2),
                discount_rate SMALLINT DEFAULT 0,
                rating_star NUMERIC(3, 2),
                sales_count INT DEFAULT 0,
                commission_rate NUMERIC(6, 4),
                seller_commission_rate NUMERIC(6, 4),
                est_commission_vnd NUMERIC(14, 2),
                product_score NUMERIC(6, 3),
                image_url TEXT,
                product_link TEXT,
                offer_link TEXT,
                is_blacklisted BOOLEAN DEFAULT FALSE,
                last_synced_at TIMESTAMPTZ DEFAULT NOW()
            );

            CREATE TABLE IF NOT EXISTS content_items (
                content_id TEXT PRIMARY KEY,
                item_id BIGINT REFERENCES products(item_id),
                page_id TEXT NOT NULL,
                format TEXT NOT NULL,
                angle TEXT NOT NULL,
                caption TEXT NOT NULL,
                first_comment_text TEXT NOT NULL,
                short_link TEXT NOT NULL,
                media_paths JSONB NOT NULL,
                compliance_status TEXT NOT NULL,
                compliance_notes TEXT,
                created_at TIMESTAMPTZ DEFAULT NOW()
            );

            CREATE TABLE IF NOT EXISTS published_posts (
                fb_post_id TEXT PRIMARY KEY,
                content_id TEXT REFERENCES content_items(content_id),
                page_id TEXT NOT NULL,
                first_comment_id TEXT,
                published_at TIMESTAMPTZ NOT NULL,
                status TEXT DEFAULT 'ACTIVE'
            );

            CREATE TABLE IF NOT EXISTS performance_metrics (
                id BIGSERIAL PRIMARY KEY,
                fb_post_id TEXT REFERENCES published_posts(fb_post_id),
                snapshot_at TIMESTAMPTZ DEFAULT NOW(),
                impressions INT DEFAULT 0,
                reach INT DEFAULT 0,
                engagements INT DEFAULT 0,
                video_avg_watch_sec NUMERIC(6, 2),
                shopee_clicks INT DEFAULT 0,
                shopee_orders INT DEFAULT 0,
                cancelled_orders INT DEFAULT 0,
                net_commission_vnd NUMERIC(14, 2) DEFAULT 0,
                epc_vnd NUMERIC(10, 2) GENERATED ALWAYS AS (
                    CASE WHEN shopee_clicks > 0 THEN net_commission_vnd / shopee_clicks ELSE 0 END
                ) STORED
            );

            CREATE TABLE IF NOT EXISTS optimization_weights (
                dimension TEXT NOT NULL,
                dimension_value TEXT NOT NULL,
                weight NUMERIC(5, 3) DEFAULT 1.000,
                sample_size INT DEFAULT 0,
                avg_epc_vnd NUMERIC(10, 2) DEFAULT 0,
                updated_at TIMESTAMPTZ DEFAULT NOW(),
                PRIMARY KEY (dimension, dimension_value)
            );
            """
        )
    else:
        from src.db.models import Base

        Base.metadata.create_all(bind=bind)


def downgrade() -> None:
    op.drop_table("optimization_weights")
    op.drop_table("performance_metrics")
    op.drop_table("published_posts")
    op.drop_table("content_items")
    op.drop_table("products")
