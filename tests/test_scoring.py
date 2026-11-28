"""Unit tests for Product Scoring Formula, Hard Filters, Multi-Armed Bandit, and Optimizer Auto-Prune."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import shutil

from src.agents.optimizer import AttributionOptimizerAgent
from src.agents.product_scout import ProductScoutAgent, compute_product_score
from src.agents.strategist import CustomerStrategistAgent
from src.brain import BrainLoader
from src.config import PROJECT_ROOT, load_yaml_config
from src.db.repository import AffiliateRepository, create_db_session
from src.integrations.meta_client import MetaGraphClient
from src.integrations.shopee_client import ShopeeAffiliateClient


def _copy_brain_to_tmp(tmp_path: Path) -> BrainLoader:
    dst = tmp_path / "agent_brain"
    if not dst.exists():
        shutil.copytree(PROJECT_ROOT / "agent_brain", dst)
    return BrainLoader(brain_dir=dst)


def test_product_score_formula_exact_weights() -> None:
    # Product_Score = 0.35*Comm + 0.25*Sales + 0.15*Rating + 0.15*Discount + 0.10*(Weight*80)
    score = compute_product_score(
        norm_commission_vnd=100.0,
        norm_sales_velocity=80.0,
        norm_rating_trust=90.0,
        norm_discount_appeal=60.0,
        category_historical_weight=1.0,  # 1.0 * 80 = 80.0
    )
    expected = (0.35 * 100.0) + (0.25 * 80.0) + (0.15 * 90.0) + (0.15 * 60.0) + (0.10 * 80.0)
    assert score == round(expected, 3)
    assert 0.0 <= score <= 100.0


def test_hard_filters_reject_low_rating_low_sales_untrusted_shop_and_blacklist(tmp_path) -> None:
    db_url = f"sqlite:///{(tmp_path / 'test_scoring.db').as_posix()}"
    repo = AffiliateRepository(create_db_session(db_url))
    niches_cfg = load_yaml_config("niches.yaml")
    shopee = ShopeeAffiliateClient("demo_app_id", "demo_secret")
    brain = _copy_brain_to_tmp(tmp_path)
    scout = ProductScoutAgent(shopee, repo, niches_cfg, brain_loader=brain)

    valid_node = {
        "itemId": 1001,
        "shopId": 5001,
        "shopName": "Mall Store",
        "shopType": 1,
        "productName": "Máy Hút Bụi Chính Hãng",
        "ratingStar": "4.85",
        "sales": 320,
        "priceMin": "450000",
        "commissionRate": "0.10",
        "commission": "45000",
    }
    ok, reason = scout.passes_hard_filters(valid_node)
    assert ok is True
    assert reason == "ok"

    # Low rating (< 4.7)
    low_rating = {**valid_node, "ratingStar": "4.50"}
    assert scout.passes_hard_filters(low_rating)[0] is False

    # Low sales (< 100)
    low_sales = {**valid_node, "sales": 45}
    assert scout.passes_hard_filters(low_sales)[0] is False

    # Non-Mall/Preferred shopType (0)
    bad_shop = {**valid_node, "shopType": 0}
    assert scout.passes_hard_filters(bad_shop)[0] is False

    # Low commission (< 15,000 VND and < 8%)
    low_comm = {**valid_node, "priceMin": "100000", "commissionRate": "0.04", "commission": "4000"}
    assert scout.passes_hard_filters(low_comm)[0] is False

    # Blacklisted shop
    assert scout.passes_hard_filters(valid_node, blacklisted_shops={5001}) == (
        False,
        "blacklisted_shop",
    )

    # Recently posted within 21 days
    assert scout.passes_hard_filters(valid_node, recently_posted_items={1001}) == (
        False,
        "recently_posted_within_21d",
    )


def test_strategist_bandit_and_30_percent_value_post_interleaving(tmp_path) -> None:
    db_url = f"sqlite:///{(tmp_path / 'test_bandit.db').as_posix()}"
    repo = AffiliateRepository(create_db_session(db_url))
    pages_cfg = load_yaml_config("pages.yaml")
    guardrails_cfg = load_yaml_config("guardrails.yaml")

    # Seed optimization weights favoring 'compare' angle and 'reel' format
    repo.upsert_weight("angle", "compare", weight=1.75, sample_size=20, avg_epc_vnd=1500.0)
    repo.upsert_weight("format", "reel", weight=1.60, sample_size=20, avg_epc_vnd=1400.0)

    strategist = CustomerStrategistAgent(repo, pages_cfg, guardrails_cfg)
    products = [
        {
            "item_id": 2001 + i,
            "shop_id": 8001,
            "shop_name": "Mall",
            "product_name": f"Sản phẩm {i}",
            "price_min": 350000,
            "discount_rate": 20,
            "rating_star": 4.9,
            "sales_count": 500,
            "target_pages": ["pg_giadung01"],
        }
        for i in range(3)
    ]

    plans = strategist.create_content_plan(products, max_items=3)
    assert len(plans) == 3
    # Because 2 affiliate posts without a value post drops value ratio below 30%, the 3rd post becomes a value post
    value_posts = [p for p in plans if p["is_value_post"] or p["angle"] == "value"]
    assert len(value_posts) >= 1


def test_optimizer_sub_id_attribution_and_auto_prune_blacklist(tmp_path) -> None:
    db_url = f"sqlite:///{(tmp_path / 'test_optimizer.db').as_posix()}"
    repo = AffiliateRepository(create_db_session(db_url))
    guardrails_cfg = load_yaml_config("guardrails.yaml")
    shopee = ShopeeAffiliateClient("demo_app_id", "demo_secret")
    meta = MetaGraphClient("demo_page", "demo_page_token")

    # Create a product from a shop that will exceed 25% cancellation rate over >= 10 orders
    bad_shop_id = 777001
    repo.upsert_product(
        {
            "item_id": 9001,
            "shop_id": bad_shop_id,
            "shop_name": "Shop Hay Hủy Đơn",
            "shop_type": 2,
            "product_name": "Tai Nghe Bluetooth",
            "category_id": 100013,
            "price_min": 250000,
            "product_score": 78.0,
        }
    )
    cid = "cid_20261124_099"
    repo.save_content_item(
        {
            "content_id": cid,
            "item_id": 9001,
            "page_id": "pg_congnghe01",
            "format": "reel",
            "angle": "painpoint",
            "caption": "Đánh giá tai nghe thực tế",
            "first_comment_text": "Link mua: https://s.shopee.vn/xyz",
            "short_link": "https://s.shopee.vn/xyz",
            "media_paths": ["artifacts/media/test.mp4"],
            "compliance_status": "APPROVED",
        }
    )
    repo.record_published_post(
        fb_post_id="fb_post_99",
        content_id=cid,
        page_id="pg_congnghe01",
        published_at=datetime.now(timezone.utc),
    )

    # Simulate 12 orders in Shopee conversionReport with 4 CANCELLED (33.3% > 25%)
    orders = [{"orderId": f"ord_{i}", "orderStatus": "CANCELLED" if i < 4 else "COMPLETED"} for i in range(12)]
    conversions = [
        {
            "conversionId": "conv_1",
            "netCommission": "96000",
            "utmContent": f"pg_congnghe01-reel-painpoint-{cid}-first_comment",
            "orders": orders,
        }
    ]

    brain = _copy_brain_to_tmp(tmp_path)
    optimizer = AttributionOptimizerAgent(shopee, meta, repo, guardrails_cfg, brain_loader=brain)
    summary = optimizer.sync_and_attribute(conversions_override=conversions)

    assert summary["posts_synced"] == 1
    assert bad_shop_id in summary["blacklisted_shops"]
    assert bad_shop_id in repo.get_blacklisted_shop_ids()
