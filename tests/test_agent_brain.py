"""Tests for the 4-tier Affiliate Brain, Human-Likeness Rubric, KOC Selection, Sale Calendar, and Funnel Diagnosis."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import shutil

from src.agents.compliance_guard import ComplianceGuardAgent
from src.agents.optimizer import AttributionOptimizerAgent
from src.agents.product_scout import ProductScoutAgent
from src.agents.strategist import CustomerStrategistAgent, get_vietnam_sale_context
from src.brain import BrainLoader, WeeklyReflectionEngine
from src.config import PROJECT_ROOT, load_yaml_config
from src.db.repository import AffiliateRepository, create_db_session
from src.integrations.llm_client import LLMClient
from src.integrations.meta_client import MetaGraphClient
from src.integrations.shopee_client import ShopeeAffiliateClient


def _copy_brain_to_tmp(tmp_path: Path) -> BrainLoader:
    dst = tmp_path / "agent_brain"
    shutil.copytree(PROJECT_ROOT / "agent_brain", dst)
    return BrainLoader(brain_dir=dst)


def test_human_likeness_rubric_passes_natural_copy_and_rejects_ai_slop(tmp_path: Path) -> None:
    brain = _copy_brain_to_tmp(tmp_path)
    llm = LLMClient(brain_loader=brain)
    pages_cfg = load_yaml_config("pages.yaml")
    page_cfg = pages_cfg["pages"][0]

    for angle in ("painpoint", "compare", "deal", "review", "value"):
        draft = llm.generate_content_draft(
            product={
                "product_name": "Máy Hút Bụi Cầm Tay Mini",
                "price_min": 249000,
                "discount_rate": 25,
                "rating_star": 4.9,
                "sales_count": 1200,
                "shop_name": "Gia Dụng Mall",
                "category_id": 100636,
            },
            page_cfg=page_cfg,
            angle=angle,
            format_type="reel",
            short_link="https://s.shopee.vn/test123",
            is_value_post=(angle == "value"),
        )
        res = brain.score_human_likeness(
            draft["caption"], page_key="pg_giadung01", is_value_post=(angle == "value")
        )
        assert res["total_score"] >= 80, f"Angle {angle} failed rubric: {res}"
        assert res["passed"] is True

    ai_slop_caption = (
        "Trong thế giới hiện đại ngày nay, hãy cùng khám phá siêu phẩm hoàn hảo 100% "
        "thay đổi cuộc sống của bạn! 🔥🔥🔥🔥"
    )
    bad = brain.score_human_likeness(ai_slop_caption, page_key="pg_giadung01")
    assert bad["total_score"] < 80
    assert bad["passed"] is False


def test_rag_teardown_retrieval_matches_category_and_format(tmp_path: Path) -> None:
    brain = _copy_brain_to_tmp(tmp_path)
    cards = brain.retrieve_teardowns(category_id=100013, format_type="reel", top_k=3)
    assert len(cards) == 3
    assert cards[0]["category_id"] == 100013
    assert cards[0]["format"] == "reel"


def test_product_scout_rejects_fatal_reviews_and_boosts_impulse_xtra(tmp_path: Path) -> None:
    db_url = f"sqlite:///{(tmp_path / 'test.db').as_posix()}"
    repo = AffiliateRepository(create_db_session(db_url))
    niches_cfg = load_yaml_config("niches.yaml")
    brain = _copy_brain_to_tmp(tmp_path)
    scout = ProductScoutAgent(ShopeeAffiliateClient("demo", "demo"), repo, niches_cfg, brain_loader=brain)

    bad_node = {
        "itemId": 111,
        "shopId": 222,
        "ratingStar": 4.8,
        "sales": 500,
        "shopType": 1,
        "priceMin": 199000,
        "commissionRate": 0.12,
        "low_rating_reviews": ["Mua về bị hỏng sau 2 ngày, nghi hàng giả"],
    }
    passed, reason = scout.passes_hard_filters(bad_node)
    assert passed is False
    assert reason == "fatal_negative_reviews"

    impulse_xtra = {
        "itemId": 112,
        "shopId": 223,
        "shopName": "Mall",
        "shopType": 1,
        "productName": "Đèn Bàn Học Chống Cận",
        "ratingStar": 4.9,
        "sales": 1000,
        "priceMin": 250000,
        "priceDiscountRate": 20,
        "commissionRate": 0.10,
        "sellerCommissionRate": 0.20,
    }
    regular = {
        **impulse_xtra,
        "itemId": 113,
        "priceMin": 500000,
        "sellerCommissionRate": 0.0,
    }
    scored = scout.score_batch([regular, impulse_xtra], category_id=100636)
    by_id = {s["item_id"]: s["product_score"] for s in scored}
    assert by_id[112] > by_id[113]


def test_vietnam_sale_calendar_and_70_30_tiering(tmp_path: Path) -> None:
    assert get_vietnam_sale_context(datetime(2026, 11, 11, 2, 0, tzinfo=timezone.utc)) == "sale_day"
    assert get_vietnam_sale_context(datetime(2026, 11, 25, 2, 0, tzinfo=timezone.utc)) == "sale_day"
    assert get_vietnam_sale_context(datetime(2026, 11, 14, 2, 0, tzinfo=timezone.utc)) == "warm_up"

    db_url = f"sqlite:///{(tmp_path / 'test.db').as_posix()}"
    repo = AffiliateRepository(create_db_session(db_url))
    strategist = CustomerStrategistAgent(
        repo, load_yaml_config("pages.yaml"), load_yaml_config("guardrails.yaml")
    )
    products = [
        {"item_id": 1, "price_min": 950000, "discount_rate": 10, "target_pages": ["pg_giadung01"]},
        {"item_id": 2, "price_min": 180000, "discount_rate": 25, "target_pages": ["pg_giadung01"]},
        {"item_id": 3, "price_min": 290000, "discount_rate": 15, "target_pages": ["pg_giadung01"]},
        {"item_id": 4, "price_min": 1200000, "discount_rate": 5, "target_pages": ["pg_giadung01"]},
    ]
    plans = strategist.create_content_plan(products, max_items=3)
    impulse_count = sum(1 for p in plans if 79000 <= p["product"]["price_min"] <= 399000)
    assert impulse_count == 2


def test_funnel_diagnosis_and_weekly_reflection(tmp_path: Path) -> None:
    assert AttributionOptimizerAgent.diagnose_funnel(100, 5, 0, 0.0) == "LOW_REACH"
    assert AttributionOptimizerAgent.diagnose_funnel(1000, 4, 0, 0.0) == "LOW_CTR"
    assert AttributionOptimizerAgent.diagnose_funnel(1000, 30, 0, 0.0) == "LOW_CR"
    assert AttributionOptimizerAgent.diagnose_funnel(1000, 25, 4, 3200.0) == "WINNING"

    db_url = f"sqlite:///{(tmp_path / 'test.db').as_posix()}"
    repo = AffiliateRepository(create_db_session(db_url))
    brain = _copy_brain_to_tmp(tmp_path)
    llm = LLMClient(brain_loader=brain)

    repo.upsert_product({
        "item_id": 9001, "shop_id": 7001, "shop_name": "Mall", "shop_type": 1,
        "product_name": "Bình Giữ Nhiệt", "category_id": 100637, "price_min": 199000,
    })
    repo.save_content_item({
        "content_id": "cid_win_001", "item_id": 9001, "page_id": "pg_giadung01",
        "format": "reel", "angle": "review", "caption": "test",
        "first_comment_text": "link", "short_link": "https://s.shopee.vn/w", "media_paths": [],
    })
    repo.record_published_post("fb_win_001", "cid_win_001", "pg_giadung01")
    repo.record_performance_metric({
        "fb_post_id": "fb_win_001", "impressions": 5000, "reach": 3200, "engagements": 150,
        "shopee_clicks": 40, "shopee_orders": 5, "cancelled_orders": 0, "net_commission_vnd": 120000.0,
    })

    engine = WeeklyReflectionEngine(repo, brain_loader=brain, llm_client=llm)
    res = engine.run_weekly_reflection(days=7)
    assert res["status"] == "updated"
    assert res["top_winners"] == 1
    assert "## Tuần " in (brain.brain_dir / "4_learned_rules/weekly_reflections.md").read_text(encoding="utf-8")


def test_compliance_guard_rejects_low_human_likeness_score(tmp_path: Path) -> None:
    db_url = f"sqlite:///{(tmp_path / 'test.db').as_posix()}"
    repo = AffiliateRepository(create_db_session(db_url))
    brain = _copy_brain_to_tmp(tmp_path)
    guard = ComplianceGuardAgent(
        ShopeeAffiliateClient("demo", "demo"),
        LLMClient(brain_loader=brain),
        repo,
        load_yaml_config("guardrails.yaml"),
        operation_mode="hitl",
        brain_loader=brain,
    )
    item = {
        "content_id": "cid_slop_001",
        "page_id": "pg_giadung01",
        "format": "photo",
        "angle": "review",
        "caption": "Trong thế giới hiện đại ngày nay hãy cùng khám phá siêu phẩm hoàn hảo 100%.",
        "first_comment_text": "https://s.shopee.vn/x",
        "short_link": "https://s.shopee.vn/x",
        "media_paths": [],
    }
    repo.save_content_item(item)
    res = guard.evaluate(item, verify_live_shopee=False)
    assert res["passed"] is False
    assert res["human_likeness_score"] < 80
    assert any("human_likeness_below_80" in r for r in res["reasons"])
