"""Tests for multi-niche viral scanning, Instagram Graph API, Threads API, and multi-platform distribution."""

from __future__ import annotations

import json
from pathlib import Path
import shutil

import httpx

from src.agents.fb_distributor import FacebookDistributorAgent
from src.agents.product_scout import ProductScoutAgent
from src.brain import BrainLoader
from src.config import PROJECT_ROOT
from src.db.repository import AffiliateRepository, create_db_session
from src.integrations.llm_client import LLMClient
from src.integrations.meta_client import (
    InstagramGraphClient,
    MetaGraphClient,
    ThreadsGraphClient,
)
from src.integrations.shopee_client import ShopeeAffiliateClient
from src.orchestrator.circuit_breaker import CircuitBreaker


def test_product_scout_scans_multiple_sort_types_and_trending_keywords(tmp_path):
    db_url = f"sqlite:///{(tmp_path / 'scout.db').as_posix()}"
    repo = AffiliateRepository(create_db_session(db_url))
    shopee = ShopeeAffiliateClient(app_id="demo_app_id", secret_key="demo_secret")

    sort_types_called: list[int] = []
    orig_fetch = shopee.fetch_product_offers

    def tracked_fetch(keyword: str, page: int = 1, limit: int = 20, sort_type: int = 2):
        sort_types_called.append(sort_type)
        return orig_fetch(keyword=keyword, page=page, limit=limit, sort_type=sort_type)

    shopee.fetch_product_offers = tracked_fetch  # type: ignore[method-assign]

    niches_cfg = {
        "hard_filters": {
            "min_rating_star": 4.7,
            "min_sales_count": 100,
            "allowed_shop_types": [1, 2, 4],
            "min_est_commission_vnd": 15000,
            "min_commission_rate": 0.08,
        },
        "scoring_weights": {"min_pass_score": 50.0},
        "scan_strategies": {
            "sort_types": [2, 5],
            "trending_keywords": ["hot trend tiktok"],
        },
        "niches": [
            {
                "category_id": 100636,
                "name": "Gia dụng",
                "keywords": ["nồi chiên không dầu"],
                "target_pages": ["pg_giadung01"],
            }
        ],
    }

    brain_dst = tmp_path / "agent_brain"
    shutil.copytree(PROJECT_ROOT / "agent_brain", brain_dst)
    scout = ProductScoutAgent(
        shopee_client=shopee,
        repository=repo,
        niches_config=niches_cfg,
        brain_loader=BrainLoader(brain_dir=brain_dst),
    )
    results = scout.run(limit_per_keyword=5)

    assert 2 in sort_types_called
    assert 5 in sort_types_called
    assert len(results) >= 2


def test_instagram_and_threads_clients_with_mock_transport():
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(f"{request.method} {request.url.path}")
        if request.url.path.endswith("/me/permissions"):
            return httpx.Response(
                200,
                json={
                    "data": [
                        {"permission": "instagram_basic", "status": "granted"},
                        {"permission": "instagram_content_publish", "status": "granted"},
                        {"permission": "instagram_manage_comments", "status": "granted"},
                    ]
                },
            )
        if request.url.path.endswith("/media"):
            return httpx.Response(200, json={"id": "ig_creation_1"})
        if request.url.path.endswith("/media_publish"):
            return httpx.Response(200, json={"id": "ig_media_999"})
        if request.url.path.endswith("/comments"):
            return httpx.Response(200, json={"id": "ig_cmt_1"})
        if request.url.path.endswith("/threads"):
            return httpx.Response(200, json={"id": "th_creation_1"})
        if request.url.path.endswith("/threads_publish"):
            return httpx.Response(200, json={"id": "th_post_888"})
        if request.url.path.endswith("/th_user_1"):
            return httpx.Response(200, json={"id": "th_user_1", "username": "aff_shop_vn"})
        return httpx.Response(404, json={"error": {"message": "not found"}})

    transport = httpx.MockTransport(handler)
    ig = InstagramGraphClient(ig_user_id="ig_1", access_token="live_ig_tok", transport=transport)
    threads = ThreadsGraphClient(threads_user_id="th_user_1", access_token="live_th_tok", transport=transport)

    ig_perm = ig.verify_permissions()
    assert ig_perm["all_required_granted"] is True
    ig_pub = ig.publish_photo_post("Review sản phẩm", "https://example.com/p.png")
    assert ig_pub["id"] == "ig_media_999"
    ig_cmt = ig.post_comment("ig_media_999", "Link mua: https://s.shopee.vn/abc")
    assert ig_cmt["id"] == "ig_cmt_1"

    th_perm = threads.verify_permissions()
    assert th_perm["username"] == "aff_shop_vn"
    th_pub = threads.publish_thread("Deal hot hôm nay!", media_type="IMAGE", media_url="https://example.com/p.png")
    assert th_pub["id"] == "th_post_888"
    th_rep = threads.reply_to_thread("th_post_888", "Link Shopee: https://s.shopee.vn/xyz")
    assert th_rep["id"] == "th_post_888"
    assert calls.count("POST /v1.0/th_user_1/threads_publish") == 2


def test_distributor_publishes_to_facebook_instagram_and_threads(tmp_path):
    db_url = f"sqlite:///{(tmp_path / 'dist.db').as_posix()}"
    repo = AffiliateRepository(create_db_session(db_url))
    shopee = ShopeeAffiliateClient(app_id="demo_app_id", secret_key="demo_secret")
    meta = MetaGraphClient(page_id="pg_1", page_access_token="demo_page_token")
    ig = InstagramGraphClient(ig_user_id="ig_1", access_token="demo_ig_token")
    threads = ThreadsGraphClient(threads_user_id="th_1", access_token="demo_threads_token")
    llm = LLMClient(provider="gemini", api_key="")
    cb = CircuitBreaker(guardrails_config={"circuit_breaker": {}})

    repo.upsert_product(
        {
            "item_id": 2500001234,
            "shop_id": 88001122,
            "shop_name": "Shopee Mall",
            "shop_type": 1,
            "product_name": "Nồi chiên không dầu 6L",
            "category_id": 100636,
            "price_min": 890000,
            "price_max": 990000,
            "discount_rate": 30,
            "rating_star": 4.9,
            "sales_count": 1200,
            "commission_rate": 0.12,
            "seller_commission_rate": 0.08,
            "est_commission_vnd": 106800,
            "product_score": 85.0,
            "image_url": "https://cf.shopee.vn/file/demo-airfryer.jpg",
            "product_link": "https://shopee.vn/product/88001122/2500001234",
            "offer_link": "https://s.shopee.vn/demo",
        }
    )
    content_data = {
        "content_id": "cid_20261125_001",
        "item_id": 2500001234,
        "page_id": "pg_giadung01",
        "format": "photo",
        "angle": "review",
        "caption": "Review nhanh nồi chiên không dầu 6L cực tiện cho gia đình.",
        "first_comment_text": "Link chính hãng: https://s.shopee.vn/aff_demo",
        "short_link": "https://s.shopee.vn/aff_demo",
        "media_paths": ["https://cf.shopee.vn/file/demo-airfryer.jpg"],
        "compliance_status": "APPROVED",
        "platforms": ["facebook", "instagram", "threads"],
        "product": {
            "item_id": 2500001234,
            "shop_id": 88001122,
            "image_url": "https://cf.shopee.vn/file/demo-airfryer.jpg",
            "product_link": "https://shopee.vn/product/88001122/2500001234",
        },
    }
    repo.save_content_item(content_data)

    distributor = FacebookDistributorAgent(
        meta_client=meta,
        shopee_client=shopee,
        llm_client=llm,
        repository=repo,
        guardrails_config={"frequency_limits": {"max_posts_per_day_per_page": 5}},
        circuit_breaker=cb,
        operation_mode="autonomous",
        ig_client=ig,
        threads_client=threads,
    )
    res = distributor.publish_content_item(content_data)

    assert res["published"] is True
    assert "fb_post_id" in res
    assert res["instagram"]["published"] is True
    assert res["threads"]["published"] is True
