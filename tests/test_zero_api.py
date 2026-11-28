"""Tests for Shopee Zero-API integration (an_redir, Product Inbox, CSV Watcher, ShortenerClient)."""

from __future__ import annotations

import json
from pathlib import Path

import httpx

from src.core.shopee_zero_api import run_self_test
from src.integrations.shopee_client import ShopeeAffiliateClient
from src.integrations.shortener_client import ShortenerClient


def test_zero_api_core_self_test() -> None:
    run_self_test()


def test_shopee_client_zero_api_an_redir_inbox_and_csv(tmp_path: Path) -> None:
    inbox_dir = tmp_path / "product_inbox"
    reports_dir = tmp_path / "shopee_reports"
    inbox_dir.mkdir()
    reports_dir.mkdir()

    (inbox_dir / "xtra_products.json").write_text(
        json.dumps(
            [
                {
                    "item_id": 987654321,
                    "shop_id": 123456,
                    "shop_name": "Gia Dụng Mall Official",
                    "shop_type": 1,
                    "product_name": "Máy xay tỏi ớt mini không dây",
                    "origin_url": "https://shopee.vn/May-Xay-Toi-Ot-Mini-i.123456.987654321?utm_source=fb&sp_atk=abc",
                    "price_vnd": 189000,
                    "discount_rate": 30,
                    "rating_star": 4.9,
                    "sales_count": 1850,
                    "commission_rate": 0.14,
                    "seller_commission_rate": 0.09,
                }
            ],
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    (reports_dir / "conversion_report.csv").write_text(
        "Order ID,Order Status,Order Amount,Total Commission,Sub_id\n"
        "ORD1,Completed,189000,26460,pg_giadung01-reel-painpoint-cid_20261126_001-first_comment\n"
        "ORD2,Cancelled,189000,0,pg_giadung01-reel-painpoint-cid_20261126_001-first_comment\n",
        encoding="utf-8",
    )

    def _mock_tinyurl(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text="https://tinyurl.com/mock-aff-001")

    shortener = ShortenerClient(
        provider="tinyurl",
        transport=httpx.MockTransport(_mock_tinyurl),
    )

    client = ShopeeAffiliateClient(
        app_id="demo_app_id",
        secret_key="demo_secret_key",
        affiliate_id="17300000001",
        country="vn",
        product_source_mode="sheet_inbox",
        report_csv_dir=reports_dir,
        product_inbox_dir=inbox_dir,
        shortener=shortener,
    )

    assert client.is_zero_api_mode is True
    assert client.is_demo_mode is False
    assert client.verify_connection()["mode"] == "zero_api_an_redir"

    offers = client.fetch_product_offers(keyword="máy xay tỏi")
    assert len(offers) == 1
    assert offers[0]["itemId"] == 987654321
    assert offers[0]["sellerCommissionRate"] == 0.09

    short_url = client.generate_short_link(
        origin_url=offers[0]["productLink"],
        sub_ids=["pg_giadung01", "reel", "painpoint", "cid_20261126_001", "first_comment"],
    )
    assert short_url == "https://tinyurl.com/mock-aff-001"

    # Without shortener, verify raw an_redir output
    client_raw = ShopeeAffiliateClient(
        app_id="demo_app_id",
        secret_key="demo_secret_key",
        affiliate_id="17300000001",
    )
    raw_an_redir = client_raw.generate_short_link(
        origin_url=offers[0]["productLink"],
        sub_ids=["pg_giadung01", "reel", "painpoint", "cid_20261126_001", "first_comment"],
    )
    assert raw_an_redir.startswith("https://s.shopee.vn/an_redir?origin_link=")
    assert "sp_atk" not in raw_an_redir
    assert "utm_source" not in raw_an_redir
    assert "affiliate_id=17300000001" in raw_an_redir
    assert "sub_id=pg_giadung01-reel-painpoint-cid_20261126_001-first_comment" in raw_an_redir

    conversions = client.fetch_conversion_report(start_time=0, end_time=9999999999)
    assert len(conversions) == 1
    assert conversions[0]["utmContent"] == "pg_giadung01-reel-painpoint-cid_20261126_001-first_comment"
    assert conversions[0]["netCommission"] == 26460.0
    assert len(conversions[0]["orders"]) == 2
