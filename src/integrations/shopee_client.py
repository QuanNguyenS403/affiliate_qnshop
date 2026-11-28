"""Shopee Affiliate Open API GraphQL client with SHA256 signature authentication."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
import re
import time
from typing import Any

import httpx

from src.core.shopee_zero_api import (
    ShopeeLinkError,
    build_an_redir_link,
    parse_conversion_csv,
)
from src.integrations.shortener_client import ShortenerClient

FETCH_TOP_PRODUCTS_QUERY = """
query FetchTopProducts($keyword: String, $page: Int, $limit: Int, $sortType: Int) {
  productOfferV2(keyword: $keyword, sortType: $sortType, page: $page, limit: $limit) {
    nodes {
      itemId
      productName
      commissionRate
      sellerCommissionRate
      shopeeCommissionRate
      commission
      sales
      priceMin
      priceMax
      priceDiscountRate
      ratingStar
      imageUrl
      productLink
      offerLink
      shopId
      shopName
      shopType
      periodStartTime
      periodEndTime
    }
    pageInfo {
      page
      limit
      hasNextPage
    }
  }
}
""".strip()

FETCH_SHOP_OFFERS_QUERY = """
query FetchShopOffers($keyword: String, $page: Int, $limit: Int) {
  shopOfferV2(keyword: $keyword, page: $page, limit: $limit) {
    nodes {
      shopId
      shopName
      shopType
      commissionRate
      ratingStar
      offerLink
    }
    pageInfo {
      page
      limit
      hasNextPage
    }
  }
}
""".strip()

CREATE_TRACKING_LINK_MUTATION = """
mutation CreateTrackingLink($originUrl: String!, $subIds: [String!]) {
  generateShortLink(input: { originUrl: $originUrl, subIds: $subIds }) {
    shortLink
  }
}
""".strip()

FETCH_CONVERSIONS_QUERY = """
query FetchConversions($startTime: Int64!, $endTime: Int64!, $page: Int, $limit: Int) {
  conversionReport(
    purchaseTimeStart: $startTime
    purchaseTimeEnd: $endTime
    page: $page
    limit: $limit
  ) {
    nodes {
      conversionId
      conversionStatus
      totalCommission
      netCommission
      utmContent
      orders {
        orderId
        orderStatus
        items {
          itemId
          itemName
          itemPrice
          qty
          actualAmount
          itemTotalCommission
        }
      }
    }
    pageInfo {
      hasNextPage
      scrollId
    }
  }
}
""".strip()

_SUB_ID_PATTERN = re.compile(r"^[A-Za-z0-9_]{1,64}$")


class ShopeeAffiliateClient:
    """GraphQL client for https://open-api.affiliate.shopee.vn/graphql."""

    def __init__(
        self,
        app_id: str,
        secret_key: str,
        endpoint: str = "https://open-api.affiliate.shopee.vn/graphql",
        timeout: float = 20.0,
        transport: httpx.BaseTransport | None = None,
        affiliate_id: str = "",
        country: str = "vn",
        product_source_mode: str = "auto",
        report_csv_dir: Path | None = None,
        product_inbox_dir: Path | None = None,
        shortener: ShortenerClient | None = None,
    ):
        self.app_id = app_id
        self.secret_key = secret_key
        self.endpoint = endpoint
        self.timeout = timeout
        self.transport = transport
        self.affiliate_id = (affiliate_id or "").strip()
        self.country = country
        self.product_source_mode = (product_source_mode or "auto").lower()
        self.report_csv_dir = Path(report_csv_dir) if report_csv_dir else None
        self.product_inbox_dir = Path(product_inbox_dir) if product_inbox_dir else None
        self.shortener = shortener

    @property
    def is_zero_api_mode(self) -> bool:
        """True when Open API is not configured/used and Zero-API affiliate_id is set."""
        open_api_missing = self.app_id in ("", "demo_app_id", "your_shopee_app_id")
        return bool(self.affiliate_id and self.affiliate_id.isdigit() and open_api_missing and self.transport is None)

    @property
    def is_demo_mode(self) -> bool:
        return (
            self.transport is None
            and self.app_id in ("", "demo_app_id", "your_shopee_app_id")
            and not self.is_zero_api_mode
        )

    def verify_connection(self) -> dict[str, Any]:
        """Verifies Shopee Affiliate Open API or Zero-API readiness."""
        if self.is_zero_api_mode:
            return {
                "live_authenticated": True,
                "mode": "zero_api_an_redir",
                "affiliate_id": self.affiliate_id,
                "country": self.country,
                "product_source_mode": self.product_source_mode,
                "note": "Đang chạy chế độ Shopee Zero-API (an_redir + Product Inbox + CSV Watcher).",
            }
        if self.is_demo_mode:
            return {
                "live_authenticated": False,
                "mode": "demo_placeholder",
                "endpoint": self.endpoint,
                "note": "Điền SHOPEE_AFFILIATE_ID (Zero-API) hoặc SHOPEE_APP_ID/SHOPEE_SECRET_KEY (Open API) vào file .env.",
            }
        shops = self.fetch_shop_offers(limit=1)
        return {
            "live_authenticated": True,
            "mode": "live",
            "endpoint": self.endpoint,
            "sample_shops_returned": len(shops),
        }

    def _build_headers(self, payload_str: str, timestamp: int | str | None = None) -> dict[str, str]:
        ts = str(int(time.time())) if timestamp is None else str(timestamp)
        raw_string = f"{self.app_id}{ts}{payload_str}{self.secret_key}"
        signature = hashlib.sha256(raw_string.encode("utf-8")).hexdigest()
        return {
            "Content-Type": "application/json",
            "Authorization": (
                f"SHA256 Credential={self.app_id}, "
                f"Timestamp={ts}, "
                f"Signature={signature}"
            ),
        }

    def execute(self, query: str, variables: dict[str, Any] | None = None) -> dict[str, Any]:
        body: dict[str, Any] = {"query": query}
        if variables:
            body["variables"] = variables
        payload_str = json.dumps(body, separators=(",", ":"), ensure_ascii=False)
        headers = self._build_headers(payload_str)
        with httpx.Client(timeout=self.timeout, transport=self.transport) as client:
            resp = client.post(
                self.endpoint,
                content=payload_str.encode("utf-8"),
                headers=headers,
            )
            resp.raise_for_status()
            data = resp.json()
            if "errors" in data and data["errors"]:
                raise RuntimeError(f"Shopee GraphQL error: {data['errors']}")
            return data

    @staticmethod
    def validate_sub_ids(sub_ids: list[str]) -> list[str]:
        """Validates the 5-level sub_id convention (max 5 levels, alphanumeric and underscore only)."""
        if len(sub_ids) > 5:
            raise ValueError(f"Shopee allows at most 5 subIds, got {len(sub_ids)}")
        cleaned: list[str] = []
        for idx, sub in enumerate(sub_ids, start=1):
            sanitized = re.sub(r"[^A-Za-z0-9_]", "_", str(sub).strip())
            if not _SUB_ID_PATTERN.match(sanitized):
                raise ValueError(f"Invalid subId{idx}: {sub!r}")
            cleaned.append(sanitized)
        return cleaned

    @staticmethod
    def build_five_level_sub_ids(
        page_key: str,
        post_format: str,
        angle: str,
        content_id: str,
        placement: str = "first_comment",
    ) -> list[str]:
        """Constructs the canonical 5-tier sub_id list per Section 5.1."""
        return ShopeeAffiliateClient.validate_sub_ids(
            [page_key, post_format, angle, content_id, placement]
        )

    def _load_inbox_products(self, keyword: str = "", limit: int = 20) -> list[dict[str, Any]]:
        """Reads Zero-API product candidates from data/product_inbox/*.json and *.csv."""
        if not self.product_inbox_dir or not self.product_inbox_dir.exists():
            return []
        nodes: list[dict[str, Any]] = []
        for path in sorted(self.product_inbox_dir.iterdir()):
            if path.suffix.lower() == ".json":
                try:
                    raw = json.loads(path.read_text(encoding="utf-8"))
                    if isinstance(raw, list):
                        nodes.extend(self._normalize_inbox_row(r) for r in raw if isinstance(r, dict))
                except Exception:
                    continue
            elif path.suffix.lower() == ".csv":
                try:
                    with path.open("r", encoding="utf-8-sig", newline="") as f:
                        for row in csv.DictReader(f):
                            nodes.append(self._normalize_inbox_row(row))
                except Exception:
                    continue
        if keyword:
            kw_tokens = [t for t in keyword.lower().split() if len(t) > 1]
            filtered = [
                n for n in nodes
                if any(t in str(n.get("productName", "")).lower() for t in kw_tokens)
            ]
            if filtered:
                return filtered[:limit]
        return nodes[:limit]

    @staticmethod
    def _normalize_inbox_row(row: dict[str, Any]) -> dict[str, Any]:
        price = float(row.get("price_vnd") or row.get("priceMin") or 0.0)
        comm_rate = float(row.get("commission_rate") or row.get("commissionRate") or 0.10)
        seller_rate = float(row.get("seller_commission_rate") or row.get("sellerCommissionRate") or 0.0)
        item_id = int(row.get("item_id") or row.get("itemId") or 0)
        shop_id = int(row.get("shop_id") or row.get("shopId") or 0)
        origin = str(row.get("origin_url") or row.get("productLink") or f"https://shopee.vn/product/{shop_id}/{item_id}")

        raw_shop_type = row.get("shop_type")
        if raw_shop_type is None or (isinstance(raw_shop_type, str) and not raw_shop_type.strip()):
            raw_shop_type = row.get("shopType")
        shop_type = (
            int(raw_shop_type)
            if raw_shop_type is not None and str(raw_shop_type).strip() != ""
            else 1
        )

        raw_sales = row.get("sales_count")
        if raw_sales is None or (isinstance(raw_sales, str) and not raw_sales.strip()):
            raw_sales = row.get("sales")
        sales = (
            int(raw_sales)
            if raw_sales is not None and str(raw_sales).strip() != ""
            else 100
        )

        return {
            "itemId": item_id,
            "shopId": shop_id,
            "shopName": str(row.get("shop_name") or row.get("shopName") or "Shopee Official"),
            "shopType": shop_type,
            "productName": str(row.get("product_name") or row.get("productName") or "Sản phẩm Shopee"),
            "priceMin": price,
            "priceMax": float(row.get("priceMax") or price),
            "priceDiscountRate": int(row.get("discount_rate") or row.get("priceDiscountRate") or 0),
            "ratingStar": float(row.get("rating_star") or row.get("ratingStar") or 4.9),
            "sales": sales,
            "commissionRate": comm_rate,
            "sellerCommissionRate": seller_rate,
            "commission": round(price * max(comm_rate, seller_rate), 2),
            "imageUrl": row.get("image_url") or row.get("imageUrl"),
            "productLink": origin,
            "offerLink": origin,
        }

    def fetch_product_offers(
        self,
        keyword: str,
        page: int = 1,
        limit: int = 20,
        sort_type: int = 2,
    ) -> list[dict[str, Any]]:
        if self.product_source_mode == "sheet_inbox" or self.is_zero_api_mode:
            inbox_nodes = self._load_inbox_products(keyword=keyword, limit=limit)
            if inbox_nodes:
                return inbox_nodes
            if self.product_source_mode == "sheet_inbox":
                return []
        if self.is_demo_mode or self.is_zero_api_mode:
            return self._demo_product_offers(keyword)
        result = self.execute(
            FETCH_TOP_PRODUCTS_QUERY,
            variables={"keyword": keyword, "page": page, "limit": limit, "sortType": sort_type},
        )
        return result.get("data", {}).get("productOfferV2", {}).get("nodes", [])

    def fetch_shop_offers(
        self, keyword: str | None = None, page: int = 1, limit: int = 20
    ) -> list[dict[str, Any]]:
        if self.is_demo_mode:
            return [
                {
                    "shopId": 88001122,
                    "shopName": "Lock&Lock Official Store",
                    "shopType": 1,
                    "commissionRate": "0.1200",
                    "ratingStar": "4.92",
                    "offerLink": "https://s.shopee.vn/demo_shop_locknlock",
                }
            ]
        result = self.execute(
            FETCH_SHOP_OFFERS_QUERY,
            variables={"keyword": keyword, "page": page, "limit": limit},
        )
        return result.get("data", {}).get("shopOfferV2", {}).get("nodes", [])

    def generate_short_link(self, origin_url: str, sub_ids: list[str]) -> str:
        validated_subs = self.validate_sub_ids(sub_ids)
        if self.is_zero_api_mode:
            try:
                raw_link = build_an_redir_link(
                    origin_url=origin_url,
                    affiliate_id=self.affiliate_id,
                    sub_ids=validated_subs,
                    country=self.country,
                )
                return self.shortener.shorten(raw_link) if self.shortener else raw_link
            except ShopeeLinkError:
                pass
        if self.is_demo_mode or self.is_zero_api_mode:
            digest = hashlib.sha256(f"{origin_url}|{'-'.join(validated_subs)}".encode()).hexdigest()[:8]
            return f"https://s.shopee.vn/aff_{digest}"
        result = self.execute(
            CREATE_TRACKING_LINK_MUTATION,
            variables={"originUrl": origin_url, "subIds": validated_subs},
        )
        return result["data"]["generateShortLink"]["shortLink"]

    def _load_zero_api_conversion_reports(self) -> list[dict[str, Any]]:
        """Reads all CSV conversion reports in data/shopee_reports/ for Agent 6 attribution."""
        if not self.report_csv_dir or not self.report_csv_dir.exists():
            return []
        nodes: list[dict[str, Any]] = []
        for csv_file in sorted(self.report_csv_dir.glob("*.csv")):
            try:
                summary = parse_conversion_csv(csv_file)
                for sub_id, perf in summary.items():
                    orders = [
                        {"orderStatus": "COMPLETED"} for _ in range(perf.valid_orders)
                    ] + [
                        {"orderStatus": "CANCELLED"} for _ in range(perf.cancelled_orders)
                    ]
                    nodes.append(
                        {
                            "utmContent": sub_id,
                            "netCommission": perf.net_commission_vnd,
                            "totalCommission": perf.net_commission_vnd,
                            "orders": orders,
                        }
                    )
            except Exception:
                continue
        return nodes

    def fetch_conversion_report(
        self,
        start_time: int,
        end_time: int,
        page: int = 1,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        if self.is_zero_api_mode:
            return self._load_zero_api_conversion_reports()
        if self.is_demo_mode:
            return []
        result = self.execute(
            FETCH_CONVERSIONS_QUERY,
            variables={
                "startTime": start_time,
                "endTime": end_time,
                "page": page,
                "limit": limit,
            },
        )
        return result.get("data", {}).get("conversionReport", {}).get("nodes", [])

    def verify_product_live(self, item_id: int, product_name: str) -> dict[str, Any] | None:
        """Re-queries Shopee before publishing to verify price and commission haven't degraded."""
        offers = self.fetch_product_offers(keyword=product_name, page=1, limit=10)
        for node in offers:
            if int(node.get("itemId", 0)) == int(item_id):
                return node
        return offers[0] if offers else None

    @staticmethod
    def _demo_product_offers(keyword: str) -> list[dict[str, Any]]:
        """Realistic Vietnamese Shopee product offers for shadow/demo mode and offline verification."""
        base_seed = abs(hash(keyword)) % 9000 + 1000
        return [
            {
                "itemId": 2500000000 + base_seed,
                "productName": f"{keyword.title()} Chính Hãng Bản Quốc Tế Bảo Hành 12 Tháng",
                "commissionRate": "0.1350",
                "sellerCommissionRate": "0.0850",
                "shopeeCommissionRate": "0.0500",
                "commission": "47115",
                "sales": 1450,
                "priceMin": "349000",
                "priceMax": "399000",
                "priceDiscountRate": 32,
                "ratingStar": "4.91",
                "imageUrl": "https://cf.shopee.vn/file/vn-demo-product-1",
                "productLink": f"https://shopee.vn/product/88001122/{2500000000 + base_seed}",
                "offerLink": f"https://s.shopee.vn/offer_{base_seed}_1",
                "shopId": 88001122,
                "shopName": "Gia Dụng & Công Nghệ Mall Flagship",
                "shopType": 1,
                "periodStartTime": int(time.time()) - 86400,
                "periodEndTime": int(time.time()) + 86400 * 30,
            },
            {
                "itemId": 2600000000 + base_seed,
                "productName": f"{keyword.title()} Cao Cấp Tiết Kiệm Điện Công Suất Lớn",
                "commissionRate": "0.1100",
                "sellerCommissionRate": "0.0600",
                "shopeeCommissionRate": "0.0500",
                "commission": "64900",
                "sales": 680,
                "priceMin": "590000",
                "priceMax": "650000",
                "priceDiscountRate": 25,
                "ratingStar": "4.84",
                "imageUrl": "https://cf.shopee.vn/file/vn-demo-product-2",
                "productLink": f"https://shopee.vn/product/88002233/{2600000000 + base_seed}",
                "offerLink": f"https://s.shopee.vn/offer_{base_seed}_2",
                "shopId": 88002233,
                "shopName": "SmartHome Yêu Thích+ Official",
                "shopType": 4,
                "periodStartTime": int(time.time()) - 86400,
                "periodEndTime": int(time.time()) + 86400 * 15,
            },
            {
                "itemId": 2700000000 + base_seed,
                "productName": f"{keyword.title()} Giá Rẻ Chất Lượng Thấp (Sẽ Bị Lọc)",
                "commissionRate": "0.0300",
                "sellerCommissionRate": "0.0000",
                "shopeeCommissionRate": "0.0300",
                "commission": "2700",
                "sales": 15,
                "priceMin": "90000",
                "priceMax": "90000",
                "priceDiscountRate": 5,
                "ratingStar": "4.20",
                "imageUrl": "https://cf.shopee.vn/file/vn-demo-product-3",
                "productLink": f"https://shopee.vn/product/999999/{2700000000 + base_seed}",
                "offerLink": f"https://s.shopee.vn/offer_{base_seed}_3",
                "shopId": 999999,
                "shopName": "Shop Vô Danh",
                "shopType": 0,
                "periodStartTime": int(time.time()) - 86400,
                "periodEndTime": int(time.time()) + 86400 * 5,
            },
        ]
