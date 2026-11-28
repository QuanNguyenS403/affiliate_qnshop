#!/usr/bin/env python3
"""
Shopee Affiliate Zero-API Core Engine (2026 Standard)
-----------------------------------------------------
Cung cấp 3 thành phần lõi thay thế Shopee Open API:
1. Dựng link Affiliate chuẩn an_redir (làm sạch URL + chuẩn hóa sub_id 5 tầng).
2. Bộ lọc cứng & chấm điểm sản phẩm theo tư duy KOC người thật (Product_Score 0-100).
3. Bộ đọc & tổng hợp file CSV Báo cáo chuyển đổi (Conversion Report) theo sub_id.

Không yêu cầu thư viện bên thứ ba — chạy trực tiếp bằng Python 3.10+ chuẩn.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import re
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable
from urllib.parse import parse_qsl, quote, urlencode, urlparse, urlunparse

# Domain chuẩn an_redir theo quốc gia (2026)
AN_REDIR_DOMAINS: dict[str, str] = {
    "vn": "https://s.shopee.vn/an_redir",
    "id": "https://s.shopee.co.id/an_redir",
    "th": "https://s.shopee.co.th/an_redir",
    "my": "https://s.shopee.com.my/an_redir",
    "ph": "https://s.shopee.ph/an_redir",
    "sg": "https://s.shopee.sg/an_redir",
}

ALLOWED_SHOPEE_HOSTS = {
    "shopee.vn",
    "www.shopee.vn",
    "shopee.co.id",
    "www.shopee.co.id",
    "shopee.co.th",
    "www.shopee.co.th",
    "shopee.com.my",
    "www.shopee.com.my",
    "shopee.ph",
    "www.shopee.ph",
    "shopee.sg",
    "www.shopee.sg",
}

SHORT_LINK_HOSTS = {"s.shopee.vn", "shp.ee", "vn.shp.ee", "shope.ee"}

# Các tham số tracking cũ vi phạm hoặc gây nhiễu ghi nhận hoa hồng
FORBIDDEN_QUERY_PREFIXES = ("utm_", "gads_", "fbclid", "gclid", "sp_atk", "xptdk", "af_")


class ShopeeLinkError(ValueError):
    """Lỗi khi URL đầu vào không hợp lệ để dựng link an_redir."""


def clean_shopee_url(raw_url: str) -> str:
    """
    Làm sạch URL sản phẩm/cửa hàng Shopee:
    - Chặn link rút gọn (s.shopee.vn, shp.ee) và domain ngoài Shopee.
    - Xóa toàn bộ query tracking cũ (utm_*, sp_atk, gads_*, ...).
    - Chặn trang chủ trống (tránh rớt tỷ lệ ghi nhận hoa hồng).
    """
    url = raw_url.strip()
    if not url:
        raise ShopeeLinkError("URL sản phẩm đang trống.")

    parsed = urlparse(url)
    host = parsed.netloc.lower()

    if host in SHORT_LINK_HOSTS:
        raise ShopeeLinkError(
            f"Không truyền link rút gọn ({host}) vào origin_link. "
            "Hãy dùng URL sản phẩm/shop đầy đủ trên shopee.vn."
        )
    if host not in ALLOWED_SHOPEE_HOSTS:
        raise ShopeeLinkError(f"Domain không phải Shopee hợp lệ: {host}")

    path = parsed.path.rstrip("/")
    if not path or path == "/":
        raise ShopeeLinkError(
            "Không dùng link trang chủ Shopee. Hãy dùng link trang sản phẩm hoặc gian hàng cụ thể."
        )

    # Xóa sạch query tracking (với link sản phẩm/shop Shopee, bỏ toàn bộ query là sạch nhất)
    kept_params = [
        (k, v)
        for k, v in parse_qsl(parsed.query, keep_blank_values=False)
        if not k.lower().startswith(FORBIDDEN_QUERY_PREFIXES)
        and k.lower() in {"item_id", "shop_id"}
    ]
    clean_query = urlencode(kept_params)

    return urlunparse(("https", host, path, "", clean_query, ""))


def normalize_sub_ids(sub_ids: Iterable[str] | None) -> str:
    """
    Chuẩn hóa tối đa 5 vị trí sub_id theo quy chuẩn Shopee 2026:
    - Nối bằng dấu '-'.
    - Ký tự '-' hoặc ký tự lạ bên trong từng sub đổi thành '_'.
    - Mỗi sub tối đa 50 ký tự.
    - Giữ nguyên vị trí trống ở giữa, cắt vị trí trống ở cuối.
    """
    if not sub_ids:
        return ""

    cleaned: list[str] = []
    for raw in list(sub_ids)[:5]:
        token = (raw or "").strip()
        if not token:
            cleaned.append("")
            continue
        # Đổi '-' và ký tự không phải chữ/số/_ thành '_'
        token = re.sub(r"[^A-Za-z0-9_]", "_", token)
        token = re.sub(r"_+", "_", token).strip("_")[:50]
        cleaned.append(token)

    # Cắt các vị trí trống ở cuối
    while cleaned and cleaned[-1] == "":
        cleaned.pop()

    return "-".join(cleaned)


def build_an_redir_link(
    origin_url: str,
    affiliate_id: str,
    sub_ids: Iterable[str] | None = None,
    country: str = "vn",
) -> str:
    """Tạo link Shopee Affiliate hợp lệ chuẩn an_redir 2026 không cần Open API."""
    aff_id = affiliate_id.strip()
    if not aff_id.isdigit():
        raise ShopeeLinkError(
            f"Affiliate ID phải là dãy chữ số (nhận được: '{affiliate_id}')."
        )

    base_domain = AN_REDIR_DOMAINS.get(country.lower())
    if not base_domain:
        raise ShopeeLinkError(f"Mã quốc gia không hỗ trợ: {country}")

    clean_url = clean_shopee_url(origin_url)
    encoded_origin = quote(clean_url, safe="")
    sub_id_str = normalize_sub_ids(sub_ids)

    link = f"{base_domain}?origin_link={encoded_origin}&affiliate_id={aff_id}"
    if sub_id_str:
        link += f"&sub_id={quote(sub_id_str, safe='-_.')}"
    return link


@dataclass
class ProductCandidate:
    item_id: int
    product_name: str
    origin_url: str
    price_vnd: float
    rating_star: float
    sales_count: int
    commission_rate: float  # Tổng tỷ lệ hoa hồng dạng thập phân, vd 0.12 = 12%
    has_xtra_commission: bool = True
    shop_type: int = 1  # 1: Mall, 2: Yêu Thích, 4: Yêu Thích+, 0: Shop thường
    discount_rate: int = 0  # % giảm giá, vd 25 = 25%
    is_blacklisted: bool = False

    @property
    def est_commission_vnd(self) -> float:
        return round(self.price_vnd * self.commission_rate, 0)


def score_product(
    product: ProductCandidate,
    category_weight: float = 1.0,
    min_rating: float = 4.7,
    min_sales: int = 100,
    min_commission_vnd: float = 15000.0,
    min_commission_rate: float = 0.08,
) -> tuple[bool, float, list[str]]:
    """
    Chấm điểm sản phẩm theo tư duy KOC người thật (thang 0-100):
    - Kiểm tra bộ lọc cứng (đánh giá, lượt bán, uy tín shop, hoa hồng tối thiểu).
    - Ưu tiên tầm giá chốt đơn xung động (79k - 399k) và có Hoa hồng XTRA.
    """
    reasons: list[str] = []

    if product.is_blacklisted:
        reasons.append("Shop/sản phẩm nằm trong blacklist")
    if product.rating_star < min_rating:
        reasons.append(f"Đánh giá thấp ({product.rating_star} < {min_rating})")
    if product.sales_count < min_sales:
        reasons.append(f"Lượt bán chưa đủ tin cậy ({product.sales_count} < {min_sales})")
    if product.shop_type not in (1, 2, 4):
        reasons.append("Không thuộc Shopee Mall / Yêu Thích / Yêu Thích+")
    if (
        product.est_commission_vnd < min_commission_vnd
        and product.commission_rate < min_commission_rate
    ):
        reasons.append(
            f"Hoa hồng thấp ({product.est_commission_vnd:,.0f}đ / {product.commission_rate:.1%})"
        )

    if reasons:
        return False, 0.0, reasons

    # Chuẩn hóa từng thành phần về 0-100
    comm_score = min(100.0, (product.est_commission_vnd / 60000.0) * 100.0)
    if product.has_xtra_commission:
        comm_score = min(100.0, comm_score + 12.0)

    sales_score = min(100.0, (product.sales_count / 2000.0) * 100.0)
    rating_score = min(100.0, max(0.0, ((product.rating_star - 4.5) / 0.5) * 100.0))
    discount_score = min(100.0, (product.discount_rate / 40.0) * 100.0)

    # Điểm cộng tầm giá chốt đơn xung động trên MXH (79k - 399k)
    if 79000 <= product.price_vnd <= 399000:
        impulse_price_score = 100.0
    elif 400000 <= product.price_vnd <= 700000:
        impulse_price_score = 75.0
    else:
        impulse_price_score = 50.0

    raw_score = (
        0.35 * comm_score
        + 0.20 * sales_score
        + 0.15 * rating_score
        + 0.10 * discount_score
        + 0.10 * impulse_price_score
        + 0.10 * min(100.0, category_weight * 80.0)
    )
    return True, round(min(100.0, raw_score), 2), ["Đạt toàn bộ tiêu chí KOC"]


@dataclass
class SubIdPerformance:
    sub_id: str
    sub_parts: list[str] = field(default_factory=list)
    total_orders: int = 0
    valid_orders: int = 0
    cancelled_orders: int = 0
    total_gmv_vnd: float = 0.0
    net_commission_vnd: float = 0.0

    @property
    def cancel_rate(self) -> float:
        return round(self.cancelled_orders / self.total_orders, 4) if self.total_orders else 0.0


def _parse_number(raw: str | None) -> float:
    if not raw:
        return 0.0
    cleaned = re.sub(r"[^\d.\-]", "", raw.replace(",", ""))
    try:
        return float(cleaned)
    except ValueError:
        return 0.0


def _pick_column(row: dict[str, str], candidates: tuple[str, ...]) -> str:
    lower_map = {k.strip().lower(): v for k, v in row.items() if k is not None}
    for name in candidates:
        if name in lower_map:
            return (lower_map[name] or "").strip()
    return ""


def parse_conversion_csv_content(csv_text: str) -> dict[str, SubIdPerformance]:
    """
    Đọc nội dung CSV xuất từ Shopee Affiliate Conversion Report
    và tổng hợp hiệu suất theo từng sub_id để nạp cho Agent 6 (Self-Optimization).
    Hỗ trợ cả tên cột tiếng Anh lẫn tiếng Việt.
    """
    reader = csv.DictReader(io.StringIO(csv_text.lstrip("\ufeff")))
    summary: dict[str, SubIdPerformance] = {}

    for row in reader:
        sub_id = _pick_column(
            row,
            ("sub_id", "sub id", "subid", "utm_content", "mã theo dõi", "sub_id1"),
        ) or "UNTRACKED"

        # Nếu file tách riêng Sub_id1..Sub_id5 thì ghép lại
        if sub_id == "UNTRACKED" or _pick_column(row, ("sub_id2",)):
            parts = [
                _pick_column(row, (f"sub_id{i}", f"sub id {i}", f"subid{i}"))
                for i in range(1, 6)
            ]
            if any(parts):
                sub_id = normalize_sub_ids(parts) or "UNTRACKED"

        status = _pick_column(
            row,
            ("order status", "conversion status", "trạng thái đơn hàng", "status"),
        ).lower()

        commission = _parse_number(
            _pick_column(
                row,
                (
                    "net affiliate commission(₫)",
                    "total commission",
                    "net commission",
                    "hoa hồng ròng",
                    "tổng hoa hồng",
                    "estimated commission",
                ),
            )
        )
        gmv = _parse_number(
            _pick_column(
                row,
                ("order amount", "actual amount", "giá trị đơn hàng", "purchase value"),
            )
        )

        if sub_id not in summary:
            summary[sub_id] = SubIdPerformance(
                sub_id=sub_id,
                sub_parts=sub_id.split("-") if sub_id != "UNTRACKED" else [],
            )

        perf = summary[sub_id]
        perf.total_orders += 1
        is_cancelled = any(
            kw in status for kw in ("cancel", "invalid", "hủy", "không hợp lệ", "hoàn")
        )
        if is_cancelled:
            perf.cancelled_orders += 1
        else:
            perf.valid_orders += 1
            perf.total_gmv_vnd += gmv
            perf.net_commission_vnd += commission

    return summary


def parse_conversion_csv(csv_path: str | Path) -> dict[str, SubIdPerformance]:
    text = Path(csv_path).read_text(encoding="utf-8-sig")
    return parse_conversion_csv_content(text)


def run_self_test() -> None:
    """Kiểm thử toàn bộ logic Zero-API."""
    # 1. Test dựng link an_redir + làm sạch query tracking + chuẩn hóa sub_id
    raw_url = (
        "https://shopee.vn/May-Xay-Toi-Ot-Mini-i.123456.987654321"
        "?sp_atk=abcdef&utm_source=fb&xptdk=12345"
    )
    link = build_an_redir_link(
        origin_url=raw_url,
        affiliate_id="17300000001",
        sub_ids=["pg-giadung01", "reel", "pain point", "cid_20261126_001", "first_comment"],
    )
    assert link.startswith("https://s.shopee.vn/an_redir?origin_link="), link
    assert "sp_atk" not in link and "utm_source" not in link, link
    assert "affiliate_id=17300000001" in link, link
    assert "sub_id=pg_giadung01-reel-pain_point-cid_20261126_001-first_comment" in link, link

    # 2. Test giữ vị trí trống ở giữa & cắt vị trí trống ở cuối
    assert normalize_sub_ids(["kolA", "tet26", "", "post9", ""]) == "kolA-tet26--post9"

    # 3. Test chặn link rút gọn
    try:
        clean_shopee_url("https://s.shopee.vn/abc123")
        raise AssertionError("Phải báo lỗi với link rút gọn")
    except ShopeeLinkError:
        pass

    # 4. Test chấm điểm sản phẩm
    good_prod = ProductCandidate(
        item_id=987654321,
        product_name="Máy xay tỏi ớt mini không dây",
        origin_url=raw_url,
        price_vnd=189000,
        rating_star=4.9,
        sales_count=1850,
        commission_rate=0.14,
        has_xtra_commission=True,
        shop_type=1,
        discount_rate=30,
    )
    ok, score, _ = score_product(good_prod)
    assert ok and score >= 75.0, (ok, score)

    # 5. Test đọc CSV báo cáo chuyển đổi
    sample_csv = (
        "Order ID,Order Status,Order Amount,Total Commission,Sub_id\n"
        "ORD001,Completed,189000,26460,pg_giadung01-reel-painpoint-cid_001-first_comment\n"
        "ORD002,Completed,250000,35000,pg_giadung01-reel-painpoint-cid_001-first_comment\n"
        "ORD003,Cancelled,189000,0,pg_giadung01-reel-painpoint-cid_001-first_comment\n"
    )
    report = parse_conversion_csv_content(sample_csv)
    perf = report["pg_giadung01-reel-painpoint-cid_001-first_comment"]
    assert perf.total_orders == 3 and perf.valid_orders == 2 and perf.cancelled_orders == 1
    assert perf.net_commission_vnd == 61460.0

    print("ALL ZERO-API SELF-TESTS PASSED!")
    print(f"Sample an_redir link: {link}")
    print(f"Sample product score: {score}/100 (Est. commission: {good_prod.est_commission_vnd:,.0f} VND)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Shopee Affiliate Zero-API Core Engine")
    parser.add_argument("--self-test", action="store_true", help="Chạy kiểm thử tích hợp")
    parser.add_argument("--build-link", type=str, help="URL sản phẩm Shopee gốc")
    parser.add_argument("--affiliate-id", type=str, help="Shopee Affiliate ID của bạn")
    parser.add_argument(
        "--sub-ids",
        type=str,
        default="",
        help="Danh sách tối đa 5 sub_id phân cách bởi dấu phẩy",
    )
    parser.add_argument("--country", type=str, default="vn", help="Mã quốc gia (mặc định: vn)")
    parser.add_argument("--parse-csv", type=str, help="Đường dẫn file CSV báo cáo chuyển đổi")

    args = parser.parse_args()

    if args.self_test:
        run_self_test()
        return

    if args.build_link:
        if not args.affiliate_id:
            print("Lỗi: cần truyền thêm --affiliate-id", file=sys.stderr)
            sys.exit(1)
        subs = [s.strip() for s in args.sub_ids.split(",")] if args.sub_ids else None
        print(build_an_redir_link(args.build_link, args.affiliate_id, subs, args.country))
        return

    if args.parse_csv:
        summary = parse_conversion_csv(args.parse_csv)
        output = {
            k: {
                "sub_parts": v.sub_parts,
                "total_orders": v.total_orders,
                "valid_orders": v.valid_orders,
                "cancelled_orders": v.cancelled_orders,
                "cancel_rate": v.cancel_rate,
                "total_gmv_vnd": v.total_gmv_vnd,
                "net_commission_vnd": v.net_commission_vnd,
            }
            for k, v in summary.items()
        }
        print(json.dumps(output, ensure_ascii=False, indent=2))
        return

    parser.print_help()


if __name__ == "__main__":
    main()