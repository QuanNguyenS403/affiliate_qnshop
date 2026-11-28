"""Agent 1: Product Scout & Scoring Agent (Săn & Chấm điểm sản phẩm)."""

from __future__ import annotations

from datetime import timedelta
import logging
from typing import Any

from sqlalchemy import select

from src.brain.brain_loader import BrainLoader
from src.db.models import ContentItem, utc_now
from src.db.repository import AffiliateRepository
from src.integrations.shopee_client import ShopeeAffiliateClient

logger = logging.getLogger(__name__)

_FATAL_REVIEW_KEYWORDS = ("hàng giả", "hàng nhái", "fake", "hỏng sau 2 ngày", "không bảo hành", "lừa đảo")


def compute_percentile_scores(values: list[float]) -> list[float]:
    """Normalizes a list of numeric values to [0.0, 100.0] using percentile rank."""
    n = len(values)
    if n == 0:
        return []
    if n == 1:
        return [100.0 if values[0] > 0 else 0.0]
    min_v = min(values)
    max_v = max(values)
    if max_v == min_v:
        return [100.0 for _ in values]

    sorted_vals = sorted(values)
    result: list[float] = []
    for v in values:
        # Blend rank percentile and min-max scaling for smooth 0-100 normalization
        less_or_equal = sum(1 for sv in sorted_vals if sv <= v)
        rank_pct = ((less_or_equal - 1) / (n - 1)) * 100.0
        minmax_pct = ((v - min_v) / (max_v - min_v)) * 100.0
        result.append(round(0.5 * rank_pct + 0.5 * minmax_pct, 2))
    return result


def compute_product_score(
    norm_commission_vnd: float,
    norm_sales_velocity: float,
    norm_rating_trust: float,
    norm_discount_appeal: float,
    category_historical_weight: float = 1.0,
    weights_cfg: dict[str, float] | None = None,
) -> float:
    """Computes Product_Score on a [0, 100] scale per Section 7.2 formula.

    Product_Score = (0.35 * Norm_Commission_VND)
                  + (0.25 * Norm_Sales_Velocity)
                  + (0.15 * Norm_Rating_Trust)
                  + (0.15 * Norm_Discount_Appeal)
                  + (0.10 * Category_Historical_Weight_Scaled)
    """
    w = weights_cfg or {
        "commission_vnd": 0.35,
        "sales_velocity": 0.25,
        "rating_trust": 0.15,
        "discount_appeal": 0.15,
        "category_historical": 0.10,
    }
    # Category historical weight defaults to 1.0 (which maps to 50-100 on [0, 100] scale)
    cat_scaled = min(100.0, max(0.0, float(category_historical_weight) * 80.0))
    score = (
        w.get("commission_vnd", 0.35) * max(0.0, min(100.0, norm_commission_vnd))
        + w.get("sales_velocity", 0.25) * max(0.0, min(100.0, norm_sales_velocity))
        + w.get("rating_trust", 0.15) * max(0.0, min(100.0, norm_rating_trust))
        + w.get("discount_appeal", 0.15) * max(0.0, min(100.0, norm_discount_appeal))
        + w.get("category_historical", 0.10) * cat_scaled
    )
    return round(min(100.0, max(0.0, score)), 3)


class ProductScoutAgent:
    """Scans Shopee Affiliate Open API, applies Hard Filters, scores products, and persists them."""

    def __init__(
        self,
        shopee_client: ShopeeAffiliateClient,
        repository: AffiliateRepository,
        niches_config: dict[str, Any],
        brain_loader: BrainLoader | None = None,
    ):
        self.shopee = shopee_client
        self.repo = repository
        self.niches_config = niches_config
        self.hard_filters = niches_config.get("hard_filters", {})
        self.scoring_weights = niches_config.get("scoring_weights", {})
        self.brain = brain_loader or BrainLoader()

    def passes_hard_filters(
        self,
        raw_node: dict[str, Any],
        blacklisted_shops: set[int] | None = None,
        recently_posted_items: set[int] | None = None,
    ) -> tuple[bool, str]:
        """Checks all Section 7.1 Hard Filters before scoring."""
        item_id = int(raw_node.get("itemId", 0))
        shop_id = int(raw_node.get("shopId", 0))
        rating_star = float(raw_node.get("ratingStar") or 0.0)
        sales_count = int(raw_node.get("sales") or 0)
        raw_shop_type = raw_node.get("shopType")
        if raw_shop_type is None or (isinstance(raw_shop_type, str) and not raw_shop_type.strip()):
            raw_shop_type = raw_node.get("shop_type")
        shop_type = (
            int(raw_shop_type)
            if raw_shop_type is not None and str(raw_shop_type).strip() != ""
            else 0
        )
        price_min = float(raw_node.get("priceMin") or 0.0)
        commission_rate = float(raw_node.get("commissionRate") or 0.0)
        seller_rate = float(raw_node.get("sellerCommissionRate") or 0.0)
        effective_rate = max(commission_rate, seller_rate)
        est_comm = float(raw_node.get("commission") or (price_min * effective_rate))

        if raw_node.get("is_blacklisted") or (blacklisted_shops and shop_id in blacklisted_shops):
            return False, "blacklisted_shop"

        if recently_posted_items and item_id in recently_posted_items:
            return False, "recently_posted_within_21d"

        min_rating = float(self.hard_filters.get("min_rating_star", 4.7))
        if rating_star < min_rating:
            return False, f"rating_below_{min_rating}"

        min_sales = int(self.hard_filters.get("min_sales_count", 100))
        if sales_count < min_sales:
            return False, f"sales_below_{min_sales}"

        allowed_shop_types = set(self.hard_filters.get("allowed_shop_types", [1, 2, 4]))
        if shop_type not in allowed_shop_types:
            return False, f"shop_type_{shop_type}_not_allowed"

        min_comm_vnd = float(self.hard_filters.get("min_est_commission_vnd", 15000))
        min_comm_rate = float(self.hard_filters.get("min_commission_rate", 0.08))
        if est_comm < min_comm_vnd and effective_rate < min_comm_rate:
            return False, "commission_below_threshold"

        # Skill 01: Reject fatal 1-3 star review signals if provided
        low_reviews = " ".join(str(r) for r in (raw_node.get("low_rating_reviews") or [])).lower()
        if low_reviews and any(kw in low_reviews for kw in _FATAL_REVIEW_KEYWORDS):
            return False, "fatal_negative_reviews"

        min_price = float(self.hard_filters.get("min_price_vnd", 0))
        if min_price > 0 and price_min < min_price:
            return False, f"price_below_{int(min_price)}"

        return True, "ok"

    def score_batch(
        self,
        candidates: list[dict[str, Any]],
        category_id: int | None = None,
        category_weight: float = 1.0,
    ) -> list[dict[str, Any]]:
        """Normalizes metrics across a candidate batch and calculates Product_Score (0-100)."""
        if not candidates:
            return []

        comm_values: list[float] = []
        sales_values: list[float] = []
        rating_values: list[float] = []
        discount_values: list[float] = []

        for c in candidates:
            price_min = float(c.get("priceMin") or 0.0)
            comm_rate = float(c.get("commissionRate") or 0.0)
            seller_rate = float(c.get("sellerCommissionRate") or 0.0)
            effective_rate = max(comm_rate, seller_rate)
            est_comm = float(c.get("commission") or (price_min * effective_rate))
            comm_values.append(est_comm)
            sales_values.append(float(c.get("sales") or 0))
            rating_values.append(float(c.get("ratingStar") or 0.0))
            discount_values.append(float(c.get("priceDiscountRate") or 0))

        norm_comms = compute_percentile_scores(comm_values)
        norm_sales = compute_percentile_scores(sales_values)
        norm_ratings = compute_percentile_scores(rating_values)
        norm_discounts = compute_percentile_scores(discount_values)

        scored: list[dict[str, Any]] = []
        for idx, c in enumerate(candidates):
            price_min = float(c.get("priceMin") or 0.0)
            price_max = float(c.get("priceMax") or price_min)
            comm_rate = float(c.get("commissionRate") or 0.0)
            seller_rate = float(c.get("sellerCommissionRate") or 0.0)
            effective_rate = max(comm_rate, seller_rate)
            est_comm = float(c.get("commission") or (price_min * effective_rate))

            score = compute_product_score(
                norm_commission_vnd=norm_comms[idx],
                norm_sales_velocity=norm_sales[idx],
                norm_rating_trust=norm_ratings[idx],
                norm_discount_appeal=norm_discounts[idx],
                category_historical_weight=category_weight,
                weights_cfg=self.scoring_weights,
            )
            # Skill 01 KOC boost: XTRA seller commission + impulse-buy price tier (79k-399k)
            koc_bonus = 0.0
            if seller_rate > 0:
                koc_bonus += 2.5
            if 79000.0 <= price_min <= 399000.0:
                koc_bonus += 2.5
            score = round(min(100.0, score + koc_bonus), 3)

            raw_shop_type = c.get("shopType")
            if raw_shop_type is None or (isinstance(raw_shop_type, str) and not raw_shop_type.strip()):
                raw_shop_type = c.get("shop_type")
            shop_type_val = (
                int(raw_shop_type)
                if raw_shop_type is not None and str(raw_shop_type).strip() != ""
                else 1
            )

            scored.append(
                {
                    "item_id": int(c["itemId"]),
                    "shop_id": int(c["shopId"]),
                    "shop_name": str(c.get("shopName", "Shopee Official")),
                    "shop_type": shop_type_val,
                    "product_name": str(c["productName"]),
                    "category_id": category_id,
                    "price_min": price_min,
                    "price_max": price_max,
                    "discount_rate": int(c.get("priceDiscountRate") or 0),
                    "rating_star": float(c.get("ratingStar") or 0.0),
                    "sales_count": int(c.get("sales") or 0),
                    "commission_rate": comm_rate,
                    "seller_commission_rate": seller_rate,
                    "est_commission_vnd": round(est_comm, 2),
                    "product_score": score,
                    "image_url": c.get("imageUrl"),
                    "product_link": c.get("productLink"),
                    "offer_link": c.get("offerLink") or c.get("productLink"),
                    "is_blacklisted": False,
                }
            )

        scored.sort(key=lambda x: x["product_score"], reverse=True)
        return scored

    def _resolve_target_pages(self, page_id: str | None = None) -> set[str]:
        if page_id:
            return {str(page_id)}
        pages: set[str] = set()
        for niche in self.niches_config.get("niches", []):
            for tp in niche.get("target_pages", []):
                if tp:
                    pages.add(str(tp))
        if not pages:
            pages.add("pg_giadung01")
        return pages

    def _get_recently_posted_items(self, target_pages: set[str], days: int) -> set[int]:
        recent_ids: set[int] = set()
        for tp in target_pages:
            recent_ids |= self.repo.get_recently_posted_item_ids(tp, days=days)

        # Include NEEDS_HUMAN items and active PublishedPost items within the dedup window
        if hasattr(self.repo, "session_factory"):
            cutoff = utc_now() - timedelta(days=days)
            with self.repo.session_factory() as session:
                stmt = (
                    select(ContentItem.item_id)
                    .where(
                        ContentItem.page_id.in_(sorted(target_pages)),
                        ContentItem.item_id.is_not(None),
                        ContentItem.created_at >= cutoff,
                        ContentItem.compliance_status.in_(["APPROVED", "PENDING", "NEEDS_HUMAN"]),
                    )
                    .distinct()
                )
                recent_ids |= {int(row) for row in session.scalars(stmt).all() if row is not None}

        if hasattr(self.repo, "get_active_published_posts"):
            for post in self.repo.get_active_published_posts(days=days):
                if post.page_id in target_pages:
                    content = self.repo.get_content_item(post.content_id)
                    if content and content.item_id is not None:
                        recent_ids.add(int(content.item_id))
        return recent_ids

    def run(self, page_id: str | None = None, limit_per_keyword: int = 15) -> list[dict[str, Any]]:
        """Scans configured niches & trending keywords across sort strategies, filters, scores, and persists."""
        blacklisted_shops = self.repo.get_blacklisted_shop_ids()
        blocked_items = self.brain.get_blocked_item_ids()
        dedup_days = int(self.hard_filters.get("dedup_days_per_page", 21))
        target_pages = self._resolve_target_pages(page_id)
        recently_posted = self._get_recently_posted_items(target_pages, days=dedup_days)
        recently_posted |= blocked_items
        category_weights = self.repo.get_weights(dimension="category")
        min_pass_score = float(self.scoring_weights.get("min_pass_score", 50.0))

        scan_cfg = self.niches_config.get("scan_strategies", {})
        sort_types = [int(s) for s in scan_cfg.get("sort_types", [2])]
        trending_keywords = list(scan_cfg.get("trending_keywords", []))

        all_qualified: list[dict[str, Any]] = []
        seen_ids: set[int] = set()

        def _collect_for_keywords(
            keywords: list[str],
            price_min_bound: float = 0.0,
            price_max_bound: float = 0.0,
        ) -> list[dict[str, Any]]:
            candidates: list[dict[str, Any]] = []
            for kw in keywords:
                for sort_type in sort_types:
                    raw_nodes = self.shopee.fetch_product_offers(
                        keyword=kw, page=1, limit=limit_per_keyword, sort_type=sort_type
                    )
                    for node in raw_nodes:
                        item_id = int(node.get("itemId", 0))
                        if item_id in seen_ids:
                            continue
                        node_price = float(node.get("priceMin") or 0.0)
                        if price_min_bound > 0 and node_price < price_min_bound:
                            continue
                        if price_max_bound > 0 and node_price > price_max_bound:
                            continue
                        passed, _ = self.passes_hard_filters(
                            node,
                            blacklisted_shops=blacklisted_shops,
                            recently_posted_items=recently_posted,
                        )
                        if passed:
                            seen_ids.add(item_id)
                            candidates.append(node)
            return candidates

        for niche in self.niches_config.get("niches", []):
            cat_id = int(niche.get("category_id", 0))
            cat_weight = category_weights.get(("category", str(cat_id)), 1.0)
            niche_candidates = _collect_for_keywords(
                niche.get("keywords", []),
                price_min_bound=float(niche.get("price_min_vnd") or 0.0),
                price_max_bound=float(niche.get("price_max_vnd") or 0.0),
            )

            scored_niche = self.score_batch(
                niche_candidates, category_id=cat_id, category_weight=cat_weight
            )
            for prod_data in scored_niche:
                self.repo.upsert_product(prod_data)
                if prod_data["product_score"] >= min_pass_score:
                    prod_data["target_pages"] = niche.get("target_pages", ["pg_giadung01"])
                    all_qualified.append(prod_data)

        if trending_keywords:
            niche_mins = [
                float(n["price_min_vnd"])
                for n in self.niches_config.get("niches", [])
                if n.get("price_min_vnd")
            ]
            niche_maxs = [
                float(n["price_max_vnd"])
                for n in self.niches_config.get("niches", [])
                if n.get("price_max_vnd")
            ]
            global_price_min = float(
                self.hard_filters.get("price_min_vnd")
                or (min(niche_mins) if niche_mins else 0.0)
            )
            global_price_max = float(
                self.hard_filters.get("price_max_vnd")
                or (max(niche_maxs) if niche_maxs else 0.0)
            )
            trending_candidates = _collect_for_keywords(
                trending_keywords,
                price_min_bound=global_price_min,
                price_max_bound=global_price_max,
            )
            scored_trending = self.score_batch(trending_candidates, category_id=0, category_weight=1.0)
            for prod_data in scored_trending:
                self.repo.upsert_product(prod_data)
                if prod_data["product_score"] >= min_pass_score:
                    prod_data["target_pages"] = ["pg_giadung01"]
                    all_qualified.append(prod_data)

        all_qualified.sort(key=lambda x: x["product_score"], reverse=True)
        logger.info("Agent 1 (ProductScout) found %d qualified products across %d niches.", len(all_qualified), len(self.niches_config.get("niches", [])))
        return all_qualified
