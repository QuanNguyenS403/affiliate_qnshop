"""Agent 2: Customer & Angle Strategist Agent (Chiến lược khách hàng & Góc tiếp cận)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import logging
import random
from typing import Any

from src.db.repository import AffiliateRepository

logger = logging.getLogger(__name__)


def get_vietnam_sale_context(now: datetime | None = None) -> str:
    """Returns Shopee VN sale calendar phase: sale_day | warm_up | normal."""
    vn_now = (now or datetime.now(timezone.utc)) + timedelta(hours=7)
    day, month = vn_now.day, vn_now.month
    if day == month or day in (15, 25):
        return "sale_day"
    for offset in (1, 2):
        upcoming = vn_now + timedelta(days=offset)
        if upcoming.day == upcoming.month or upcoming.day in (15, 25):
            return "warm_up"
    return "normal"


class CustomerStrategistAgent:
    """Selects audience angle, post format, and time slot using Multi-Armed Bandit (80/20) & 30% Value rule."""

    def __init__(
        self,
        repository: AffiliateRepository,
        pages_config: dict[str, Any],
        guardrails_config: dict[str, Any],
        rng: random.Random | None = None,
    ):
        self.repo = repository
        self.pages_config = pages_config
        self.guardrails_config = guardrails_config
        self.rng = rng or random.Random()

    def _get_page_config(self, page_key: str) -> dict[str, Any]:
        for p in self.pages_config.get("pages", []):
            if p.get("page_key") == page_key:
                return p
        pages = self.pages_config.get("pages", [])
        return pages[0] if pages else {"page_key": page_key, "name": page_key}

    def _select_by_bandit(
        self,
        dimension: str,
        candidates: list[str],
        weights_map: dict[tuple[str, str], float],
        exploit_ratio: float = 0.80,
    ) -> tuple[str, str]:
        """Epsilon-Greedy selection: 80% Exploit highest historical weight, 20% Explore."""
        if not candidates:
            return "default", "exploit"
        if self.rng.random() > exploit_ratio:
            return self.rng.choice(candidates), "explore"
        scored = sorted(
            candidates,
            key=lambda c: weights_map.get((dimension, str(c)), 1.0),
            reverse=True,
        )
        return scored[0], "exploit"

    def should_schedule_value_post(self, page_key: str, plan_index: int) -> bool:
        """Ensures at least 30% of posts are pure value content without affiliate links (Section 8)."""
        min_ratio = float(
            self.guardrails_config.get("frequency_limits", {}).get("min_value_content_ratio", 0.30)
        )
        counts = self.repo.get_daily_post_counts(page_key)
        total_24h = counts["total_posts_24h"] + plan_index
        value_24h = counts["value_posts_24h"]
        if total_24h >= 2 and (value_24h / max(1, total_24h + 1)) < min_ratio:
            return True
        return False

    def _select_products_with_price_tiering(
        self, qualified_products: list[dict[str, Any]], max_items: int
    ) -> list[dict[str, Any]]:
        """Skill 01: Enforces ~70% impulse-buy tier (79k-399k VND) and ~30% high-ticket (>500k)."""
        if len(qualified_products) <= max_items:
            return qualified_products[:max_items]
        impulse = [p for p in qualified_products if 79000 <= float(p.get("price_min") or 0) <= 399000]
        others = [p for p in qualified_products if p not in impulse]
        impulse_quota = max(1, round(max_items * 0.70)) if impulse else 0
        selected = impulse[:impulse_quota]
        for p in others:
            if len(selected) >= max_items:
                break
            selected.append(p)
        for p in impulse[impulse_quota:]:
            if len(selected) >= max_items:
                break
            selected.append(p)
        return selected

    def create_content_plan(
        self,
        qualified_products: list[dict[str, Any]],
        max_items: int = 3,
    ) -> list[dict[str, Any]]:
        """Generates an ordered daily content plan pairing top products with optimal angle, format, and slot."""
        weights_map = self.repo.get_weights()
        opt_cfg = self.guardrails_config.get("optimization", {})
        exploit_ratio = float(opt_cfg.get("bandit_exploit_ratio", 0.80))
        sale_context = get_vietnam_sale_context()
        prioritized_products = self._select_products_with_price_tiering(qualified_products, max_items)

        plans: list[dict[str, Any]] = []
        for idx, product in enumerate(prioritized_products):
            target_pages = product.get("target_pages") or ["pg_giadung01"]
            page_key = target_pages[0]
            page_cfg = self._get_page_config(page_key)

            formats = page_cfg.get("preferred_formats", ["reel", "carousel", "photo"])
            angles = list(page_cfg.get("preferred_angles", ["painpoint", "compare", "review", "deal"]))
            slots = page_cfg.get("posting_slots", ["11:30", "19:30", "21:00"])

            # Heuristic boost based on product attributes & Vietnam Sale Calendar
            if (int(product.get("discount_rate", 0)) >= 30 or sale_context == "sale_day") and "deal" in angles:
                angles = ["deal"] + [a for a in angles if a != "deal"]
            elif sale_context == "warm_up" and "painpoint" in angles:
                angles = ["painpoint"] + [a for a in angles if a != "painpoint"]

            is_value = self.should_schedule_value_post(page_key, idx)
            if is_value:
                chosen_angle = "value"
                bandit_mode = "guardrail_value_30pct"
                plan_product = {
                    "category_id": product.get("category_id"),
                    "price_min": product.get("price_min", 0),
                    "topic": str(product.get("product_name") or "Mẹo vặt đời sống & gia dụng"),
                    "product_name": "Mẹo hay hữu ích hằng ngày",
                    "product_link": "",
                    "offer_link": product.get("offer_link") or "https://shopee.vn",
                    "is_promoted": False,
                }
            else:
                chosen_angle, bandit_mode = self._select_by_bandit(
                    "angle", angles, weights_map, exploit_ratio
                )
                plan_product = product

            chosen_format, _ = self._select_by_bandit(
                "format", formats, weights_map, exploit_ratio
            )
            chosen_slot = slots[idx % len(slots)]

            plans.append(
                {
                    "product": plan_product,
                    "page_key": page_key,
                    "page_config": page_cfg,
                    "format": chosen_format,
                    "angle": chosen_angle,
                    "scheduled_slot": chosen_slot,
                    "is_value_post": is_value,
                    "bandit_mode": bandit_mode,
                    "sale_context": sale_context,
                }
            )

        logger.info("Agent 2 (Strategist) created %d content plans (sale_context=%s).", len(plans), sale_context)
        return plans
