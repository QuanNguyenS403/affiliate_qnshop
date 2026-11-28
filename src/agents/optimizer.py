"""Agent 6: Attribution & Self-Optimization Agent (Đo lường & Tự tối ưu)."""

from __future__ import annotations

from collections import defaultdict
import logging
import re
import time
from typing import Any

from src.brain.brain_loader import BrainLoader
from src.db.repository import AffiliateRepository
from src.integrations.meta_client import MetaGraphAPIError, MetaGraphClient
from src.integrations.shopee_client import ShopeeAffiliateClient
from src.orchestrator.circuit_breaker import CircuitBreaker

logger = logging.getLogger(__name__)


class AttributionOptimizerAgent:
    """Syncs Meta Insights + Shopee conversionReport, matches sub_id, updates Bandit weights, and auto-prunes."""

    def __init__(
        self,
        shopee_client: ShopeeAffiliateClient,
        meta_client: MetaGraphClient,
        repository: AffiliateRepository,
        guardrails_config: dict[str, Any],
        circuit_breaker: CircuitBreaker | None = None,
        brain_loader: BrainLoader | None = None,
    ):
        self.shopee = shopee_client
        self.meta = meta_client
        self.repo = repository
        self.opt_cfg = guardrails_config.get("optimization", {})
        self.circuit_breaker = circuit_breaker
        self.brain = brain_loader or BrainLoader()

    @staticmethod
    def diagnose_funnel(
        reach: int,
        clicks: int,
        orders: int,
        epc_vnd: float,
    ) -> str:
        """Skill 05: Classifies post funnel state into LOW_REACH | LOW_CTR | LOW_CR | WINNING | NORMAL."""
        if reach < 200:
            return "LOW_REACH"
        ctr = clicks / max(1, reach)
        if reach >= 500 and ctr < 0.01:
            return "LOW_CTR"
        if clicks >= 20 and orders == 0:
            return "LOW_CR"
        if orders >= 2 and epc_vnd >= 1500.0:
            return "WINNING"
        return "NORMAL"

    @staticmethod
    def extract_content_id_from_utm(utm_content: str | None) -> str | None:
        """Extracts subId4 (content_id, e.g. cid_20261124_042) from Shopee utmContent / sub_id string."""
        if not utm_content:
            return None
        parts = [p.strip() for p in re.split(r"[-|,]", str(utm_content)) if p.strip()]
        for part in parts:
            if part.startswith("cid_"):
                return part
        if len(parts) >= 4:
            return parts[3]
        return None

    def sync_and_attribute(
        self,
        start_time: int | None = None,
        end_time: int | None = None,
        conversions_override: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Pulls Meta Insights & Shopee conversionReport, matches via subId4, and persists PerformanceMetrics."""
        now_ts = int(time.time())
        start_ts = start_time or (now_ts - 86400 * 14)
        end_ts = end_time or now_ts

        conversions = (
            conversions_override
            if conversions_override is not None
            else self.shopee.fetch_conversion_report(start_time=start_ts, end_time=end_ts)
        )

        # Aggregate conversion metrics by content_id (subId4)
        conv_by_cid: dict[str, dict[str, float | int]] = defaultdict(
            lambda: {"orders": 0, "cancelled": 0, "net_commission_vnd": 0.0, "clicks": 0}
        )
        for node in conversions:
            cid = self.extract_content_id_from_utm(node.get("utmContent"))
            if not cid:
                continue
            net_comm = float(node.get("netCommission") or node.get("totalCommission") or 0.0)
            orders = node.get("orders") or []
            for order in orders:
                status = str(order.get("orderStatus", "")).upper()
                conv_by_cid[cid]["orders"] = int(conv_by_cid[cid]["orders"]) + 1
                if status in ("CANCELLED", "INVALID", "RETURNED", "UNPAID"):
                    conv_by_cid[cid]["cancelled"] = int(conv_by_cid[cid]["cancelled"]) + 1
            if not orders:
                conv_by_cid[cid]["orders"] = int(conv_by_cid[cid]["orders"]) + 1
            conv_by_cid[cid]["net_commission_vnd"] = (
                float(conv_by_cid[cid]["net_commission_vnd"]) + net_comm
            )

        active_posts = self.repo.get_active_published_posts(days=14)
        synced_count = 0
        low_retention_streak_by_angle: dict[str, int] = defaultdict(int)
        min_retention = float(self.opt_cfg.get("min_reel_3s_retention_ratio", 0.20))
        winning_posts_to_clone: list[str] = []
        funnel_diagnoses: dict[str, str] = {}

        for post in active_posts:
            if str(post.fb_post_id).startswith(("ig:", "threads:")):
                logger.debug("Skipping non-Facebook post %s for FB Insights.", post.fb_post_id)
                continue
            if not self.meta.is_demo_mode and post.fb_post_id.startswith(("your_facebook_page_id_", "demo_")):
                logger.info("Skipping demo placeholder post %s in live Meta mode.", post.fb_post_id)
                continue
            try:
                insights = self.meta.fetch_post_insights(post.fb_post_id)
            except MetaGraphAPIError as exc:
                if exc.error_code == 100 and "does not exist" in str(exc).lower():
                    logger.info("Skipping deleted/missing Facebook post %s", post.fb_post_id)
                else:
                    logger.warning("Meta insights failed for %s: %s", post.fb_post_id, exc)
                continue
            cid_stats = conv_by_cid.get(post.content_id, {})
            reach = int(insights.get("reach", 0))
            engagements = int(insights.get("engagements", 0))
            clicks = int(cid_stats.get("clicks", 0))
            orders = int(cid_stats.get("orders", 0))
            cancelled = int(cid_stats.get("cancelled", 0))
            net_comm = float(cid_stats.get("net_commission_vnd", 0.0))

            self.repo.record_performance_metric(
                {
                    "fb_post_id": post.fb_post_id,
                    "impressions": int(insights.get("impressions", 0)),
                    "reach": reach,
                    "engagements": engagements,
                    "video_avg_watch_sec": float(insights.get("video_avg_watch_sec", 0.0)),
                    "shopee_clicks": clicks,
                    "shopee_orders": orders,
                    "cancelled_orders": cancelled,
                    "net_commission_vnd": net_comm,
                }
            )
            synced_count += 1

            content = self.repo.get_content_item(post.content_id)
            epc_vnd = (net_comm / clicks) if clicks > 0 else 0.0
            diagnosis = self.diagnose_funnel(reach=reach, clicks=clicks, orders=orders, epc_vnd=epc_vnd)
            funnel_diagnoses[post.content_id] = diagnosis

            if content:
                if content.format == "reel":
                    retention_3s = float(insights.get("reel_3s_retention_ratio", 0.35))
                    if retention_3s < min_retention:
                        low_retention_streak_by_angle[content.angle] += 1
                if diagnosis == "WINNING":
                    winning_posts_to_clone.append(post.content_id)
                    self.brain.append_winning_post(
                        {
                            "content_id": content.content_id,
                            "page_id": content.page_id,
                            "item_id": content.item_id,
                            "format": content.format,
                            "angle": content.angle,
                            "epc_vnd": round(epc_vnd, 2),
                            "orders": orders,
                            "net_commission_vnd": net_comm,
                        }
                    )
                elif diagnosis == "LOW_CR" and content.item_id is not None:
                    self.brain.record_blocked_item(
                        int(content.item_id),
                        reason=f"low_cr_high_clicks_{clicks}_zero_orders",
                    )

        weights_summary = self.recompute_weights_and_prune(low_retention_streak_by_angle)

        # Check Reach drop circuit breaker per page
        for page_id in {p.page_id for p in active_posts}:
            health = self.repo.get_reach_health(page_id=page_id)
            if self.circuit_breaker:
                self.circuit_breaker.check_reach_health(page_id=page_id, health=health)

        return {
            "posts_synced": synced_count,
            "weights_updated": weights_summary["weights_updated"],
            "blacklisted_shops": weights_summary["blacklisted_shops"],
            "penalized_angles": weights_summary["penalized_angles"],
            "winning_posts_to_clone": winning_posts_to_clone,
            "funnel_diagnoses": funnel_diagnoses,
        }

    def recompute_weights_and_prune(
        self, low_retention_streak_by_angle: dict[str, int] | None = None
    ) -> dict[str, Any]:
        """Updates optimization_weights by EPC & RPM and blacklists shops with >25% cancellation rate."""
        lookback_days = int(self.opt_cfg.get("lookback_days", 14))
        records = self.repo.get_performance_records_for_optimization(days=lookback_days)

        dim_epcs: dict[tuple[str, str], list[float]] = defaultdict(list)
        shop_orders: dict[int, dict[str, int]] = defaultdict(lambda: {"orders": 0, "cancelled": 0})

        for rec in records:
            epc = float(rec.get("epc_vnd", 0.0))
            reach = max(1, int(rec.get("reach", 1)))
            rpm = (float(rec.get("net_commission_vnd", 0.0)) / reach) * 1000.0
            blended_value = 0.7 * epc + 0.3 * (rpm / 10.0)

            dim_epcs[("category", str(rec["category_id"]))].append(blended_value)
            dim_epcs[("angle", str(rec["angle"]))].append(blended_value)
            dim_epcs[("format", str(rec["format"]))].append(blended_value)
            dim_epcs[("hour_slot", str(rec["hour_slot"]))].append(blended_value)

            shop_id = rec.get("shop_id")
            if shop_id is not None:
                shop_orders[int(shop_id)]["orders"] += int(rec.get("shopee_orders", 0))
                shop_orders[int(shop_id)]["cancelled"] += int(rec.get("cancelled_orders", 0))

        # Compute global mean to normalize weights around 1.000 [0.400 .. 2.000]
        all_vals = [v for vals in dim_epcs.values() for v in vals]
        total_val = sum(all_vals)
        has_positive_signal = bool(all_vals) and total_val > 0
        global_mean = (total_val / len(all_vals)) if has_positive_signal else 1.0

        weights_updated = 0
        for (dim, dim_val), vals in dim_epcs.items():
            avg_val = sum(vals) / len(vals)
            if not has_positive_signal:
                clamped_weight = 1.0
            else:
                raw_weight = 1.0 + 0.5 * ((avg_val - global_mean) / global_mean)
                clamped_weight = round(min(2.0, max(0.4, raw_weight)), 3)
            self.repo.upsert_weight(
                dimension=dim,
                dimension_value=dim_val,
                weight=clamped_weight,
                sample_size=len(vals),
                avg_epc_vnd=round(avg_val, 2),
            )
            weights_updated += 1

        # Auto-Prune Rule 1: Shop cancellation rate > 25% after >= 10 orders
        max_cancel_rate = float(self.opt_cfg.get("max_cancel_rate_for_blacklist", 0.25))
        min_orders = int(self.opt_cfg.get("min_orders_for_blacklist", 10))
        blacklisted_shops: list[int] = []

        for shop_id, stats in shop_orders.items():
            total_ord = stats["orders"]
            canc_ord = stats["cancelled"]
            if total_ord >= min_orders and (canc_ord / total_ord) > max_cancel_rate:
                self.repo.blacklist_shop(shop_id)
                blacklisted_shops.append(shop_id)
                logger.warning(
                    "Auto-Prune blacklisted shop %d (cancel_rate=%.1f%% over %d orders)",
                    shop_id,
                    (canc_ord / total_ord) * 100.0,
                    total_ord,
                )

        # Auto-Prune Rule 2: 3s Reel retention < 20% for 5 consecutive posts
        max_streak = int(self.opt_cfg.get("consecutive_low_retention_posts", 5))
        penalized_angles: list[str] = []
        for angle, streak in (low_retention_streak_by_angle or {}).items():
            if streak >= max_streak:
                self.repo.upsert_weight("angle", angle, weight=0.45, sample_size=streak, avg_epc_vnd=0.0)
                penalized_angles.append(angle)
                logger.warning(
                    "Auto-Prune reduced weight for angle '%s' due to %d consecutive low-retention Reels.",
                    angle,
                    streak,
                )

        return {
            "weights_updated": weights_updated,
            "blacklisted_shops": blacklisted_shops,
            "penalized_angles": penalized_angles,
        }
