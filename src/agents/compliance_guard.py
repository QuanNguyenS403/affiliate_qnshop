"""Agent 4: Compliance & Policy Guardrail Agent (Kiểm duyệt an toàn & Chính sách)."""

from __future__ import annotations

import logging
import re
from typing import Any

from src.brain.brain_loader import BrainLoader
from src.db.repository import AffiliateRepository
from src.integrations.llm_client import LLMClient
from src.integrations.notifier import Notifier
from src.integrations.shopee_client import ShopeeAffiliateClient

logger = logging.getLogger(__name__)

_URL_REGEX = re.compile(r"(https?://\S+|s\.shopee\.vn/\S+|shopee\.vn/\S+)", re.IGNORECASE)


class ComplianceGuardAgent:
    """Two-layer compliance verification (Meta Policies 2026 + Shopee live check) & Cosine Similarity guard."""

    def __init__(
        self,
        shopee_client: ShopeeAffiliateClient,
        llm_client: LLMClient,
        repository: AffiliateRepository,
        guardrails_config: dict[str, Any],
        operation_mode: str = "hitl",
        notifier: Notifier | None = None,
        brain_loader: BrainLoader | None = None,
    ):
        self.shopee = shopee_client
        self.llm = llm_client
        self.repo = repository
        self.guardrails = guardrails_config.get("compliance", {})
        self.operation_mode = operation_mode.lower()
        self.notifier = notifier
        self.brain = brain_loader or BrainLoader()

    def check_meta_policy_layer(self, caption: str) -> tuple[bool, list[str]]:
        """Layer 1: Meta Advertising Policies 2026 & Anti-Spam check."""
        violations: list[str] = []
        lowered = caption.lower()

        if self.guardrails.get("forbid_external_links_in_caption", True):
            if _URL_REGEX.search(caption):
                violations.append("external_link_in_caption")

        banned_groups = self.guardrails.get("banned_phrases", {})
        for category, phrases in banned_groups.items():
            for phrase in phrases:
                if phrase.lower() in lowered:
                    violations.append(f"banned_{category}:{phrase}")

        return len(violations) == 0, violations

    def check_cosine_similarity_layer(
        self,
        caption: str,
        page_id: str | None = None,
        exclude_content_id: str | None = None,
        recent_captions_override: list[str] | None = None,
    ) -> tuple[bool, float]:
        """Layer 2: Checks Cosine Similarity < 0.82 against last 50 posts."""
        threshold = float(self.guardrails.get("max_cosine_similarity", 0.82))
        lookback = int(self.guardrails.get("similarity_lookback_posts", 50))
        corpus = (
            recent_captions_override
            if recent_captions_override is not None
            else self.repo.get_recent_captions(
                page_id=page_id,
                exclude_content_id=exclude_content_id,
                limit=lookback,
            )
        )
        max_sim = self.llm.max_similarity_against_corpus(caption, corpus)
        return max_sim < threshold, max_sim

    def check_shopee_live_layer(self, product: dict[str, Any] | None) -> tuple[bool, str]:
        """Layer 3: Verifies product is still available, price hasn't spiked, and commission is valid."""
        if not product:
            return True, "value_post_no_product"

        item_id = int(product.get("item_id", 0))
        product_name = str(product.get("product_name", ""))
        original_price = float(product.get("price_min", 0.0))

        live_node = self.shopee.verify_product_live(item_id=item_id, product_name=product_name)
        if not live_node:
            return False, "shopee_product_unavailable"

        live_price = float(live_node.get("priceMin") or original_price)
        max_spike = float(self.guardrails.get("price_spike_tolerance_ratio", 0.15))
        if original_price > 0 and ((live_price - original_price) / original_price) > max_spike:
            return False, f"price_spiked_from_{original_price}_to_{live_price}"

        live_comm = max(
            float(live_node.get("commissionRate") or 0.0),
            float(live_node.get("sellerCommissionRate") or 0.0),
        )
        min_live_comm = float(self.guardrails.get("min_live_commission_rate", 0.06))
        if live_comm < min_live_comm:
            return False, f"live_commission_dropped_to_{live_comm}"

        return True, "shopee_live_verified"

    def evaluate(
        self,
        content_item: dict[str, Any],
        recent_captions_override: list[str] | None = None,
        verify_live_shopee: bool = True,
    ) -> dict[str, Any]:
        """Evaluates a content item across all compliance layers and determines status."""
        content_id = str(content_item["content_id"])
        caption = str(content_item["caption"])
        page_id = str(content_item.get("page_id", "pg_giadung01"))
        product = content_item.get("product")
        is_value_post = content_item.get("angle") == "value" or not content_item.get("item_id")

        reasons: list[str] = []

        # 1. Meta Policy Layer
        meta_ok, meta_violations = self.check_meta_policy_layer(caption)
        if not meta_ok:
            reasons.extend(meta_violations)

        # 2. Cosine Similarity Layer
        sim_ok, max_sim = self.check_cosine_similarity_layer(
            caption,
            page_id=page_id,
            exclude_content_id=content_id,
            recent_captions_override=recent_captions_override,
        )
        if not sim_ok:
            reasons.append(f"cosine_similarity_too_high:{max_sim:.3f}")

        # 3. Human-Likeness Rubric Layer (100 points, >= 80 required)
        rubric = self.brain.score_human_likeness(
            caption=caption,
            page_key=page_id,
            is_value_post=is_value_post,
        )
        min_human_score = int(self.guardrails.get("min_human_likeness_score", 80))
        if rubric["total_score"] < min_human_score:
            reasons.append(f"human_likeness_below_{min_human_score}:{rubric['total_score']} ({rubric['feedback']})")

        # 4. Shopee Live Check Layer
        if verify_live_shopee and not is_value_post and product:
            shopee_ok, shopee_note = self.check_shopee_live_layer(product)
            if not shopee_ok:
                reasons.append(shopee_note)

        if reasons:
            notes = "; ".join(reasons)
            self.repo.update_compliance_status(content_id, "REJECTED", notes=notes)
            return {
                "passed": False,
                "status": "REJECTED",
                "cosine_similarity": max_sim,
                "human_likeness_score": rubric["total_score"],
                "reasons": reasons,
                "notes": notes,
            }

        # Determine post-approval status based on OPERATION_MODE (Stage 1..4)
        status = "APPROVED"
        if self.operation_mode == "hitl":
            status = "NEEDS_HUMAN"
        elif self.operation_mode == "semi_autonomous":
            price = float((product or {}).get("price_min", 0.0))
            if price > 1500000:
                status = "NEEDS_HUMAN"

        notes = f"PASS (human_score={rubric['total_score']}/100, max_similarity={max_sim:.3f}, mode={self.operation_mode})"
        self.repo.update_compliance_status(content_id, status, notes=notes)

        if status == "NEEDS_HUMAN" and self.notifier:
            self.notifier.send_hitl_approval_request(content_item)

        return {
            "passed": True,
            "status": status,
            "cosine_similarity": max_sim,
            "human_likeness_score": rubric["total_score"],
            "reasons": [],
            "notes": notes,
        }
