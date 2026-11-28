"""Agent 3: Creative & Content Production Agent (Sản xuất nội dung & Media)."""

from __future__ import annotations

from datetime import datetime
import logging
from pathlib import Path
from typing import Any
import uuid
from zoneinfo import ZoneInfo

from src.db.repository import AffiliateRepository
from src.integrations.llm_client import LLMClient
from src.integrations.shopee_client import ShopeeAffiliateClient
from src.media.image_builder import ImageBuilder
from src.media.reel_builder import ReelBuilder

logger = logging.getLogger(__name__)


class CreativeStudioAgent:
    """Produces original Vietnamese caption, 5-tier sub_id short link, comparison cards, and 9:16 Reels."""

    def __init__(
        self,
        shopee_client: ShopeeAffiliateClient,
        llm_client: LLMClient,
        repository: AffiliateRepository,
        media_output_dir: Path,
        use_ffmpeg: bool = True,
    ):
        self.shopee = shopee_client
        self.llm = llm_client
        self.repo = repository
        self.image_builder = ImageBuilder(media_output_dir)
        self.reel_builder = ReelBuilder(media_output_dir, self.image_builder)
        self.use_ffmpeg = use_ffmpeg

    @staticmethod
    def generate_content_id(seq: int | None = None) -> str:
        """Generates subId4-compatible content_id (VN TZ timestamp + seq + 4-hex, <= 50 chars)."""
        now_vn = datetime.now(ZoneInfo("Asia/Ho_Chi_Minh"))
        seq_part = f"{int(seq):02d}" if seq is not None else "00"
        rand_part = uuid.uuid4().hex[:4]
        return f"cid_{now_vn.strftime('%Y%m%d_%H%M%S')}_{seq_part}_{rand_part}"

    def produce_content(
        self,
        plan: dict[str, Any],
        seq: int | None = None,
        existing_content_id: str | None = None,
        rewrite_attempt: int = 0,
        compliance_feedback: str | None = None,
    ) -> dict[str, Any]:
        """Generates copy, tracking link, and media assets for a content plan."""
        product = plan["product"]
        page_key = plan["page_key"]
        page_cfg = plan["page_config"]
        post_format = plan["format"]
        angle = plan["angle"]
        is_value_post = bool(plan.get("is_value_post", False) or angle == "value")

        content_id = existing_content_id or self.generate_content_id(seq)

        # Build 5-tier sub_id and request Shopee short link
        if is_value_post:
            sub_ids = ShopeeAffiliateClient.build_five_level_sub_ids(
                page_key=page_key,
                post_format=post_format,
                angle="value",
                content_id=content_id,
                placement="first_comment",
            )
            short_link = ""
        else:
            origin_url = (
                product.get("product_link")
                or product.get("offer_link")
                or f"https://shopee.vn/product/{product['shop_id']}/{product['item_id']}"
            )
            sub_ids = ShopeeAffiliateClient.build_five_level_sub_ids(
                page_key=page_key,
                post_format=post_format,
                angle=angle,
                content_id=content_id,
                placement="first_comment",
            )
            short_link = self.shopee.generate_short_link(origin_url=origin_url, sub_ids=sub_ids)

        draft = self.llm.generate_content_draft(
            product=product,
            page_cfg=page_cfg,
            angle=angle,
            format_type=post_format,
            short_link=short_link,
            is_value_post=is_value_post,
            rewrite_attempt=rewrite_attempt,
            feedback=compliance_feedback,
        )

        pros = draft.get("pros", [])
        cons = draft.get("cons", [])
        script_lines = draft.get("script_lines", [])

        # Build original media assets based on format
        if post_format == "reel":
            reel_path = self.reel_builder.build_reel(
                content_id=content_id,
                product=product,
                script_lines=script_lines,
                pros=pros,
                cons=cons,
                use_ffmpeg=self.use_ffmpeg,
            )
            media_paths = [reel_path.as_posix()]
        elif post_format == "carousel":
            slides = self.image_builder.build_carousel_slides(
                content_id=content_id,
                product=product,
                script_lines=script_lines,
                pros=pros,
                cons=cons,
            )
            media_paths = [p.as_posix() for p in slides]
        else:
            card = self.image_builder.build_comparison_card(
                content_id=content_id,
                product=product,
                pros=pros,
                cons=cons,
            )
            media_paths = [card.as_posix()]

        content_record = {
            "content_id": content_id,
            "item_id": None if is_value_post else int(product["item_id"]),
            "page_id": page_key,
            "format": post_format,
            "angle": angle,
            "caption": draft["caption"],
            "first_comment_text": draft["first_comment_text"],
            "short_link": short_link,
            "sub_ids": sub_ids,
            "media_paths": media_paths,
            "compliance_status": "PENDING",
            "compliance_notes": None,
            "scheduled_slot": plan.get("scheduled_slot", "11:30"),
            "platforms": page_cfg.get("platforms", ["facebook", "instagram", "threads"]),
            "product": product,
        }

        self.repo.save_content_item(content_record)
        logger.info(
            "Agent 3 (CreativeStudio) produced %s (%s / %s) for %s",
            content_id,
            post_format,
            angle,
            page_key,
        )
        return content_record
