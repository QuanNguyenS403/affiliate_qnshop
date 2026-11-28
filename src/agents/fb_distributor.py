"""Agent 5: Facebook Distribution & Engagement Agent (Phân phối & Tương tác)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import logging
import random
import time
from typing import Any, Callable

from src.db.repository import AffiliateRepository
from src.integrations.llm_client import LLMClient
from src.integrations.meta_client import (
    InstagramGraphClient,
    MetaGraphAPIError,
    MetaGraphClient,
    ThreadsGraphClient,
)
from src.integrations.shopee_client import ShopeeAffiliateClient
from src.orchestrator.circuit_breaker import CircuitBreaker

logger = logging.getLogger(__name__)


class FacebookDistributorAgent:
    """Publishes Feed/Carousel/Reels to Facebook, Instagram, and Threads with sub_id tracking."""

    def __init__(
        self,
        meta_client: MetaGraphClient,
        shopee_client: ShopeeAffiliateClient,
        llm_client: LLMClient,
        repository: AffiliateRepository,
        guardrails_config: dict[str, Any],
        circuit_breaker: CircuitBreaker,
        operation_mode: str = "hitl",
        simulate_delay: bool = False,
        rng: random.Random | None = None,
        ig_client: InstagramGraphClient | None = None,
        threads_client: ThreadsGraphClient | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ):
        self.meta = meta_client
        self.ig = ig_client
        self.threads = threads_client
        self.shopee = shopee_client
        self.llm = llm_client
        self.repo = repository
        self.freq_cfg = guardrails_config.get("frequency_limits", {})
        self.circuit_breaker = circuit_breaker
        self.operation_mode = operation_mode.lower()
        self.simulate_delay = simulate_delay
        self.rng = rng or random.Random()
        self.sleep_fn = sleep_fn

    def check_frequency_guardrails(
        self, page_id: str, post_format: str, now: datetime | None = None
    ) -> tuple[bool, str]:
        """Enforces daily post limits, Reel limits, and minimum spacing between posts (Section 8)."""
        current_time = now or datetime.now(timezone.utc)
        counts = self.repo.get_daily_post_counts(page_id, since=current_time - timedelta(hours=24))

        max_posts = int(self.freq_cfg.get("max_posts_per_day_per_page", 5))
        if counts["total_posts_24h"] >= max_posts:
            return False, f"daily_post_limit_reached:{counts['total_posts_24h']}/{max_posts}"

        max_reels = int(self.freq_cfg.get("max_reels_per_day_per_page", 3))
        if post_format == "reel" and counts["reels_24h"] >= max_reels:
            return False, f"daily_reel_limit_reached:{counts['reels_24h']}/{max_reels}"

        min_interval_hours = float(self.freq_cfg.get("min_interval_hours", 3.0))
        last_pub = counts["last_published_at"]
        if last_pub is not None:
            if last_pub.tzinfo is None:
                last_pub = last_pub.replace(tzinfo=timezone.utc)
            elapsed_hours = (current_time - last_pub).total_seconds() / 3600.0
            if elapsed_hours < min_interval_hours:
                return False, f"min_interval_not_elapsed:{elapsed_hours:.2f}h<{min_interval_hours}h"

        return True, "ok"

    def compute_delayed_comment_seconds(self) -> int:
        """Selects a random delay between 45 and 120 seconds for Delayed First Comment."""
        low = int(self.freq_cfg.get("delayed_comment_min_sec", 45))
        high = int(self.freq_cfg.get("delayed_comment_max_sec", 120))
        return self.rng.randint(low, high)

    def publish_content_item(self, content_item: dict[str, Any]) -> dict[str, Any]:
        """Publishes an approved content item and posts the Delayed First Comment with sub_id link."""
        if self.circuit_breaker.is_open:
            return {
                "published": False,
                "reason": f"circuit_breaker_paused:{self.circuit_breaker.trip_reason}",
            }

        content_id = str(content_item["content_id"])
        page_id = str(content_item["page_id"])
        post_format = str(content_item["format"])
        caption = str(content_item["caption"])
        first_comment_text = str(content_item["first_comment_text"])
        media_paths = list(content_item.get("media_paths") or [])

        # Stage 1: Shadow Mode saves everything but does not publish to Facebook
        if self.operation_mode == "shadow":
            logger.info("[Shadow Mode] Skipping live Facebook publish for %s", content_id)
            return {
                "published": False,
                "shadow_mode": True,
                "content_id": content_id,
                "reason": "shadow_mode_active",
            }

        allowed, freq_reason = self.check_frequency_guardrails(page_id, post_format)
        if not allowed:
            return {"published": False, "content_id": content_id, "reason": freq_reason}

        fb_page_id = str(content_item["fb_page_id"]) if content_item.get("fb_page_id") else None
        try:
            video_id: str | None = None
            if post_format == "reel":
                video_path = media_paths[0] if media_paths else ""
                pub_res = self.meta.publish_reel(
                    caption=caption, video_path=video_path, page_id=fb_page_id
                )
                fb_post_id = str(pub_res.get("post_id") or pub_res.get("video_id") or pub_res["id"])
                if pub_res.get("video_id"):
                    video_id = str(pub_res["video_id"])
            elif post_format == "carousel" and len(media_paths) > 1:
                pub_res = self.meta.publish_carousel_post(
                    caption=caption, image_paths=media_paths, page_id=fb_page_id
                )
                fb_post_id = str(pub_res.get("id") or pub_res.get("post_id"))
            else:
                img_path = media_paths[0] if media_paths else ""
                pub_res = self.meta.publish_photo_post(
                    caption=caption, image_path=img_path, page_id=fb_page_id
                )
                fb_post_id = str(pub_res.get("post_id") or pub_res.get("id"))
        except MetaGraphAPIError as exc:
            self.circuit_breaker.record_meta_error(exc.error_code or exc.status_code, str(exc))
            return {
                "published": False,
                "content_id": content_id,
                "reason": f"meta_api_error:{exc.error_code}",
            }

        # Persist published post immediately BEFORE any delay or comment attempt
        self.repo.record_published_post(
            fb_post_id=fb_post_id,
            content_id=content_id,
            page_id=page_id,
            first_comment_id=None,
        )

        # Delayed First Comment (45-120 seconds in live mode)
        delay_sec = self.compute_delayed_comment_seconds()
        is_live_network = (
            not self.meta.is_demo_mode and getattr(self.meta, "transport", None) is None
        )
        if self.simulate_delay:
            self.sleep_fn(min(float(delay_sec), 0.05))
        elif is_live_network and delay_sec > 0:
            self.sleep_fn(float(delay_sec))

        comment_id: str | None = None
        comment_posted = False
        if first_comment_text:
            try:
                cmt_res = self.meta.post_comment(post_id=fb_post_id, message=first_comment_text)
                comment_id = str(cmt_res.get("id")) if cmt_res.get("id") else None
                comment_posted = True
            except MetaGraphAPIError as cmt_exc:
                err_exc: MetaGraphAPIError = cmt_exc
                if post_format == "reel" and cmt_exc.error_code in (12, 100) and video_id and video_id != fb_post_id:
                    logger.warning(
                        "First comment failed on %s (code=%s), retrying once with video_id=%s",
                        fb_post_id,
                        cmt_exc.error_code,
                        video_id,
                    )
                    try:
                        cmt_res = self.meta.post_comment(post_id=video_id, message=first_comment_text)
                        comment_id = str(cmt_res.get("id")) if cmt_res.get("id") else None
                        comment_posted = True
                    except MetaGraphAPIError as fallback_exc:
                        err_exc = fallback_exc

                if not comment_posted:
                    logger.error(
                        "Delayed first comment failed for content_id=%s fb_post_id=%s: %s",
                        content_id,
                        fb_post_id,
                        err_exc,
                    )
                    self.circuit_breaker.record_meta_error(
                        err_exc.error_code or err_exc.status_code, str(err_exc)
                    )
                    return {
                        "published": True,
                        "comment_posted": False,
                        "fb_post_id": fb_post_id,
                        "first_comment_id": None,
                        "comment_error": f"meta_api_error:{err_exc.error_code}",
                        "delayed_comment_sec": delay_sec,
                        "content_id": content_id,
                    }

            if comment_id:
                self.repo.update_first_comment_id(fb_post_id, comment_id)

        self.circuit_breaker.record_success()

        platforms = [str(p).lower() for p in (content_item.get("platforms") or ["facebook"])]
        ig_result: dict[str, Any] | None = None
        if "instagram" in platforms and self.ig is not None:
            try:
                ig_result = self._publish_instagram(content_item)
            except Exception as ig_exc:
                logger.error("Instagram publish failed for %s: %s", content_id, ig_exc)
                ig_result = {"published": False, "error": str(ig_exc)}

        threads_result: dict[str, Any] | None = None
        if "threads" in platforms and self.threads is not None:
            try:
                threads_result = self._publish_threads(content_item)
            except Exception as th_exc:
                logger.error("Threads publish failed for %s: %s", content_id, th_exc)
                threads_result = {"published": False, "error": str(th_exc)}

        result: dict[str, Any] = {
            "published": True,
            "comment_posted": comment_posted,
            "fb_post_id": fb_post_id,
            "first_comment_id": comment_id,
            "delayed_comment_sec": delay_sec,
            "content_id": content_id,
        }
        if ig_result is not None:
            result["instagram"] = ig_result
        if threads_result is not None:
            result["threads"] = threads_result
        return result

    def _build_platform_comment(self, content_item: dict[str, Any], placement: str) -> str:
        """Builds a platform-attributed affiliate comment/reply using a 5-level sub_id link."""
        base_comment = str(content_item.get("first_comment_text") or "").strip()
        product = content_item.get("product") or {}
        item_id = product.get("item_id") or content_item.get("item_id")
        if not item_id or not base_comment:
            return base_comment

        origin_url = (
            product.get("product_link")
            or product.get("offer_link")
            or f"https://shopee.vn/product/{product.get('shop_id', 0)}/{item_id}"
        )
        sub_ids = ShopeeAffiliateClient.build_five_level_sub_ids(
            page_key=str(content_item["page_id"]),
            post_format=str(content_item["format"]),
            angle=str(content_item.get("angle") or "review"),
            content_id=str(content_item["content_id"]),
            placement=placement,
        )
        platform_link = self.shopee.generate_short_link(origin_url=origin_url, sub_ids=sub_ids)
        orig_link = str(content_item.get("short_link") or "")
        if orig_link and orig_link in base_comment:
            return base_comment.replace(orig_link, platform_link)
        return f"{base_comment}\nLink Shopee chính hãng: {platform_link}"

    def _publish_instagram(self, content_item: dict[str, Any]) -> dict[str, Any]:
        assert self.ig is not None
        content_id = str(content_item["content_id"])
        page_id = str(content_item["page_id"])
        post_format = str(content_item["format"])
        caption = str(content_item["caption"])
        media_paths = list(content_item.get("media_paths") or [])
        product_img = str((content_item.get("product") or {}).get("image_url") or "")

        if post_format == "reel" and media_paths:
            video_url = self.ig.resolve_media_url(media_paths[0], fallback_url=product_img)
            pub = self.ig.publish_reel(caption=caption, video_url=video_url)
        elif post_format == "carousel" and len(media_paths) > 1:
            urls = [self.ig.resolve_media_url(p, fallback_url=product_img) for p in media_paths]
            pub = self.ig.publish_carousel_post(caption=caption, image_urls=urls)
        else:
            img_url = self.ig.resolve_media_url(media_paths[0] if media_paths else "", fallback_url=product_img)
            pub = self.ig.publish_photo_post(caption=caption, image_url=img_url)

        ig_post_id = str(pub["id"])
        ig_db_id = f"ig:{ig_post_id}"
        self.repo.record_published_post(
            fb_post_id=ig_db_id,
            content_id=content_id,
            page_id=page_id,
            first_comment_id=None,
        )
        ig_comment_text = self._build_platform_comment(content_item, "ig_comment")
        ig_cmt_id: str | None = None
        if ig_comment_text:
            try:
                cmt = self.ig.post_comment(media_id=ig_post_id, message=ig_comment_text)
                ig_cmt_id = str(cmt.get("id")) if cmt.get("id") else None
                if ig_cmt_id:
                    self.repo.update_first_comment_id(ig_db_id, ig_cmt_id)
            except Exception as exc:
                logger.error("Instagram comment failed for %s (%s): %s", content_id, ig_post_id, exc)
                return {
                    "published": True,
                    "comment_posted": False,
                    "ig_post_id": ig_post_id,
                    "comment_id": None,
                    "comment_error": str(exc),
                }

        return {
            "published": True,
            "comment_posted": bool(ig_cmt_id or not ig_comment_text),
            "ig_post_id": ig_post_id,
            "comment_id": ig_cmt_id,
        }

    def _publish_threads(self, content_item: dict[str, Any]) -> dict[str, Any]:
        assert self.threads is not None
        content_id = str(content_item["content_id"])
        page_id = str(content_item["page_id"])
        caption = str(content_item["caption"])
        media_paths = list(content_item.get("media_paths") or [])
        product_img = str((content_item.get("product") or {}).get("image_url") or "")

        img_url = self.threads.resolve_media_url(
            media_paths[0] if media_paths else "", fallback_url=product_img
        )
        if img_url.startswith(("http://", "https://")):
            pub = self.threads.publish_thread(text=caption, media_type="IMAGE", media_url=img_url)
        else:
            pub = self.threads.publish_thread(text=caption, media_type="TEXT")

        threads_post_id = str(pub["id"])
        th_db_id = f"threads:{threads_post_id}"
        self.repo.record_published_post(
            fb_post_id=th_db_id,
            content_id=content_id,
            page_id=page_id,
            first_comment_id=None,
        )
        reply_text = self._build_platform_comment(content_item, "threads_reply")
        reply_id: str | None = None
        if reply_text:
            try:
                reply_res = self.threads.reply_to_thread(reply_to_id=threads_post_id, text=reply_text)
                reply_id = str(reply_res.get("id")) if reply_res.get("id") else None
                if reply_id:
                    self.repo.update_first_comment_id(th_db_id, reply_id)
            except Exception as exc:
                logger.error("Threads reply failed for %s (%s): %s", content_id, threads_post_id, exc)
                return {
                    "published": True,
                    "comment_posted": False,
                    "threads_post_id": threads_post_id,
                    "reply_id": None,
                    "comment_error": str(exc),
                }

        return {
            "published": True,
            "comment_posted": bool(reply_id or not reply_text),
            "threads_post_id": threads_post_id,
            "reply_id": reply_id,
        }

    def poll_and_reply_comments(self) -> list[dict[str, Any]]:
        """Polls new comments on active posts and auto-replies with subId5='reply_bot' links."""
        if self.circuit_breaker.is_open or self.operation_mode == "shadow":
            return []

        active_posts = self.repo.get_active_published_posts(days=7)
        max_replies = int(self.freq_cfg.get("auto_reply_max_per_poll", 10))
        cooldown_sec = float(self.freq_cfg.get("auto_reply_cooldown_sec", 20))
        is_live_network = (
            not self.simulate_delay
            and not self.meta.is_demo_mode
            and getattr(self.meta, "transport", None) is None
        )
        replies_sent: list[dict[str, Any]] = []

        for post in active_posts:
            if len(replies_sent) >= max_replies or self.circuit_breaker.is_open:
                break
            if str(post.fb_post_id).startswith(("ig:", "threads:")):
                continue
            content = self.repo.get_content_item(post.content_id)
            if not content or not content.item_id:
                continue
            product = self.repo.get_product(content.item_id)
            if not product:
                continue

            try:
                comments = self.meta.fetch_post_comments(post.fb_post_id)
            except MetaGraphAPIError as exc:
                logger.error("Failed fetching comments for %s: %s", post.fb_post_id, exc)
                self.circuit_breaker.record_meta_error(exc.error_code or exc.status_code, str(exc))
                continue

            for cmt in comments:
                if len(replies_sent) >= max_replies or self.circuit_breaker.is_open:
                    break
                cmt_id = str(cmt.get("id") or "").strip()
                first_cmt_id = str(post.first_comment_id or "").strip()
                if first_cmt_id and (
                    cmt_id == first_cmt_id
                    or (
                        bool(cmt_id)
                        and cmt_id.rsplit("_", 1)[-1] == first_cmt_id.rsplit("_", 1)[-1]
                    )
                ):
                    continue
                from_id = str((cmt.get("from") or {}).get("id") or "")
                if from_id and from_id == str(self.meta.page_id):
                    continue
                if int(cmt.get("comment_count", 0)) > 0:
                    continue
                msg = str(cmt.get("message", "")).strip()
                if not msg:
                    continue

                sub_ids = ShopeeAffiliateClient.build_five_level_sub_ids(
                    page_key=content.page_id,
                    post_format=content.format,
                    angle=content.angle,
                    content_id=content.content_id,
                    placement="reply_bot",
                )
                origin_url = (
                    product.product_link
                    or product.offer_link
                    or f"https://shopee.vn/product/{product.shop_id}/{product.item_id}"
                )
                reply_short_link = self.shopee.generate_short_link(
                    origin_url=origin_url, sub_ids=sub_ids
                )
                reply_text = self.llm.generate_comment_reply(
                    comment_text=msg,
                    product_name=product.product_name,
                    price_vnd=float(product.price_min),
                    short_link=reply_short_link,
                )
                try:
                    res = self.meta.post_comment(post_id=cmt_id, message=reply_text)
                    self.circuit_breaker.record_success()
                except MetaGraphAPIError as exc:
                    logger.error("Failed auto-replying to comment %s: %s", cmt_id, exc)
                    self.circuit_breaker.record_meta_error(exc.error_code or exc.status_code, str(exc))
                    continue

                replies_sent.append(
                    {
                        "comment_id": cmt["id"],
                        "reply_id": res.get("id"),
                        "fb_post_id": post.fb_post_id,
                        "reply_short_link": reply_short_link,
                    }
                )
                if is_live_network and cooldown_sec > 0 and len(replies_sent) < max_replies:
                    self.sleep_fn(cooldown_sec)

        return replies_sent
