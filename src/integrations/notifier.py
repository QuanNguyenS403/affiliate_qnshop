"""Telegram Notifier for HITL approval requests (with inline Approve/Reject buttons), daily reports, and Circuit Breaker alerts."""

from __future__ import annotations

import logging
import re
from typing import Any

import httpx

logger = logging.getLogger(__name__)


def _redact_bot_token(text: str) -> str:
    return re.sub(r"bot[^/\s]+/", "bot<REDACTED>/", text)


class Notifier:
    """Sends alerts, interactive HITL inline-button previews, and daily reports via Telegram Bot API."""

    def __init__(
        self,
        bot_token: str = "",
        chat_id: str = "",
        timeout: float = 15.0,
        transport: httpx.BaseTransport | None = None,
    ):
        self.bot_token = bot_token
        self.chat_id = chat_id
        self.timeout = timeout
        self.transport = transport
        self._last_update_offset: int = 0

    @property
    def is_configured(self) -> bool:
        return (
            bool(self.bot_token)
            and bool(self.chat_id)
            and self.bot_token not in ("your_telegram_bot_token", "demo_token")
            and self.chat_id not in ("your_telegram_chat_id", "demo_chat")
        )

    def send_telegram_message(
        self, text: str, reply_markup: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        if not self.is_configured:
            logger.info("[Notifier Dry-Run] Telegram message:\n%s", text)
            return {"ok": True, "dry_run": True, "text": text, "reply_markup": reply_markup}

        url = f"https://api.telegram.org/bot{self.bot_token}/sendMessage"
        payload: dict[str, Any] = {
            "chat_id": self.chat_id,
            "text": text,
            "disable_web_page_preview": False,
        }
        if reply_markup:
            payload["reply_markup"] = reply_markup

        try:
            with httpx.Client(timeout=self.timeout, transport=self.transport) as client:
                resp = client.post(url, json=payload)
                resp.raise_for_status()
                return resp.json()
        except httpx.HTTPError as exc:
            logger.warning("Telegram sendMessage failed (%s): %s", type(exc).__name__, _redact_bot_token(str(exc)))
            return {"ok": False, "error": _redact_bot_token(str(exc))}

    def send_circuit_breaker_alert(self, reason: str, details: dict[str, Any]) -> dict[str, Any]:
        msg = (
            "🚨 [CIRCUIT BREAKER TRIGGERED — PAUSED] 🚨\n"
            f"Lý do ngắt khẩn cấp: {reason}\n"
            f"Chi tiết: {details}\n"
            "Toàn bộ lịch xuất bản đã được chuyển sang trạng thái PAUSED để bảo vệ Facebook Page."
        )
        return self.send_telegram_message(msg)

    def send_hitl_approval_request(self, content_item: dict[str, Any]) -> dict[str, Any]:
        cid = str(content_item.get("content_id"))
        msg = (
            "📝 [HITL PREVIEW — CẦN PHÊ DUYỆT]\n"
            f"• Mã nội dung (subId4): {cid}\n"
            f"• Page: {content_item.get('page_id')} | Định dạng: {content_item.get('format')} | Góc: {content_item.get('angle')}\n"
            f"• Link rút gọn: {content_item.get('short_link')}\n"
            f"• Media: {content_item.get('media_paths')}\n\n"
            f"--- CAPTION ---\n{content_item.get('caption')}\n\n"
            f"--- FIRST COMMENT ---\n{content_item.get('first_comment_text')}\n\n"
            f"💡 Lệnh duyệt nhanh: /approve {cid} hoặc /reject {cid}"
        )
        inline_keyboard = {
            "inline_keyboard": [
                [
                    {"text": "✅ Approve (Duyệt đăng)", "callback_data": f"approve:{cid}"},
                    {"text": "❌ Reject (Từ chối)", "callback_data": f"reject:{cid}"},
                ]
            ]
        }
        return self.send_telegram_message(msg, reply_markup=inline_keyboard)

    def poll_hitl_updates(self, repository: Any) -> list[dict[str, str]]:
        """Polls Telegram getUpdates for Approve/Reject button clicks or /approve <cid> commands."""
        if not self.is_configured:
            return []

        url = f"https://api.telegram.org/bot{self.bot_token}/getUpdates"
        params: dict[str, Any] = {"timeout": 1}
        if self._last_update_offset > 0:
            params["offset"] = self._last_update_offset

        decisions: list[dict[str, str]] = []
        try:
            with httpx.Client(timeout=self.timeout, transport=self.transport) as client:
                resp = client.get(url, params=params)
                if resp.status_code != 200:
                    logger.warning("Telegram getUpdates returned HTTP %d", resp.status_code)
                    return []
                updates = resp.json().get("result", [])
        except httpx.HTTPError as exc:
            logger.warning("Telegram getUpdates failed (%s): %s", type(exc).__name__, _redact_bot_token(str(exc)))
            return []

        for upd in updates:
            self._last_update_offset = int(upd["update_id"]) + 1
            action: str | None = None
            cid: str | None = None

            if "callback_query" in upd:
                data = str(upd["callback_query"].get("data", ""))
                if ":" in data:
                    action, cid = data.split(":", 1)
            elif "message" in upd:
                text = str(upd["message"].get("text", "")).strip()
                parts = text.split()
                if len(parts) == 2 and parts[0].lower() in ("/approve", "/reject"):
                    action = parts[0].lstrip("/").lower()
                    cid = parts[1].strip()

            if action in ("approve", "reject") and cid:
                new_status = "APPROVED" if action == "approve" else "REJECTED"
                updated = repository.update_compliance_status(
                    cid, new_status, notes=f"HITL Telegram decision: {new_status}"
                )
                if updated:
                    decisions.append({"content_id": cid, "status": new_status})
                    self.send_telegram_message(
                        f"✅ Đã cập nhật trạng thái {cid} -> {new_status}"
                    )
        return decisions

    def send_daily_summary_report(self, summary: dict[str, Any]) -> dict[str, Any]:
        msg = (
            "📊 [BÁO CÁO TỔNG KẾT NGÀY — SHOPEE x FACEBOOK AI AFFILIATE]\n"
            f"• Số sản phẩm đã quét đạt chuẩn: {summary.get('products_qualified', 0)}\n"
            f"• Số bài đã xuất bản: {summary.get('posts_published', 0)}\n"
            f"• Tổng lượt tiếp cận (Reach): {summary.get('total_reach', 0):,}\n"
            f"• Tổng lượt click Shopee: {summary.get('shopee_clicks', 0):,}\n"
            f"• Tổng đơn hàng phát sinh: {summary.get('shopee_orders', 0)}\n"
            f"• Hoa hồng thực nhận (Net Commission): {summary.get('net_commission_vnd', 0):,.0f} VNĐ\n"
            f"• EPC trung bình: {summary.get('avg_epc_vnd', 0):,.0f} VNĐ/click\n"
        )
        return self.send_telegram_message(msg)
