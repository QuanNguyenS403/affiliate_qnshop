"""Weekly Reflection Engine (Sunday 03:00 AM self-learning loop)."""

from __future__ import annotations

from datetime import datetime
import json
import logging
import re
from typing import Any
from zoneinfo import ZoneInfo

from src.brain.brain_loader import BrainLoader
from src.db.repository import AffiliateRepository
from src.integrations.llm_client import LLMClient

logger = logging.getLogger(__name__)


class WeeklyReflectionEngine:
    """Analyzes Top 5 highest-EPC posts & Bottom 5 0-order posts to update 4_learned_rules/."""

    def __init__(
        self,
        repository: AffiliateRepository,
        brain_loader: BrainLoader | None = None,
        llm_client: LLMClient | None = None,
    ):
        self.repo = repository
        self.brain = brain_loader or BrainLoader()
        self.llm = llm_client

    def run_weekly_reflection(self, days: int = 7) -> dict[str, Any]:
        records = self.repo.get_performance_records_for_optimization(days=days)
        if not records:
            return {
                "status": "skipped_no_data",
                "top_winners": 0,
                "zero_order_losers": 0,
            }

        winners = sorted(
            [r for r in records if float(r.get("net_commission_vnd", 0.0)) > 0],
            key=lambda r: float(r.get("epc_vnd", 0.0)),
            reverse=True,
        )[:5]
        losers = sorted(
            [r for r in records if int(r.get("shopee_orders", 0)) == 0 and int(r.get("shopee_clicks", 0)) > 0],
            key=lambda r: int(r.get("shopee_clicks", 0)),
            reverse=True,
        )[:5]

        reflection_md, new_avoid_angles = self._synthesize_reflection(winners, losers)

        reflections_path = self.brain.brain_dir / "4_learned_rules/weekly_reflections.md"
        reflections_path.parent.mkdir(parents=True, exist_ok=True)
        existing = reflections_path.read_text(encoding="utf-8") if reflections_path.exists() else ""
        now_vn = datetime.now(ZoneInfo("Asia/Ho_Chi_Minh"))
        date_label = now_vn.strftime("%Y-%m-%d")
        section = f"\n\n## Tuần {date_label}\n{reflection_md.strip()}\n"
        reflections_path.write_text(existing.rstrip() + section, encoding="utf-8")

        if new_avoid_angles:
            dnr = self.brain.get_do_not_repeat()
            existing_angles = list(dnr.get("low_performing_angles") or [])
            for a in new_avoid_angles:
                if a not in existing_angles:
                    existing_angles.append(a)
            dnr["low_performing_angles"] = existing_angles
            dnr["last_updated_at"] = now_vn.isoformat()
            self.brain._write_yaml("4_learned_rules/do_not_repeat.yaml", dnr)

        logger.info(
            "Weekly Reflection completed: %d winners, %d losers analyzed.",
            len(winners),
            len(losers),
        )
        return {
            "status": "updated",
            "top_winners": len(winners),
            "zero_order_losers": len(losers),
            "new_avoid_angles": new_avoid_angles,
        }

    def _synthesize_reflection(
        self,
        winners: list[dict[str, Any]],
        losers: list[dict[str, Any]],
    ) -> tuple[str, list[str]]:
        if self.llm and self.llm.has_live_api_key:
            try:
                prompt = (
                    "Bạn là chuyên gia phân tích tăng trưởng Shopee Affiliate. "
                    f"Dựa trên Top bài thắng: {json.dumps(winners, ensure_ascii=False)} "
                    f"và Top bài nhiều click nhưng 0 đơn: {json.dumps(losers, ensure_ascii=False)}. "
                    "Hãy thực hiện 3 việc ngắn gọn dạng quy tắc hành động:\n"
                    "1. Chỉ ra 3 yếu tố chung giúp nhóm bài thắng chốt đơn tốt.\n"
                    "2. Chỉ ra 3 sai lầm lặp lại ở nhóm bài thua.\n"
                    "3. Đề xuất 3 góc nội dung mới cho tuần tới."
                )
                text = self.llm.generate_raw_text(prompt)
                if text:
                    return text, []
            except Exception as exc:
                sanitized = re.sub(r"([?&]key=)[^&\s]+", r"\1REDACTED", str(exc))
                logger.warning("Gemini weekly reflection fallback used: %s", sanitized)

        win_angles = sorted({str(w.get("angle", "review")) for w in winners})
        win_formats = sorted({str(w.get("format", "reel")) for w in winners})
        lose_angles = sorted({str(l.get("angle", "")) for l in losers if l.get("angle") and l.get("angle") not in win_angles})

        lines = [
            f"- **Nhóm bài thắng ({len(winners)} bài)**: Góc hiệu quả nhất: `{', '.join(win_angles) or 'chưa đủ dữ liệu'}`; định dạng chủ lực: `{', '.join(win_formats) or 'reel'}`.",
            f"- **Nhóm bài 0 đơn ({len(losers)} bài)**: Cần rà soát lại giá/mã giảm giá Shopee trước khi đăng; góc kém hiệu quả: `{', '.join(lose_angles) or 'không có'}`.",
            "- **Hành động tuần tới**: Nhân bản 2–3 biến thể góc `compare` và `comment_qa` cho các sản phẩm đang có EPC dương; giữ tỷ lệ 70% sản phẩm giá 79k–399k.",
        ]
        return "\n".join(lines), lose_angles
