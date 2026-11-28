"""4-Tier Affiliate Brain loader: Knowledge, Skills, Case Bank RAG, and Human-Likeness Rubric."""

from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path
import re
from typing import Any
from zoneinfo import ZoneInfo

import yaml

from src.config import PROJECT_ROOT

_URL_RE = re.compile(r"(https?://\S+|s\.shopee\.vn/\S+|shopee\.vn/\S+)", re.IGNORECASE)
_EMOJI_RE = re.compile(
    "["
    "\U0001F300-\U0001F9FF"
    "\U00002600-\U000027BF"
    "\U0001FA00-\U0001FAFF"
    "]",
    flags=re.UNICODE,
)

DEFAULT_AI_SLOP_PHRASES = [
    "trong thế giới hiện đại",
    "bạn đang tìm kiếm một giải pháp hoàn hảo",
    "hãy cùng khám phá",
    "không thể phủ nhận rằng",
    "siêu phẩm",
    "đỉnh cao",
    "hoàn hảo 100%",
    "đột phá vượt trội",
    "thay đổi cuộc sống của bạn",
]

_HONEST_FLAW_MARKERS = (
    "điểm trừ",
    "nhược điểm",
    "lưu ý",
    "hơi ",
    "chưa ",
    "không hợp",
    "nên cân nhắc",
    "tuy nhiên",
    "nhưng ",
)

_CONCRETE_DETAIL_RE = re.compile(
    r"(\d+[.,]?\d*\s*(k|đ|vnđ|%|w|mah|ml|l|cm|mm|kg|g|giờ|tiếng|phút|giây|ngày|tuần|tháng|năm|sao|lượt))"
    r"|(\d{1,3}(?:[.,]\d{3})+đ)",
    re.IGNORECASE,
)

_HARD_SELL_CTA_PHRASES = (
    "mua ngay kẻo lỡ",
    "click vào link ngay",
    "chốt đơn ngay lập tức",
    "xả kho vỡ nợ",
    "rẻ như cho không",
)


class BrainLoader:
    """Loads 4-tier agent_brain knowledge, retrieves RAG teardown cards, and scores human-likeness."""

    def __init__(self, brain_dir: Path | None = None):
        self.brain_dir = Path(brain_dir) if brain_dir else (PROJECT_ROOT / "agent_brain")
        self._persona_cache: dict[str, Any] | None = None

    def _read_yaml(self, rel_path: str) -> dict[str, Any]:
        path = self.brain_dir / rel_path
        if not path.exists():
            return {}
        with path.open("r", encoding="utf-8") as f:
            return yaml.safe_load(f) or {}

    def _write_yaml(self, rel_path: str, data: dict[str, Any]) -> None:
        path = self.brain_dir / rel_path
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as f:
            yaml.safe_dump(data, f, allow_unicode=True, sort_keys=False)

    def _read_text(self, rel_path: str) -> str:
        path = self.brain_dir / rel_path
        if not path.exists():
            return ""
        return path.read_text(encoding="utf-8").strip()

    def get_persona(self, page_key: str) -> dict[str, Any]:
        if self._persona_cache is None:
            self._persona_cache = self._read_yaml("1_knowledge/persona_profile.yaml")
        personas = self._persona_cache.get("personas", {})
        if page_key in personas:
            return dict(personas[page_key])
        default_key = self._persona_cache.get("default_persona", "pg_giadung01")
        return dict(personas.get(default_key, {
            "persona_name": "Minh Anh — Dân văn phòng thích đồ tiện ích",
            "pronouns": "mình / mọi người",
            "tone": "thân thiện, thực tế, thẳng thắn",
            "sentence_style": "câu ngắn 10-18 chữ, ngắt đoạn thoáng",
            "max_emojis_per_post": 3,
            "banned_phrases": list(DEFAULT_AI_SLOP_PHRASES),
        }))

    def get_banned_ai_phrases(self, page_key: str | None = None) -> list[str]:
        phrases = set(p.lower() for p in DEFAULT_AI_SLOP_PHRASES)
        if page_key:
            persona = self.get_persona(page_key)
            for p in persona.get("banned_phrases", []):
                phrases.add(str(p).lower())
        return sorted(phrases)

    def get_do_not_repeat(self) -> dict[str, Any]:
        return self._read_yaml("4_learned_rules/do_not_repeat.yaml")

    def get_blocked_item_ids(self) -> set[int]:
        data = self.get_do_not_repeat()
        blocked = data.get("blocked_items") or []
        result: set[int] = set()
        for entry in blocked:
            if isinstance(entry, dict) and entry.get("item_id") is not None:
                result.add(int(entry["item_id"]))
            elif isinstance(entry, (int, str)) and str(entry).isdigit():
                result.add(int(entry))
        return result

    def record_blocked_item(self, item_id: int, reason: str) -> None:
        data = self.get_do_not_repeat()
        blocked = list(data.get("blocked_items") or [])
        existing_ids = {
            int(b["item_id"]) for b in blocked if isinstance(b, dict) and b.get("item_id") is not None
        }
        if int(item_id) not in existing_ids:
            now_vn = datetime.now(ZoneInfo("Asia/Ho_Chi_Minh"))
            blocked.append({
                "item_id": int(item_id),
                "reason": reason,
                "recorded_at": now_vn.strftime("%Y-%m-%d"),
            })
            data["blocked_items"] = blocked
            data["last_updated_at"] = now_vn.isoformat()
            self._write_yaml("4_learned_rules/do_not_repeat.yaml", data)

    def retrieve_teardowns(
        self,
        category_id: int | None = None,
        format_type: str | None = None,
        top_k: int = 3,
    ) -> list[dict[str, Any]]:
        """Retrieves top-K structural KOC teardown cards matching category_id & format_type."""
        path = self.brain_dir / "3_case_bank/human_teardowns.jsonl"
        if not path.exists():
            return []

        cards: list[dict[str, Any]] = []
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                cards.append(json.loads(line))
            except json.JSONDecodeError:
                continue

        def _score_card(card: dict[str, Any]) -> tuple[int, str]:
            score = 0
            if category_id is not None and card.get("category_id") == int(category_id):
                score += 3
            if format_type and card.get("format") == format_type:
                score += 2
            return (score, str(card.get("case_id", "")))

        ranked = sorted(cards, key=_score_card, reverse=True)
        return ranked[:top_k]

    def append_winning_post(self, record: dict[str, Any]) -> None:
        """Persists a winning post pattern into 3_case_bank/our_winning_posts.jsonl (deduped by content_id)."""
        path = self.brain_dir / "3_case_bank/our_winning_posts.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        existing_cids: set[str] = set()
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    existing_cids.add(str(json.loads(line).get("content_id", "")))
                except json.JSONDecodeError:
                    continue
        cid = str(record.get("content_id", ""))
        if cid and cid in existing_cids:
            return
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    def build_prompt_context(
        self,
        page_key: str,
        category_id: int | None = None,
        format_type: str = "reel",
    ) -> str:
        """Builds a compact RAG + Persona + Rules context block for LLM copywriting."""
        persona = self.get_persona(page_key)
        teardowns = self.retrieve_teardowns(category_id=category_id, format_type=format_type, top_k=3)
        do_not_repeat = self.get_do_not_repeat()
        banned_patterns = do_not_repeat.get("banned_patterns") or []

        teardown_lines = [
            f"- [{c.get('case_id')}] Hook: {c.get('hook_pattern')} | Tâm lý: {c.get('psychological_trigger')} "
            f"| Nhược điểm thật: {c.get('honest_flaw_mentioned')} | CTA: {c.get('cta_style')}"
            for c in teardowns
        ]

        return (
            f"=== HỒ SƠ PERSONA ===\n"
            f"Nhân vật: {persona.get('persona_name')}\n"
            f"Xưng hô: {persona.get('pronouns')}\n"
            f"Giọng văn: {persona.get('tone')}\n"
            f"Nhịp câu: {persona.get('sentence_style')} | Tối đa {persona.get('max_emojis_per_post', 3)} emoji.\n"
            f"CẤM TUYỆT ĐỐI từ ngữ mùi AI: {', '.join(persona.get('banned_phrases', []))}\n"
            f"TRÁNH LẶP LẠI: {', '.join(str(p) for p in banned_patterns[:5])}\n\n"
            f"=== CÔNG THỨC 70-20-10 ===\n"
            f"70% câu chuyện/nỗi đau đời thường cụ thể -> 20% trải nghiệm thật + 1 nhược điểm nhỏ hợp lý -> 10% dẫn link tinh tế dưới bình luận.\n\n"
            f"=== MẪU TƯ DUY NGƯỜI THẬT (CHỈ HỌC MẠCH TÂM LÝ, KHÔNG COPY CHỮ) ===\n"
            + ("\n".join(teardown_lines) if teardown_lines else "- Chia sẻ tự nhiên như người dùng thật.")
        )

    def score_human_likeness(
        self,
        caption: str,
        page_key: str | None = None,
        is_value_post: bool = False,
    ) -> dict[str, Any]:
        """Evaluates a caption against the 100-point Human-Likeness Rubric (pass >= 80)."""
        text = caption.strip()
        lowered = text.lower()
        feedback_items: list[str] = []

        # 1. Natural Hook (0-25)
        first_para = text.split("\n")[0].strip() if text else ""
        first_lower = first_para.lower()
        hook_score = 25
        if len(first_para) < 20:
            hook_score -= 10
            feedback_items.append("Hook mở đầu quá ngắn, thiếu tình huống đời thực.")
        if any(slop in first_lower for slop in ("trong thế giới", "hãy cùng khám phá", "bạn đang tìm kiếm", "không thể phủ nhận")):
            hook_score -= 15
            feedback_items.append("Hook mở đầu bị sáo rỗng kiểu quảng cáo AI.")
        if not any(ch in first_para for ch in ("?", "!", ":") ) and len(first_para) > 140:
            hook_score -= 5
            feedback_items.append("Câu mở đầu hơi dài, nên ngắt gọn để dừng ngón tay người xem.")
        hook_score = max(0, hook_score)

        # 2. Zero AI-Slop & Natural Rhythm (0-25)
        banned_phrases = self.get_banned_ai_phrases(page_key)
        found_slop = [p for p in banned_phrases if p in lowered]
        slop_score = 25
        if found_slop:
            slop_score = max(0, 25 - 12 * len(found_slop))
            feedback_items.append(f"Dính từ khóa văn mẫu AI: {', '.join(found_slop[:3])}.")
        # Penalize robotic 5-bullet brochure lists
        bullet_lines = sum(1 for line in text.splitlines() if re.match(r"^\s*([-*•]|\d+\.)\s+", line))
        if bullet_lines >= 5:
            slop_score = max(0, slop_score - 10)
            feedback_items.append("Bố cục liệt kê quá nhiều gạch đầu dòng giống tờ rơi.")

        # 3. Authenticity & Honest Flaw / Concrete Detail (0-20)
        auth_score = 0
        has_concrete = bool(_CONCRETE_DETAIL_RE.search(text))
        has_flaw = any(marker in lowered for marker in _HONEST_FLAW_MARKERS)
        if has_concrete:
            auth_score += 10
        else:
            feedback_items.append("Thiếu chi tiết định lượng cụ thể (giá, thời gian dùng, thông số).")
        if has_flaw or is_value_post:
            auth_score += 10
        else:
            feedback_items.append("Thiếu 1 nhược điểm nhỏ/lưu ý khách quan để tăng độ tin cậy.")

        # 4. Persona & Mobile Readability (0-15)
        persona = self.get_persona(page_key or "pg_giadung01")
        max_emojis = int(persona.get("max_emojis_per_post", 3))
        emoji_count = len(_EMOJI_RE.findall(text))
        persona_score = 15
        if emoji_count > max_emojis:
            persona_score -= 8
            feedback_items.append(f"Dùng {emoji_count} emoji vượt giới hạn ({max_emojis}).")
        paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
        if len(paragraphs) < 2 and len(text) > 180:
            persona_score -= 5
            feedback_items.append("Đoạn văn dính liền, cần ngắt đoạn thoáng dễ đọc trên điện thoại.")
        if not any(w in lowered for w in ("mình", "mọi người", "anh em", "bạn", "nhà mình")):
            persona_score -= 4
            feedback_items.append("Thiếu đại từ xưng hô gần gũi theo Persona.")
        persona_score = max(0, persona_score)

        # 5. Subtle & Compliant CTA (0-15)
        cta_score = 15
        if _URL_RE.search(text):
            cta_score = 0
            feedback_items.append("Chèn link URL trực tiếp vào caption.")
        elif any(p in lowered for p in _HARD_SELL_CTA_PHRASES):
            cta_score -= 10
            feedback_items.append("CTA mang tính giục mua phản cảm.")
        elif not is_value_post and not any(k in lowered for k in ("bình luận", "comment", "ghim", "dưới bài")):
            cta_score -= 5
            feedback_items.append("Chưa điều hướng tinh tế người xem xuống bình luận đầu tiên.")
        cta_score = max(0, cta_score)

        total_score = hook_score + slop_score + auth_score + persona_score + cta_score
        return {
            "total_score": total_score,
            "passed": total_score >= 80,
            "breakdown": {
                "hook": hook_score,
                "anti_ai_slop": slop_score,
                "authenticity": auth_score,
                "persona_readability": persona_score,
                "subtle_cta": cta_score,
            },
            "feedback": " | ".join(feedback_items) if feedback_items else "Đạt chuẩn người thật.",
        }
