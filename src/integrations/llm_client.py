"""LLM & Embedding wrapper for Vietnamese content generation, compliance review, and Cosine Similarity."""

from __future__ import annotations

from collections import Counter
import hashlib
import json
import logging
import math
import random
import re
import time
from typing import Any, Callable

import httpx

logger = logging.getLogger(__name__)

_RETRYABLE_STATUS_CODES = frozenset({429, 500, 502, 503, 504})

_VALUE_FALLBACK_TEMPLATES: list[dict[str, Any]] = [
    {
        "caption": (
            "Tối về mệt chỉ muốn nghỉ sớm mà nhìn góc nhà bừa bộn lại thấy ngán?\n\n"
            "Mình vừa rút gọn quy trình dọn dẹp còn 15 phút mỗi tối nhờ đổi 2 thói quen nhỏ. "
            "Đầu tiên là chia đồ theo tần suất dùng hằng ngày, món nào 1 tuần không đụng thì cất gọn vào hộp.\n\n"
            "Thứ hai là chọn đồ dễ tháo rửa trong 30 giây, chứ đồ xịn mà rửa cực thì vài bữa cũng bỏ xó. "
            "Nhược điểm duy nhất là 2 ngày đầu hơi mất công sắp xếp lại một chút.\n\n"
            "Mọi người ở nhà thường mất bao lâu để dọn gọn góc bàn hay góc bếp mỗi tối?"
        ),
        "pros": [
            "Tiết kiệm còn khoảng 15 phút dọn mỗi tối",
            "Áp dụng được ngay cho phòng trọ lẫn nhà phố",
            "Giảm cảm giác ngợp khi về nhà muộn",
        ],
        "cons": [
            "2 ngày đầu hơi mất công phân loại đồ cũ",
            "Cần duy trì thói quen cất đồ đúng vị trí",
        ],
        "script_lines": [
            "Mẹo dọn gọn góc nhà chỉ trong 15 phút mỗi tối!",
            "Chia đồ theo tần suất dùng trong 1 tuần",
            "Ưu tiên đồ dễ tháo rửa trong 30 giây",
            "Bạn mất bao lâu để dọn góc bàn mỗi tối?",
        ],
    },
    {
        "caption": (
            "Tháng nào tiền điện cũng nhảy vọt dù nhà mình đi làm cả ngày tối mới bật máy lạnh?\n\n"
            "Mình vừa thử chỉnh lại 3 thói quen nhỏ trong 2 tuần qua và hóa đơn giảm hẳn khoảng 18%. "
            "Đầu tiên là để điều hòa mức 26-27 độ kết hợp quạt gió thoảng nhẹ thay vì hạ xuống 20 độ ngay từ đầu.\n\n"
            "Thứ hai là vệ sinh lưới lọc bụi mỗi 2 tuần một lần, mất tầm 10 phút nhưng máy chạy êm và mát nhanh hơn hẳn. "
            "Lưu ý nhỏ là nếu phòng có nắng chiếu trực tiếp buổi chiều thì vẫn nên kéo rèm dày trước khi ra ngoài.\n\n"
            "Ở nhà mọi người thường kết hợp cách nào để phòng mát nhanh mà không tốn điện?"
        ),
        "pros": [
            "Giảm tải cho máy nén và tiết kiệm khoảng 18% điện",
            "Chỉ tốn 10 phút vệ sinh lưới lọc mỗi 2 tuần",
            "Không khí lưu thông đều, dễ ngủ hơn ban đêm",
        ],
        "cons": [
            "Phòng hướng Tây nắng gắt vẫn cần thêm rèm chắn nhiệt",
            "Cần nhớ lịch xịt rửa lưới lọc định kỳ",
        ],
        "script_lines": [
            "3 thói quen giúp giảm 18% tiền điện điều hòa mỗi tháng!",
            "Giữ mức 26-27 độ kết hợp quạt gió nhẹ",
            "Rửa lưới lọc bụi 10 phút mỗi 2 tuần",
            "Nhà bạn đang bật điều hòa bao nhiêu độ?",
        ],
    },
    {
        "caption": (
            "Ngồi làm việc tại nhà tầm 2 tiếng là thấy mỏi vai gáy, nhìn xuống bàn thì dây sạc rối tung?\n\n"
            "Mình từng bị tình trạng này suốt cả tháng cho tới khi áp dụng quy tắc sắp xếp 3 vùng trong 20 phút. "
            "Vùng giữa chỉ giữ đúng màn hình ngang tầm mắt và bàn phím, còn toàn bộ ổ cắm mình gom gọn ra mép sau.\n\n"
            "Cứ mỗi 45 phút ngồi máy thì đứng dậy vươn vai khoảng 2 phút cho đỡ cứng cổ. "
            "Điểm trừ nhẹ là tuần đầu chưa quen tay nên đôi lúc vẫn tiện tay đặt ly nước sát ổ điện.\n\n"
            "Mọi người thường mất bao lâu để dọn lại góc bàn làm việc sau một tuần bận rộn?"
        ),
        "pros": [
            "Giảm mỏi cổ vai gáy khi làm việc 2-4 tiếng liên tục",
            "Chỉ mất 20 phút chia lại 3 vùng trên mặt bàn",
            "Nhắc nghỉ ngắn 2 phút mỗi 45 phút tập trung",
        ],
        "cons": [
            "Tuần đầu dễ quên thói quen đặt đồ đúng vùng",
            "Cần chú ý để ly nước xa khu vực dây nguồn",
        ],
        "script_lines": [
            "Mẹo chia 3 vùng góc làm việc trong 20 phút cho đỡ mỏi cổ!",
            "Đưa màn hình ngang tầm mắt và gom dây ra sau",
            "Đứng dậy giãn cơ 2 phút sau mỗi 45 phút ngồi",
            "Góc bàn nhà bạn đang gọn hay vẫn rối dây?",
        ],
    },
    {
        "caption": (
            "Đặt đồ gia dụng online đôi khi nhìn ảnh rất ưng nhưng nhận về lại mỏng nhẹ hơn tưởng tượng?\n\n"
            "Sau vài lần tự rút kinh nghiệm, mình luôn check kỹ 3 thông số trước khi bấm đặt món bất kỳ. "
            "Thứ nhất là xem kỹ ảnh thật do người mua trước chụp ở mục đánh giá 3-4 sao, vì nhóm này nhận xét khá công tâm sau 1 tuần dùng.\n\n"
            "Thứ hai là đọc phần công suất thực tế và trọng lượng tính bằng gam hoặc kg thay vì chỉ nhìn ảnh mẫu. "
            "Hơi mất thêm khoảng 5 phút soi kỹ một chút, nhưng đổi lại ít khi bị cảnh mua về rồi cất xó.\n\n"
            "Khi xem đánh giá mua đồ online, mọi người hay đọc nhận xét 5 sao hay lướt xem phản hồi 3 sao trước?"
        ),
        "pros": [
            "Tránh mua nhầm hàng mỏng nhẹ so với ảnh quảng cáo",
            "Chỉ tốn thêm 5 phút đọc đánh giá 3-4 sao có ảnh thật",
            "Kiểm tra được công suất và trọng lượng thực tế",
        ],
        "cons": [
            "Mất thêm vài phút đối chiếu thông số trước khi chọn",
            "Một số món mới mở bán chưa có nhiều ảnh phản hồi",
        ],
        "script_lines": [
            "3 mẹo soi thông số trong 5 phút trước khi mua đồ online!",
            "Đọc kỹ nhận xét 3-4 sao có ảnh chụp thật",
            "Đối chiếu công suất và trọng lượng thay vì chỉ nhìn ảnh",
            "Bạn hay xem đánh giá mấy sao trước tiên?",
        ],
    },
]


def _sanitize_error_text(text: str) -> str:
    return re.sub(r"([?&]key=)[^&\s]+", r"\1REDACTED", text)


def _tokenize_vi(text: str) -> list[str]:
    """Tokenizes Vietnamese text into unigrams and character 3-grams for semantic/lexical similarity."""
    lowered = re.sub(r"\s+", " ", text.lower().strip())
    words = re.findall(r"[\wàáảãạăắằẳẵặâấầẩẫậèéẻẽẹêếềểễệìíỉĩịòóỏõọôốồổỗộơớờởỡợùúủũụưứừửữựỳýỷỹỵđ]+", lowered)
    bigrams = [f"{words[i]}_{words[i + 1]}" for i in range(len(words) - 1)]
    return words + bigrams


def cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    """Computes cosine similarity between two numeric vectors."""
    if not vec_a or not vec_b or len(vec_a) != len(vec_b):
        return 0.0
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return round(dot / (norm_a * norm_b), 4)


def text_cosine_similarity(text_a: str, text_b: str) -> float:
    """Computes cosine similarity directly over Vietnamese unigram+bigram term vectors."""
    tokens_a = _tokenize_vi(text_a)
    tokens_b = _tokenize_vi(text_b)
    if not tokens_a or not tokens_b:
        return 0.0
    counts_a = Counter(tokens_a)
    counts_b = Counter(tokens_b)
    vocab = sorted(set(counts_a.keys()) | set(counts_b.keys()))
    vec_a = [float(counts_a[w]) for w in vocab]
    vec_b = [float(counts_b[w]) for w in vocab]
    return cosine_similarity(vec_a, vec_b)


class LLMClient:
    """Wrapper for Gemini API / LLM text generation and vector embeddings with deterministic fallback."""

    def __init__(
        self,
        provider: str = "gemini",
        api_key: str = "",
        model: str = "gemini-2.5-pro",
        timeout: float = 25.0,
        transport: httpx.BaseTransport | None = None,
        brain_loader: Any | None = None,
        max_retries: int = 3,
        sleep_fn: Callable[[float], None] = time.sleep,
    ):
        self.provider = provider
        self.api_key = api_key
        self.model = model
        self.timeout = timeout
        self.transport = transport
        self._brain = brain_loader
        self.max_retries = max(0, int(max_retries))
        self.sleep_fn = sleep_fn

    @property
    def brain(self) -> Any:
        if self._brain is None:
            from src.brain.brain_loader import BrainLoader
            self._brain = BrainLoader()
        return self._brain

    @property
    def has_live_api_key(self) -> bool:
        return bool(self.api_key) and self.api_key not in ("your_llm_api_key", "demo_key")

    def get_embedding(self, text: str, dim: int = 128) -> list[float]:
        """Generates a fixed-dimension normalized embedding vector for a Vietnamese text."""
        vec = [0.0] * dim
        for token in _tokenize_vi(text):
            digest = hashlib.md5(token.encode("utf-8")).digest()
            idx = int.from_bytes(digest[:2], "big") % dim
            sign = 1.0 if (digest[2] % 2 == 0) else -1.0
            vec[idx] += sign
        norm = math.sqrt(sum(x * x for x in vec))
        if norm > 0:
            vec = [round(x / norm, 6) for x in vec]
        return vec

    def max_similarity_against_corpus(self, candidate: str, corpus: list[str]) -> float:
        """Returns the maximum Cosine Similarity of `candidate` against a list of recent captions."""
        if not corpus:
            return 0.0
        cand_emb = self.get_embedding(candidate)
        max_sim = 0.0
        for past in corpus:
            lexical_sim = text_cosine_similarity(candidate, past)
            emb_sim = cosine_similarity(cand_emb, self.get_embedding(past))
            sim = max(lexical_sim, emb_sim)
            if sim > max_sim:
                max_sim = sim
        return round(max_sim, 4)

    def generate_content_draft(
        self,
        product: dict[str, Any],
        page_cfg: dict[str, Any],
        angle: str,
        format_type: str,
        short_link: str,
        is_value_post: bool = False,
        rewrite_attempt: int = 0,
        feedback: str | None = None,
    ) -> dict[str, Any]:
        """Produces original Vietnamese caption (no external link), script lines, pros/cons, and first comment."""
        product_name = str(product.get("product_name", "Sản phẩm gia dụng thông minh"))
        price_min = int(float(product.get("price_min", 299000)))
        discount = int(product.get("discount_rate", 20))
        rating = float(product.get("rating_star", 4.85))
        sales = int(product.get("sales_count", 500))
        shop_name = str(product.get("shop_name", "Shop Chính Hãng"))
        price_str = f"{price_min:,}".replace(",", ".") + "đ"

        if self.has_live_api_key:
            try:
                return self._call_gemini_for_draft(
                    product, page_cfg, angle, format_type, short_link, is_value_post, rewrite_attempt, feedback
                )
            except Exception as exc:
                logger.warning(
                    "Gemini draft generation failed (%s: %s); falling back to local template copy.",
                    type(exc).__name__,
                    _sanitize_error_text(str(exc)),
                )

        # Built-in natural Vietnamese copywriting engine (70-20-10 + Persona + Honest Flaw, zero AI slop)
        page_key = str(page_cfg.get("page_key", "pg_giadung01"))
        variant_tags = [
            "dùng thật 2 tuần",
            "test kỹ trước khi chốt",
            "kinh nghiệm tự mua dùng",
        ]
        variant_note = variant_tags[rewrite_attempt % len(variant_tags)]

        if is_value_post or angle == "value":
            topic = str(product.get("topic") or "")
            category_id = str(product.get("category_id") or "")
            seed_input = f"{product_name}:{topic}:{page_key}:{format_type}:{category_id}"
            topic_seed = int.from_bytes(
                hashlib.sha256(seed_input.encode("utf-8")).digest()[:4], "big"
            )
            tpl = _VALUE_FALLBACK_TEMPLATES[(topic_seed + rewrite_attempt) % len(_VALUE_FALLBACK_TEMPLATES)]
            return {
                "caption": tpl["caption"],
                "first_comment_text": "Cảm ơn mọi người đã ghé đọc chia sẻ nhỏ hôm nay của mình nhé!",
                "pros": list(tpl["pros"]),
                "cons": list(tpl["cons"]),
                "script_lines": list(tpl["script_lines"]),
            }

        if angle == "painpoint":
            caption = (
                f"Đi làm về mệt rã rời mà vẫn phải loay hoay dọn dẹp mất cả 45 phút, nhiều lúc bực thật sự ({variant_note})?\n\n"
                f"Đợt rồi mình chuyển sang dùng {product_name} của {shop_name} vì thấy {sales}+ lượt mua và {rating}/5 sao. "
                f"Cảm giác rõ nhất là thao tác gọn nhẹ hẳn, tiết kiệm được kha khá thời gian buổi tối.\n\n"
                f"Điểm trừ nhỏ là nên đọc kỹ hướng dẫn lần đầu để dùng đúng cách và bền hơn, bù lại tầm giá {price_str} (đang giảm {discount}%) thì quá ổn.\n\n"
                f"Ai hay bị cảnh tương tự thì ngó thử xem, link gian hàng chính hãng mình để dưới bình luận cho gọn bài nhé."
            )
        elif angle == "compare":
            caption = (
                f"Đặt lên bàn cân {product_name} tầm giá {price_str}: Có đáng tiền hơn mấy mẫu giá rẻ trôi nổi không ({variant_note})?\n\n"
                f"Mình check kỹ mẫu từ {shop_name} với {sales} lượt bán thực tế ({rating}/5 sao). "
                f"Phần hoàn thiện chắc tay hơn hẳn mấy loại rẻ tiền, dùng hằng ngày không bị ọp ẹp.\n\n"
                f"Nhược điểm nhẹ là ít lựa chọn màu sắc, nhưng mức {price_str} sau giảm {discount}% thì hiệu năng trên giá thành rất hợp lý.\n\n"
                f"Mình có ghim link gian hàng chính hãng ở bình luận đầu tiên để mọi người tự so giá nhé."
            )
        elif angle == "deal":
            caption = (
                f"Ai đang để sẵn {product_name} trong giỏ hàng thì tối nay canh săn nhé ({variant_note})!\n\n"
                f"Mình thấy {shop_name} vừa hạ {discount}% còn khoảng {price_str}, mẫu này đã có {sales}+ đơn và giữ mức {rating}/5 sao. "
                f"Dùng thực tế khá ổn áp cho nhu cầu hằng ngày, lại có bảo hành chính hãng.\n\n"
                f"Lưu ý nhỏ là khung giờ tung mã giảm giá thường hết khá nhanh nếu chậm tay.\n\n"
                f"Chỗ đặt hàng chính hãng mình ghim sẵn ở bình luận đầu tiên bên dưới cho mọi người tiện bấm nhé."
            )
        else:  # review
            caption = (
                f"Đừng vội đặt {product_name} nếu bạn chưa nghe 1 điểm trừ nhỏ này ({variant_note})!\n\n"
                f"Sau khi dùng mẫu của {shop_name} ({rating}/5 sao trên {sales} đơn), mình thấy phần hiệu năng hoàn toàn xứng với tầm giá {price_str} (đang giảm {discount}%). "
                f"Thao tác nhanh, gọn, hợp với người bận rộn.\n\n"
                f"Điểm trừ nhẹ là hộp đóng gói tiêu chuẩn đôi khi hơi móp lúc vận chuyển, nhưng máy bên trong vẫn nguyên vẹn và chạy êm.\n\n"
                f"Link shop chính hãng mình để dưới phần bình luận đầu tiên cho bạn nào cần tham khảo thêm nha."
            )

        if not is_value_post and angle != "value":
            template = page_cfg.get(
                "first_comment_template",
                "Link sản phẩm chính hãng mình để ở đây nhé: {short_link}",
            )
            first_comment = template.format(short_link=short_link)

        pros = [
            f"Chính hãng từ {shop_name} ({rating}/5 sao)",
            f"Đã kiểm chứng bởi {sales}+ lượt mua",
            f"Giá hợp lý {price_str} (ưu đãi {discount}%)",
        ]
        cons = [
            "Cần đọc kỹ hướng dẫn trước khi dùng lần đầu",
            "Màu sắc/phân loại hot đôi khi hết sớm",
        ]
        # Skill 03: 4-beat Reels script (0-3s Hook -> 3-18s Demo -> 18-26s Honest Catch -> 26-35s Soft CTA)
        script_lines = [
            f"Đừng mua {product_name[:30]} nếu chưa biết điểm này!",
            f"Test thực tế: {rating}/5 sao từ {sales}+ người mua",
            f"Điểm trừ nhỏ nhưng giá chỉ {price_str} (-{discount}%)",
            "Ghim link Mall chính hãng ở bình luận đầu tiên!",
        ]

        return {
            "caption": caption,
            "first_comment_text": first_comment,
            "pros": pros,
            "cons": cons,
            "script_lines": script_lines,
        }

    def _post_with_retry(
        self,
        url: str,
        json_payload: dict[str, Any],
        max_retries: int | None = None,
        sleep_fn: Callable[[float], None] | None = None,
    ) -> dict[str, Any]:
        retries = self.max_retries if max_retries is None else max(0, int(max_retries))
        sleeper = sleep_fn or self.sleep_fn
        headers = {"x-goog-api-key": self.api_key}
        last_exc: Exception | None = None

        with httpx.Client(timeout=self.timeout, transport=self.transport) as client:
            for attempt in range(retries + 1):
                try:
                    resp = client.post(url, headers=headers, json=json_payload)
                except (httpx.TimeoutException, httpx.TransportError) as exc:
                    last_exc = exc
                    if attempt >= retries:
                        raise
                    delay = round(1.0 * (2 ** attempt) + random.uniform(0.0, 0.4), 3)
                    logger.warning(
                        "Gemini request %s failed (%s), retrying %d/%d in %.2fs",
                        url,
                        type(exc).__name__,
                        attempt + 1,
                        retries,
                        delay,
                    )
                    sleeper(delay)
                    continue

                if resp.status_code in _RETRYABLE_STATUS_CODES:
                    retry_after_raw = resp.headers.get("Retry-After")
                    delay: float | None = None
                    if retry_after_raw is not None:
                        try:
                            delay = max(0.0, float(retry_after_raw.strip()))
                        except ValueError:
                            delay = None
                    if delay is None:
                        delay = round(1.0 * (2 ** attempt) + random.uniform(0.0, 0.4), 3)

                    if attempt < retries:
                        logger.warning(
                            "Gemini API returned HTTP %d on %s, retrying %d/%d in %.2fs",
                            resp.status_code,
                            url,
                            attempt + 1,
                            retries,
                            delay,
                        )
                        sleeper(delay)
                        continue
                    resp.raise_for_status()

                resp.raise_for_status()
                return resp.json()

        if last_exc is not None:
            raise last_exc
        raise RuntimeError("Gemini request failed without response")

    @staticmethod
    def _parse_draft_json(text: str) -> dict[str, Any]:
        cleaned = str(text or "").strip()
        if cleaned.startswith("```"):
            cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
            cleaned = re.sub(r"\s*```$", "", cleaned)
            cleaned = cleaned.strip()
        parsed = json.loads(cleaned)
        if not isinstance(parsed, dict):
            raise ValueError("Gemini draft response JSON must be an object")
        caption = parsed.get("caption")
        if not isinstance(caption, str) or not caption.strip():
            raise ValueError("Gemini draft JSON missing valid 'caption' string")
        for list_key in ("pros", "cons", "script_lines"):
            val = parsed.get(list_key)
            if not isinstance(val, list):
                raise ValueError(f"Gemini draft JSON missing valid '{list_key}' list")
            parsed[list_key] = [str(item) for item in val]
        parsed["caption"] = caption.strip()
        return parsed

    def _call_gemini_for_draft(
        self,
        product: dict[str, Any],
        page_cfg: dict[str, Any],
        angle: str,
        format_type: str,
        short_link: str,
        is_value_post: bool,
        rewrite_attempt: int,
        feedback: str | None,
    ) -> dict[str, Any]:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent"
        page_key = str(page_cfg.get("page_key", "pg_giadung01"))
        cat_id = product.get("category_id")
        brain_ctx = self.brain.build_prompt_context(
            page_key=page_key,
            category_id=int(cat_id) if cat_id is not None else None,
            format_type=format_type,
        )
        pure_value = bool(is_value_post or angle == "value")
        if pure_value:
            audience_hint = str(page_cfg.get("target_audience") or "gia đình & dân văn phòng Việt Nam")
            prompt = (
                f"{brain_ctx}\n\n"
                f"=== NHIỆM VỤ ===\n"
                f"Bạn là nhân vật của Facebook Page '{page_cfg.get('name')}'. "
                f"Viết bài CHIA SẺ GIÁ TRỊ THUẦN TÚY (VALUE POST) định dạng {format_type} hướng đến: {audience_hint}.\n"
                f"YÊU CẦU BẮT BUỘC:\n"
                f"1. ĐÂY LÀ BÀI CHIA SẺ MẸO/KINH NGHIỆM THỰC TẾ: TUYỆT ĐỐI KHÔNG quảng cáo hay review bất kỳ sản phẩm cụ thể nào, "
                f"KHÔNG nhắc tên shop/giá bán/mã giảm giá, và KHÔNG kêu gọi người xem ghé bình luận xem link mua hàng.\n"
                f"2. Mở đầu bằng tình huống đời thường cụ thể (không sáo rỗng), câu ngắn 10-18 chữ, ngắt đoạn thoáng.\n"
                f"3. Nêu ít nhất 1 lưu ý nhỏ khách quan + con số thời gian/mẹo thực tế (ví dụ 15 phút, 2 thói quen).\n"
                f"4. TUYỆT ĐỐI KHÔNG chèn link URL vào caption, không kêu gọi like/share/comment chấm, tối đa 3 emoji.\n"
                f"5. Nếu là Reels, 4 dòng script_lines phải là mẹo hữu ích thuần túy (KHÔNG nhắc link mua hàng).\n"
                f"Lần viết lại: {rewrite_attempt}. Phản hồi lỗi cũ cần sửa: {feedback}.\n"
                f"Trả về JSON có các khóa: caption, pros (list 3 chuỗi), cons (list 2 chuỗi), script_lines (list 4 chuỗi)."
            )
        else:
            prompt = (
                f"{brain_ctx}\n\n"
                f"=== NHIỆM VỤ ===\n"
                f"Bạn là nhân vật của Facebook Page '{page_cfg.get('name')}'. "
                f"Viết bài định dạng {format_type} với góc tiếp cận '{angle}' cho sản phẩm: "
                f"{json.dumps(product, ensure_ascii=False)}.\n"
                f"YÊU CẦU BẮT BUỘC:\n"
                f"1. Mở đầu bằng tình huống đời thường cụ thể (không sáo rỗng), câu ngắn 10-18 chữ, ngắt đoạn thoáng.\n"
                f"2. Nêu ít nhất 1 nhược điểm nhỏ/lưu ý khách quan + thông số/giá thật.\n"
                f"3. TUYỆT ĐỐI KHÔNG chèn link URL vào caption, không kêu gọi like/share/comment chấm, tối đa 3 emoji.\n"
                f"4. Nếu là Reels, 4 dòng script_lines phải theo khung 4 nhịp (0-3s Hook, 3-18s Demo, 18-26s Honest Catch, 26-35s Soft CTA).\n"
                f"Lần viết lại: {rewrite_attempt}. Phản hồi lỗi cũ cần sửa: {feedback}.\n"
                f"Trả về JSON có các khóa: caption, pros (list 3 chuỗi), cons (list 2 chuỗi), script_lines (list 4 chuỗi)."
            )
        data = self._post_with_retry(
            url,
            {
                "contents": [{"parts": [{"text": prompt}]}],
                "generationConfig": {"responseMimeType": "application/json"},
            },
        )
        text = data["candidates"][0]["content"]["parts"][0]["text"]
        parsed = self._parse_draft_json(text)
        template = page_cfg.get(
            "first_comment_template",
            "Link sản phẩm chính hãng mình để ở đây nhé: {short_link}",
        )
        parsed["first_comment_text"] = (
            "Cảm ơn mọi người đã theo dõi!"
            if pure_value
            else template.format(short_link=short_link)
        )
        return parsed

    def generate_raw_text(self, prompt: str) -> str:
        """Calls Gemini for freeform analysis (used by WeeklyReflectionEngine)."""
        if not self.has_live_api_key:
            return ""
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent"
        data = self._post_with_retry(
            url,
            {"contents": [{"parts": [{"text": prompt}]}]},
        )
        return str(data["candidates"][0]["content"]["parts"][0]["text"]).strip()

    def generate_comment_reply(
        self,
        comment_text: str,
        product_name: str,
        price_vnd: float,
        short_link: str,
    ) -> str:
        """Skill 04: Natural, non-repetitive Vietnamese reply that answers the question before linking."""
        price_str = f"{int(price_vnd):,}".replace(",", ".") + "đ"
        lowered = comment_text.lower()

        if self.has_live_api_key:
            try:
                prompt = (
                    f"Trả lời bình luận của khách trên Facebook về sản phẩm '{product_name}' (giá ~{price_str}). "
                    f"Bình luận khách: '{comment_text}'. "
                    f"Quy tắc Skill 04: Trả lời thẳng câu hỏi trước bằng giọng thân thiện tự nhiên như người dùng thật, "
                    f"nếu khách chê/nghi ngờ thì đồng cảm văn minh; cuối câu mới nhắc link ghim: {short_link}. "
                    f"Viết ngắn gọn 1-2 câu."
                )
                reply = self.generate_raw_text(prompt)
                if reply:
                    return reply
            except Exception as exc:
                logger.warning(
                    "Gemini comment reply failed (%s: %s); falling back to template reply.",
                    type(exc).__name__,
                    _sanitize_error_text(str(exc)),
                )

        if any(k in lowered for k in ("dở", "tệ", "lừa", "hỏng", "kém", "không bền", "mắc", "đắt")):
            return (
                f"Cảm ơn bạn đã góp ý thẳng thắn! Đúng là mẫu {product_name} hợp dùng nhu cầu cơ bản hằng ngày hơn, "
                f"nếu cần dùng cường độ cao thì nên cân nhắc dòng công suất lớn hơn chút. Bạn tham khảo thêm đánh giá thực tế từ người mua ở đây nha: {short_link}"
            )
        if any(k in lowered for k in ("giặt", "rửa", "bền", "pin", "bảo hành", "dùng được", "size")):
            return (
                f"Dùng hằng ngày rất ổn bạn ơi, mẫu {product_name} của shop chính hãng có hỗ trợ bảo hành rõ ràng nên yên tâm hơn. "
                f"Thông số chi tiết và phân loại mình để ở link ghim này nhé: {short_link}"
            )
        if any(k in lowered for k in ("giá", "bao nhiêu", "bn", "price")):
            return (
                f"Mẫu {product_name} hiện tầm {price_str} tùy mã giảm giá trong khung giờ săn sale bạn nha. "
                f"Bạn bấm vào gian hàng chính hãng này để xem giá sau voucher nhé: {short_link}"
            )
        if any(k in lowered for k in ("mua", "link", "đặt", "order", "chỗ nào", "ở đâu")):
            return (
                f"Mình gửi bạn link gian hàng chính hãng của {product_name} trên Shopee để bạn xem cho tiện nhé: {short_link}"
            )
        return (
            f"Cảm ơn bạn đã quan tâm! Mình thấy {product_name} tầm {price_str} dùng khá ổn cho nhu cầu cơ bản, "
            f"bạn xem thêm đánh giá từ người mua trước ở đây nhé: {short_link}"
        )
