"""Pillow-based image builder for product comparison cards, price badges, and Carousel slides."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont


class ImageBuilder:
    """Creates original visual cards (specs, price/discount badges, pros/cons comparison) using Pillow."""

    def __init__(self, output_dir: Path):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def _load_font(self, size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
        candidates = [
            "C:/Windows/Fonts/arial.ttf",
            "C:/Windows/Fonts/segoeui.ttf",
            "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        ]
        for font_path in candidates:
            if Path(font_path).exists():
                try:
                    return ImageFont.truetype(font_path, size=size)
                except Exception:
                    continue
        return ImageFont.load_default()

    def build_comparison_card(
        self,
        content_id: str,
        product: dict[str, Any],
        pros: list[str],
        cons: list[str],
        size: tuple[int, int] = (1080, 1080),
    ) -> Path:
        """Generates a single 1080x1080 original comparison & price-badge image."""
        img = Image.new("RGB", size, color=(248, 250, 252))
        draw = ImageDraw.Draw(img)
        w, h = size

        title_font = self._load_font(38)
        sub_font = self._load_font(28)
        body_font = self._load_font(24)

        # Header banner
        draw.rectangle([(0, 0), (w, 180)], fill=(238, 77, 45))
        product_name = str(product.get("product_name", "Sản phẩm chọn lọc"))[:48]
        shop_name = str(product.get("shop_name", "Shop Chính Hãng"))
        draw.text((48, 42), product_name, fill=(255, 255, 255), font=title_font)
        draw.text((48, 108), f"Gian hàng: {shop_name}", fill=(255, 237, 213), font=sub_font)

        # Price & Discount Badge
        price_min = int(float(product.get("price_min", 299000)))
        discount = int(product.get("discount_rate", 20))
        rating = float(product.get("rating_star", 4.85))
        sales = int(product.get("sales_count", 500))
        price_str = f"{price_min:,}".replace(",", ".") + " VNĐ"

        draw.rounded_rectangle([(48, 215), (w - 48, 365)], radius=20, fill=(255, 255, 255), outline=(226, 232, 240), width=3)
        draw.text((80, 245), f"Giá tham khảo: {price_str}", fill=(185, 28, 28), font=title_font)
        draw.text(
            (80, 305),
            f"Ưu đãi: -{discount}%   |   Đánh giá: {rating}/5.0 ★   |   Đã bán: {sales}+",
            fill=(51, 65, 85),
            font=sub_font,
        )

        # Pros Box
        draw.rounded_rectangle([(48, 400), (w - 48, 690)], radius=20, fill=(240, 253, 244), outline=(134, 239, 172), width=3)
        draw.text((80, 425), "ƯU ĐIỂM NỔI BẬT", fill=(21, 128, 61), font=sub_font)
        y = 480
        for pro in pros[:3]:
            draw.text((80, y), f"✓ {pro[:62]}", fill=(20, 83, 45), font=body_font)
            y += 58

        # Cons / Notes Box
        draw.rounded_rectangle([(48, 725), (w - 48, 980)], radius=20, fill=(254, 242, 242), outline=(252, 165, 165), width=3)
        draw.text((80, 750), "ĐIỂM CẦN LƯU Ý TRƯỚC KHI MUA", fill=(185, 28, 28), font=sub_font)
        y = 805
        for con in cons[:2]:
            draw.text((80, y), f"• {con[:62]}", fill=(127, 29, 29), font=body_font)
            y += 58

        out_path = self.output_dir / f"{content_id}_card.png"
        img.save(out_path, format="PNG")
        return out_path

    def build_carousel_slides(
        self,
        content_id: str,
        product: dict[str, Any],
        script_lines: list[str],
        pros: list[str],
        cons: list[str],
    ) -> list[Path]:
        """Generates 3 original carousel slides (Hook+Price, Comparison Card, Summary)."""
        slides: list[Path] = []
        # Slide 1: Main comparison card
        slides.append(self.build_comparison_card(content_id, product, pros, cons))

        # Slide 2 & 3: Storyboard slides
        for idx, headline in enumerate(script_lines[:2], start=2):
            img = Image.new("RGB", (1080, 1080), color=(15, 23, 42))
            draw = ImageDraw.Draw(img)
            title_font = self._load_font(40)
            body_font = self._load_font(28)

            draw.rounded_rectangle([(60, 60), (1020, 1020)], radius=28, fill=(30, 41, 59), outline=(238, 77, 45), width=4)
            draw.text((110, 150), f"ĐÁNH GIÁ CHI TIẾT #{idx - 1}", fill=(249, 115, 22), font=body_font)
            draw.text((110, 240), headline[:45], fill=(255, 255, 255), font=title_font)

            y = 370
            items = pros if idx == 2 else cons
            for line in items:
                draw.text((110, y), f"• {line[:55]}", fill=(226, 232, 240), font=body_font)
                y += 80

            slide_path = self.output_dir / f"{content_id}_slide_{idx}.png"
            img.save(slide_path, format="PNG")
            slides.append(slide_path)

        return slides
