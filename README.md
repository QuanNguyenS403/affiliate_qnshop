# Shopee-to-Facebook Autonomous AI Affiliate System

Hệ thống Multi-Agent tự động hóa quy trình tiếp thị liên kết (Affiliate Marketing) từ **Shopee Việt Nam** lên **Facebook Page** (bài viết Feed, ảnh Carousel và Facebook Reels), tích hợp vòng lặp tự tối ưu hóa sản phẩm và nội dung dựa trên dữ liệu chuyển đổi thực tế.

---

## 1. Đánh giá khả năng tự động hóa thực tế

AI Agent hiện đã có thể tự động hóa **85%–95% quy trình vận hành hàng ngày**, nhưng **không nên vận hành theo kiểu "thả rông 100% không giám sát" (zero-touch)** do các ràng buộc chính sách từ Shopee và Meta. Kiến trúc trong tài liệu này áp dụng mô hình **Autonomous with Guardrails & Circuit Breaker** (tự vận hành độc lập trong khung an toàn, tự động dừng và cảnh báo khi chạm ngưỡng rủi ro).

| Giai đoạn | Mức độ tự động | Cơ chế thực thi | Ràng buộc / Lưu ý thực tế |
| :--- | :--- | :--- | :--- |
| Săn & chấm điểm sản phẩm | 100% tự động | [Shopee Affiliate Open API](https://affiliate.shopee.vn/open_api) (`productOfferV2`, `shopOfferV2`) | Cần kiểm tra lại tỷ lệ hoa hồng Seller (Xtra) và trạng thái ngân sách trước khi đăng. |
| Tạo link & gắn mã tracking | 100% tự động | GraphQL Mutation `generateShortLink` kèm `sub_id` 5 tầng | Tách riêng `sub_id` cho từng Page, định dạng, góc nội dung để quy đổi doanh thu chính xác. |
| Sản xuất nội dung & Media | 90%–95% tự động | LLM (viết kịch bản/caption) + FFmpeg / AI Image & TTS | [Meta siết mạnh nội dung không nguyên bản trên Feed và Reels](https://campaignme.com/meta-cracks-down-on-spam-content-copycats-and-impersonators-on-facebook-reels/); cần tạo nội dung gốc, không re-up video Shopee nguyên bản. |
| Kiểm duyệt chính sách | 95% tự động | Rule Engine + LLM Compliance Checker | Chặn từ khóa vi phạm [Meta Advertising Policies 2026](https://www.auditsocials.com/platforms/meta-ad-policies) và [chính sách chống spam](https://about.fb.com/news/2025/04/cracking-down-spammy-content-facebook/). |
| Đăng bài & gắn link bình luận | 100% tự động | [Meta Facebook Pages API](https://developers.facebook.com/documentation/pages-api) & [Reels Publishing API](https://developers.facebook.com/documentation/video-api/guides/reels-publishing) | Chỉ hỗ trợ **Facebook Page** (không hỗ trợ trang cá nhân); Reels API giới hạn **30 Reels / 24 giờ**. |
| Đo lường & tự tối ưu hóa | 100% tự động | [Meta Insights APIs](https://developers.facebook.com/docs/insights/guides/) + Shopee `conversionReport` | Đối chiếu `sub_id` để tính CTR, CR, EPC và tự động điều chỉnh trọng số chọn sản phẩm. |
| Đăng ký API, KYC & xử lý sự cố | Thủ công (1 lần / khi cần) | Con người thực hiện (Human-in-the-Loop) | Xét duyệt Shopee Open API, Meta App Review, xác minh doanh nghiệp và xử lý khiếu nại Page. |

---

## 2. Kiến trúc hệ thống Multi-Agent

Hệ thống được thiết kế theo mô hình **State Machine / Graph Orchestration** (ví dụ: LangGraph hoặc Celery + Redis Workflow) gồm **6 Agent chuyên biệt** phối hợp qua cơ sở dữ liệu trung tâm (PostgreSQL) và hàng đợi tác vụ (Redis).

### Luồng hoạt động tổng thể

```text
[Scheduler / Event Trigger]
        │
        ▼
(1) Product Scout & Scoring Agent ──► Shopee Affiliate Open API (GraphQL)
        │  (Top sản phẩm đạt ngưỡng điểm)
        ▼
(2) Customer & Angle Strategist Agent ──► Lịch sử chuyển đổi (PostgreSQL)
        │  (Chọn góc nội dung, tệp khách hàng, khung giờ)
        ▼
(3) Creative & Content Production Agent ──► LLM + Image/Video Pipeline (FFmpeg)
        │  (Caption gốc, ảnh so sánh/carousel, video Reels, bình luận mồi)
        ▼
(4) Compliance & Policy Guardrail Agent ──► Kiểm tra chính sách Meta + Check lại giá/hoa hồng Shopee
        │  (PASS → Lên lịch | FAIL → Yêu cầu viết lại tối đa 2 lần hoặc loại)
        ▼
(5) Facebook Distribution & Engagement Agent ──► Meta Graph API (Feed / Reels / Comment)
        │  (Đăng bài → Chờ 45–120 giây → Gắn link Affiliate có sub_id ở comment đầu tiên)
        ▼
(6) Attribution & Self-Optimization Agent ──► Meta Insights API + Shopee conversionReport
        │  (Tính EPC, CTR, CR theo từng sub_id → Cập nhật trọng số cho Agent 1 & Agent 2)
        └──► Vòng lặp khép kín (Closed-Loop Feedback)
```

---

## 3. Cấu trúc thư mục dự án

```text
shopee-fb-ai-affiliate/
├── README.md
├── docker-compose.yml
├── Dockerfile
├── pyproject.toml
├── .env.example
├── config/
│   ├── niches.yaml                # Danh mục sản phẩm, bộ lọc giá, hoa hồng tối thiểu
│   ├── pages.yaml                 # Cấu hình từng Facebook Page (tông giọng, khung giờ)
│   └── guardrails.yaml            # Từ khóa cấm, ngưỡng tương đồng, giới hạn tần suất
├── src/
│   ├── main.py                    # Điểm khởi chạy Orchestrator & Scheduler
│   ├── orchestrator/
│   │   ├── graph.py               # Luồng trạng thái Multi-Agent (LangGraph)
│   │   └── circuit_breaker.py     # Ngắt khẩn cấp khi lỗi API hoặc tụt reach bất thường
│   ├── agents/
│   │   ├── product_scout.py       # Agent 1: Săn & chấm điểm sản phẩm
│   │   ├── strategist.py          # Agent 2: Chọn tệp khách hàng & góc tiếp cận
│   │   ├── creative_studio.py     # Agent 3: Viết bài, dựng ảnh & Reels (FFmpeg)
│   │   ├── compliance_guard.py    # Agent 4: Kiểm duyệt chính sách & chống trùng lặp
│   │   ├── fb_distributor.py      # Agent 5: Đăng bài, Reels, comment & auto-reply
│   │   └── optimizer.py           # Agent 6: Đối soát đơn hàng & cập nhật trọng số
│   ├── integrations/
│   │   ├── shopee_client.py       # Client GraphQL + ký xác thực SHA256
│   │   ├── meta_client.py         # Client Meta Graph API (Feed, Reels, Comment, Insights)
│   │   ├── llm_client.py          # Wrapper gọi LLM + Embedding
│   │   └── notifier.py            # Gửi cảnh báo & báo cáo ngày qua Telegram / Email
│   ├── db/
│   │   ├── models.py              # SQLAlchemy ORM models
│   │   ├── migrations/            # Alembic migrations
│   │   └── repository.py          # Truy vấn dữ liệu & lịch sử hiệu suất
│   └── media/
│       ├── image_builder.py       # Tạo ảnh so sánh / badge giá bằng Pillow
│       └── reel_builder.py        # Render video dọc 9:16 + phụ đề bằng FFmpeg
└── tests/
    ├── test_shopee_auth.py
    ├── test_scoring.py
    └── test_compliance.py
```

---

## 4. Cài đặt & Vận hành

```bash
# 1. Tạo bản sao cấu hình môi trường và điền API Keys
cp .env.example .env

# 2. Khởi chạy với Docker Compose
docker compose up -d --build
docker compose exec agent-worker alembic upgrade head
docker compose exec agent-worker python -m src.main --healthcheck

# Hoặc chạy trực tiếp trên máy local:
pip install -e ".[dev]"
python -m src.main --healthcheck
python -m src.main --run-once
pytest
```
