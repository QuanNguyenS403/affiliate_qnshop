# Skill 05: Chẩn Đoán Phễu & Nhân Bản Bài Thắng (Funnel Diagnosis)

Áp dụng tư duy đọc số liệu thực chiến theo 4 trạng thái phễu:

| Triệu chứng dữ liệu | Mã trạng thái | Nguyên nhân gốc rễ | Hành động tự động của AI Agent |
| :--- | :--- | :--- | :--- |
| **Ít view / tụt reach** | `LOW_REACH` | Hook 3 giây đầu yếu, chủ đề nhàm hoặc media thiếu nguyên bản | Giữ nguyên sản phẩm nếu tốt, đổi hoàn toàn Hook mở đầu & khung hình đầu tiên |
| **Nhiều view nhưng ít click link** | `LOW_CTR` | Nội dung giải trí nhưng chưa kích thích nhu cầu mua, hoặc CTA ẩn quá kỹ | Giữ nguyên Hook, viết lại phần chứng minh công dụng và làm rõ lợi ích giá/voucher ở câu chốt |
| **Nhiều click nhưng không ra đơn** | `LOW_CR` | Giá trên Shopee cao hơn kỳ vọng, hết mã, phí ship cao hoặc đánh giá xấu | **Đổi sản phẩm / đổi shop ngay lập tức**, ghi vào `do_not_repeat.yaml`, không viết thêm bài cho link này |
| **Ra đơn tốt & EPC cao** | `WINNING` | Đã tìm đúng "Winning Product × Winning Angle" | **Nhân bản ngay 2–3 biến thể mới** (đổi góc: `compare`, `comment_qa`, `sale_hour`) & lưu vào `our_winning_posts.jsonl` |
