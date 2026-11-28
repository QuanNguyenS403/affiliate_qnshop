# Product Inbox (Zero-API Sheet / Telegram Input)

Thả file `.json` hoặc `.csv` chứa danh sách sản phẩm Shopee (đặc biệt các sản phẩm có **Hoa hồng XTRA**) vào thư mục này khi chạy `PRODUCT_SOURCE_MODE=sheet_inbox` (hoặc `auto`).

## Định dạng JSON mẫu (`products_week1.json`)
```json
[
  {
    "item_id": 987654321,
    "shop_id": 123456,
    "shop_name": "Gia Dụng Mall Official",
    "shop_type": 1,
    "product_name": "Máy xay tỏi ớt mini không dây",
    "origin_url": "https://shopee.vn/May-Xay-Toi-Ot-Mini-i.123456.987654321",
    "price_vnd": 189000,
    "discount_rate": 30,
    "rating_star": 4.9,
    "sales_count": 1850,
    "commission_rate": 0.14,
    "seller_commission_rate": 0.09,
    "category_id": 100636
  }
]
```

## Định dạng CSV mẫu
Các cột hỗ trợ: `item_id,shop_id,shop_name,shop_type,product_name,origin_url,price_vnd,discount_rate,rating_star,sales_count,commission_rate,seller_commission_rate,category_id`
