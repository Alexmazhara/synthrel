# Data Integrity Validation Report (`ecommerce_stress_benchmark`)

- **Data Directory:** `output`
- **Checks Passed:** 34 / 34

| Category | Check | Total Rows | Violations | Status |
| :--- | :--- | ---: | ---: | :---: |
| PK | `categories.id unique` | 50 | 0 | PASS |
| UNIQUE | `categories.name unique` | 50 | 0 | PASS |
| PK | `products.id unique` | 1,000 | 0 | PASS |
| UNIQUE | `products.sku unique` | 1,000 | 0 | PASS |
| PK | `customers.id unique` | 10,000 | 0 | PASS |
| UNIQUE | `customers.email unique` | 10,000 | 0 | PASS |
| PK | `orders.id unique` | 50,000 | 0 | PASS |
| PK | `order_items.id unique` | 150,000 | 0 | PASS |
| PK | `payments.id unique` | 47,500 | 0 | PASS |
| PK | `shipments.id unique` | 40,000 | 0 | PASS |
| UNIQUE | `shipments.tracking_number unique` | 40,000 | 0 | PASS |
| PK | `reviews.id unique` | 15,000 | 0 | PASS |
| FK | `products.category_id -> categories.id` | 1,000 | 0 | PASS |
| FK | `orders.customer_id -> customers.id` | 50,000 | 0 | PASS |
| FK | `order_items.order_id -> orders.id` | 150,000 | 0 | PASS |
| FK | `order_items.product_id -> products.id` | 150,000 | 0 | PASS |
| FK | `payments.order_id -> orders.id` | 47,500 | 0 | PASS |
| FK (1:1) | `payments.order_id unique_parent` | 47,500 | 0 | PASS |
| FK | `shipments.payment_id -> payments.id` | 40,000 | 0 | PASS |
| FK (1:1) | `shipments.payment_id unique_parent` | 40,000 | 0 | PASS |
| Status Rule | `shipments.payment_id satisfies {'status': 'success'}` | 40,000 | 0 | PASS |
| FK | `shipments.order_id -> orders.id` | 40,000 | 0 | PASS |
| FK | `reviews.shipment_id -> shipments.id` | 15,000 | 0 | PASS |
| Status Rule | `reviews.shipment_id satisfies {'status': 'delivered'}` | 15,000 | 0 | PASS |
| FK | `reviews.order_id -> orders.id` | 15,000 | 0 | PASS |
| FK | `reviews.product_id -> products.id` | 15,000 | 0 | PASS |
| FK | `reviews.customer_id -> customers.id` | 15,000 | 0 | PASS |
| Temporal | `orders.created_at (greater_or_equal) customers.created_at` | 50,000 | 0 | PASS |
| Temporal | `payments.payment_date (greater_or_equal) orders.created_at` | 47,500 | 0 | PASS |
| Temporal | `shipments.shipped_at (greater_or_equal) payments.payment_date` | 40,000 | 0 | PASS |
| Temporal | `shipments.delivered_at (greater_or_equal) shipments.shipped_at` | 40,000 | 0 | PASS |
| Temporal | `reviews.created_at (greater_or_equal) shipments.delivered_at` | 15,000 | 0 | PASS |
| Amounts | `orders.total_amount == SUM(order_items.quantity * unit_price)` | 50,000 | 0 | PASS |
| Amounts | `payments.amount == orders.total_amount` | 47,500 | 0 | PASS |
