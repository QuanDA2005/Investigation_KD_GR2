# Kiểm toán Output MSE so với SFT + projection

Chỉ đọc checkpoint và dữ liệu; không huấn luyện hoặc cập nhật tham số.

- Số tensor tham số thay đổi: **102/104**
- Chênh lệch trọng số lớn nhất: **0.000198438764**
- RMSE embedding query: **1.71295009e-05**
- RMSE embedding document: **2.51878324e-05**
- Trên 12 query / 64 doc lấy mẫu: số query đổi thứ tự top-10: **0**

- Trên **169** query full dev: đổi thứ tự top-10: **2**; đổi tập top-10: **0**; đổi nDCG: **0**.

**Không suy ra KD có ích/vô ích chỉ từ phép kiểm này.**
