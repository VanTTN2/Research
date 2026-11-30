# Giải thích slide 30–45: Model development workflow và một vòng Federated Learning

*(NeurIPS 2020 FL Tutorial, Phần I, mục "Cross-Device Federated Learning")*

Nhóm slide này trả lời một câu hỏi rất thực tế: **một kỹ sư ML làm ra và đưa mô hình FL vào sản phẩm như thế nào**, và **bên trong một vòng huấn luyện FL thì thiết bị và server làm gì**.

---

## A. Slide 30–33: Quy trình phát triển mô hình (model development workflow)

### Slide 30 – Quy trình truyền thống (dữ liệu tập trung)
```
cloud data ──► Train & evaluate on cloud data ──► Model development workflow
```
Bình thường, kỹ sư gom dữ liệu về cloud, tự do xem dữ liệu, huấn luyện, đánh giá, sửa lỗi rồi lặp lại. Đây là điểm xuất phát quen thuộc.

### Slide 31 – Bước kiểm định cuối (final model validation)
Trước khi phát hành, mô hình phải qua các bước kiểm định cuối (chất lượng, kích thước, độ trễ, an toàn…). Bước này vẫn thuộc phía kỹ sư.

### Slide 32 – Triển khai xuống thiết bị (deploy to devices for on-device inference)
Mô hình được đẩy xuống điện thoại để **suy luận trên thiết bị** (ví dụ gợi ý từ trên Gboard). Từ đây dữ liệu người dùng phát sinh ngay trên thiết bị.

### Slide 33 – Thay "train trên cloud" bằng "federated training"
```
                ┌──────────────────────────────────────────┐
                ▼                                          │
 Train & evaluate on decentralized data  (federated training)
                │                                          │
                ▼                                          │
       Final model validation ──► Deploy to devices ───────┘
```
Ý chính: **chỉ thay một khối** trong quy trình. Thay vì train/evaluate trên dữ liệu cloud, kỹ sư train/evaluate **trên dữ liệu phân tán ở thiết bị** (chỉ những thiết bị *opted-in*, tức người dùng đã đồng ý). Các bước validation và deploy vẫn giữ nguyên.

Hệ quả quan trọng:
- **Huấn luyện ≠ triển khai.** Mô hình đang được huấn luyện liên kết *không* chạy ngay cho người dùng. Chỉ khi qua validation, kỹ sư mới chủ động đẩy bản inference xuống (Phần IV của tutorial nhấn mạnh: "training has no visible effect to the user").
- Kỹ sư **không nhìn thấy dữ liệu thô**, nên việc debug, tune hyperparameter khó hơn (đây là bài toán mở ở Phần IV).
- Thường kỹ sư vẫn phát triển ban đầu bằng **dữ liệu proxy** trên cloud, rồi mới chuyển sang federated training trên dữ liệu thật.

---

## B. Slide 34–44: Một vòng FL diễn ra thế nào (hoạt hình từng bước)

### Bước 1 – "Need me?" / "Not now" / "Yes!" (slide 34–36): check-in
- Thiết bị **chủ động hỏi server**: "Có việc cho tôi không?". Server không gọi được thiết bị (cross-device không có địa chỉ cố định).
- Thiết bị chỉ check-in khi **đủ điều kiện**: đang sạc, có wifi, máy rảnh. Như vậy người dùng không bị ảnh hưởng pin, mạng.
- Server có thể trả lời **"Not now"** (đủ người rồi, hoặc không có task) hoặc **"Yes!"** (được chọn tham gia vòng này).

### Bước 2 – Nhận mô hình, huấn luyện cục bộ (slide 37–38)
- Thiết bị được chọn tải **initial model** (mô hình toàn cục hiện tại).
- Huấn luyện trên dữ liệu cục bộ, tạo ra **updated model**.
- Bản cập nhật này là **ephemeral (tạm thời)**: dùng xong để tổng hợp là bỏ, không lưu lâu dài.

### Bước 3 – Ba nguyên tắc privacy (slide 39–41)
| Slide | Nguyên tắc | Ý nghĩa |
|---|---|---|
| 39 | **Focused collection** | Thiết bị chỉ gửi đúng thứ cần cho phép tính này (bản cập nhật mô hình), không gửi dữ liệu thô hay thông tin thừa. |
| 40 | **Ephemeral reports** | Server **không lưu** báo cáo của từng thiết bị; tổng hợp xong là xóa. |
| 41 | **Only-in-aggregate** | Kỹ sư chỉ được truy cập **kết quả đã tổng hợp** (ký hiệu ∑), không xem được bản cập nhật của riêng ai. |

Lưu ý: đây là **nguyên tắc thiết kế**, chưa phải bảo đảm toán học. Để bảo đảm thật cần Secure Aggregation (server không đọc được từng bản cập nhật) và Differential Privacy (kết quả tổng hợp không lộ thông tin cá nhân), ở Phần III.

### Bước 4 – Tổng hợp thành combined model và lặp lại (slide 41–43)
- Server cộng/trung bình (∑) các bản cập nhật → **combined model**.
- Combined model trở thành initial model của **vòng tiếp theo** ("(another)" trên slide), với **một nhóm thiết bị khác**. Thiết bị cross-device thường chỉ tham gia một lần (stateless).

### Slide 44 – Quy mô điển hình
- **100–1000 client mỗi vòng**
- **Hàng nghìn vòng** mới hội tụ
- **1–10 phút mỗi vòng**

Tức là một mô hình có thể cần vài ngày huấn luyện, và qua tay hàng trăm nghìn đến hàng triệu thiết bị khác nhau.

---

## C. Slide 45: Thuật toán Federated Averaging (FedAvg)

Đây là "công thức toán" đứng sau hoạt hình ở trên (McMahan et al., AISTATS 2017):

1. Server gửi mô hình w_t cho K client được chọn.
2. **Mỗi client chạy nhiều bước SGD** trên dữ liệu cục bộ, được w_t^k.
3. **Server lấy trung bình có trọng số**: w_{t+1} = Σ_k (n_k / n) · w_t^k, với n_k là số mẫu của client k.

Điểm mấu chốt là "nhiều bước SGD cục bộ": nhờ vậy cần **ít vòng giao tiếp hơn nhiều** so với gửi gradient mỗi bước (Phần II nói giảm khoảng 100 lần). Đổi lại, khi dữ liệu non-IID thì các client "trôi" mỗi người một hướng (client drift).

---

## D. Liên hệ với lộ trình của bạn (cross-silo MIA)

Các slide này mô tả **cross-device**. Với cross-silo y tế, quy trình **khung** giống nhau (phát triển → federated training → validation → deploy), nhưng chi tiết khác:

| | Cross-device (slide) | Cross-silo MIA (luận án) |
|---|---|---|
| Check-in | Thiết bị tự hỏi "Need me?", tùy pin/wifi | Các bệnh viện kết nối ổn định, server chủ động gọi |
| Ai tham gia mỗi vòng | 100–1000 thiết bị ngẫu nhiên, mỗi vòng khác nhau | Thường **tất cả** 3–10 site, vòng nào cũng vậy |
| Trạng thái client | Stateless | Stateful (có thể giữ control variate, personalized head…) |
| Số vòng | Hàng nghìn | Thường vài chục đến vài trăm |
| Trọng số tổng hợp | n_k / n | Chính là chỗ Paper 1–2 muốn cải tiến (heterogeneity/drift-aware weighting) |

Vì cross-silo là stateful và full participation, những phương pháp cần client giữ trạng thái (SCAFFOLD, personalized FL) dùng được tự nhiên, còn client selection ít quan trọng hơn. Điều này khớp với mục 1.4 của lộ trình.
