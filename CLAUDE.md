# Context dự án Research (VanThan / VanTTN2)

File này gom ngữ cảnh làm việc của project "Research" để các phiên Claude sau (và chính VanThan) đọc lại nhanh. Cập nhật lần cuối: 30/11/2026.

## Người dùng và cách làm việc

- VanThan là nghiên cứu sinh (NCS) tại **AiTA Lab**, đồng thời là giảng viên (thiết kế học liệu môn IDB201 tại FPT).
- Viết tiếng Việt. Khi giải thích, dùng tiếng Việt nhưng **giữ nguyên thuật ngữ kỹ thuật tiếng Anh** (client drift, aggregation, personalized FL...).
- Repo này là **public**. Không đưa dữ liệu cá nhân, đề thi hay tài liệu nội bộ chưa công bố lên đây.

## Bản đồ repo GitHub của VanTTN2

| Repo | Nội dung | Ghi chú |
|---|---|---|
| `VanTTN2/Research` (repo này, public) | Lộ trình PhD về Federated Learning và ghi chú đọc tài liệu | Nhánh mặc định: `claude/project-thread-oinl4d` |
| `VanTTN2/IDB202` (public) | Học liệu môn **IDB201 – Introduction to Databases** (FPT, BCS_AD honors, K22A) | Tên repo là 202 nhưng mã môn là IDB201. Đọc `CLAUDE.md` và `docs/project-context.md` của repo đó trước |
| `VanTTN2/PE_DBI202` (private) | Đề thi thực hành DBI202 (exam1: PrimarySchoolHealthManagement, 9 câu) | |

Không có repo nào tên DBI201. Khi VanThan nói "DBI201" thì nhiều khả năng là IDB201 (repo IDB202); hỏi lại nếu chưa chắc.

## Mảng 1: Luận án PhD về Federated Learning

**Tên định hướng:** *Heterogeneity-Aware Adaptive and Personalized Federated Learning* (Methods and Validation in Cross-Silo Medical Imaging and Heterogeneous Edge Environments).

- FL là chuyên môn cốt lõi. **Cross-silo Medical Image Analysis** (FLamby: Fed-ISIC2019, Fed-Camelyon16...) là miền ứng dụng đầu tiên. **Jetson Orin/Nano** chỉ là testbed cho system heterogeneity, không đại diện cho bệnh viện.
- Phân biệt rõ statistical heterogeneity (giữa các site) và system heterogeneity (năng lực thiết bị).
- Kế hoạch 3 paper:
  - **Paper 1** (nộp M8–M9): phân tích heterogeneity / client drift và heterogeneity-aware weighting hoặc aggregation. Không phải client selection (cross-silo thường mọi site đều tham gia mỗi vòng).
  - **Paper 2** (nộp trước M18): Drift-aware Adaptive Aggregation kèm phân tích hội tụ. Phải phân biệt rõ với Reddi et al. 2021 (FedOpt: FedAdagrad/FedAdam/FedYogi); tránh dùng cụm "Adaptive Federated Optimization" làm tên đóng góp.
  - **Paper 3** (nộp M25–M27): personalized FL dựa trên tín hiệu heterogeneity từ Paper 1–2.
- 7 phase trong 36 tháng (các phase chồng lấn):

| Phase | Thời gian | Trọng tâm |
|---|---|---|
| 1 | M1–M2 | Diagnostic, bù ML/optimization/PyTorch |
| 2 | M2–M5 | FL fundamentals, benchmark v1 reproducible |
| 3 | M4–M9 | MIA/FLamby, Paper 1 |
| 4 | M10–M18 | Drift-aware Adaptive Aggregation, Paper 2 |
| 5 | M17–M27 | Personalized FL, Paper 3 |
| 6 | M22–M30 | Edge FL trên Jetson |
| 7 | M28–M36 | Tích hợp, viết và bảo vệ luận án |

- Kế thừa có chọn lọc từ KMFed/FedalMER. Kiểm tra sớm quy định tốt nghiệp về bài được chấp nhận (quyết định trước M12).

Tài liệu:
- Lộ trình đầy đủ: [AiTA_Lab_PhD_FL_Research_Roadmap_3_Years.md](AiTA_Lab_PhD_FL_Research_Roadmap_3_Years.md)
- Bản giải thích lộ trình (Claude Doc, 03/11/2026): https://claude.ai/artifact/Rt4dH12vYUXXHoNSQPCecN

## Mảng 2: Đọc tài liệu Federated Learning

Thư mục [`notes/`](notes/):
- [NeurIPS2020_FL_Tutorial_TomTat.md](notes/NeurIPS2020_FL_Tutorial_TomTat.md): tóm tắt tiếng Việt 4 phần của tutorial FL tại NeurIPS 2020 (Kairouz, McMahan, Smith), mỗi phần có ghi chú liên hệ với lộ trình PhD.
- [Slide30-45_Model_Deployment_Workflow.md](notes/Slide30-45_Model_Deployment_Workflow.md): giải thích slide 30–45 của tutorial (model development workflow và một vòng FL cross-device).

Tài liệu gốc nên đọc kèm: Kairouz et al., *Advances and Open Problems in Federated Learning* (arXiv:1912.04977).

## Mảng 3: Học liệu môn IDB201 (không lưu trong repo này)

Học liệu IDB201 thuộc repo `VanTTN2/IDB202`. Ở đây chỉ ghi trạng thái để tra cứu:

- Phase 2 (slides, labs, tests, ngân hàng 400 câu, rà soát nhất quán) xong ngày 28/10/2026 và đã có trên IDB202.
- Phản biện lần 1: phiếu BM.09 (học liệu), BM.10 (syllabus), BM.12 (question bank) cùng bản phản hồi của người thiết kế (`_PhanHoi_Lan1`).
- Bộ đã sửa đầy đủ ngày 24/11/2026 (25 file: slides 10 chương, 5 lab, group project và template báo cáo, PT1/PT2, QB 464 câu active, QB MC MOOC, syllabus, 3 file phản hồi) nằm trong thư mục project files `IDB201_revised_2026-11-24/`. **Bộ này chưa được đẩy lên IDB202** (repo đó vẫn ở bản 28/10).
- Các quyết định đã chốt (24/11/2026):
  - QB sau khi gán lại Bloom: R93 / U149 / Ap103 / An119.
  - Quét trùng với PT1/PT2: thay 80 câu QB (26 câu trùng nội dung, 60 câu cùng dạng bài tính toán nhưng khác dữ liệu). Người dùng yêu cầu bỏ hết các câu tính toán cùng dạng; giữ các câu khái niệm cùng chủ đề (định nghĩa, ký hiệu, "vì sao"). Danh sách nằm ở đầu file QB và ô D12 của BM.12.
  - Bỏ ánh xạ CLO5 → PLO8 (đã sửa sheet CLO của syllabus và ô D13 của BM.10).
- Báo cáo rà soát phản biện (Claude Doc): https://claude.ai/artifact/LQqBXw2evw3FLavhVpNVPn (mục "Đã sửa (24/11/2026)").
