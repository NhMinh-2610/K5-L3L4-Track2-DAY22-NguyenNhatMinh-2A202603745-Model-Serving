# Thiết kế thực hiện Lab 22 trên máy RAM 8 GB

Trạng thái: đã hoàn tất với Qwen3-1.7B Q4_K_M + Q8_0. KLD được tạo từ BF16, kiểm tra rồi mới xóa BF16 để tiết kiệm dung lượng. Kết quả và điều chỉnh được ghi trong nhật ký thực hiện.

## Mục tiêu và bằng chứng lúc thiết kế

Hoàn thiện bốn thí nghiệm, gate và báo cáo bằng số đo trên máy người học. Tuân thủ README, RUBRIC và `verify.py`; không lấy số instructor làm số của mình.

Máy Windows có Intel Core i5-1235U, Python 3.13.7 và pytest. RAM 8 GB danh nghĩa; truy vấn CIM không được phép nên chưa xác minh RAM khả dụng/GPU. Ổ chứa repo còn khoảng 5,4 GiB lúc khảo sát. Chưa tìm thấy bốn binary llama.cpp trong PATH, biến môi trường cấu hình hoặc thư mục `models/`. `results/` mới có README; report và gate chưa điền. Lần pytest đầu hiển thị 17 dấu pass rồi không tiến triển thêm, đã ngắt; chưa có kết luận toàn bộ suite.

## Các phương án

1. **Qwen3-1.7B, chuẩn bị theo giai đoạn (đã chọn):** BF16 khoảng 3,45 GB chỉ tồn tại lúc tạo và kiểm tra base logits. Sau khi xóa BF16, tải Q4_K_M + Q8_0 khoảng 2,94 GB và giữ KLD khoảng 0,62 GB. Không cần giữ cả ba weights cùng lúc.
2. **Giữ cả ba weights 1.7B:** tiện tính lại base nhưng khoảng 7 GB cùng KLD, vượt dung lượng trống đã khảo sát. Không chọn.
3. **Qwen3-0.6B:** nhẹ hơn nhưng phương án đã chốt là 1.7B; không tự chuyển model nếu gặp thiếu RAM/đĩa.

Không cần cloud/GPU, đổi engine hay xây lại các starter. Tạo KLD là bước độc lập trước tải quant; Task 5 chỉ đọc base đã tạo bằng `--kld-base`, không dùng `--base-model` để tạo lại sau khi BF16 đã xóa.

## Vòng đời file và tài nguyên

| Giai đoạn | File lớn cùng tồn tại | Dung lượng ước tính |
|---|---|---:|
| Tạo và kiểm tra base | BF16 + KLD | 4,07 GB ≈ 3,79 GiB |
| Sau dọn BF16 và tải quant | Q4_K_M + Q8_0 + KLD | 3,56 GB ≈ 3,32 GiB |

Đây là dung lượng file model/KLD, chưa gồm binary, archive, log và file tạm. Tải trực tiếp vào `.part`, đổi tên cùng thư mục sau kiểm hash; tránh cache/bản sao thứ hai. Kiểm tra dung lượng thực tế mỗi giai đoạn và giữ ít nhất 1 GiB dự phòng. RAM tạo KLD từ BF16 phải được đo riêng: kiểm tra RAM trống, dùng context 512, một tiến trình, không server khác. Không suy RAM từ dung lượng đĩa; nếu OOM hoặc paging kéo dài, dừng và báo giới hạn, giữ nguyên model đã chọn.

Chỉ xóa đúng `models/Qwen3-1.7B-BF16.gguf` do lượt thực thi tải, sau khi tiến trình kết thúc, kiểm hash BF16 đúng nguồn, tạo KLD thành công và dùng BF16 đọc/đối chiếu lại KLD thành công. Lưu manifest nguồn, SHA256 của BF16/văn bản/KLD, build engine, context/chunk và kết quả kiểm tra trước khi xóa. Xác minh đường dẫn tuyệt đối nằm trong thư mục model đã chọn; không dùng wildcard hoặc xóa thư mục. Nếu kiểm tra lỗi thì không xóa BF16, không tải hai quant.

## Cách đo

- Dùng Qwen3-1.7B xuyên suốt; base BF16, quant và tokenizer phải tương ứng. Không dùng KLD 8B/0.6B cho quant 1.7B.
- Chạy tuần tự từng model/server. CPU là cấu hình ban đầu; ghi phiên bản engine và cờ thực tế.
- Context 4096 mỗi slot; đo `-np 1 2` trước, 4 là tùy khả năng RAM. Cả 0.6B và 1.7B cần KV f16 448/896/1792 MiB tương ứng 1/2/4 slot, chưa gồm weights và buffer.
- Prompt A:0, B:0, B:256, mỗi biến thể 20 lượt. Ghi dự đoán trước đo.
- Gate đề xuất, ghi trước cả bước tạo base: KLD ≤ 0,05; same-top ≥ 90%; giảm điểm tiếng Việt ≤ 5 điểm phần trăm so với Q8_0. Đây là ngưỡng thực nghiệm đề xuất, không phải chuẩn chất lượng production.
- KLD dùng context 512, 8 chunk; tốc độ lặp 5 lần; đủ 30 task tiếng Việt mỗi quant.
- SLO ghi trước: TTFT p95 ≤ 2 giây, ITL ≤ 100 ms. Open-loop, seed 22, 20 request/rate, output cố định 32 token. Mỗi đường ít nhất 4 rate; không nới SLO sau khi thấy số.

## Hoàn thành và giới hạn

Cần bốn JSON kết quả, các SVG do starter sinh, `submission/gate.json`, report đầy đủ và `python verify.py` exit 0. Đồng thời tự đối chiếu RUBRIC vì verifier không chấm chất lượng lập luận. Không ép model trượt gate thành khuyến nghị đạt; nếu không có cấu hình đạt SLO, báo đúng giới hạn.

Tương thích Windows, tiến trình pytest bị chờ, RAM khi tạo base 1.7B và thứ tự kiểm tra/xóa BF16 là các điểm phải kiểm tra trước đo. Chỉ sửa mã sau khi tái hiện và xác định nguyên nhân. Kế hoạch chi tiết ở `../plans/2026-12-08-lab-8gb.md`.

## Nguồn đã đối chiếu

- Repo: `README.md`, `RUBRIC.md`, `steps/`, `verify.py`, cấu hình Qwen3 và reference.
- [Model 1.7B và kích thước GGUF](https://huggingface.co/unsloth/Qwen3-1.7B-GGUF/tree/main).
- [File BF16 1.7B và SHA256 nguồn](https://huggingface.co/unsloth/Qwen3-1.7B-GGUF/blob/main/Qwen3-1.7B-BF16.gguf).
- [llama.cpp b12977, bản có Windows x64 CPU](https://github.com/ggml-org/llama.cpp/releases/tag/b12977).
