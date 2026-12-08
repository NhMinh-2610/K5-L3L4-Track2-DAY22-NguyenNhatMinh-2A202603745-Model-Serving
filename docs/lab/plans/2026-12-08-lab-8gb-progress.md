# Nhật ký thực hiện Lab 22

Ngày đo: 08/12/2026, Asia/Saigon. Kế hoạch: [quy trình thực hiện](2026-12-08-lab-8gb.md); [thiết kế](../specs/2026-12-08-lab-8gb-design.md).

## Môi trường và chuẩn bị

- Windows 11, Intel Core i5-1235U, 10 core / 12 logical processor, Intel UHD Graphics; chạy llama.cpp CPU, GPU layers 0. RAM 8 GB danh nghĩa, 7,63 GiB usable; Python 3.13.7. Cắm sạc trong lượt đo chính thức.
- Lúc chuẩn bị: RAM khả dụng 0,75 GiB, đĩa trống 5,41 GiB. Các lần kiểm tra sau khoảng 0,4–1,2 GiB RAM; trước tạo base ghi nhận 0,68 GiB RAM khả dụng và 11,32 GiB commit headroom. Không chạy nhiều thí nghiệm model cùng lúc.
- Baseline pytest: 41 test qua trong 4,04 s. Trong môi trường hạn chế socket, test streaming từng bị chờ; chạy ở môi trường có localhost hoạt động, UTF-8 và tắt nạp plugin tự động. DNS hạn chế cũng từng thất bại; tải trực tiếp từ nguồn công khai khi mạng hoạt động.
- llama.cpp b12977, commit 1579b0254, Clang 22.1.8, Windows x64 CPU, backend Alder Lake. ZIP có SHA256 `1c61e1b217253870cd32b1f8b066c8d9873776b30a3f26720f33468361dd78f8`; kiểm tra trước giải nén, sau đó xóa ZIP. Đặt thư mục binary trong cả `LLAMA_BIN_DIR` và PATH.
- Lỗi dừng server trên Windows: `Popen.send_signal(SIGINT)` gây `ValueError: Unsupported signal: 2`. Sửa bằng terminate/wait trên Windows, giữ SIGINT trên POSIX, luôn đóng log; hai ca test dùng tiến trình con thật đã tái hiện rồi qua sau sửa. Toàn bộ suite lúc đó: 43 test qua trong 3,97 s. Smoke test server Q4 có health, 4 token streaming và dừng sạch.

## Base logits và các file model

- Gate được chốt trước tạo base: mean KLD ≤ 0,05, same-top ≥ 90%, giảm điểm VN ≤ 5 điểm phần trăm so với Q8_0. Không sửa gate sau khi có số đo.
- BF16 1.7B tải trực tiếp, 3.447.349.568 byte, SHA256 khớp nguồn, 882,9 s. Tạo KLD với 4 luồng, context 512, đủ 8/8 chunk, exit 0, 276,7 s.
- Kiểm tra lại KLD bằng BF16: 8/8 chunk, exit 0, mean KLD -0,0, same-top 100%, 278,92 s. KLD 619931604 byte, SHA256 `47da8770fad6aa7ba1d8033b028e777d52e8d5d45687a2156554efada8b267ee`. Nguồn, hash văn bản, hash BF16 và lệnh nằm trong [manifest](../../../results/kld-base-manifest.json).
- Chỉ xóa đúng BF16 đã tải sau khi xác minh các kiểm tra trên; KLD giữ nguyên. Đĩa trống sau xóa 4,88 GiB.
- Q4_K_M: 1.107.409.472 byte, tải 714,0 s; Q8_0: 1.834.426.944 byte, tải 1002,4 s. Cả hai khớp SHA256 trong `tools/get_models.py`. Chỉ tải hai file đồng thời; inference luôn tuần tự.

## KV và prompt

- KV: tính 5 config. Qwen3-1.7B GQA f16: 114688 B/token, 448,0 MiB tại context 4096; server cấp 448,0 MiB, lệch 0,0%. 2 slot với 4096 token/slot cần 896 MiB KV, chưa gồm weights và buffers. Bước KV mất 7,89 s.
- Dự đoán prefix A tốt hơn B được ghi trước đo. Lượt context 8192 cũ chạy 3336,72 s rồi timeout 300 s ở B/reuse256, lượt đo index 15. Log có A20/B0_20/B256_15, nhưng không có JSON client hoàn chỉnh; các timing server cũ không dùng thay TTFT client.
- Kernel-Power ghi nhận Modern Standby lúc 17:46:14, thao tác nắp lúc 17:47:29 và standby lúc 18:08:11; thức lại 18:36/18:37. Log cũ lưu riêng dưới `results/logs/interrupted-20261208/`.
- Đo lại cả ba biến thể ở context 4096 để giảm 448 MiB KV; prompt khoảng 3032 token cộng tối đa 8 output nên vẫn đủ. Giữ hệ thống/màn hình thức tạm thời trong lượt đo, không đổi power plan và không ghi đè thao tác ngủ thủ công.
- Thêm checkpoint atomic theo lượt, chỉ lưu mẫu client hợp lệ, resume warm-up prompt trước đó, không đếm lại mẫu. Hai ca test lỗi/khác context tái hiện trước sửa; suite 45 test qua trong 4,47 s.
- Lượt chính thức: đủ 60 mẫu, 20/biến thể, không lỗi, mỗi biến thể một phiên liên tục; 2460,73 s. Warm-up được loại khỏi thống kê.

| Biến thể | Mẫu | TTFT median (s) | prompt_n median | cache_n median |
|---|---:|---:|---:|---:|
| A·reuse 0 | 20 | 3.261023 | 42.5 | 2990 |
| B·reuse 0 | 20 | 52.342672 | 3018.5 | 14 |
| B·reuse 256 | 20 | 42.397434 | 3018.5 | 14 |

B/reuse256 giảm TTFT median trong phiên đo nhưng vẫn cache 14 token; không kết luận quan hệ nhân quả riêng của reuse vì thứ tự chạy tuần tự và tải nền/nhiệt chưa cách ly.

## Quant ladder

Mỗi model đo tốc độ 5 lần, KLD 8 chunk và đủ 30 câu VN. Tổng bước quant 593,58 s. Cửa context dài là tùy chọn, chưa chạy và để null.

| Model | pp512 mean ± std (token/s) | tg128 mean ± std (token/s) | Mean KLD | Same-top % | VN | Gate |
|---|---:|---:|---:|---:|---:|---|
| Qwen3-1.7B-Q4_K_M.gguf | 95.959338 ± 4.979492 | 12.798955 ± 1.079512 | 0.020843 | 89.657 | 22/30 | trượt |
| Qwen3-1.7B-Q8_0.gguf | 46.278524 ± 12.633736 | 7.501046 ± 0.779091 | 0.002389 | 96.716 | 22/30 | qua |

Q4 trượt same-top 89,657% < 90% dù mean KLD qua và điểm VN không giảm. Chọn Q8 để sweep. Cả hai chỉ đúng 22/30 = 73,33%; gate tương đối không chứng minh chất lượng tuyệt đối tốt. Tốc độ phiên này tăng ở cả prefill và decode với Q4; không ép quan sát theo kỳ vọng chung. Q8 pp512 có stddev/mean khoảng 27,3%, nên cần đọc cùng giới hạn tài nguyên.

## Pilot luồng và sweep chính thức

- Pilot Q8: 10 luồng hoàn tất 5 request, TTFT p95 9,499269 s, ITL p95 0,513457 s, median E2E 13,813545 s; chưa đạt SLO. 4 luồng timeout sau 120 s/26 token ở lượt đo index 2; không có sự kiện ngủ mới, nguyên nhân chưa xác định. Không gán thống kê hoàn chỉnh cho nhóm thiếu mẫu. [Dữ liệu pilot](../../../results/thread-pilot.json).
- Giữ cấu hình 10 luồng đã hoàn tất pilot; chưa chứng minh là số luồng tối ưu. Formal sweep dùng `-t 10 -tb 10`, Q8, `-np 1 2`, context 4096/slot; warm-up hai vòng trên mọi slot và một request đơn trước mỗi đường.
- Bốn rate 0,02/0,04/0,08/0,16 req/s chọn trước sweep từ pilot, cùng chuỗi đến seed 22, gamma shape 1, 20 request/rate, output cố định 32 token, `ignore_eos=true`, prefix chung. Cùng seed/input/output ở mọi mức và số slot.
- SLO giữ nguyên: TTFT p95 ≤ 2 s, ITL p95 ≤ 0,1 s. ITL p95 là p95 qua mean khoảng cách các event SSE có nội dung của từng request. Goodput chỉ đếm request đạt hai ngưỡng. Percentile chỉ tính trên request thành công, phải đọc cùng tỷ lệ lỗi.
- Pilot vượt bound dừng mặc định 5 s. Trước sweep đặt `stop_factor=15` tương ứng 30 s, vẫn timeout 30 s/request, 20 mẫu/mức, dừng sau hai mức không ổn định liên tiếp. Do p95 chỉ xét request thành công, bound 30 s thông thường không thể kích hoạt trước timeout toàn request; giới hạn hoạt động là timeout, số mẫu và hai mức không ổn định.
- Chương trình đo dùng nguyên payload, warm-up, open-loop, summarize và knee của starter; lưu checkpoint sau mỗi rate, giữ một server cho mỗi đường. Nếu resume thì chỉ warm-up lại đường chưa hoàn tất.

| Slot | Rate req/s | Thành công | TTFT p95 (s) | ITL p95 (s) | Goodput req/s | Stable |
|---|---:|---:|---:|---:|---:|---|
| 1 | 0.02 | 19/20 | 12.556490 | 0.752494 | 0.0000 | True |
| 1 | 0.04 | 20/20 | 15.261787 | 0.249208 | 0.0000 | True |
| 1 | 0.08 | 20/20 | 10.616823 | 0.171175 | 0.0000 | True |
| 1 | 0.16 | 20/20 | 17.585971 | 0.144596 | 0.0000 | True |
| 2 | 0.02 | 15/20 | 14.650226 | 0.449774 | 0.0000 | True |
| 2 | 0.04 | 3/20 | 17.408678 | 0.430290 | 0.0000 | True |
| 2 | 0.08 | 0/20 | null | null | 0.0000 | False |
| 2 | 0.16 | 0/20 | null | null | 0.0000 | False |

- Đủ 160 kết quả: 1 slot 79/80 thành công, 2 slot 18/80 thành công. Cả hai knee null và mọi goodput bằng 0. Hai mức cuối của 2 slot đều không ổn định, kích hoạt điều kiện dừng sau mức cuối 0,16 req/s. Kết thúc 20:59:50, lưu JSON/SVG, tiến trình thoát 0.
- Không mở rộng vô hạn xuống dưới 0,02 req/s vì pilot khi không tải đã trượt cả hai SLO. Kết luận chỉ là chưa tìm thấy knee trong dải đã đo, không suy ra không thể đạt ở mọi cấu hình hay rate khác.
- Trong đường 2 slot, một lần kiểm tra chỉ còn 167 MiB RAM trống. Chưa đo page fault, nhiệt hay xung nên không khẳng định nguyên nhân timeout. Sau dừng model: 1660 MiB RAM khả dụng, đĩa trống 2,07 GiB, không còn tiến trình native dưới `models/`. Không có Kernel-Power mới từ 18:38. Yêu cầu giữ máy thức đã được giải phóng, tiến trình hỗ trợ thoát 0.

## Sửa công cụ, tái lập và nghiệm thu

- Sửa provenance checkpoint: từ chối resume khác build, `LLAMA_ARG_*` hoặc `LLAMA_BIN_DIR`; giữ thời điểm gốc của mẫu, lệnh mặc định đo mới. Checkpoint cũ thiếu metadata không tự bổ sung rồi dùng lại. Bốn ca hồi quy mới thất bại trước sửa rồi qua; tổng suite 49 test qua trong 4,09 s. JSON/SVG chính thức không được ghi lại khi sửa công cụ.
- Demo tùy chọn hiện tôn trọng `--ctx` cho cả hai mức cache reuse. Ca CLI context 4096 thất bại trước sửa, mặc định 8192 vẫn qua; sau sửa module checkpoint 8/8 qua. Toàn suite 51 test qua trong 4,52 s.
- `verify.py`: 26 PASS / 0 FAIL / 0 INFO. Đối chiếu độc lập số mẫu, percentile nearest-rank, goodput, gate, knee, hash ba file lớn, BF16 đã xóa, SVG XML, đường dẫn và các ô báo cáo. `git diff --check` sạch. Ba SVG đã render và kiểm tra trực quan.
- Đối chiếu RUBRIC về tái lập, KV, thứ tự prompt, gate, knee và khuyến nghị; giữ kết quả trượt/null, các hạn chế và phần tùy chọn chưa đo. Bản chấm điểm do giảng viên quyết định.
- Tài liệu hướng dẫn đóng góp nằm trong `CONTRIBUTING.md`; tài liệu lab nằm dưới `docs/lab/`. Đường dẫn thư mục test tạm trong hai log hồi quy đã rút gọn, giữ nguyên lỗi/assertion và kết quả test. Không tạo commit/push hay thay đổi mã nguồn trong lượt chỉnh tài liệu.

## Kiểm tra sau chỉnh tài liệu

- Toàn bộ suite: 51 test qua trong 4,46 s; verify.py: 26 PASS, 0 FAIL, 0 INFO.
- 65 file được bảo vệ giữ nguyên SHA256: mã nguồn chạy lab, test, dữ liệu, kết quả JSON/SVG, gate, công cụ kiểm tra, rubric và tài liệu tham khảo. Thời điểm sửa gate không thay đổi.
- Toàn bộ 455 token số trong báo cáo giữ nguyên theo thứ tự; hash hai quant và KLD vẫn khớp, BF16 vẫn đã xóa. Các mẫu lỗi, gate trượt, knee null, phần tùy chọn chưa đo và giới hạn tài nguyên vẫn được trình bày.
- 9 liên kết tài liệu tương đối hợp lệ; kiểm tra khoảng trắng bằng git diff --check đạt. Các biểu đồ giữ nguyên nội dung đã được kiểm tra trực quan.

## Đóng gói bài nộp

- Kiểm tra trước commit: 51 test qua trong 5,00 s; verify.py 26 PASS, 0 FAIL, 0 INFO; git diff --check sạch.
- Nhánh main đã đồng bộ với origin/main trước tạo commit. Phạm vi đóng gói gồm 19 tệp mã nguồn, test, tài liệu, gate và kết quả JSON/SVG.
- Không đưa model, file KLD, binary hay log vào Git. Manifest KLD chỉ chứa thông tin nguồn và kiểm tra để tái lập, không chứa dữ liệu logits.
