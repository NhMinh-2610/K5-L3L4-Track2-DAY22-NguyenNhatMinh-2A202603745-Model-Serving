# LAB 22 · Serving model bằng số đo trên máy RAM 8 GB

Người thực hiện: **Nguyễn Nhât Minh — 2A202603745**. Các số liệu trong báo cáo được đo trên cấu hình bên dưới.

Máy: Windows 11, Intel Core i5-1235U (10 core / 12 logical processor), RAM 8 GB danh nghĩa (7,63 GiB usable), Intel UHD Graphics. Chạy **CPU**, GPU layers 0; cắm sạc. Engine: llama.cpp **b12977**, 1.1.1-dev, commit **1579b0254**, Clang 22.1.8 Windows x86_64, backend Alder Lake. Ngày đo: **08/12/2026**, Asia/Saigon.

Model: Qwen3-1.7B Q4_K_M và Q8_0, nhỏ hơn Qwen3-8B của đề vì RAM 8 GB. Các thí nghiệm/model chạy tuần tự. Bench và server chính dùng 10 luồng; base BF16 tạo với 4 luồng.

## Khuyến nghị

**Chưa có cấu hình được chứng minh đạt đồng thời TTFT p95 ≤ 2 s và ITL p95 ≤ 100 ms trong dải đã đo.** Qwen3-1.7B-Q8_0 là bản giữ lại sau gate; không chọn Q4_K_M vì trượt same-top. Dùng Q8, 10 luồng, `-np 1` làm mốc nghiên cứu tiếp để tiết kiệm KV, chưa khuyến nghị triển khai dưới SLO đã chốt. Điểm đúng 22/30 cũng chưa bảo đảm chất lượng vận hành.

| | Giá trị | Lấy từ |
|---|---|---|
| Bản quant khuyến nghị | Qwen3-1.7B-Q8_0 (qua gate tương đối) | `results/quant.json` |
| Số slot (-np) | 1 (mốc nghiên cứu, chưa đạt cả hai SLO) | `results/sweep.json` |
| Knee đạt cả hai SLO (req/s) | Không tìm thấy trong dải đã đo | `results/sweep.json` |
| SLO ghi trước đo | TTFT p95 ≤ 2 s · ITL p95 ≤ 100 ms | quy ước bên dưới |

## 1 · KV calculator

Với attention GQA chuẩn: **bytes/token = 2 (K,V) × layers × kv_heads × head_dim × bytes/element**. F16 dùng 2 byte/element; đọc `head_dim` tường minh trong config.

| Config | Layers | KV heads | Head dim | B/token F16 | MiB ở 4096 token |
|---|---:|---:|---:|---:|---:|
| Qwen3-0.6B | 28 | 8 | 128 | 114688 | 448 |
| Qwen3-1.7B | 28 | 8 | 128 | 114688 | 448 |
| Qwen3-14B | 40 | 8 | 128 | 163840 | 640 |
| Qwen3-4B | 36 | 8 | 128 | 147456 | 576 |
| Qwen3-8B | 36 | 8 | 128 | 147456 | 576 |

Qwen3-1.7B: 2 × 28 × 8 × 128 × 2 = **114688 B/token**. Đối chiếu `llama-server -c 4096 -np 1 -ctk f16 -ctv f16 -v`: tính **448.00 MiB**, server **448.00 MiB**, lệch **0.00%**, đạt yêu cầu ≤ 2%. Đây chỉ là KV, chưa gồm weights và buffer tính toán. 2 slot giữ 4096 token/slot cần 896 MiB KV theo công thức.

## 2 · Thứ tự prompt

**Dự đoán đã viết trước đo, có tham khảo README:** A tái dùng prefix tốt hơn B; `--cache-reuse 256` không khôi phục được toàn bộ prefix phía sau timestamp mới. Ba biến thể đều dùng Q4_K_M, một slot, context 4096, temperature 0, output tối đa 8 token; loại một lượt warm-up trước các lượt đo.

| Biến thể | Lượt | TTFT median (ms) | TTFT mean (ms) | prompt_n median | cache_n median |
|---|---:|---:|---:|---:|---:|
| A·reuse 0 | 20 | 3261 | 3303 | 42.5 | 2990 |
| B·reuse 0 | 20 | 52343 | 57437 | 3018.5 | 14 |
| B·reuse 256 | 20 | 42397 | 45715 | 3018.5 | 14 |

B/reuse0 chậm hơn A **16.05 lần** theo median TTFT. Với B/reuse256, median TTFT thấp hơn B/reuse0 khoảng **19.0%** trong phiên này, nhưng median cache vẫn **14**, prompt phải tính lại **3018,5 token**: reuse không phục hồi khối prefix dài. Không quy kết riêng mức giảm thời gian cho reuse vì chạy tuần tự, chưa random hóa thứ tự hay kiểm soát tải nền/nhiệt.

Lượt context 8192 trước đó bị Modern Standby và không lưu JSON client; không dùng các timing server cũ thay cho TTFT client. Đã đo lại đủ 60 lượt context 4096 với checkpoint theo lượt, không lỗi trong bộ chính thức. Khi resume, warm-up lại prompt trước đó và không đếm lại mẫu đã lưu.

![TTFT theo lượt](../results/prompt_order.svg)

## 3 · Quant ladder và gate

Gate ghi trong `submission/gate.json` **trước khi tạo base**: mean KLD ≤ **0,05**; same-top ≥ **90%**; giảm điểm VN ≤ **5 điểm phần trăm** so với **Q8_0**. Mục tiêu là giới hạn lệch phân phối và suy giảm theo tác vụ, chưa phải chuẩn chất lượng production.

Base logits tự tạo từ BF16 1.7B trên cùng `data/logix/kld_text.txt`, context **512**, **8 chunk**. Đọc kiểm tra lại bằng BF16: mean KLD ≈ 0, same-top 100%; file **619931604 byte**. Sau đó mới xóa BF16 và tải hai quant. SHA256 base: `47da8770fad6aa7ba1d8033b028e777d52e8d5d45687a2156554efada8b267ee`. Chi tiết: [manifest](../results/kld-base-manifest.json). Các lần đo quant dùng lại file KLD, không cần tải lại BF16.

Tốc độ `llama-bench` pp512 và tg128, **5 lần lặp/model**, mean ± stddev. Điểm VN: đủ 30 task, greedy temperature 0, seed 0, đối chiếu đáp án bằng parser của repo.

| Model | GiB | pp512 token/s | tg128 token/s | Mean KLD | Same-top % | VN | Gate |
|---|---:|---:|---:|---:|---:|---:|---|
| Qwen3-1.7B-Q4_K_M | 1.031 | 96.0 ± 5.0 | 12.8 ± 1.1 | 0.020843 | 89.657 | 22/30 | TRƯỢT |
| Qwen3-1.7B-Q8_0 | 1.708 | 46.3 ± 12.6 | 7.5 ± 0.8 | 0.002389 | 96.716 | 22/30 | QUA |

Q4 nhanh hơn Q8 **70.6% ở decode** và **107.4% ở prefill** trong số đo CPU này. Vì vậy không lặp lại kết luận chung rằng prefill không tăng tốc: quan sát máy này tăng ở cả hai pha. Q8 pp512 có stddev/mean khoảng **27.3%**, RAM và tải nền chưa cách ly, nên không quy mọi chênh lệch cho quant thuần túy.

Q4 qua ngưỡng mean KLD và không giảm điểm VN, nhưng **trượt same-top 89,657% < 90%** nên không được chọn. Q8 qua gate với same-top **96.716%**, mean KLD **0.002389**. Cả hai đúng **22/30 = 73,33%**, drop tương đối 0 điểm; gate tương đối không chứng minh chất lượng tuyệt đối tốt. Ví dụ cả hai trả 1010 cho câu vi00 có đáp án 910. Cửa context dài chưa chạy, ghi null vì là phần tùy chọn.

![Quant ladder](../results/quant.svg)

## 4 · Knee

**SLO và cách hiểu ITL đã ghi trước đo:** TTFT p95 ≤ 2 s. Mỗi request lấy mean khoảng cách giữa các event SSE có nội dung; ITL p95 là p95 qua các mean đó, ngưỡng 100 ms. Đây là gap ở phía client, không phải phép đo GPU từng token độc lập.

Pilot gửi tuần tự 5 request/cấu hình trên Q8: 10 luồng hoàn tất, TTFT p95 **9,499 s**, ITL p95 **513,5 ms**, median E2E **13,814 s**, chưa đạt SLO. Nhóm 4 luồng bị timeout 120 s sau 26 token, không có sự kiện ngủ mới; giữ log và ghi nguyên nhân chưa xác định, không gán thống kê cho nhóm chưa đủ mẫu. Chọn cấu hình 10 luồng đã hoàn tất pilot; đây không phải bằng chứng tối ưu toàn bộ số luồng. [Dữ liệu pilot](../results/thread-pilot.json).

Mỗi mức dùng 20 request Poisson/gamma shape 1, seed 22, rescale thời điểm cuối về `n/rate`; cùng chuỗi câu hỏi ở mọi mức và số slot. Prefix chung, `ignore_eos=true`, output 32 token, context 4096/slot. Warm-up cả hai vòng trên mọi slot rồi đo một request đơn trước khi tải.

| -np | Knee TTFT của starter (req/s) | Knee đạt cả hai SLO (req/s) |
|---|---:|---:|
| 1 | Không có (null) | Không có |
| 2 | Không có (null) | Không có |

| -np | Rate req/s | Thành công /20 | TTFT p95 (s) | ITL p95 (ms) | Xong req/s | Goodput req/s | Đạt cả hai SLO |
|---|---:|---:|---:|---:|---:|---:|---|
| 1 | 0.020 | 19/20 | 12.556 | 752.5 | 0.0185 | 0.0000 | không |
| 1 | 0.040 | 20/20 | 15.262 | 249.2 | 0.0395 | 0.0000 | không |
| 1 | 0.080 | 20/20 | 10.617 | 171.2 | 0.0778 | 0.0000 | không |
| 1 | 0.160 | 20/20 | 17.586 | 144.6 | 0.1397 | 0.0000 | không |
| 2 | 0.020 | 15/20 | 14.650 | 449.8 | 0.0149 | 0.0000 | không |
| 2 | 0.040 | 3/20 | 17.409 | 430.3 | 0.0057 | 0.0000 | không |
| 2 | 0.080 | 0/20 | — | — | 0.0000 | 0.0000 | không |
| 2 | 0.160 | 0/20 | — | — | 0.0000 | 0.0000 | không |

Ví dụ điểm tải thấp nhất của 1 slot: 0.020 req/s, TTFT p95 12.556 s, ITL p95 752.5 ms, 1 lỗi. Số tại điểm này được lấy nguyên từ JSON, không thay bằng goodput tối đa ở điểm khác.

Tăng 1 → 2 slot tăng KV từ 448 → 896 MiB. Ở cùng rate thấp nhất, số lỗi 1 → 5; TTFT p95 12.556 → 14.650 s; ITL p95 752.5 → 449.8 ms. Percentile chỉ trên các request thành công với số lượng khác nhau, nên không coi ITL thấp hơn riêng lẻ là bằng chứng mượt hơn. Throughput hoàn thành cao nhất đã đo: 0.1397 req/s (1 slot), 0.0149 req/s (2 slot); các giá trị này không tự động là tải đạt SLO.

`knee_rate` của starter chỉ xét TTFT p95, không lỗi và heuristic ổn định, dừng ở lần trượt đầu tiên. Cột cả hai SLO bổ sung ITL p95 ≤ 100 ms theo quy ước đã ghi trước đo. Goodput đếm request có TTFT ≤ 2 s và mean ITL ≤ 0,1 s; không đồng nghĩa throughput hay offered rate. Điểm có bất kỳ lỗi nào không được nhận làm knee, kể cả khi heuristic `stable=true`.

Đã giữ nguyên SLO. Pilot mặc định có TTFT p95 9,50 s, lớn hơn bound dừng sớm 5 s của starter; trước sweep đặt `stop_factor=15` (30 s), vẫn giữ timeout request 30 s, tối đa 20 request/mức và dừng sau hai mức không ổn định liên tiếp. Đây là điều chỉnh ngân sách dừng thí nghiệm, không nới SLO. Bộ đo dùng nguyên payload, warm-up, open-loop, summarize và knee của starter, lưu checkpoint sau từng mức.

Lưu ý cơ chế dừng: p95 TTFT chỉ tính trên request thành công, còn timeout 30 s giới hạn toàn bộ request. Vì bound TTFT cũng là 30 s, điều kiện p95 > 30 s thông thường không thể kích hoạt; không coi bound này là lớp bảo vệ hữu hiệu trước các timeout. Trong lượt đo này, các giới hạn thực tế là timeout 30 s/request, 20 request/mức và dừng sau hai mức không ổn định liên tiếp. Với 2 slot, stable=false ở 0,08 và 0,16 req/s, nên cơ chế hai mức liên tiếp kích hoạt sau mức cuối 0,16 req/s; không phải bound độ trễ. Giữ nguyên tham số và số đo lịch sử, không chỉnh ngưỡng sau đo.

Hai điểm 2 slot ở 0,08 và 0,16 req/s đều 0/20 thành công: percentile ghi —, đồ thị không vẽ điểm thiếu; không được đọc thành độ trễ bằng 0.

![Knee](../results/sweep.svg)

## Giới hạn và khả năng tái lập

- RAM trống lúc chuẩn bị/tiếp tục khoảng 0,4–1,2 GiB; một lần kiểm tra trong sweep 2 slot chỉ còn 167 MiB. Đây là dấu hiệu áp lực bộ nhớ, chưa đo page fault để khẳng định nguyên nhân timeout. Máy không cách ly tác vụ nền, không khóa xung hay đo nhiệt độ. Kết quả chỉ áp dụng phiên đo này; file weights vừa đĩa/RAM không bảo đảm SLO.
- p95 với 20 request là nearest-rank thứ 19 nếu cả 20 thành công; khi có lỗi, percentile chỉ trên request thành công nên phải đọc cùng số lỗi. Không nhận điểm có lỗi hoặc hàng chờ không ổn định làm knee.
- Tập VN chỉ 30 câu synthetic LogiX; chênh 1 câu tương đương 3,33 điểm phần trăm. Chưa kiểm context dài 16k/32k, tải từ máy khác, hay chạy bền nhiều giờ. Không ngoại suy sang 8B hoặc engine khác.
- Máy từng Modern Standby ở lượt cũ; lượt đo lại dùng yêu cầu giữ hệ thống/màn hình thức tạm thời, không thay power plan. [API Microsoft](https://learn.microsoft.com/en-us/windows/win32/api/winbase/nf-winbase-setthreadexecutionstate) vẫn tôn trọng thao tác ngủ/đóng nắp của người dùng. Log cũ giữ riêng; mọi kết luận chính dùng JSON client mới.
- Bộ đo cần sửa dừng tiến trình trên Windows (terminate/wait thay SIGINT không được hỗ trợ) và thêm checkpoint prompt theo lượt. Các sửa này có test hồi quy. Demo tùy chọn `--trim-demo` hiện dùng cùng `--ctx` với các biến thể chính; `--ctx 4096` không còn âm thầm cấp context 8192 cho demo. Demo không thuộc số đo chính thức ở đây. Gate không được sửa sau khi thấy số.

Chạy từ root, đặt `LLAMA_BIN_DIR` và thêm cùng thư mục vào PATH trên Windows; `PYTHONUTF8=1`, `LLAMA_ARG_N_GPU_LAYERS=0`. Hai model tải qua tier 8gb, engine Windows CPU b12977. Lệnh tái lập:

```powershell
python steps/1_kv.py --model models/Qwen3-1.7B-Q4_K_M.gguf --config data/configs/Qwen3-1.7B.json --ctx 4096 --cache-types f16
python steps/2_prompt_order.py --model models/Qwen3-1.7B-Q4_K_M.gguf --turns 20 --variants A:0 B:0 B:256 --ctx 4096
python steps/3_quant.py --models models/Qwen3-1.7B-Q4_K_M.gguf models/Qwen3-1.7B-Q8_0.gguf --kld-base models/Qwen3-1.7B-base.kld --ctx 512 --chunks 8 --repeats 5 --reference models/Qwen3-1.7B-Q8_0.gguf
$env:LLAMA_ARG_THREADS = '10'
python steps/4_sweep.py --model models/Qwen3-1.7B-Q8_0.gguf --np 1 2 --rates 0.02 0.04 0.08 0.16 --n 20 --n-predict 32 --seed 22 --slo-ttft 2 --slo-itl 0.1 --timeout 30 --stop-factor 15
python -m pytest -q tests
python verify.py
```

Lệnh prompt trên đo mới toàn bộ mẫu. Chỉ thêm `--resume` để khôi phục một lượt bị ngắt với cùng engine và các biến `LLAMA_ARG_*`/`LLAMA_BIN_DIR`; mẫu đã đủ sẽ không đo lại và giữ thời điểm gốc. Checkpoint cũ chưa lưu build/runtime bị từ chối: hãy lưu trữ riêng trước khi đo mới, không tự bổ sung metadata cho số đo cũ. Các kiểm tra tương thích checkpoint áp dụng cho lượt chạy tiếp theo; bộ số liệu trong báo cáo được lưu theo từng phiên đo.

Lượt đo sử dụng chương trình gọi trực tiếp các hàm sweep của starter, cùng tham số trên, thêm checkpoint sau mỗi mức và ghi `-t 10 -tb 10` tường minh trong argv. Không commit weights, KLD hay server log; giữ các file đó cục bộ để tái lập. Các đồ thị sinh từ JSON đã đo.
