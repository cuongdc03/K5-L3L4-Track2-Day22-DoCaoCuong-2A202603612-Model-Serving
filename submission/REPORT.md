# LAB 22 · Báo cáo: engine + quant nào cho Trợ lý Vận hành trên máy của chúng tôi?

Nhóm: Đỗ Cao Cường (2A202603612) · Máy: Apple M4, 24 GB RAM (GPU tích hợp, Metal) · Engine + phiên bản: llama.cpp b12977 (commit 1579b0254)
Model: Qwen3-8B (Q4_K_M dùng cho Task 2 và 4) · Ngày đo: 2026-12-08

## Khuyến nghị

[điền 2–3 câu: dùng engine nào, bản quant nào, mấy slot (-np); throughput hoặc goodput tại knee dưới SLO; bản đó qua gate hay không.]

| | Giá trị | Lấy từ |
|---|---|---|
| Bản quant khuyến nghị | [điền tên file] | `results/quant.json` |
| Số slot (-np) | 4 (sơ bộ, theo Q4_K_M) | `results/sweep.json` |
| Knee dưới SLO (req/s) | 0,33 (sơ bộ, theo Q4_K_M) | `results/sweep.json` |
| SLO đã ghi trước khi đo | TTFT p95 ≤ 2 s · ITL ≤ 100 ms | `results/sweep.json` |

## 1 · KV calculator

Công thức: bytes/token = 2 (K và V) × số layer × kv_heads × head_dim × bytes mỗi phần tử (f16 = 2), đọc từ `config.json`. Với q8_0, mỗi 32 phần tử tốn 34 byte (1,0625 byte/phần tử).

| Config | Layer | kv_heads | head_dim | bytes/token (f16) | MiB @ 4096 |
|---|---|---|---|---|---|
| Qwen3-0.6B | 28 | 8 | 128 | 114.688 | 448 |
| Qwen3-1.7B | 28 | 8 | 128 | 114.688 | 448 |
| Qwen3-4B | 36 | 8 | 128 | 147.456 | 576 |
| Qwen3-8B | 36 | 8 | 128 | 147.456 | 576 |
| Qwen3-14B | 40 | 8 | 128 | 163.840 | 640 |

Đối chiếu với llama-server (Qwen3-8B Q4_K_M, `-c 4096`, `-np 1`, chạy với `-v`, lấy dòng `llama_kv_cache: size` của lần cấp phát thật, không lấy lần thử "fit" 0,00 MiB):

| Cache | Công thức | Server | Lệch |
|---|---|---|---|
| f16 | 576,00 MiB | 576,0 MiB | 0,00 % |
| q8_0 | 306,00 MiB | 306,0 MiB | 0,00 % |

Hai số khớp hoàn toàn nên không có gì để giải thích. q8_0 nhỏ hơn f16 khoảng 47 %, tức cùng RAM chứa được gần gấp đôi context hoặc số slot. Công thức này chỉ đúng cho model attention thuần (Qwen3); với model hybrid hoặc MLA hàm từ chối thay vì trả số sai.

## 2 · Thứ tự prompt

**Dự đoán (viết trước khi đo):**
- Layout A: lượt 1 phải prefill lạnh cả ~3.032 token (khoảng 30–45 s với 8B Q4_K_M). Từ lượt 2, khối cố định ~2.900 token nằm trong cache nên `cache_n` ≈ 2.900 và chỉ tính lại phần giờ + câu hỏi. TTFT trung vị chỉ còn vài giây.
- Layout B (reuse 0): giờ nằm ở đầu và đổi mỗi lượt nên prefix chung gần như bằng 0. `cache_n` ≈ 0 và `prompt_n` ≈ 3.032 ở mọi lượt, TTFT gần bằng lượt lạnh (~30–45 s), chậm hơn A khoảng 8–10 lần.
- Layout B (reuse 256): tôi đoán `--cache-reuse` chỉ cứu được một phần, `cache_n` tăng nhưng không về mức của A. Lý do: reuse dịch các khối khớp ≥ 256 token, còn token mới ở đầu vẫn phải tính lại.

**Kết quả đo** (Qwen3-8B Q4_K_M, `-np 1`, 20 lượt mỗi biến thể, trung vị):

| Biến thể | TTFT | prompt_n | cache_n |
|---|---|---|---|
| A · reuse 0 | 0,37 s | 42 | 2.990 |
| B · reuse 0 | 16,9 s | 3.018 | 14 |
| B · reuse 256 | 16,9 s | 3.018 | 14 |

**So với dự đoán:**
- Đúng hướng với A và B: A giữ ~2.990 token trong cache, B gần như mất hết (`cache_n` = 14, chỉ khớp được vài token mở đầu chung).
- Sai về độ lớn: B chậm hơn A khoảng 46 lần, không phải 8–10 lần, vì A nhanh hơn dự đoán nhiều (0,37 s, tôi đoán vài giây). B cũng nhanh hơn dự đoán (16,9 s thay vì 30–45 s), tức prefill của máy này khoảng 180 token/s.
- Sai về `--cache-reuse 256`: tôi đoán cứu được một phần, thực tế **không cứu gì** (cache_n vẫn 14, TTFT 16,9 s). Giờ ở đầu prompt đổi nên mọi khớp phía sau bị chặn, reuse chỉ có tác dụng khi prompt mới bỏ bớt một đoạn.
- Kết luận: đặt phần thay đổi (giờ, câu hỏi) ở cuối prompt, khối cố định ở đầu. Đây là quyết định rẻ nhất để giảm TTFT.

![TTFT theo lượt](../results/prompt_order.svg)

## 3 · Quant ladder và gate

Ngưỡng (đã ghi trong `submission/gate.json` trước khi đo): mean KLD ≤ 0,05 · trùng token đầu ≥ 90 % · điểm 30 task tiếng Việt giảm ≤ 5 điểm so với bản lớn nhất. Lý do: trợ lý gọi tool và trả lời tiếng Việt nên lệch phân phối nhỏ chấp nhận được, nhưng đổi token đầu quá 10 % hoặc mất hơn 5 điểm trên việc thật là sai việc; ngưỡng lấy theo mức tham chiếu của đề.

[điền: bảng kích thước, tg t/s ± độ lệch, pp t/s, mean KLD, same-top %, điểm tiếng Việt, qua/trượt gate. Quant tăng tốc pha nào, không tăng tốc pha nào?]

![Quant ladder](../results/quant.svg)

## 4 · Knee

Tải open-loop (Poisson), Qwen3-8B Q4_K_M, 20 request mỗi mức, SLO ghi trước khi đo: TTFT p95 ≤ 2 s, ITL ≤ 100 ms.

| -np | Rate thử (req/s) | p95 TTFT (s) | ITL p50 (ms) | Knee dưới SLO |
|---|---|---|---|---|
| 1 | 0,22 / 0,33 / 0,44 | 3,79 / 4,74 / 6,69 | 61 | không có (đã vỡ ở mức thấp nhất) |
| 2 | 0,22 / 0,33 / 0,44 / 0,55 / 0,66 | 2,62 / 2,94 / 3,67 / 3,63 / 16,55 | 68–85 | không có (đã vỡ ở mức thấp nhất) |
| 4 | 0,22 / 0,33 / 0,44 / 0,55 | 0,63 / 0,96 / 3,94 / 24,56 | 73–137 | **0,33 req/s** |

- Chỉ `-np 4` giữ được SLO ở bất kỳ mức nào đã thử: knee 0,33 req/s (p95 TTFT 0,96 s). Ở 0,44 req/s nó đã vỡ (3,94 s), ở 0,55 req/s hàng chờ dài ra và có 8 lỗi.
- `-np 1` và `-np 2` vỡ SLO ngay ở 0,22 req/s, nên knee của chúng nằm dưới dải đã thử. Tôi không biết giá trị thật, chỉ biết là < 0,22 req/s. Không nên đọc "không có knee" là "knee bằng 0".
- Giá của việc thêm slot là ITL: p50 lúc tải nhẹ tăng 61 → 68 → 73 ms (`-np` 1 → 2 → 4), và ở `-np 4` quá knee ITL p50 nhảy lên 137 ms, vượt SLO 100 ms.
- Goodput lớn nhất lại thuộc `-np 2` (0,41 req/s ở rate 0,55), cao hơn `-np 4` (0,29 req/s), nhưng tại mức đó p95 TTFT đã 3,6 s nên không qua SLO. Knee chỉ tính các mức còn dưới SLO.

![Knee](../results/sweep.svg)

## Giới hạn

- Việc tải Q8_0 (hoàn tất 19:38) chạy chồng lên lúc đo Task 2, có thể làm TTFT chậm hơn thực tế. Hai biến thể B cho TTFT gần như bằng nhau (16,90 và 16,90 s) nên nhiễu có vẻ nhỏ, nhưng tôi không kiểm chứng bằng lần chạy lại.
- Task 2: lượt đầu của A đã có `cache_n` ≈ 2.992 (TTFT 0,35 s), nên số liệu không chứa lượt prefill lạnh của A.
- Task 4: mỗi mức chỉ 20 request, p95 của 20 mẫu là giá trị thứ 19 nên rất nhạy với một request chậm. Mỗi mức tải chạy một lần, chưa lặp.
- Task 4: dải rate tự chọn không đủ thấp cho `-np 1` và `-np 2`, nên chưa biết knee thật của hai mức này (chỉ biết < 0,22 req/s). `-np 1` chỉ đo được 3 mức rate vì vòng thang dừng sớm.
- Tải dùng một prefix 3k token chung cho mọi request (`--prefix shared`), thuận lợi cho cache; ở tải thật với prefix khác nhau, knee sẽ thấp hơn.
- Các số chỉ áp dụng cho Apple M4 24 GB, Qwen3-8B Q4_K_M, llama.cpp b12977; máy khác sẽ cho knee khác.
- Chưa đo Task 3 (quant ladder, gate): thiếu file base logits KLD và chưa so Q4_K_M với Q8_0, nên chưa có cơ sở để khuyến nghị bản quant.
