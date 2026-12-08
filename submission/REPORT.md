# LAB 22 · Báo cáo: engine + quant nào cho Trợ lý Vận hành trên máy của chúng tôi?

Nhóm: Đỗ Cao Cường (2A202603612) · Máy: Apple M4, 24 GB RAM (GPU tích hợp, Metal) · Engine + phiên bản: llama.cpp b12977 (commit 1579b0254)
Model: Qwen3-8B (Q4_K_M dùng cho Task 2 và 4) · Ngày đo: 2026-12-08

## Khuyến nghị

Dùng llama.cpp b12977 với **Qwen3-8B Q4_K_M** và **`-np 4`**. Tại knee 0,22 req/s, p95 TTFT là 1,08 s (SLO ≤ 2 s) và goodput 0,21 req/s; ở 0,33 req/s SLO vỡ (lần chạy đầu cho knee 0,33, nên khoảng thực là 0,22–0,33 req/s). Q4_K_M qua cả ba cửa gate (KLD 0,0121 ≤ 0,05; trùng token đầu 91,5 % ≥ 90 %; điểm tiếng Việt không giảm so với Q8_0) và decode nhanh hơn Q8_0 khoảng 1,75 lần (18,9 so với 10,8 token/s), nên không có lý do chọn Q8_0 trên máy này. Lưu ý: sweep chỉ đo Q4_K_M, chưa đo Q8_0.

| | Giá trị | Lấy từ |
|---|---|---|
| Bản quant khuyến nghị | `Qwen3-8B-Q4_K_M.gguf` (qua gate) | `results/quant.json` |
| Số slot (-np) | 4 | `results/sweep.json` |
| Knee dưới SLO (req/s) | 0,22 (lần 2; lần 1 cho 0,33) | `results/sweep.json` |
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

Base logits do tôi tự tính từ `Qwen3-8B-BF16.gguf` (unsloth, sha256 đã kiểm), 8 chunk × 512 token, không phải file của giáo viên. `llama-bench` lặp 5 lần.

| Bản | Kích thước | tg128 (t/s) | pp512 (t/s) | mean KLD | trùng token đầu | PPL / base | Tiếng Việt | Gate |
|---|---|---|---|---|---|---|---|---|
| Q4_K_M | 4,68 GiB | 18,9 ± 0,6 | 224 ± 4 | 0,0121 | 91,5 % | 1,011 | 24/30 (80,0 %) | QUA |
| Q8_0 | 8,11 GiB | 10,8 ± 0,3 | 208 ± 4 | 0,0002 | 98,8 % | 1,001 | 23/30 (76,7 %) | QUA |

- **Quant tăng tốc decode, gần như không tăng tốc prefill.** Decode (tg128) nhanh hơn khoảng 1,75 lần vì bị giới hạn bởi băng thông bộ nhớ và Q4_K_M đọc ít byte hơn. Prefill (pp512) chỉ hơn 7 % (224 so với 208 t/s), vì prefill bị giới hạn bởi tính toán.
- **Chất lượng:** Q4_K_M lệch phân phối rõ hơn Q8_0 (KLD 0,0121 so với 0,0002; đổi token đầu 8,5 % so với 1,2 %), nhưng vẫn trong ngưỡng.
- **Tiếng Việt:** Q4_K_M được 24/30, Q8_0 được 23/30. Chênh 1 câu trên 30 là nhiễu, không phải bằng chứng Q4_K_M tốt hơn. Vì vậy mức giảm so với bản lớn nhất là −3,3 điểm (tức không giảm).
- **Cửa 2 (context dài) không đo** vì là tùy chọn trong lab.

![Quant ladder](../results/quant.svg)

## 4 · Knee

Tải open-loop (Poisson), Qwen3-8B Q4_K_M, 20 request mỗi mức, SLO ghi trước khi đo: TTFT p95 ≤ 2 s, ITL ≤ 100 ms. Số dưới đây là **lần chạy thứ hai** (`results/sweep.json`, rate thấp hơn); lần chạy đầu nằm ở cuối mục.

| -np | Rate thử (req/s) | p95 TTFT (s) | ITL p50 (ms) | Knee dưới SLO |
|---|---|---|---|---|
| 1 | 0,05 / 0,10 / 0,15 / 0,22 | 2,37 / 3,11 / 4,51 / 5,09 | 71–75 | không có (vỡ ngay ở 0,05) |
| 2 | 0,05 / 0,10 / 0,15 / 0,22 | 0,58 / 2,01 / 4,25 / 11,33 | 84–93 | **0,05 req/s** |
| 4 | 0,05 / 0,10 / 0,15 / 0,22 / 0,33 | 0,68 / 0,58 / 0,73 / 1,08 / 7,18 | 57–81 | **0,22 req/s** |

- `-np 4` có knee cao nhất: 0,22 req/s (p95 TTFT 1,08 s, goodput 0,21 req/s). Ở 0,33 req/s p95 TTFT là 7,18 s nên vỡ SLO.
- `-np 2` chỉ giữ SLO ở 0,05 req/s (ở 0,10 req/s p95 TTFT là 2,01 s, vượt SLO 0,01 s). `-np 1` vỡ SLO ngay ở mức thấp nhất đã thử (0,05 req/s, 2,37 s), nên knee của nó nằm dưới 0,05 req/s.
- Giá của việc thêm slot là ITL: p50 lúc tải nhẹ khoảng 71 ms ở `-np 1`, 84 ms ở `-np 2`, 57–72 ms ở `-np 4`. Chênh giữa các mức không đơn điệu và lần chạy đầu cho thứ tự khác (61 → 68 → 73 ms), nên tôi không kết luận chắc về giá ITL; ITL vẫn dưới SLO 100 ms ở mọi mức dưới knee.
- Thứ hạng ổn định giữa hai lần chạy: `-np 4` > `-np 2` > `-np 1`. Giá trị knee thì không ổn định (xem dưới).

**Hai lần chạy cho kết quả khác nhau.** Lần chạy đầu cho knee của `-np 4` là 0,33 req/s (p95 TTFT 0,96 s ở 0,33; 3,94 s ở 0,44). Lần hai cho 0,22 req/s (7,18 s ở 0,33). Với `-np 2` ở 0,22 req/s, p95 TTFT là 2,62 s (lần 1) so với 11,33 s (lần 2). Chênh lệch lớn như vậy cho thấy p95 của 20 request rất nhạy với một vài request chậm và với trạng thái máy (lần hai chạy ngay sau Task 3 với model BF16 16 GB vừa chiếm RAM, máy có thể còn nóng hoặc bộ nhớ còn bị xáo trộn). Khuyến nghị dùng giá trị thận trọng hơn: **knee ≈ 0,22 req/s** (lần 2); khoảng thực của `-np 4` nằm giữa 0,22 và 0,33 req/s.

![Knee](../results/sweep.svg)

## Giới hạn

- Việc tải Q8_0 (hoàn tất 19:38) chạy chồng lên lúc đo Task 2, có thể làm TTFT chậm hơn thực tế. Hai biến thể B cho TTFT gần như bằng nhau (16,90 và 16,90 s) nên nhiễu có vẻ nhỏ, nhưng tôi không kiểm chứng bằng lần chạy lại.
- Task 2: lượt đầu của A đã có `cache_n` ≈ 2.992 (TTFT 0,35 s), nên số liệu không chứa lượt prefill lạnh của A.
- Task 4: mỗi mức chỉ 20 request, p95 của 20 mẫu là giá trị thứ 19 nên rất nhạy với một request chậm. Mỗi mức tải chạy một lần, chưa lặp.
- Task 4: knee của `-np 4` đổi từ 0,33 (lần 1) xuống 0,22 req/s (lần 2); `-np 1` vỡ SLO ngay ở 0,05 req/s nên knee thật chưa biết (< 0,05).
- Tải dùng một prefix 3k token chung cho mọi request (`--prefix shared`), thuận lợi cho cache; ở tải thật với prefix khác nhau, knee sẽ thấp hơn.
- Các số chỉ áp dụng cho Apple M4 24 GB, Qwen3-8B Q4_K_M, llama.cpp b12977; máy khác sẽ cho knee khác.
- Task 3: base logits tự tính từ BF16 của unsloth, không phải file của giáo viên; chỉ 8 chunk × 512 token (4.096 token) nên KLD có sai số mẫu. 30 task tiếng Việt quá ít để phân biệt Q4_K_M và Q8_0 (chênh 1 câu). Cửa 2 (context dài) chưa đo.
- Task 3 chạy sau khi tải xong, nhưng bước tải BF16 16 GB và việc tính base logits làm RAM căng; `llama-bench` có thể bị nhiễu nhẹ, độ lệch chuẩn ghi trong bảng.
- Sweep (Task 4) chỉ đo Q4_K_M; chưa so với Q8_0 nên khuyến nghị "Q4_K_M + `-np 4`" dựa vào tốc độ decode và gate, không phải một sweep của Q8_0.
