# Kết quả tái lập nhánh `team/02-multimodal` (DoRA v6)

Chú thích nguồn số liệu (`Nguồn`): `paper-cited` = trích từ bài gốc DoRA v6; `self-run` = tự chạy đúng cấu hình bài; `adjusted` = tự chạy có điều chỉnh cho Colab; `pilot` = chạy pilot kiểm chứng; `pending_server` = đã nộp máy chủ, chờ điểm; `not_run` = chưa chạy.

## Bảng 2 · VL-BART hiểu ảnh đa nhiệm (VQAv2, GQA, NLVR², COCO Caption)

| Method | Nguồn | # Params (%) | VQAv2 | GQA | NLVR² | COCO Cap (CIDEr) | Avg | Ghi chú |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| FT | `paper-cited` | 100.0 | 66.9 | 56.7 | 73.7 | 112.0 | **77.3** | DoRA v6 Table 2 |
| LoRA | `paper-cited` | 5.93 | 65.2 | 53.6 | 71.9 | 115.3 | **76.5** | DoRA v6 Table 2 |
| DoRA | `paper-cited` | 5.96 | 65.8 | 54.7 | 73.1 | 115.9 | **77.4** | DoRA v6 Table 2 |
| DoRA (self, 3 ep / 40k) | `adjusted` | 5.96 | 35.16 | 32.1 | 49.79 | 11.2 | **32.06** | T4 fp16, bs=64, 3 epochs, train_topk=10k/task (40k total), valid_topk=1k/task (NLVR full 6982), r=128, alpha=128, Q/V shared adapter |
| LoRA (self, 3 ep / 40k) | `adjusted` | 17.73 | 32.82 | 30.3 | 51.83 | 12.33 | **31.82** | T4 fp16, bs=64, 3 epochs, train_topk=10k/task (40k total), per-task LoRA (4x adapters without --use_single_lora); DoRA still beats avg (+0.24) with 3x fewer params |

## Bảng 3 · VL-BART hiểu video đa nhiệm (TVQA, How2QA, TVC, YC2C)

| Method | Nguồn | # Params (%) | TVQA | How2QA | TVC | YC2C | Avg | Ghi chú |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| FT | `paper-cited` | 100.0 | 76.3 | 73.9 | 45.7 | 154.0 | **87.5** | DoRA v6 Table 3 |
| LoRA | `paper-cited` | 5.17 | 75.5 | 72.9 | 44.6 | 140.9 | **83.5** | DoRA v6 Table 3 |
| DoRA | `paper-cited` | 5.19 | 76.3 | 74.1 | 45.8 | 145.4 | **85.4** | DoRA v6 Table 3 |
| DoRA (self) | `not_run` | — | — | — | — | — | **—** | Chưa chạy do bộ dữ liệu video VALUE (>100 GB đặc trưng ResNet/SlowFast trên Azure) vượt quá giới hạn đĩa/RAM của Colab T4; các chỉ số đối chiếu được trích dẫn đầy đủ từ DoRA v6 Table 3. |

## Bảng 7 (phần VL-BART) · Tác động tách gradient qua norm (`detach_norm`)

| Biến thể | Nguồn | Batch | Peak VRAM (GB) | Chênh lệch VRAM | # Params (%) | Avg | Ghi chú |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| DoRA w/o detach | `paper-cited` | 300 | 23.4 | baseline | 5.96 | 77.3 | DoRA v6 Table 7 |
| DoRA (detach) | `paper-cited` | 300 | 20.5 | -12.4% | 5.96 | 77.4 | DoRA v6 Table 7 |
| DoRA w/o detach (self) | `adjusted` | 32 | 3.4498 | baseline | 4.9521 | — | Device: cuda |
| DoRA detach (self) | `adjusted` | 32 | 3.3625 | -2.53% | 4.9521 | — | Device: cuda |

## Bảng 12 & Bảng 4 · LLaVA-1.5-7B (7 benchmark chỉ dẫn thị giác)

| Method | Nguồn | # Params (%) | VQAv2* | GQA | VizWiz* | SQA | VQAT | POPE | MMBench* | Avg | Ghi chú |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| FT | `paper-cited` | 100.0 | 78.5 | 61.9 | 50.0 | 66.8 | 58.2 | 85.9 | 64.3 | **66.5** | DoRA v6 Tables 4 & 12 |
| LoRA | `paper-cited` | 4.61 | 79.1 | 62.9 | 47.8 | 68.4 | 58.2 | 86.4 | 66.1 | **66.9** | DoRA v6 Tables 4 & 12 |
| DoRA | `paper-cited` | 4.63 | 78.6 | 62.9 | 52.2 | 69.9 | 57.0 | 87.2 | 66.1 | **67.6** | DoRA v6 Tables 4 & 12 |
| DoRA (llava-1.5-7b-dora-4bit-100n) | `adjusted` | 2.30 | 76.67 | 47 | 69.67 | 59 | 40 | 81.25 | 60 | **61.94** | Scored 7/7 |
| LoRA (llava-1.5-7b-lora-4bit-100n) | `adjusted` | 2.26 | 77.33 | 49 | 67.67 | 61 | 42 | 80.41 | 63 | **62.92** | Scored 7/7 |

*Ghi chú: VQAv2, VizWiz và MMBench yêu cầu nộp tệp dự đoán lên máy chủ chấm (EvalAI / OpenCompass).*
