# DoRA Commonsense

Nhánh này dùng LLaMA2-7B và LLaMA3-8B base trên BoolQ, PIQA, HellaSwag và ARC-c. Phạm vi gồm đánh giá
adapter DoRA công bố và tự huấn luyện QDoRA từ checkpoint base. Các file của lượt thử ngắn trước đây
nằm trong lịch sử Git đến commit `8f9c372`. [DoRA v6](https://arxiv.org/html/2402.09353v6)

## Dữ liệu và adapter dùng chung

```sh
python -m experiments.commonsense.prepare_data
python -m experiments.commonsense.study_data
python -m unittest discover -s tests -v
```

`inputs.json` giữ revision, checksum và số mẫu nguồn. Lệnh chuẩn bị dữ liệu lưu cache ngoài các file
được Git theo dõi. `paper_reference.json` giữ số liệu tham chiếu của bài báo.

`study_data` xác minh từng dòng của Commonsense170K theo tám file train gốc cùng revision.
Corpus theo thứ tự BoolQ, PIQA, SIQA, HellaSwag, WinoGrande, ARC-c, ARC-e và OBQA. Lấy đúng 5.000 mẫu
không hoàn lại bằng seed 42 và phân bổ theo tỷ lệ nguồn. Các mẫu dev cùng các prompt trùng với test
bị loại khỏi danh sách ứng viên. Manifest lưu ID, hash từng mẫu, số lượng mỗi nguồn và checksum file
train dùng chung cho hai mô hình. [LLM-Adapters](https://github.com/AGI-Edgerunners/LLM-Adapters/tree/816657208af4db747803f87ba40a4c71383fed7a)

## Experiment 1 · Đánh giá adapter của tác giả

Mỗi checkpoint tác giả được ghim theo revision và SHA-256. Cấu hình thực tế của cả hai là DoRA rank 16,
alpha 32. Script đổi tensor độ lớn từ định dạng PEFT cũ sang định dạng hiện tại, rồi so khớp toàn bộ
tên và shape với adapter gắn vào backbone. Revision base của nhóm lấy từ `inputs.json`. Metadata adapter
công bố ghi ID base và không ghi revision. [Adapter của tác giả](https://huggingface.co/sliuau/DoRA-weights/tree/c266e51523330848a9ea493054a43af7dfa737be/llama_dora_commonsense_checkpoints)

```sh
python -m pip install -r experiments/commonsense/requirements-study.txt
python -m experiments.commonsense.study_model --model llama2-7b
python -m experiments.commonsense.study_eval --experiment reproduction --model llama2-7b --smoke 20
python -m experiments.commonsense.study_eval --experiment reproduction --model llama2-7b
```

Dùng PyTorch CUDA từ 2.6 để nạp adapter `.bin` đã xác minh. Bản FP16 gộp adapter trước khi chấm. Với
LLaMA3-8B trên hai T4, thêm `--placement balanced`. Nếu cần hạ bộ nhớ, dùng `--precision nf4` trong
thư mục output riêng và báo cáo thay đổi. Chấm beam 4, tối đa 32 token mới, batch 1 và parser theo mã
tác giả. Thứ tự là BoolQ, PIQA, ARC-c, HellaSwag. `--tasks` chạy tiếp từng bộ nếu cần. Chạy lại cùng
lệnh trong cùng thư mục để tiếp tục từ chunk đã lưu. Dùng `--budget-seconds` để dừng trước giới hạn phiên.

## Experiment 2 · QDoRA từ base model

Hai mô hình dùng cùng file 5.000 mẫu theo seed 42. Mỗi lượt khởi tạo một adapter PEFT mới từ base NF4,
rank 16, alpha 32, FP16 compute và học cả độ lớn lẫn hướng. Giữ template cùng loss toàn chuỗi và phần
đuôi đáp án khi quá 256 token. Kiểm tra loss hữu hạn trước khi huấn luyện.

```sh
CUDA_VISIBLE_DEVICES=0 python -m experiments.commonsense.study_train --model llama2-7b --smoke-steps 20
CUDA_VISIBLE_DEVICES=0 python -m experiments.commonsense.study_train --model llama2-7b
CUDA_VISIBLE_DEVICES=0 python -m experiments.commonsense.study_train --model llama2-7b --resume
python -m experiments.commonsense.study_eval --experiment self_training --model llama2-7b \
  --training-run runs/commonsense/study/self_training/llama2-7b/train
```

Chạy một GPU với micro-batch 1 và tích lũy 16 bước giúp giữ batch hiệu dụng 16. Huấn luyện một epoch
gồm khoảng 313 bước. Dùng AdamW, LR 1e−4, lịch tuyến tính, warmup 20 bước và gradient checkpointing.
Lưu checkpoint mỗi 50 bước với adapter, optimizer, scheduler, scaler, RNG và trạng thái Trainer.
Khi đặt `--budget-seconds`, trainer dừng ở ranh giới bước và lưu checkpoint để tiếp tục. Dùng cùng
mã, GPU, bộ thư viện và manifest khi truyền `--resume`. Bộ chấm Experiment 2 dùng adapter của lượt đầy đủ.

## Tổng hợp báo cáo

```sh
python -m experiments.commonsense.study_report --output runs/commonsense/study-report
```

`comparison.csv` đối chiếu số bài báo và số thực nghiệm. `benchmarks.csv` ghi từng bộ, tổng mẫu,
lỗi parse và chênh lệch điểm phần trăm. Báo cáo HTML theo IMRaD nhúng biểu đồ accuracy, tỷ lệ tham số
và thời gian đã đo. Mỗi cấu hình cần đủ 16.322 dự đoán theo ID trước khi được điền điểm. Trung bình
được tính lại trên bốn bộ. Experiment 1 dùng mốc DoRA cùng rank. Experiment 2 dùng LoRA paper làm tham chiếu.

## Chạy trên Kaggle

Tạo notebook riêng tư từ một commit Git và chỉ đóng gói các file mã đã chọn. Ví dụ dưới đây tạo và
lưu notebook smoke cho LLaMA2-7B. Gắn secret `HF_TOKEN` trên giao diện Kaggle trước khi chạy GPU.
[Kaggle CLI và Secrets](https://github.com/Kaggle/kaggle-cli/blob/main/docs/kernels.md)

Với `--verified-mirror`, notebook tải các shard từ bản phân phối Nous Research đã ghim và so từng file
với checksum hoặc mã Git blob của revision Meta trong `verified_base/sources.json`. LLaMA2-7B dùng các
file cấu hình Meta đã xác minh cùng tokenizer SentencePiece khớp checksum. LLaMA3-8B khớp cả các file
cấu hình và tokenizer dùng để chạy. Chế độ này không cần truyền token lên notebook. Repo phân phối và
checksum được ghi lại trong mỗi run. [Bản phân phối LLaMA2](https://huggingface.co/NousResearch/Llama-2-7b-hf/tree/8efe6c9b93655b934e27bd9981e3ec13e55aee9d) · [Bản phân phối LLaMA3](https://huggingface.co/NousResearch/Meta-Llama-3-8B/tree/315b20096dc791d381d514deb5f8bd9c8d6d3061)

```sh
python -m experiments.commonsense.study_kaggle --owner <user> --action reproduction --model llama2-7b \
  --smoke 20 --budget-seconds 3200 --output runs/commonsense/kaggle-reproduction-smoke
kaggle kernels push -p runs/commonsense/kaggle-reproduction-smoke --no-run
```

- `reproduction` đánh giá adapter tác giả. Bỏ `--smoke` cho lượt đầy đủ của từng model. Khi cần hai GPU
  cho FP16, truyền `--placement balanced` và chọn `NvidiaTeslaT4` cho phiên Kaggle.
- `train` chạy QDoRA 5K hoặc một lượt pilot riêng khi có `--smoke 20`. Với phiên sau, truyền
  `--resume --input-kernel <user>/<notebook-train-truoc> --revision <commit-cua-phien-truoc>`.
- `self-eval` nhận output train qua `--input-kernel <user>/<notebook-train>` và chấm adapter đã hoàn tất.
- `report` tổng hợp bằng CPU. Truyền `--input-kernel` nhiều lần để lấy output mới nhất cho từng model và experiment.

Khi chấm qua nhiều phiên, chuyển output từ notebook trước bằng `--input-kernel` và giữ cùng
`--action`, model, precision và placement. `--name-suffix` tạo slug mới cho phiên kế tiếp. Có thể
chia lần chạy theo `--tasks boolq piqa arc_c` rồi `--tasks hellaswag`. Kết quả nằm dưới
`/kaggle/working/study`. Lưu phiên hoàn tất bằng Save & Run All và dùng output của phiên đã lưu để tiếp tục.
Dành thời gian cho thao tác lưu trước khi phiên kết thúc. Kiểm tra tốc độ từ lượt smoke và quota thực tế
trước khi đặt ngân sách cho lượt đầy đủ. Chỉ lưu checkpoint, dữ liệu và dự đoán trong notebook riêng tư hoặc
thư mục `runs/` cục bộ.
