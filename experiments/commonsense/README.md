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
