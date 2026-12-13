# Kết quả DoRA Commonsense

Các kết quả thử ngắn trước kế hoạch mới được lưu trong lịch sử Git đến commit `8f9c372`.
Báo cáo theo kế hoạch mới chỉ điền điểm cho các lượt đã chấm đầy đủ trên những split đã ghim.

- [Báo cáo tổng hợp DoRA Commonsense](paper-report/report.html) kèm [bốn biểu đồ SVG](paper-report).
- [Báo cáo hoàn chỉnh DoRA† rank 16](dora-rank16/report.html) và [điểm bốn bộ trên cả hai model](dora-rank16/benchmarks.csv).
- [Báo cáo DoRA rank 32](dora-rank32/report.html) và [điểm đã đối soát](dora-rank32/benchmarks.csv).
- [Báo cáo so sánh với Bảng 1](kaggle-latest/report.html) và [điểm từng benchmark](kaggle-latest/benchmarks.csv).
- [Kết quả BoolQ, PIQA và ARC-c từ log Kaggle](kaggle-table1-2026-12-11.html) và [checksum các file dự đoán đã đối soát](kaggle-phase1-verified.json).
- [Chạy thử DoRA rank 32 trên 80 câu mỗi model](kaggle-r32-smoke.json). Phép đối chiếu Bảng 1 sử dụng toàn bộ split kiểm thử.
- [Notebook Python và mã tải từ Kaggle](../../../notebooks/commonsense/README.md).

Để dựng lại báo cáo tổng hợp từ thư mục dự đoán đã tải về, chạy từ gốc repo.

```bash
python -m experiments.commonsense.paper_report \
  --runs-dir runs/commonsense/study-api/results \
  --output runs/commonsense/paper-report
```
