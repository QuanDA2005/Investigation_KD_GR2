# Gói bổ sung GR2 SFT/KD — 25/10/2026

**BẮT ĐẦU TỪ FILE** `docs/HUONG_DAN_CHAY_TIEP_SFT_KD_GR2.md`.

Gói này CHỈ gồm hai script mới, không chứa hoặc ghi đè `01_frozen.py`, `02_train.py`, dữ liệu hoặc kết quả cũ.

- `scripts/12_run_experiments.py`: gọi scripts gốc để kiểm tra, chạy 1-step, SFT, KD, đánh giá trên dev, ghi log và tạo báo cáo.
- `scripts/13_compare_sft_kd.py`: tạo CSV/Markdown với số liệu thật, so per-query, KD-vs-matched-SFT, kiểm tra split/qrels, bootstrap theo query.
- `docs/HUONG_DAN_CHAY_TIEP_SFT_KD_GR2.md`: hướng dẫn CMD tiếng Việt.

## Cách chép

Từ ZIP, chép **hai file trong thư mục `scripts/`** vào `.\retrieval\scripts\`, và file trong `docs/` vào `.\retrieval\docs\`.

Chạy ở CMD từ thư mục gốc sau khi `.venv` đã kích hoạt:

```cmd
python scripts/12_run_experiments.py --phase check
python scripts/12_run_experiments.py --phase sft --dry-run
python scripts/12_run_experiments.py --phase learn
python scripts/12_run_experiments.py --phase sft --steps 20 --batch 4 --seed 42
python scripts/12_run_experiments.py --phase eval --steps 20 --batch 4 --seed 42
```

Sau khi SFT chạy/đánh giá thành công:

```cmd
python scripts/12_run_experiments.py --phase kd --steps 20 --batch 4 --seed 42
python scripts/12_run_experiments.py --phase eval --steps 20 --batch 4 --seed 42
python scripts/12_run_experiments.py --phase report --steps 20 --batch 4 --seed 42
```

**Chưa xác nhận integration test CUDA thực tế trong Windows của bạn.** Test đã làm: Python compile, command dry-run với CLI giả lập, phân tích 169 records và sinh các bảng từ JSON test fixture. Test fixture không nằm trong ZIP và không phải kết quả nghiên cứu.
