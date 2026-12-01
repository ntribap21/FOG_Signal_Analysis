# Bắt đầu triển khai FoG-STAR Hybrid CNN–CFS–SVM-RBF

## 1. Phạm vi hiện tại

Nhánh FoG-STAR Hybrid đang được phát triển độc lập trên nền source `v5.zip`, không thay đổi GUI và pipeline Daphnet cũ.

Đã triển khai:

- Đọc FoG-STAR CSV tổng hoặc recording-level CSV.
- Ánh xạ 12 kênh AnkleL/R Acc + Gyro.
- Chuẩn hóa nhãn FOG 0/1 hoặc legacy `Label` 1/2 khi được xác minh bằng `fog_severity`.
- Chia recording/task thành Segment, xử lý gap ngắn và không nội suy nhãn.
- Dual-branch preprocessing, windowing, soft Activity targets.
- Chuẩn hóa đơn vị vật lý từ derivative `_mg` sang đơn vị FoG-STAR chuẩn.
- Audit read-only cho nhiều CSV trong thư mục.

Đã bổ sung trong bước hiện tại: batch preparation cho nhiều recording, feature schema bilateral ankle 944 cột và bộ trích xuất deterministic features dựa trên `feature_registry.py`/`signal_processing.py` của v5.

Chưa triển khai: CNN training, CFS trong fold, nested CNN OOF, Soft Context Fusion, SVM hybrid training, calibration/threshold và event evaluator dựa trên predictions. Trích xuất DWT/CWT thật cần PyWavelets trong môi trường chạy.

## 2. Đơn vị tín hiệu: đã xác minh cho recording-level derivative

README FoG-STAR chính thức quy định:

- Accelerometer: g.
- Gyroscope: degree/second (deg/s).
- Sampling frequency: 60 Hz.

File recording-level được cung cấp có hậu tố `_mg` trên cả Acc và Gyro. Đối chiếu 5 mẫu đầu với bản xem dữ liệu gốc cho thấy các giá trị trong derivative lớn hơn đúng khoảng 1000 lần:

- Acc: `-1014.984` tương ứng xấp xỉ `-1.015 g`.
- Gyro: `212.810` tương ứng xấp xỉ `0.2128 deg/s`.

Vì vậy `fogstar_hybrid.py` phiên bản 0.3.0 nhân `0.001` cho các cột có hậu tố `_mg`, áp dụng cho cả Acc và Gyro, trước khi lọc và tạo window. Các cột canonical không có suffix hoặc có suffix `_g` / `_deg_s` / `_dps` được giữ scale 1.0.

Chú ý: `_mg` trên Gyro là tên suffix gây hiểu nhầm; trong derivative đã kiểm tra, nó biểu thị số liệu milli-scaled của đại lượng gyro, không phải milligravity. Quy tắc chuyển đổi được ghi trong `_summary.json` và `_channel_audit.csv`.

Không áp dụng quy tắc này cho file khác có schema khác nếu chưa kiểm tra nguồn và range.

## 3. Audit toàn bộ recording trước preprocessing/training

Chạy audit read-only cho thư mục recording-level:

```powershell
python audit_fogstar_dataset.py `
  --input "E:\TEEP\Datasets\dataset_fog_Borzi\fog_star_recordings" `
  --recursive `
  --output "E:\TEEP\FOG_Research\reports\fogstar_audit"
```

Audit không chỉnh sửa file nguồn, không lọc, không tạo window và không train. Nó xuất:

- `*_recording_audit.csv`: sampling rate, số mẫu, gap, task, FOG ratio, missing labels/signals, status.
- `*_channel_audit.csv`: đơn vị, scale factor, min/max, percentiles từng channel sau chuẩn hóa.
- `*_subject_audit.csv`: tổng hợp theo Subject.
- `*_errors.csv`: file không đọc được hoặc sai schema.
- `*_summary.json`: cấu hình, danh sách file, SHA-256 và kết quả chung.
- `*_report.md`: báo cáo dễ đọc.

Nếu thư mục có `clinical_data.csv`, tool sẽ skip vì đây không phải sensor recording. Nên đưa vào một thư mục chỉ chứa recording CSV; không trộn bản full `sensor_data.csv` cùng các file recording con để tránh đếm trùng.

### Audit một file

```powershell
python audit_fogstar_dataset.py `
  --input "E:\TEEP\Datasets\dataset_fog_Borzi\fog_star_recordings\S01R01.csv" `
  --output "E:\TEEP\FOG_Research\reports\S01R01_audit"
```

## 4. Cài đặt và kiểm thử

Trong PowerShell:

```powershell
cd E:\TEEP\FOG_Research
.\.venv\Scripts\Activate.ps1
python -m pip install numpy pandas scipy pytest
```

Kiểm thử:

```powershell
python -m pytest -q test_fogstar_hybrid.py test_audit_fogstar_dataset.py
python -m py_compile fogstar_hybrid.py audit_fogstar_dataset.py
```

## 5. Chuẩn bị dataset sau khi audit đạt

Sau khi audit toàn bộ recording, kiểm tra các lỗi, gaps, missing values, subject coverage và unit conversion. Sau đó mới chạy preparation.

Với folder chỉ chứa recording CSV `SxxRxx.csv`, có thể tạo danh sách file bằng PowerShell:

```powershell
$files = Get-ChildItem `
  "E:\TEEP\Datasets\dataset_fog_Borzi\fog_star_recordings" `
  -Filter "S*R*.csv" -File -Recurse |
  Select-Object -ExpandProperty FullName

python fogstar_hybrid.py --input $files `
  --output "E:\TEEP\FOG_Research\data\fogstar_hybrid_all"
```

Nếu input là một file `sensor_data.csv` gộp, dùng trực tiếp file đó thay cho danh sách per-recording.

## 6. Output preparation

- `.npz`: `X_activity`, `X_fog`, `activity_target`, `y`, `fog_ratio`, identity và timing arrays.
- `_manifest.csv`: một dòng/window.
- `_sample_annotations.csv`: sample-level FOG/Activity/severity annotations.
- `_ground_truth_events.csv`: ground-truth FOG episodes từ annotation gốc.
- `_summary.json`: cấu hình, đếm dữ liệu, channel map, unit conversion và hash nguồn.

NPZ load an toàn bằng `np.load(path, allow_pickle=False)`.

## 7. Kết quả audit S01R01.csv đã upload

Đã chạy trên file thật được upload:

- 19,058 samples.
- 1 subject (S01), 1 recording, 4 task groups.
- Estimated sampling rate: khoảng 59.9988 Hz.
- 0 timestamp gaps > 0.10 s bên trong từng Task group.
- 10,307 FOG samples; 8,751 Non-FOG samples.
- Không có missing/nonfinite signal cells hoặc invalid labels.
- Tất cả 12 channel có scale factor 0.001 từ derivative sang canonical units.
- Audit status: PASS cho cả 4 Task groups.

Đây mới là một recording của S01, chưa phải audit toàn bộ 22 bệnh nhân.

## 8. Thứ tự phát triển tiếp theo

1. Chạy audit toàn bộ folder và kiểm tra báo cáo 22 bệnh nhân.
2. Chốt data integrity và unit conversion cho tất cả recording.
3. Định nghĩa và triển khai feature extractor 12 kênh; xác nhận actual feature count thay vì hard-code 944.
4. So sánh feature distribution, constant features, missingness và cross-recording consistency.
5. Triển khai nested subject-wise CNN OOF, CFS, fusion, SVM và event evaluator.

Không tuyên bố CNN, CFS-944 hoặc hybrid LOSO đã hoàn thành trước khi các bước tương ứng được triển khai và kiểm thử.

## 9. Nguồn dữ liệu

- FoG-STAR v3 Zenodo: https://zenodo.org/records/17838806
- README ghi Accelerometer (g), Gyroscope (deg/s), 60 Hz và Activity/FOG labels.
- Dataset license: CC-BY 4.0; cite dataset và các bài báo FoG-STAR khi sử dụng.


## 10. Kết quả audit toàn bộ FoG-STAR do người dùng cung cấp (2026-11-30)

Đã đọc `fogstar_audit_summary.json`, `fogstar_audit_subject_audit.csv` và `fogstar_audit_channel_audit.csv` trong `chatgpt.zip`:

- 31/31 sensor CSV đã audit; 0 file failed/skipped; 22 subjects (S01–S22).
- 106 Subject/Session/Task groups; 329,027 samples.
- 64,327 FOG samples và 264,700 Non-FOG samples (FOG ratio khoảng 19.55%).
- 12 ankle channels hiện diện đầy đủ; 0 missing/nonfinite channel cells theo báo cáo.
- Unit conversion thống nhất: `*_mg` derivative scale 0.001; Acc -> g; Gyro -> deg/s.
- Label 1/2 được xác minh với `fog_severity > 0`; severity mismatch = 0.
- 16 subjects có FOG; 6 subjects không có FOG ghi nhận: S06, S07, S08, S10, S14, S18.
- Có 11 recording groups WARN, thuộc S09 (4), S10 (3), S12 (1), S14 (1), S16 (1), S21 (1). Không có gap >0.1s được tổng hợp trong subject audit.

**Giới hạn:** ZIP được gửi chỉ có summary, subject audit và channel audit; thiếu `fogstar_audit_recording_audit.csv` và `fogstar_audit_errors.csv`. Vì vậy chưa xác định được cột `Issues` cụ thể của 11 recording groups WARN. Không được tự suy đoán nguyên nhân hoặc coi toàn bộ dataset là PASS trước khi nhận đủ hai file này.

## 11. Batch preparation cho toàn bộ 22 subjects

Sau khi review 11 warning groups, chạy batch preparation:

```powershell
python prepare_fogstar_batch.py `
  --input-dir "E:\TEEP\Datasets\dataset_fog_Borzi\fog_star_recordings" `
  --recursive `
  --output "E:\TEEP\FOG_Research\data\fogstar_hybrid_all"
```

Mặc định yêu cầu đủ 22 subjects. Chỉ dùng `--allow-partial-subjects` cho smoke test.

Output gồm NPZ, manifest, sample annotations, ground-truth event CSV và summary JSON. NPZ lưu `session_id`/`task_id` cùng window metadata để giữ group identity.

## 12. Handcrafted feature extractor — schema FoG-STAR bilateral ankle 944 v1

Chạy xem schema, không cần input:

```powershell
python fogstar_feature_extractor.py --show-schema
```

Schema được xác nhận có 944 tên feature duy nhất:

- 68 feature/channel × 12 channels = 816 axis features.
- 128 window-level features.
- DWT db4 level 4; D5 được loại khỏi schema vì 120 samples chỉ hỗ trợ useful decomposition level 4.
- `Freq_Std_Low` (0.1–0.68 Hz) lấy từ `X_activity` vì `X_fog` đã high-pass ở 0.5 Hz.
- CWT 2 feature trên Forward axis cho bốn sensor/modality groups; CWT trên Gyro là mở rộng cần ablation, không được coi là reproduction chính xác của tài liệu gốc.
- Temporal RMS trend của Gyro được đặt unit name `deg/s^2`; Acc dùng `g/s`.
- Không có Imputer, StandardScaler, CFS hay model fitting tại bước feature extraction. NaN được giữ lại để xử lý fold-local trong training.

Chi tiết nhóm:

| Feature group | Count |
|---|---:|
| Axis basic | 168 |
| Axis statistical + spectral shape + entropy + autocorrelation | 144 |
| Axis DWT db4 D1–D4 + D3/D4 ratio | 204 |
| Axis Rodriguez/Mazilu (excluding Freq_Std_Low) | 288 |
| Axis low-frequency (Freq_Std_Low) | 12 |
| Temporal | 36 |
| Magnitude | 28 |
| Within-sensor correlation | 12 |
| Between-sensor magnitude cross-correlation | 12 |
| CWT | 8 |
| Rodriguez/Ahlrichs multi-axis | 32 |
| **Total** | **944** |

Cài PyWavelets trong `.venv` trước khi chạy DWT/CWT:

```powershell
python -m pip install PyWavelets
```

Smoke test 20 windows:

```powershell
python fogstar_feature_extractor.py `
  --input "E:\TEEP\FOG_Research\data\fogstar_hybrid_all.npz" `
  --output "E:\TEEP\FOG_Research\data\features_944_smoke" `
  --limit-windows 20 `
  --no-csv
```

Trích xuất toàn bộ windows sau khi smoke test đạt:

```powershell
python fogstar_feature_extractor.py `
  --input "E:\TEEP\FOG_Research\data\fogstar_hybrid_all.npz" `
  --output "E:\TEEP\FOG_Research\data\features_944" `
  --no-csv
```

Giữ CSV ở lần smoke test nếu cần kiểm tra thủ công; với toàn bộ dataset nên dùng NPZ để giảm dung lượng/ thời gian ghi.

## 13. Kiểm thử module mới

```powershell
python -m pytest -q test_fogstar_hybrid.py test_audit_fogstar_dataset.py test_fogstar_feature_extractor.py test_prepare_fogstar_batch.py
python -m py_compile fogstar_hybrid.py audit_fogstar_dataset.py fogstar_feature_extractor.py prepare_fogstar_batch.py
```

Validation ở môi trường phát triển: 30 tests passed; `--show-schema` xác nhận 944 unique columns (816 axis + 128 window). Batch preparation smoke test trên S01R01 tạo 311 windows (176 FOG, 135 Non-FOG), 4 segments và lưu Session_ID/Task_ID.

**Giới hạn xác minh:** PyWavelets không có trong môi trường container hiện tại và không thể cài từ mạng trong phiên này. Vì thế test kiểm tra schema, mapping, pipeline plumbing và reset temporal history đã chạy; nhưng phép tính số DWT/CWT thật trên 944 feature chưa được thực thi end-to-end ở môi trường này. Cần cài PyWavelets trong `.venv` rồi chạy smoke test 20 windows trên Windows trước khi trích xuất toàn bộ.

## 14. Bước tiếp theo

1. Upload `fogstar_audit_recording_audit.csv` và `fogstar_audit_errors.csv` để xác định nguyên nhân 11 warning groups.
2. Chạy `prepare_fogstar_batch.py` trên toàn bộ 31 CSV, xác minh đủ 22 subjects và số windows.
3. Cài PyWavelets, chạy extractor trên 20 windows, kiểm tra NaN/constant features và schema.
4. Chạy extractor toàn bộ dataset.
5. Sau khi feature matrix đạt QA, mới triển khai `train_fog_hybrid.py`: fold-local Imputer/Scaler/CFS, nested Subject-wise CNN OOF, Soft Context Fusion, SVM-RBF, calibration/threshold và event evaluation.


## Activity label 0 (Unknown/Unannotated) — preparation 0.5.0

`activity=0` is not a valid eighth class. Treat it as Unknown/Unannotated. It is independent of the binary FOG label. Preparation must preserve any window whose FOG-label coverage is sufficient, even when its Activity labels are all zero or missing.

Window metadata policy:
- `activity_coverage`: fraction of 120 samples annotated with Activity code 1..7. Code 0 and NaN are excluded.
- `activity_target`: seven-class proportions normalized over valid Activity samples only. An all-zero vector is the sentinel when no valid Activity samples exist; mask it from supervised CNN loss.
- `activity_supervision_mask`: true at coverage >= 0.80 (primary CNN training).
- `activity_partial_mask`: true at coverage >= 0.50 (optional partial-label ablation).
- `activity_loss_weight`: equals Activity coverage.
- Per-window counts: `activity_zero_count`, `activity_missing_count`, `activity_unknown_count`.
- Manifest status: `supervised`, `partial`, `low_coverage`, or `unknown`.

The FOG label is calculated independently from FOG annotations and is not changed by Activity code 0. Ground-truth FOG episodes are also preserved independently; event dominant Activity ignores code 0 and is -1 when no valid Activity class exists in the episode.

Batch options (defaults shown):

```powershell
python prepare_fogstar_batch.py `
  --input-dir "E:\TEEP\Datasets\dataset_fog_Borzi\fog_star_recordings" `
  --recursive `
  --activity-train-coverage 0.80 `
  --activity-partial-coverage 0.50 `
  --output "E:\TEEP\FOG_Research\data\fogstar_hybrid_all"
```

After the batch preparation succeeds, and only then, run the feature extractor on the generated NPZ:

```powershell
python fogstar_feature_extractor.py `
  --input "E:\TEEP\FOG_Research\data\fogstar_hybrid_all.npz" `
  --output "E:\TEEP\FOG_Research\data\features_944_smoke" `
  --limit-windows 20 `
  --no-csv
```

If preparation exits with an error, the NPZ is not created; a subsequent feature-extractor `NPZ not found` message is a cascading error, not an independent feature-extractor bug. Run the updated preparation module and inspect the new summary/manifest before retrying feature extraction.
