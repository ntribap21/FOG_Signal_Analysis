# FoG-STAR Hybrid Trainer v0.1.2

## 1. Mục tiêu thay đổi

v0.1.2 giữ nguyên frozen dataset v1.0.2, 12-channel bilateral ankle Activity CNN, 944 handcrafted features, CFS, Soft Context Fusion, Weighted SVM-RBF và nested subject-wise LOSO. Phiên bản này bổ sung tìm kiếm trong Inner CV cho:

- SVM `C` và `gamma` với miền rộng hơn;
- normalized SVM decision-margin threshold;
- median-filter window size cho chuỗi dự đoán theo thời gian.

Các bước trên không sử dụng outer-test labels để chọn tham số.

## 2. Search grid mặc định

| Tham số | Grid mặc định |
|---|---|
| C | `0.001, 0.01, 0.1, 1, 10, 100` |
| Gamma | `scale, auto, 0.001, 0.01, 0.1` |
| CFS k | `35, 45, 55` |
| Alpha | `0, 0.5, 1` |
| Class weight | `balanced` |
| Threshold | `-1, -0.5, 0, 0.5, 1` |
| Median filter size | `1, 3, 5` |

Tổng số tổ hợp hyperparameter/post-processing được xếp hạng mỗi inner split:

`3 × 3 × 6 × 5 × 1 × 5 × 3 = 4,050`.

SVM chỉ được fit một lần cho từng tổ hợp cơ sở `(k, alpha, C, gamma, class_weight)`: `3 × 3 × 6 × 5 = 270` SVM fits mỗi inner split. Các threshold và median sizes được đánh giá lại trên cùng validation scores, không fit lại SVM.

Với 22 outer folds và 3 inner folds, ước tính 17.820 inner SVM model fits, 267.300 post-processing evaluations, 22 outer SVM refits và 352 CNN fits ở cấu hình mặc định. Đây là khối lượng công việc lớn hơn v0.1.1.

## 3. Threshold policy

SVM vẫn dùng `decision_function()`, không bật `SVC(probability=True)`. Trainer tính một robust score scale chỉ từ decision scores của chính SVM trên training partition:

`score_scale = median(abs(training_decision_scores))`

Nếu median quá nhỏ, code fallback sang MAD rồi standard deviation; nếu vẫn không dùng được thì scale=1. Validation/test score được chia cho scale này và so sánh với threshold grid.

Đây là **scale normalization của decision margin**, không phải xác suất, không phải Platt scaling, isotonic calibration hay temperature scaling. `decision_score` gốc vẫn được lưu; file predictions bổ sung `normalized_decision_score` và `decision_score_scale`.

Threshold được chọn riêng cho mỗi outer fold bằng Inner CV. Không gộp raw decision scores của các outer models để chọn một threshold toàn cục.

## 4. Median filter policy

Median filter được áp dụng lên binary predictions sau thresholding. Nó được thực hiện riêng theo `subject_id + recording_id + segment_id`, sắp theo `window_start_s`, và tách thêm tại các khoảng trống thời gian. Không lọc xuyên subject, recording, segment hoặc khoảng sensor-invalid bị thiếu.

- size 1: không lọc, giữ nguyên dự đoán;
- size 3/5: median filter trên chuỗi nhị phân;
- chỉ chấp nhận số nguyên dương lẻ.

Filter dùng cửa sổ centered (`mode="nearest"`) nên là bước offline. Đây chưa phải xử lý causal cho thiết bị thời gian thực. Kết quả event evaluator được tính từ predictions sau median filter; `y_pred_raw` cũng được xuất để có thể so sánh trước/sau filter.

**Objective chọn trong Inner CV của v0.1.2 vẫn là pooled window-level GM**, sau đó tie-break bằng F1, sensitivity, specificity; khi hòa tiếp thì ưu tiên median size nhỏ hơn và threshold gần 0 hơn. Event metrics là kết quả outer-test thứ cấp, không được dùng để điều chỉnh thủ công sau khi xem outer test.

## 5. Chạy kiểm tra trước training

Từ project root, thiết lập import path để các test feature extractor nhìn thấy `feature_registry.py` ở root:

```powershell
$env:PYTHONPATH = "$PWD;$PWD\fogstar_hybrid"
python -m pytest -q fogstar_hybrid\test_train_fog_hybrid.py fogstar_hybrid\test_preflight_fog_hybrid_loso.py fogstar_hybrid\test_audit_back_sensor.py
```

Chạy dry-run frozen dataset:

```powershell
python .\fogstar_hybrid\train_fog_hybrid.py `
  --dataset ".\data\fogstar_sensor_quality_dataset_v1_0_2.npz" `
  --output ".\reports\train_fog_hybrid_dryrun_v0_1_2" `
  --dry-run `
  --device cuda
```

Chạy preflight (không fit model):

```powershell
python .\fogstar_hybrid\preflight_fog_hybrid_loso.py `
  --dataset ".\data\fogstar_sensor_quality_dataset_v1_0_2.npz" `
  --output-json ".\reports\preflight_nested_loso_v0_1_2.json"
```

Preflight phân biệt tổng hyperparameter combinations với số SVM models thực tế, và tính min/max Activity-supervised windows qua cả inner OOF CNN fits, inner final CNN fits, outer OOF CNN fits và outer final CNN fits.

## 6. Development smoke run

Dùng output mới. Đây chỉ là kiểm tra code path, không phải kết quả nghiên cứu:

```powershell
python .\fogstar_hybrid\train_fog_hybrid.py `
  --dataset ".\data\fogstar_sensor_quality_dataset_v1_0_2.npz" `
  --output ".\reports\train_fog_hybrid_smoke_v0_1_2" `
  --outer-subjects "S01,S02" `
  --inner-folds 2 `
  --oof-cnn-folds 2 `
  --cnn-epochs 2 `
  --cnn-batch-size 128 `
  --k-grid "35" `
  --alpha-grid "0,1" `
  --c-grid "0.1,1" `
  --gamma-grid "scale,0.01" `
  --class-weight-grid "balanced" `
  --threshold-grid "-0.5,0,0.5" `
  --median-filter-grid "1,3" `
  --device cuda
```

## 7. Full 22-fold LOSO

```powershell
python .\fogstar_hybrid\train_fog_hybrid.py `
  --dataset ".\data\fogstar_sensor_quality_dataset_v1_0_2.npz" `
  --output ".\reports\train_fog_hybrid_loso_v0_1_2" `
  --inner-folds 3 `
  --oof-cnn-folds 3 `
  --cnn-epochs 25 `
  --cnn-batch-size 128 `
  --c-grid "0.001,0.01,0.1,1,10,100" `
  --gamma-grid "scale,auto,0.001,0.01,0.1" `
  --threshold-grid "-1,-0.5,0,0.5,1" `
  --median-filter-grid "1,3,5" `
  --device cuda
```

Không dùng output folder của baseline v0.1.1 hoặc E4/E6/E8. Giữ toàn bộ kết quả phiên bản cũ.

## 8. Regression mode để đối chiếu với v0.1.1

Để tắt tác động của hai tính năng mới và dùng lại grid C/gamma v0.1.1:

```powershell
python .\fogstar_hybrid\train_fog_hybrid.py `
  --dataset ".\data\fogstar_sensor_quality_dataset_v1_0_2.npz" `
  --output ".\reports\regression_v0_1_2_match_v0_1_1" `
  --c-grid "0.1,1,10" `
  --gamma-grid "scale,auto" `
  --threshold-grid "0" `
  --median-filter-grid "1" `
  --device cuda
```

Threshold 0 trên normalized score tương đương dấu của raw SVC decision score, vì score scale dương. Tuy vậy, phiên bản code và môi trường phải được ghi trong báo cáo.

## 9. Output mới

`outer_loso_predictions.csv` giữ `y_pred` là dự đoán cuối sau median filter và bổ sung:

- `y_pred_raw`: dự đoán trước median filter;
- `normalized_decision_score`: SVM margin sau scale normalization;
- `decision_score_scale`: scale lấy từ training partition;
- `decision_threshold`: threshold chọn trong inner CV;
- `median_filter_size`: size chọn trong inner CV.

`nested_inner_tuning_all_folds.csv` có thêm `threshold` và `median_filter_size` cho từng candidate. Model bundle ghi threshold normalized và score scale tương ứng để áp dụng lại đúng quy tắc.

## 10. Giới hạn

1. Threshold được chọn theo window-level GM, không trực tiếp tối ưu event F1 hoặc false episodes/hour.
2. Normalized decision margin không phải probability calibration.
3. Median filter centered là offline, không chứng minh causal latency.
4. Các lựa chọn hyperparameter vẫn có thể overfit Inner CV; outer LOSO chỉ đánh giá protocol đã được xác định.
5. Một seed 42 không đo được độ biến thiên do khởi tạo CNN; nên có thí nghiệm nhiều seed sau khi khóa pipeline.

---

# Preliminary Back sensor audit and integration plan

## A. Audit Back channels first

Use `audit_back_sensor.py` on the raw FoG-STAR recording directory. It checks for six Back/Trunk channels, numeric values, non-finite cells, timestamp rate/gaps and long exact-value runs. It does not modify data or automatically label a sensor as failed.

```powershell
python .\fogstar_hybrid\audit_back_sensor.py `
  --input-dir "E:\TEEP\Datasets\dataset_fog_Borzi\fog_star_recordings" `
  --output-dir ".\reports\back_sensor_audit_v0_1_0" `
  --gap-threshold-sec 0.10 `
  --flatline-run-samples 60
```

Outputs:

- `back_sensor_recording_audit.csv`
- `back_sensor_audit_issues.csv`
- `back_sensor_audit_summary.json`

`LONG_EXACT_CONSTANT_RUN_REVIEW` is a review flag only. Physiological stillness can produce low-variation signals; do not automatically exclude those windows.

## B. Recommended first experiment: Back for Activity CNN only

Do not append Back channels directly to the existing `CHANNELS` constant. The current prep uses one channel list for both `X_activity` and `X_fog`; adding Back there blindly would also change the FOG feature-extractor input and break its 12-ankle contract.

Implement separate channel sets:

- `ANKLE_CHANNELS`: the existing 12 channels;
- `BACK_CHANNELS`: Back Acc XYZ + Back Gyro XYZ (6 channels);
- `ACTIVITY_CHANNELS = ANKLE_CHANNELS + BACK_CHANNELS` (18 channels);
- `FOG_FEATURE_CHANNELS = ANKLE_CHANNELS` (keep 12 ankle channels for the first Back-context experiment).

Then prepare `X_activity` as `(N, 120, 18)` but keep ankle `X_fog` / handcrafted features unchanged for this first experiment. Preserve canonical order and save the exact 18 `channel_names` in the new NPZ.

## C. Sensor-validity policy for a fair comparison

Keep separate quality masks for ankle and Back during preparation/audit. Do not globally invalidate an ankle-valid FOG window simply because Back is missing. For the first strict 18-channel comparison, create a clearly named common-valid subset where both ankle and Back are valid, and evaluate the 12-channel control and 18-channel Back model on the same windows/subjects. Report coverage loss separately.

A future missing-modality model may use separate masks or a fallback, but that requires its own design and tests.

## D. New frozen dataset and trainer are required

The current trainer v0.1.2 intentionally still validates `X_activity=(N,120,12)` and the v1.0.2 SHA. It cannot train on an 18-channel Back tensor. After Back preparation is approved, create a new frozen dataset version with a new SHA, update the freezer/channel contract, and create a trainer release that accepts the new 18-channel schema. Never overwrite frozen v1.0.2 or reuse its hash.

Only after the Back audit and alignment checks pass should the 18-channel dataset be frozen and run through a new full 22-fold LOSO. The first comparison should isolate Back's contribution to Activity context; add Back handcrafted features (ATER/APA or additional axis features) as a separate later ablation.
