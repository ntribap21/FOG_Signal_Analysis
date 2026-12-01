"""Single numerical pipeline shared by GUI, batch and CLI. Original formulas preserved."""
RELEASE_VERSION = 'fog-unified-1.4-cwt'
import copy
import hashlib
import json
import re
from pathlib import Path
from fractions import Fraction
import numpy as np
import pandas as pd
from scipy import signal
try:
    from scipy.integrate import trapezoid as _trapezoid_integral
except ImportError:
    _trapezoid_integral = np.trapz

from feature_registry import (
    BASE, GROUPS, DAPHNET_SENSORS, FOG_STAR_SENSORS, ALL_SENSORS,
    options, serialize_options, DWT_FEATURES, axis_names,
    window_names, feature_names, axis_extra, window_extra,
    temporal_extra, wavelet_module
)
PIPELINE_VERSION = 'original14-unified-v1'
GUI_SENSORS = DAPHNET_SENSORS
ALL_GUI_SENSORS = ALL_SENSORS
GUI_AXES = ('Forward', 'Vertical', 'Lateral')
DAPHNET_COLUMNS = ['Time_ms'] + [f'{s}_{a}_mg' for s in DAPHNET_SENSORS for a in GUI_AXES] + ['Label']
FOG_STAR_COLUMNS = ['Time_ms'] + [f'{s}_{a}_mg' for s in FOG_STAR_SENSORS for a in GUI_AXES] + ['Label']
GUI_COLUMNS = DAPHNET_COLUMNS

FOG_STAR_POSITIONS = ('ankleL', 'ankleR', 'back', 'wrist')
FOG_STAR_MODALITIES = ('acc', 'gyro')
FOG_STAR_AXES = ('x', 'y', 'z')
FOG_STAR_SIGNAL_COLS = [
    f'{pos}_{mod}_{ax}'
    for pos in FOG_STAR_POSITIONS
    for mod in FOG_STAR_MODALITIES
    for ax in FOG_STAR_AXES
]


def interpolate_short_gaps(df, signal_cols, max_gap_samples):
    out = df.copy()

    for col in signal_cols:
        x = pd.to_numeric(out[col], errors='coerce')
        x = x.replace([np.inf, -np.inf], np.nan)

        out[col] = x.interpolate(
            method='linear',
            limit=max_gap_samples,
            limit_area='inside'
        )

    return out


def read_fog_star_csv(csv_path, subject_filter=None, max_interp_gap_sec=0.25, fs=60.0):
    df = pd.read_csv(csv_path)
    df.columns = [c.strip() for c in df.columns]
    if 'subject_id' in df.columns and 'subjectID' not in df.columns:
        df.rename(columns={'subject_id': 'subjectID'}, inplace=True)
    if 'task_id' in df.columns and 'taskID' not in df.columns:
        df.rename(columns={'task_id': 'taskID'}, inplace=True)

    missing_cols = [c for c in FOG_STAR_SIGNAL_COLS if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Tệp FoG-STAR thiếu các kênh tín hiệu: {missing_cols[:5]}...")
    if 'fog' not in df.columns:
        raise ValueError("Tệp FoG-STAR thiếu cột nhãn 'fog' (0/1).")

    if subject_filter is not None:
        df = df[df['subjectID'].isin(subject_filter)].copy()

    df['Subject_ID'] = df['subjectID'].apply(lambda x: f"S{int(x):02d}")
    task_col = df['taskID'] if 'taskID' in df.columns else 1
    session_col = (
        df['sessionID']
        if 'sessionID' in df.columns
        else pd.Series(1, index=df.index)
    )

    df['Recording_ID'] = [
        f"S{int(s):02d}"
        f"Session{int(sess):02d}"
        f"Task{int(t):02d}"
        for s, sess, t in zip(
            df['subjectID'],
            session_col,
            task_col
        )
    ]

    fog_vals = pd.to_numeric(
        df['fog'], errors='coerce'
    )

    if fog_vals.isna().any():
        raise ValueError(
            "FoG-STAR chứa nhãn fog bị thiếu. "
            "Không tự động chuyển missing thành Non-FOG."
        )

    if not fog_vals.isin([0, 1]).all():
        raise ValueError(
            "Cột fog chỉ được chứa 0 hoặc 1."
        )

    df['Binary_Label'] = fog_vals.astype(np.int8)
    df['Label'] = df['Binary_Label']
    df['Original_Label'] = np.where(
        df['Binary_Label'] == 1, 2, 1
    )
    df['Valid_Experiment'] = True

    if not fog_vals.isin([0, 1]).all():
        raise ValueError("Cột 'fog' của FoG-STAR chỉ được chứa 0 hoặc 1.")
    df['Binary_Label'] = fog_vals
    df['Label'] = fog_vals
    df['Original_Label'] = np.where(df['Binary_Label'] == 1, 2, 1)
    df['Valid_Experiment'] = True
    max_gap_samples = int(round(max_interp_gap_sec * fs))
    processed_segments = []
    segment_counter = 0
    group_cols = ['Subject_ID', 'Recording_ID']
    if 'sessionID' in df.columns:
        group_cols.append('sessionID')

    for _, group in df.groupby(group_cols, sort=False):
        group = group.reset_index(drop=True)
        time_col = next((c for c in ('time', 'timestamp', 'Time_s', 'Time_ms') if c in group.columns), None)
        if time_col is not None:
            t_raw = group[time_col].to_numpy(dtype=float)
            t_sec = t_raw / 1000.0 if (time_col == 'Time_ms' or np.nanmedian(np.diff(t_raw)) > 1.0) else t_raw
            dt = np.diff(t_sec)
            breaks = np.flatnonzero(dt > max_interp_gap_sec) + 1
        else:
            breaks = []

        sub_chunks = np.split(group, breaks) if len(breaks) else [group]
        for chunk in sub_chunks:
            if len(chunk) < int(2.0 * fs):
                continue
            chunk = chunk.copy().reset_index(drop=True)            
            chunk[FOG_STAR_SIGNAL_COLS] = interpolate_short_gaps(
                chunk,
                FOG_STAR_SIGNAL_COLS,
                max_gap_samples
            )

            valid_mask = chunk[FOG_STAR_SIGNAL_COLS].notna().all(axis=1).to_numpy()
            if not valid_mask.all():
                edges = np.diff(np.r_[False, valid_mask, False].astype(int))
                for st, en in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)):
                    if en - st >= int(2.0 * fs):
                        sub = chunk.iloc[st:en].copy().reset_index(drop=True)
                        sub['Segment_ID'] = segment_counter
                        sub['Time_ms'] = np.arange(len(sub), dtype=float) * (1000.0 / fs)
                        processed_segments.append((segment_counter, sub))
                        segment_counter += 1
            else:
                chunk['Segment_ID'] = segment_counter
                chunk['Time_ms'] = np.arange(len(chunk), dtype=float) * (1000.0 / fs)
                processed_segments.append((segment_counter, chunk))
                segment_counter += 1

    if not processed_segments:
        raise ValueError("Không trích xuất được đoạn tín hiệu hợp lệ nào từ tệp FoG-STAR.")
    return processed_segments


def adaptive_sliding_windows(segments, fs, window_sec=2.0, overlap_pct=50.0, label_mode='Majority', fog_thresh_pct=50.0):
    win_samples = int(round(window_sec * fs)) # 120 mẫu khi fs=60.0, 128 mẫu khi fs=64.0
    step_samples = max(1, int(round(win_samples * (1.0 - overlap_pct / 100.0))))
    windows_data = []
    windows_meta = []
    win_id = 0
    for seg_id, seg_df in segments:
        n_total = len(seg_df)
        if n_total < win_samples:
            continue
        labels = seg_df['Binary_Label'].to_numpy(dtype=np.int8)
        times_s = seg_df['Time_ms'].to_numpy(dtype=float) / 1000.0
        subj_id = str(seg_df['Subject_ID'].iloc[0])
        rec_id = str(seg_df['Recording_ID'].iloc[0])
        for start_idx in range(0, n_total - win_samples + 1, step_samples):
            end_idx = start_idx + win_samples
            w_labels = labels[start_idx:end_idx]
            fog_ratio = float(np.mean(w_labels == 1))

            if label_mode == 'Majority':
                y_win = 1 if fog_ratio >= 0.5 else 0
            elif label_mode == 'Strict FOG':
                y_win = 1 if fog_ratio == 1.0 else 0
            else:
                y_win = 1 if (fog_ratio * 100.0) >= fog_thresh_pct else 0

            meta = {
                'Subject_ID': subj_id,
                'Recording_ID': rec_id,
                'Segment_ID': int(seg_id),
                'Window_ID': win_id,
                'Start_Time': float(times_s[start_idx]),
                'End_Time': float(times_s[end_idx - 1]),
                'Samples': win_samples,
                'FOG_Ratio': fog_ratio,
                'Binary_Label': int(y_win),
                'Label': int(y_win),
            }
            
        
            # Giữ metadata theo cửa sổ; tránh mode() trên dữ liệu toàn NaN.
            for extra_col in (
                'taskID', 'task_id', 'activity', 'fog_severity',
                'sessionID', 'subjectID', 'subject_id'
            ):
                if extra_col not in seg_df.columns:
                    continue

                vals = seg_df[extra_col].iloc[start_idx:end_idx]
                vals = pd.to_numeric(vals, errors='coerce').dropna()

                if vals.empty:
                    meta[extra_col] = -1
                else:
                    mode_values = vals.mode()
                    meta[extra_col] = mode_values.iloc[0]

            # Subtype chỉ xét những mẫu thực sự là FOG.
            if 'fog_severity' in seg_df.columns:
                fog_mask = (w_labels == 1)
                severity = pd.to_numeric(
                    seg_df['fog_severity'].iloc[start_idx:end_idx],
                    errors='coerce'
                ).to_numpy(dtype=float)

                valid_severity = severity[
                    fog_mask & np.isfinite(severity) & (severity >= 0)
                ]

                if len(valid_severity) == 0:
                    meta['Severity_Label'] = -1
                    meta['Severity_Purity'] = 0.0
                    meta['Pure_Subtype'] = 0
                else:
                    values, counts = np.unique(
                        valid_severity.astype(int),
                        return_counts=True
                    )
                    winner = int(np.argmax(counts))
                    meta['Severity_Label'] = int(values[winner])
                    meta['Severity_Purity'] = float(
                        counts[winner] / len(valid_severity)
                    )

                    # Pure chỉ khi tất cả mẫu FOG có subtype hợp lệ
                    # đều thuộc cùng một subtype.
                    meta['Pure_Subtype'] = int(
                        len(values) == 1
                        and len(valid_severity) == int(np.sum(fog_mask))
                    )
            else:
                meta['Severity_Label'] = -1
                meta['Severity_Purity'] = 0.0
                meta['Pure_Subtype'] = 0
            windows_meta.append(meta)
            windows_data.append(seg_df.iloc[start_idx:end_idx])
            win_id += 1

    return windows_data, windows_meta, win_samples, step_samples

def bandpass_and_detrend_segment(df_segment, signal_cols, fs, lowcut=0.5, highcut=16.0, order=4, detrend_type='linear'):
    out = df_segment.copy()
    nyq = 0.5 * float(fs)
    low = max(0.001, lowcut / nyq)
    high = min(0.999, highcut / nyq)
    b, a = signal.butter(order, [low, high], btype='bandpass')
    padlen = 3 * max(len(a), len(b))
    for col in signal_cols:
        x = out[col].to_numpy(dtype=float)
        if len(x) > padlen:
            x_filt = signal.filtfilt(b, a, x)
        else:
            x_filt = signal.lfilter(b, a, x)
        if detrend_type:
            mode = 'linear' if str(detrend_type).lower() == 'linear' else 'constant'
            x_filt = signal.detrend(x_filt, type=mode)
        out[col] = x_filt

    return out

def extract_features_for_profile(windows_data, windows_meta, fs, profile_name, engine):
    """
    Bước 3: Rút trích đặc trưng tự động nhận diện 9 kênh (DAPHNET) hoặc 24 kênh (FoG-STAR).
    """
    if profile_name == 'FOG_STAR':
        channel_map = {col: col for col in FOG_STAR_SIGNAL_COLS} # Đã ở đơn vị chuẩn g và deg/s
        scale_factor = 1.0
    else:
        # Daphnet: đổi từ mg sang g (chia 1000.0)
        channel_map = {
            f'{s}_{a}_mg': f'{s}_{a}'
            for s in ('Ankle', 'Thigh', 'Trunk')
            for a in ('Forward', 'Vertical', 'Lateral')
        }
        scale_factor = 1.0 / 1000.0

    rows = []
    for win_df, meta in zip(windows_data, windows_meta):
        row = dict(meta)
        for raw_col, feat_prefix in channel_map.items():
            sig = win_df[raw_col].to_numpy(dtype=float) * scale_factor
            feats = engine._compute_features(sig, fs)
            for f_name in ('Mean', 'RMS', 'Std', 'Variance', 'Min', 'Max', 'SMA',
                           'Dominant Frequency', 'Total Power', 'Loco Power',
                           'Freeze Power', 'Freeze Index', 'Low Freq Ratio', 'PSE'):
                col_key = f"{feat_prefix}_{f_name.replace(' ', '_')}"
                row[col_key] = float(feats[f_name])
        rows.append(row)

    feature_df = pd.DataFrame(rows)
    return feature_df

class FrozenControl:
    def __init__(self,value): self._value=value
    def value(self): return self._value
    def currentText(self): return self._value
    def isChecked(self): return bool(self._value)
    
class ProcessingEngine:
    def __init__(self,config):
        self.feature_config = config
        for name,value in config['controls'].items(): setattr(self,name,FrozenControl(value))

    def get_sensor_columns(self):
        return [
            f"{s}_{a}_mg"
            for s in ALL_GUI_SENSORS
            for a in GUI_AXES
        ]
    def get_dataframe_time_array(self, dataframe, sampling_rate):

        if "Time_ms" in dataframe.columns:
            return (
                dataframe["Time_ms"]
                .to_numpy(dtype=float) / 1000.0
            )

        if sampling_rate:
            return (
                np.arange(len(dataframe), dtype=float)
                / sampling_rate
            )

        return None
    def nearest_label_values(self, original_time, original_values, new_time):

        indices = np.searchsorted(
            original_time,
            new_time,
            side="left"
        )

        indices = np.clip(
            indices,
            0,
            len(original_time) - 1
        )

        left_indices = np.maximum(indices - 1, 0)

        choose_left = (
            np.abs(new_time - original_time[left_indices])
            <=
            np.abs(new_time - original_time[indices])
        )

        nearest_indices = np.where(
            choose_left,
            left_indices,
            indices
        )

        return original_values[nearest_indices]
    def resample_dataframe(self, dataframe, source_fs, target_fs):

        if source_fs is None or source_fs <= 0:
            raise ValueError(
                "Không xác định được Sampling Rate để Resample."
            )

        if target_fs <= 0:
            raise ValueError(
                "Target Sampling Rate phải lớn hơn 0."
            )

        if len(dataframe) < 2:
            return dataframe.copy()

        original_time = self.get_dataframe_time_array(
            dataframe, source_fs
        )

        if original_time is None:
            raise ValueError("Không tạo được Time array.")

        if np.isclose(source_fs, target_fs):
            return dataframe.copy()

        start_time = float(original_time[0])
        end_time = float(original_time[-1])
        duration = end_time - start_time

        new_count = max(
            2,
            int(round(duration * target_fs)) + 1
        )

        new_time = np.linspace(
            start_time,
            end_time,
            new_count
        )

        ratio = (
            Fraction(float(target_fs)).limit_denominator(1000)
            /
            Fraction(float(source_fs)).limit_denominator(1000)
        )

        up = ratio.numerator
        down = ratio.denominator

        output = pd.DataFrame(
            index=np.arange(new_count)
        )
        output["Time_ms"] = new_time * 1000.0

        for column in [
            c for c in self.get_sensor_columns()
            if c in dataframe.columns
        ]:
            values = dataframe[column].to_numpy(dtype=float)

            if not np.isfinite(values).all():
                raise ValueError(
                    f"Signal '{column}' chứa NaN/Inf."
                )

            resampled_values = signal.resample_poly(
                values,
                up,
                down
            )

            old_index = np.linspace(
                0, 1, len(resampled_values)
            )
            new_index = np.linspace(0, 1, new_count)

            output[column] = np.interp(
                new_index,
                old_index,
                resampled_values
            )

        for column in [
            "Label",
            "Original_Label",
            "Binary_Label"
        ]:
            if column in dataframe.columns:
                output[column] = self.nearest_label_values(
                    original_time,
                    dataframe[column].to_numpy(),
                    new_time
                )

        return output
    def apply_filter_to_dataframe(self, dataframe, fs):

        if fs is None or fs <= 0:
            raise ValueError(
                "Sampling Rate không hợp lệ cho Filter."
            )

        nyquist = fs / 2.0
        filter_type = self.filter_type_combo.currentText()
        order = int(self.filter_order_spinbox.value())
        cutoff_1 = self.cutoff_1_spinbox.value()

        if filter_type == "Low-pass":
            if cutoff_1 <= 0 or cutoff_1 >= nyquist:
                raise ValueError(
                    "Low-pass cutoff phải thỏa 0 < cutoff < Nyquist."
                )
            b, a = signal.butter(
                order, cutoff_1, btype="lowpass", fs=fs
            )

        elif filter_type == "High-pass":
            if cutoff_1 <= 0 or cutoff_1 >= nyquist:
                raise ValueError(
                    "High-pass cutoff phải thỏa 0 < cutoff < Nyquist."
                )
            b, a = signal.butter(
                order, cutoff_1, btype="highpass", fs=fs
            )

        else:
            cutoff_2 = self.cutoff_2_spinbox.value()
            if (
                cutoff_1 <= 0
                or cutoff_2 <= cutoff_1
                or cutoff_2 >= nyquist
            ):
                raise ValueError(
                    "Band-pass cần Cutoff 1 < Cutoff 2 < Nyquist."
                )
            b, a = signal.butter(
                order, [cutoff_1, cutoff_2],
                btype="bandpass", fs=fs
            )

        processed = dataframe.copy()

        for column in self.get_sensor_columns():
            if column not in processed.columns:
                continue

            values = processed[column].to_numpy(dtype=float)

            if not np.isfinite(values).all():
                raise ValueError(
                    f"Signal '{column}' chứa NaN/Inf."
                )

            minimum_length = max(len(a), len(b)) * 3

            if len(values) <= minimum_length:
                filtered = signal.lfilter(b, a, values)
            else:
                filtered = signal.filtfilt(b, a, values)

            processed[column] = filtered

        return processed
    def apply_detrend_to_dataframe(self, dataframe):

        processed = dataframe.copy()
        detrend_type = (
            "linear"
            if self.detrend_type_combo.currentText() == "Linear"
            else "constant"
        )

        for column in self.get_sensor_columns():
            if column not in processed.columns:
                continue

            values = processed[column].to_numpy(dtype=float)

            if not np.isfinite(values).all():
                raise ValueError(
                    f"Signal '{column}' chứa NaN/Inf."
                )

            processed[column] = signal.detrend(
                values,
                type=detrend_type
            )

        return processed
    def assign_window_label(self, binary_values):
        """
        Gán một Binary Label cho một window.

        binary_values phải là mảng 0/1.
        Hàm đồng thời trả về FOG Ratio để hiển thị/debug.
        """

        values = np.asarray(binary_values, dtype=float)
        values = values[np.isfinite(values)]

        if values.size == 0:
            return 0, 0.0

        fog_ratio = float(np.mean(values >= 0.5))
        mode = self.window_label_mode_combo.currentText()

        if mode == "Majority":
            label = 1 if fog_ratio > 0.5 else 0

        elif mode == "FOG Threshold":
            threshold = (
                self.window_fog_threshold_spinbox.value()
                / 100.0
            )
            label = 1 if fog_ratio >= threshold else 0

        else:
            # Strict FOG: mọi sample phải là FOG.
            label = 1 if fog_ratio >= 1.0 else 0

        return label, fog_ratio
    def _compute_features(self,x,fs):
        x=np.asarray(x,dtype=float)
        if x.ndim != 1 or not np.isfinite(x).all(): raise ValueError("Signal chứa NaN/Inf; không xóa mẫu riêng từng trục.")
        if len(x)<2: raise ValueError("Window phải có ít nhất 2 sample.")
        mean=float(np.mean(x)); rms=float(np.sqrt(np.mean(x*x))); std=float(np.std(x)); var=float(np.var(x)); mn=float(np.min(x)); mx=float(np.max(x)); sma=float(np.mean(np.abs(x)))
        xc=x-mean; n=len(xc)
        freq=np.fft.rfftfreq(n,1.0/fs); mag=(2.0/n)*np.abs(np.fft.rfft(xc));
        if len(mag)>1: mag[0]*=0.5
        di=int(np.argmax(mag[1:])+1) if len(mag)>1 else 0
        dom=float(freq[di])

        nperseg=min(64,n);
        noverlap = nperseg // 2 if nperseg >= 2 else 0
        nfft = max(256, n);
        pf,pp=signal.welch(
            xc,fs=fs, window="hann",
            nperseg=nperseg, noverlap=noverlap, nfft=nfft,
            detrend=False, scaling="density")
        integ = lambda y, z: ( float(_trapezoid_integral(y, x=z)) if len(y) > 1 else 0.0)
        total=integ(pp,pf); 
        lm=(pf >= 0.5) & (pf <= 3.0); 
        fm=(pf >= 3.0) & (pf <= 8.0); 
        
        loco=integ(pp[lm],pf[lm]); 
        freeze=integ(pp[fm],pf[fm]);
        
        fi=freeze/loco if loco>0 else 0.0; 
        low=loco/total if total>0 else 0.0

        ps=pp/np.sum(pp) if np.sum(pp)>0 else pp; ps=ps[ps>0]; pse=float(-np.sum(ps*np.log2(ps))) if len(ps) else 0.0
        result = {"Mean":mean,"RMS":rms,"Std":std,"Variance":var,"Min":mn,"Max":mx,"SMA":sma,"Dominant Frequency":dom,"Total Power":total,"Loco Power":loco,"Freeze Power":freeze,"Freeze Index":fi,"Low Freq Ratio":low,"PSE":pse,"FFT_Freq":freq,"FFT_Mag":mag,"PSD_Freq":pf,"PSD_Power":pp}
        result.update({k.replace("_", " "): v for k,v in axis_extra(x,fs,getattr(self,"feature_config",{})).items()})
        return result
    def _all_feature_rows(self):
        if not self.windowing_applied or not self.window_metadata or not self.window_signal_data:
            raise ValueError('Hãy APPLY WINDOWING trước khi Publish.')
        rows=[];config=self.feature_config
        for meta,values,shared in window_feature_records(self.window_signal_data,self.window_metadata,float(self.windowing_sampling_rate),config):
            for (sensor,axis),f in values.items():
                row=dict(Window_ID=int(meta['Window_ID']),Segment_ID=int(meta['Segment_ID']),Sensor=sensor,
                         Axis=dict(zip(GUI_AXES,['X','Y','Z']))[axis],Start_Time=float(meta['Start_Time']),
                         End_Time=float(meta['End_Time']),Binary_Label=int(meta['Binary_Label']),FOG_Ratio=float(meta['FOG_Ratio']))
                row.update({key:f[key] for key in axis_names(config)});row.update(shared);rows.append(row)
        return pd.DataFrame(rows)


def gui_read_raw(path):

    path = Path(path)

    if path.suffix.lower() == '.txt':
        frame = pd.read_csv(path, sep=r'\s+', header=None)
        if frame.shape[1] != 11:
            raise ValueError('DAPHNET TXT cần đúng 11 cột.')
        frame.columns = DAPHNET_COLUMNS
        profile = 'DAPHNET'
        source_fs = 64.0

    else:
        raw = pd.read_csv(path)
        raw.columns = [str(c).strip() for c in raw.columns]

        # FoG-STAR: raw 24-channel schema
        if all(c in raw.columns for c in FOG_STAR_SIGNAL_COLS):
            frame = pd.DataFrame(index=raw.index)

            time_col = next(
                (c for c in ('time', 'timestamp', 'Time_s', 'Time_ms')
                 if c in raw.columns),
                None
            )
            if time_col is None:
                raise ValueError('FoG-STAR thiếu cột time/timestamp.')

            t = pd.to_numeric(raw[time_col], errors='raise').to_numpy(float)
            if time_col == 'Time_ms':
                time_ms = t
            elif time_col == 'Time_s' or np.nanmedian(np.diff(t)) < 1.0:
                time_ms = t * 1000.0
            else:
                time_ms = t

            frame['Time_ms'] = time_ms

            # Chuyển tên trục raw x/y/z sang tên trục GUI.
            axis_map = {
                'x': 'Forward',
                'y': 'Vertical',
                'z': 'Lateral',
            }
            pos_map = {'ankleL': 'AnkleL', 'ankleR': 'AnkleR', 'back': 'Back', 'wrist': 'Wrist'}
            mod_map = {'acc': 'Acc', 'gyro': 'Gyro'}
            for pos in FOG_STAR_POSITIONS:
                for modality in FOG_STAR_MODALITIES:
                    sensor = f'{pos_map[pos]}_{mod_map[modality]}'
                    for raw_axis, gui_axis in axis_map.items():
                        raw_col = f'{pos}_{modality}_{raw_axis}'
                        gui_col = f'{sensor}_{gui_axis}_mg'
                        frame[gui_col] = pd.to_numeric(
                            raw[raw_col], errors='coerce'
                        )
            if 'fog' not in raw.columns:
                raise ValueError("FoG-STAR thiếu cột 'fog'.")

            fog = pd.to_numeric(raw['fog'], errors='coerce')
            if fog.isna().any() or not fog.isin([0, 1]).all():
                raise ValueError("Cột fog phải đầy đủ và chỉ chứa 0/1.")

            frame['Label'] = fog.astype(np.int8)

            # Giữ lại metadata để phục vụ phân loại subtype.
            for col in ('subjectID', 'subject_id', 'sessionID',
                        'taskID', 'task_id', 'activity', 'fog_severity'):
                if col in raw.columns:
                    frame[col] = raw[col].to_numpy()

            profile = 'FOG_STAR'
            source_fs = 60.0

        elif set(FOG_STAR_COLUMNS).issubset(raw.columns):
            extra_cols = [
                c for c in ('subjectID', 'subject_id', 'sessionID', 'taskID', 'task_id', 'activity', 'fog_severity')
                if c in raw.columns
            ]
            frame = raw[FOG_STAR_COLUMNS + extra_cols].copy()
            if frame['Label'].isin([1, 2]).all() and not frame['Label'].isin([0]).any():
                for c in FOG_STAR_COLUMNS:
                    if c not in ('Time_ms', 'Label'):
                        frame[c] = pd.to_numeric(frame[c], errors='coerce') / 1000.0
                frame['Label'] = (pd.to_numeric(frame['Label'], errors='raise') == 2).astype(np.int8)
            profile = 'FOG_STAR'
            source_fs = 60.0

        # Daphnet CSV 
        elif set(DAPHNET_COLUMNS).issubset(raw.columns):
            frame = raw[DAPHNET_COLUMNS].copy()
            profile = 'DAPHNET'
            source_fs = 64.0

        else:
            raise ValueError(
                'CSV không khớp FoG-STAR raw 24 kênh hoặc Daphnet schema.'
            )

    if len(frame) < 2:
        raise ValueError('Bản ghi cần ít nhất 2 mẫu.')

    frame['Time_ms'] = pd.to_numeric(frame['Time_ms'], errors='raise')
    dt = np.diff(frame['Time_ms'].to_numpy(float) / 1000.0)

    if not np.all(np.isfinite(dt)) or not np.all(dt > 0):
        raise ValueError('Timestamp phải tăng nghiêm ngặt.')

    median_dt = float(np.median(dt))
    measured_fs = 1.0 / median_dt

    if not np.isclose(measured_fs, source_fs, rtol=0.05):
        raise ValueError(
            f'Fs không khớp profile {profile}: đo được {measured_fs:.3f} Hz.'
        )

    signal_cols = [
        c for c in frame.columns
        if c not in (
            'Time_ms', 'Label', 'subjectID', 'subject_id', 
            'sessionID', 'taskID', 'task_id', 'activity', 'fog_severity'
        )
    ]

    for col in signal_cols:
        frame[col] = pd.to_numeric(frame[col], errors='coerce')

    frame[signal_cols] = frame[signal_cols].replace(
        [np.inf, -np.inf], np.nan
    )

    # Chỉ nội suy khoảng ngắn; không bfill/ffill toàn bộ khoảng mất dữ liệu.
    max_gap = max(1, int(round(0.25 * measured_fs)))
    frame[signal_cols] = frame[signal_cols].interpolate(
        method='linear', limit=max_gap, limit_area='inside'
    )

    if frame[signal_cols].isna().any().any():
        raise ValueError(
            'Raw còn khoảng thiếu tín hiệu dài hơn 0.25 giây. '
            'Hãy tách/loại đoạn lỗi trước khi xử lý.'
        )

    if profile == 'DAPHNET':
        if not frame['Label'].isin([0, 1, 2]).all():
            raise ValueError('Daphnet Label phải là 0, 1 hoặc 2.')
    else:
        if not frame['Label'].isin([0, 1]).all():
            raise ValueError('FoG-STAR fog phải là 0 hoặc 1.')

    frame.attrs['source_fs'] = float(source_fs)
    frame.attrs['measured_fs'] = float(measured_fs)
    frame.attrs['profile'] = profile
    return frame


def gui_labels(frame):
    """Chuẩn hóa nhãn GUI nhưng giữ khác biệt giữa hai dataset."""
    frame = frame.copy()
    profile = frame.attrs.get('profile', 'DAPHNET')
    source_fs = frame.attrs.get('source_fs', 64.0)

    frame.attrs['profile'] = profile
    frame.attrs['source_fs'] = source_fs

    if profile == 'FOG_STAR':
        # FoG-STAR đã có nhãn binary 0=Non-FOG, 1=FOG.
        label = pd.to_numeric(frame['Label'], errors='raise')
        if not label.isin([0, 1]).all():
            raise ValueError('FoG-STAR Label phải là 0/1.')

        frame['Original_Label'] = label.astype(np.int8)
        frame['Binary_Label'] = label.astype(np.int8)
        frame['Valid_Experiment'] = True
        return frame

    # Daphnet: 0=outside, 1=Non-FOG, 2=FOG.
    label = pd.to_numeric(frame['Label'], errors='raise')
    if not label.isin([0, 1, 2]).all():
        raise ValueError('Daphnet Label phải là 0/1/2.')

    frame['Original_Label'] = label.astype(np.int8)
    frame['Binary_Label'] = label.map({1: 0, 2: 1})
    frame['Valid_Experiment'] = label.isin([1, 2])
    return frame


def gui_split(frame, fs=64., valid_only=False):
    if frame is None or frame.empty:
        return []
    
    fs = float(frame.attrs.get('source_fs', fs) or 64.0)
    profile = frame.attrs.get('profile', 'DAPHNET')
    if valid_only:
        if profile == 'FOG_STAR':
            # Cả Non-FOG (0) và FOG (1) đều thuộc thí nghiệm.
            data = frame.copy()
        else:
            # Daphnet: loại label 0 = outside experiment.
            data = frame.loc[
                frame.Original_Label.isin([1, 2])
            ].copy()
    else:
        data = frame.copy()

    if data.empty:
        return []
    t = data.Time_ms.to_numpy(float) / 1000.0
    if profile == 'FOG_STAR':
        valid = np.ones(len(data), dtype=bool)
    else:
        valid = data.Original_Label.isin([1, 2]).to_numpy()
    boundaries = np.flatnonzero((np.diff(t) > 1.5 / fs) | (valid[1:] != valid[:-1])) + 1
    return [
        (i + 1, part.copy())
        for i, part in enumerate([
            data.iloc[a:b] for a, b in zip(np.r_[0, boundaries], np.r_[boundaries, len(data)])
        ])
        if len(part)
    ]


def _select_scope(frame, config):
    source_fs = float(config.get('source_fs', frame.attrs.get('source_fs', 64.0)))
    profile = frame.attrs.get('profile', 'DAPHNET')
    scope = config['selection']
    mask = np.ones(len(frame), bool)
    valid_exp = np.ones(len(frame), bool) if profile == 'FOG_STAR' else frame.Original_Label.isin([1, 2]).to_numpy()
    if scope['mode'] == 0:
        mask &= valid_exp
    if scope['mode'] == 1:
        if scope['end'] <= scope['start']:
            raise ValueError('End phải lớn hơn Start.')
        t = frame.Time_ms.to_numpy() / 1000.0
        mask &= (t >= scope['start']) & (t <= scope['end'])
    if scope['exclude_zero']:
        mask &= valid_exp
    selected = frame.loc[mask].copy()
    selected.attrs['source_fs'] = source_fs
    selected.attrs['profile'] = profile
    return gui_split(selected, source_fs)


def _append_trunk_posture_branch(frame, fs, config):

    fo = options(config)

    if not fo['apa']:

        return frame
    cutoff = float(fo['apa_gravity_cutoff_hz'])
    if not 0 < cutoff < fs / 2:
        raise ValueError('APA gravity cutoff phải nhỏ hơn Nyquist.')
    data = frame.copy()
    sos = signal.butter(2, cutoff, btype='lowpass', fs=fs, output='sos')
    trunk_sensor = 'Trunk' if 'Trunk_Forward_mg' in data.columns else 'Back_Acc'
    for axis in GUI_AXES:
        source = f'{trunk_sensor}_{axis}_mg'
        target = f'Trunk_Posture_{axis}_mg'
        values = data[source].to_numpy(dtype=float)
        zi = signal.sosfilt_zi(sos) * values[0]
        filtered, _ = signal.sosfilt(sos, values, zi=zi)
        data[target] = filtered
    return data

def gui_signal_scale(sensor, frame=None):
    if sensor in FOG_STAR_SENSORS or str(sensor).endswith(('_Acc', '_Gyro')):
        return 1.0
    return 1.0 / 1000.0

def gui_process(runs, config):
    config = Config.from_dict(config)
    engine = ProcessingEngine(config)
    controls = config['controls']
    source_fs = float(config.get('source_fs', 64.0))
    fs = float(controls['target_fs_spinbox']) if controls['resample_checkbox'] else source_fs
    output = []
    for sid, frame in runs:
        data = frame.copy()
        if controls['resample_checkbox']:
            data = engine.resample_dataframe(data, source_fs, fs)
        if options(config)['apa']:
            data = _append_trunk_posture_branch(data, fs, config)
        if controls['filter_checkbox']:
            data = engine.apply_filter_to_dataframe(data, fs)
        if controls['detrend_checkbox']:
            data = engine.apply_detrend_to_dataframe(data)
        data.attrs['source_fs'] = fs
        data = gui_labels(data)
        output.append((sid, data))
    return output, fs

def gui_windows(runs,config,fs):
    config=Config.from_dict(config)
    engine=ProcessingEngine(config);c=config['controls']
    size=max(1,int(round(c['window_length_spinbox']*fs)))
    if size<2:raise ValueError('Window cần ít nhất 2 mẫu để phân tích feature.')
    step=max(1,int(round(size*(1-c['window_overlap_spinbox']/100))))
    axes=[a for a,flag in zip(GUI_AXES,['windowing_axis_x_checkbox','windowing_axis_y_checkbox','windowing_axis_z_checkbox']) if c[flag]]
    if not axes:raise ValueError('Hãy chọn ít nhất một axis.')
    sensor = c['windowing_sensor_combo']
    columns = [f'{sensor}_{a}_mg' for a in axes]

    if sensor in ('Trunk', 'Back_Acc') and options(config)['apa']:
        columns.extend([
            'Trunk_Posture_Forward_mg',
            'Trunk_Posture_Vertical_mg',
            'Trunk_Posture_Lateral_mg',
        ])
    items=[];meta=[];sid=0
    for _,frame in runs:
        # Never join separate runs; outside-experiment samples cannot reach ML.
        for _,part in gui_split(frame,fs,True):
            sid+=1;t=part.Time_ms.to_numpy(float)/1000;y=part.Binary_Label.to_numpy(float)
            for start in range(0,len(part)-size+1,step):
                end=start+size;wid=len(items)+1
                label,ratio=engine.assign_window_label(y[start:end])
                
                scale = gui_signal_scale(sensor, part)

                items.append({
                    'Window_ID': wid,
                    'Time': t[start:end].copy(),
                    'Signals': {
                        col: (
                            part[col].to_numpy(float)[start:end].copy()
                            * scale
                        )
                        for col in columns
                    }
                })
                meta.append({'Window_ID':wid,'Segment_ID':sid,'Start_Index':start,'End_Index':end-1,
                             'Start_Time':float(t[start]),'End_Time':float(t[end-1]),'Samples':size,
                             'Binary_Label':int(label),'FOG_Ratio':ratio})
    if not items:raise ValueError('Không có đoạn hợp lệ đủ dài để tạo window.')
    return items,meta,size,step

def gui_feature_rows(items,meta,fs,config):
    config=Config.from_dict(config)
    # Reuse original feature/export logic; schema stays one window/axis per row.
    engine=ProcessingEngine(config);engine.windowing_applied=True;engine.window_metadata=meta
    engine.window_signal_data=items;engine.windowing_sampling_rate=fs
    return engine._all_feature_rows()

# Configuration/exclusion additions; algorithms above retain their original formulas.
def recording_id(path):
    name = Path(path).stem.upper()
    if 'SENSOR' in name or 'FOG_STAR' in name or 'FOGSTAR' in name:
        return name
    match = re.fullmatch(r'(S\d+R\d+)(?:\(\d+\))?', name)
    if not match:
        raise ValueError('Tên file phải là SxxRxx.txt (Daphnet) hoặc sensor_data.csv (FoG-STAR).')
    return match.group(1)


def normalize_exclusions(value):
    if value is None: return {}
    if not isinstance(value,dict): raise ValueError('excluded_regions phải là object theo Recording_ID.')
    output={}
    for name,regions in value.items():
        rid=recording_id(str(name)+'.txt')
        if not isinstance(regions,list): raise ValueError('Danh sách đoạn loại trừ không hợp lệ.')
        output[rid]=[]
        for row in regions:
            start=float(row['start_s']);end=float(row['end_s']);enabled=row.get('enabled',True)
            if not isinstance(enabled,bool) or not np.isfinite([start,end]).all() or start<0 or end<=start:
                raise ValueError('Đoạn loại trừ cần 0 <= Start < End và enabled true/false.')
            output[rid].append(dict(start_s=start,end_s=end,reason=str(row.get('reason','')),enabled=enabled))
        output[rid].sort(key=lambda r:(r['start_s'],r['end_s']))
    return output


def exclusion_mask(frame,regions):
    t=frame.Time_ms.to_numpy(float)/1000;mask=np.zeros(len(frame),bool)
    for region in regions:
        if region.get('enabled',True):mask |= (t>=region['start_s'])&(t<=region['end_s'])
    return mask


def _canonicalize_dict(config):
    result=copy.deepcopy(dict(config));result.pop('config_id',None)
    active_recording=result.pop('recording_id',None)
    if result.get('schema') not in ('original-core-gui-v1','fog-unified-v1'):raise ValueError('Config không thuộc pipeline unified/original. Cần chuyển đổi rõ cấu hình cũ trước khi sử dụng.')
    result['excluded_regions']=normalize_exclusions(result.get('excluded_regions',{}))
    if result.get('schema') in ('original-core-gui-v1','fog-unified-v1'):
        c=result['controls']
        for key in ['resample_checkbox','filter_checkbox','detrend_checkbox','windowing_axis_x_checkbox','windowing_axis_y_checkbox','windowing_axis_z_checkbox']:
            if not isinstance(c[key],bool):raise ValueError(key+' cần true/false.')
        
        source_fs = float(result.get('source_fs', 64.0))
        if np.isclose(source_fs, 60.0, rtol=0.05):
            source_fs = 60.0
        elif np.isclose(source_fs, 64.0, rtol=0.05):
            source_fs = 64.0
        else:
            raise ValueError('source_fs phải là 64 Hz (DAPHNET) hoặc 60 Hz (FoG-STAR).')
        result['source_fs'] = source_fs
        
        if c['detrend_type_combo'] not in ['Linear','Constant']:raise ValueError('Detrend type không hợp lệ.')
        if not 0<c['window_fog_threshold_spinbox']<=100:raise ValueError('FOG threshold phải >0 và <=100%.')
        if not np.isfinite(c['window_length_spinbox']):raise ValueError('Window length không hợp lệ.')
        fs = float(c['target_fs_spinbox']) if c['resample_checkbox'] else source_fs
        if not np.isfinite(fs) or fs<16:raise ValueError('Export features cần Fs >= 16 Hz.')
        sensors=result.get('sensors',[c['windowing_sensor_combo']]);axes=result.get('axes',[a for a,k in zip(GUI_AXES,['windowing_axis_x_checkbox','windowing_axis_y_checkbox','windowing_axis_z_checkbox']) if c[k]])
        if not sensors or len(set(sensors)) != len(sensors) or any(s not in ALL_GUI_SENSORS for s in sensors):
            raise ValueError('Chọn vị trí cảm biến hợp lệ.')
        if not axes or len(set(axes)) != len(axes) or any(a not in GUI_AXES for a in axes):
            raise ValueError('Chọn 1–3 trục.')
        result['sensors'] = [s for s in ALL_GUI_SENSORS if s in sensors]
        result['axes'] = [a for a in GUI_AXES if a in axes]
        if not 0<=c['window_overlap_spinbox']<100 or round(c['window_length_spinbox']*fs)<2:raise ValueError('Window/overlap không hợp lệ.')
        if c['filter_checkbox']:
            lo=c['cutoff_1_spinbox'];hi=c['cutoff_2_spinbox']
            if c['filter_type_combo'] not in ['Low-pass','High-pass','Band-pass'] or not 0<lo<fs/2 or not 1<=int(c['filter_order_spinbox'])<=12:raise ValueError('Filter không hợp lệ.')
            if c['filter_type_combo']=='Band-pass' and not lo<hi<fs/2:raise ValueError('Band-pass cần low < high < Nyquist.')
        scope=result['selection']
        if not isinstance(scope['exclude_zero'],bool):raise ValueError('exclude_zero cần true/false.')
        if scope['mode'] not in [0,1,2] or (scope['mode']==1 and not 0<=scope['start']<scope['end']):raise ValueError('Selection không hợp lệ.')
        if c['window_label_mode_combo'] not in ['Majority','FOG Threshold','Strict FOG']:raise ValueError('Quy tắc nhãn không hợp lệ.')
        result['feature_schema']='one-window-per-row'
    result['schema']='fog-unified-v1'
    result['feature_version'] = 'selected-individual-features-v4-apa-fusion'
    fo=options(result)
    has_individual_selection = (
        fo['axis_features'] != BASE
        or any(bool(values) for values in fo['window_features'].values())
    )
    # Keep legacy default config compact, but persist explicit selections (and CFS)
    # so GUI, batch, NPZ/CSV and trainer all receive the exact same feature schema.
    if has_individual_selection or fo['cfs']:
        result['feature_options'] = serialize_options(fo)
        result['feature_version'] = 'selected-individual-features-v4-apa-fusion'
        result['feature_names'] = feature_names(result)
        result['undefined_feature_policy'] = 'nan; train-fold median imputation with indicators; empty features -> 0'
    else:
        for key in ['feature_options','feature_names','undefined_feature_policy']:
            result.pop(key, None)

    if fo['cwt']:
        from cwt_features import settings as cwt_settings
        result['cwt_settings']=cwt_settings(fs)
    else:
        result.pop('cwt_settings',None)
    if not feature_names(result): raise ValueError('Cần chọn ít nhất một đặc trưng.')
    if fo['wavelet']:
        selected_dwt = set(fo['axis_features']).intersection(DWT_FEATURES)
        requested_levels = [
            int(match.group(1))
            for name in selected_dwt
            if (match := re.match(r'Wavelet_D(\d+)_', name))
        ]
        if 'Wavelet_D3_D4_Energy_Ratio' in selected_dwt and fo['wavelet_level'] < 4:
            raise ValueError('Wavelet_D3_D4_Energy_Ratio cần DWT level >= 4.')
        if requested_levels and max(requested_levels) > fo['wavelet_level']:
            raise ValueError(
                f'Đã chọn Wavelet D{max(requested_levels)} nhưng DWT level hiện tại là '
                f'{fo["wavelet_level"]}. Hãy tăng DWT level hoặc bỏ chọn feature đó.'
            )
        pywt=wavelet_module();wavelet=pywt.Wavelet(fo['wavelet_name']);n=int(round(c['window_length_spinbox']*fs))
        maximum=pywt.dwt_max_level(n,wavelet.dec_len)
        if fo['wavelet_level']>maximum: raise ValueError(f'{n} mẫu: {wavelet.name} chỉ hỗ trợ mức hữu ích <= {maximum}. Giảm DWT level hoặc tăng window.')
    if fo['harmonic'] and fo['harmonic_f0_hz']*fo['harmonic_count']>=fs/2: raise ValueError('Harmonic cao nhất phải nhỏ hơn Nyquist.')
    result['spectral_settings'] = {
        'method': 'welch',
        'window': 'hann',
        'nperseg_rule': 'min(64, n)',
        'noverlap_rule': 'nperseg // 2',
        'nfft_rule': 'max(256, n)',
        'detrend': False,
        'scaling': 'density',
        'loco_band_hz': [0.5, 3.0],
        'freeze_band_hz': [3.0, 8.0],
        'band_power_method': 'trapezoid_including_endpoints',
        'fi_zero_denominator_value': 0.0
    }
    result['processing_order']=['selection','recording_exclusions','split_runs','resample','filter','detrend','windowing','features']
    effective=copy.deepcopy(result)
    if effective['selection']['mode']!=1:effective['selection'].update(start=None,end=None)
    ec=effective['controls']
    if not ec['resample_checkbox']:ec['target_fs_spinbox'] = source_fs
    if not ec['filter_checkbox']:
        for key in ['filter_type_combo','filter_order_spinbox','cutoff_1_spinbox','cutoff_2_spinbox']:ec[key]=None
    elif ec['filter_type_combo']!='Band-pass':ec['cutoff_2_spinbox']=None
    if not ec['detrend_checkbox']:ec['detrend_type_combo']=None
    if ec['window_label_mode_combo']!='FOG Threshold':ec['window_fog_threshold_spinbox']=None
    result['config_id']=hashlib.sha256(json.dumps(effective,sort_keys=True).encode()).hexdigest()[:16]
    if active_recording:result['recording_id']=active_recording
    return result


def merge_configs(configs):
    if not configs:raise ValueError('Không có config.')
    first=canonical_config(configs[0]);merged=copy.deepcopy(first)
    def common(c):
        c=copy.deepcopy(c)
        for k in ['excluded_regions','config_id','recording_id']:c.pop(k,None)
        if c.get('selection',{}).get('mode')!=1:
            c['selection'].pop('start',None);c['selection'].pop('end',None)
        return c
    for config in configs[1:]:
        current=canonical_config(config)
        if common(current)!=common(first):raise ValueError('Config chung khác nhau; không tự ghi đè filter/window/channels.')
        for rid,regions in current['excluded_regions'].items():
            target=merged['excluded_regions'].setdefault(rid,[])
            for region in regions:
                conflict=next((r for r in target if (r['start_s'],r['end_s'])==(region['start_s'],region['end_s'])),None)
                if conflict is not None and conflict!=region:raise ValueError('Điều kiện loại trừ mâu thuẫn: '+rid)
                if region not in target:target.append(region)
    return canonical_config(merged)




def gui_select(frame,config):
    config=Config.from_dict(config)
    rid=config.get('recording_id')
    regions=normalize_exclusions(config.get('excluded_regions',{})).get(rid,[])
    excluded=exclusion_mask(frame,regions)
    # Split on original index discontinuity as well as time gap; never bridge a removed sample.
    pieces=[];idx=np.flatnonzero(~excluded)
    boundaries=np.r_[0,np.flatnonzero(np.diff(idx)>1)+1,len(idx)]
    for a,b in zip(boundaries[:-1],boundaries[1:]):
        if b>a:pieces.extend(_select_scope(frame.iloc[idx[a:b]],config))
    return [(i+1,d) for i,(_,d) in enumerate(pieces)]


def prepare_recording(path, config):
    path = Path(path)
    config = canonical_config(config)
    rid = recording_id(path)
    local = copy.deepcopy(config)
    local['recording_id'] = rid
    raw = gui_labels(gui_read_raw(path))
    regions = config['excluded_regions'].get(rid, [])
    excluded = exclusion_mask(raw, regions)
    if raw.attrs.get('source_fs') and float(raw.attrs['source_fs']) != float(local.get('source_fs', 64.0)):
        local['source_fs'] = float(raw.attrs['source_fs'])
    runs = gui_select(raw, local)
    processed, fs = gui_process(runs, local)
    # Build identical windows for every selected position, then combine channel features.
    items=None;meta=None
    for sensor in config['sensors']:
        per=copy.deepcopy(local);per['controls']['windowing_sensor_combo']=sensor
        for axis,key in zip(GUI_AXES,['windowing_axis_x_checkbox','windowing_axis_y_checkbox','windowing_axis_z_checkbox']):per['controls'][key]=axis in config['axes']
        channel_items,channel_meta,_,_=gui_windows(processed,per,fs)
        if items is None:items=channel_items;meta=channel_meta
        else:
            if channel_meta!=meta:raise ValueError('Cửa sổ giữa các vị trí không đồng bộ.')
            for item,new in zip(items,channel_items):item['Signals'].update(new['Signals'])
    rows=[];names=feature_names(config)
    for m,channel_values,shared in window_feature_records(items,meta,fs,local):
        row=dict(Subject_ID=re.match(r'S\d+',rid).group(),Recording_ID=rid,Segment_ID=m['Segment_ID'],Window_ID=m['Window_ID'],Start_Time=m['Start_Time'],End_Time=m['End_Time'],Label=m['Binary_Label'],FOG_Ratio=m['FOG_Ratio'],Config_ID=config['config_id'])
        for (sensor,axis),values in channel_values.items():
            row.update({f'{sensor}_{axis}_{key}':values[key] for key in axis_names(config)})
        row.update(shared);rows.append(row)
    report=dict(Recording_ID=rid,Subject_ID=re.match(r'S\d+',rid).group(),Status='ok',Raw_Samples=len(raw),Excluded_Samples=int(excluded.sum()),Excluded_FOG_Samples=int((excluded & (raw.Label.to_numpy()==2)).sum()),Excluded_Non_FOG_Samples=int((excluded & (raw.Label.to_numpy()==1)).sum()),Excluded_Regions=json.dumps(regions,ensure_ascii=False),Selected_Samples=sum(len(d) for _,d in runs),Selected_Runs=len(runs),Windows=len(meta),FOG_Windows=sum(m['Binary_Label']==1 for m in meta),Non_FOG_Windows=sum(m['Binary_Label']==0 for m in meta))
    return pd.DataFrame(rows),names,report


class Config(dict):
    """The single validated configuration type shared by GUI, batch and CLI.

    JSON remains a mapping for compatibility; never dispatch algorithms by schema.
    original-core-gui-v1 is migrated to the same original14-unified-v1 algorithm.
    """
    @classmethod
    def from_dict(cls,value):
        if not isinstance(value,dict):raise TypeError('Configuration must be a JSON object or Config.')
        return cls(_canonicalize_dict(value))
    def validate(self):
        value=_canonicalize_dict(self);self.clear();self.update(value);return self
    def dictionary(self):return copy.deepcopy(dict(self))

def canonical_config(value):return Config.from_dict(value)

def compute_features(x,fs):
    # Feature extraction needs no GUI state.
    return ProcessingEngine.__new__(ProcessingEngine)._compute_features(x,fs)


def window_feature_records(items,metadata,fs,config):
    if len(items)!=len(metadata): raise ValueError('Window signals và metadata không khớp.')
    engine=ProcessingEngine(config);o=options(config);history=[];previous_segment=None;previous_start=None
    controls=config['controls'];step=max(1,int(round(round(controls['window_length_spinbox']*fs)*(1-controls['window_overlap_spinbox']/100))))/fs
    for item,meta in zip(items,metadata):
        start=float(meta['Start_Time']);segment=meta['Segment_ID'];values={}
        if segment!=previous_segment or previous_start is None or not 0<start-previous_start<=step+1.5/fs: history=[]
        for sensor in config['sensors']:
            for axis in config['axes']:
                f=engine._compute_features(item['Signals'][f'{sensor}_{axis}_mg'],fs)
                values[(sensor,axis)]={key.replace(' ','_'):value for key,value in f.items() if not key.startswith(('FFT_','PSD_'))}
        shared=window_extra(item['Signals'],fs,config,values)
        shared.update(temporal_extra(history,values,start,config,fs))
        yield meta,values,shared
        history.append((start,values));history=history[-o['temporal_history']:]
        previous_segment=segment;previous_start=start
