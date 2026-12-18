from __future__ import annotations
import ast
import csv
import io
import json
import math
import sys
import zipfile
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
import numpy as np
from matplotlib.figure import Figure
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from PySide6.QtCore import Qt, QThread, Signal, QTimer
from PySide6.QtGui import QColor, QPalette
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QSplitter,
    QListWidget, QListWidgetItem, QPushButton, QLabel, QComboBox,
    QTabWidget, QTableView, QTableWidget, QTableWidgetItem, QFileDialog,
    QMessageBox, QCheckBox, QScrollArea, QAbstractItemView, QSpinBox, QHeaderView,
)

RATE_METRICS = [
    'sensitivity', 'specificity', 'geometric_mean', 'ppv', 'npv',
    'accuracy', 'fog_f1', 'balanced_accuracy', 'youden_index',
    'macro_roc_auc', 'pooled_roc_auc',
]
COUNTS = ['TP', 'FP', 'FN', 'TN']
LABELS = {
    'sensitivity': 'Sensitivity / Recall',
    'specificity': 'Specificity',
    'geometric_mean': 'Geometric Mean (GM)',
    'ppv': 'Precision / PPV',
    'npv': 'NPV',
    'accuracy': 'Accuracy',
    'fog_f1': 'FOG F1',
    'balanced_accuracy': 'Balanced accuracy',
    'youden_index': 'Youden index',
    'macro_roc_auc': 'Macro ROC-AUC',
    'pooled_roc_auc': 'Pooled ROC-AUC',
    'TP': 'TP', 'FP': 'FP', 'FN': 'FN', 'TN': 'TN',
}
COLORS = [
    '#2563eb', '#f97316', '#059669', '#9333ea',
    '#dc2626', '#0891b2', '#a16207', '#db2777',
]


@dataclass
class FoldInfo:
    fold_name: str
    subject: str
    sensitivity: float | None
    specificity: float | None
    geometric_mean: float | None
    balanced_accuracy: float | None
    fog_f1: float | None
    ppv: float | None = None
    roc_auc: float | None = None
    pr_auc: float | None = None
    c_val: float | None = None
    gamma_val: str | float | None = None
    threshold: float | None = None
    median_filter_size: int | None = None
    inner_gm_fold_mean: float | None = None
    inner_gm_pooled: float | None = None
    cfs_enabled: bool = False
    cfs_features: list = field(default_factory=list)


@dataclass
class Run:
    name: str
    source: str
    root: str
    values: dict
    settings: dict
    config: dict
    warnings: list = field(default_factory=list)
    shap_data: list = field(default_factory=list)
    fold_infos: list = field(default_factory=list)
    feature_names: list = field(default_factory=list)
    roc_data: dict = field(default_factory=dict)

    @property
    def n(self):
        return sum(self.values[k] for k in COUNTS)


def metrics(counts):
    c = {}
    for key in COUNTS:
        value = float(counts[key])
        if not math.isfinite(value) or value < 0 or value != int(value):
            raise ValueError(f'Số liệu {key} không hợp lệ: {value}')
        c[key] = int(value)
    tn, fp, fn, tp = (c[k] for k in ['TN', 'FP', 'FN', 'TP'])

    def div(a, b):
        return a / b if b else float('nan')

    sensitivity = div(tp, tp + fn)
    specificity = div(tn, tn + fp)
    gm = math.sqrt(sensitivity * specificity) if math.isfinite(sensitivity) and math.isfinite(specificity) else float('nan')
    return dict(
        c,
        sensitivity=sensitivity,
        specificity=specificity,
        geometric_mean=gm,
        ppv=div(tp, tp + fp),
        npv=div(tn, tn + fn),
        accuracy=div(tp + tn, tp + tn + fp + fn),
        fog_f1=div(2 * tp, 2 * tp + fp + fn),
        balanced_accuracy=(sensitivity + specificity) / 2,
        youden_index=sensitivity + specificity - 1,
        macro_roc_auc=float('nan'),
        pooled_roc_auc=float('nan'),
        median_roc_auc=float('nan'),
        macro_pr_auc=float('nan'),
        pooled_pr_auc=float('nan'),
    )


def _safe_float(v):
    if v is None or v == '':
        return None
    try:
        f = float(v)
        return f if math.isfinite(f) else None
    except (ValueError, TypeError):
        return None


def _compute_roc_from_predictions_csv(raw_csv_text: str, n_grid: int = 200) -> dict:
    from sklearn.metrics import roc_curve, roc_auc_score, average_precision_score

    by_subj: dict[str, tuple[list[int], list[float]]] = {}
    y_all: list[int] = []
    s_all: list[float] = []
    sig_type = ''

    for r in csv.DictReader(io.StringIO(raw_csv_text)):
        if 'sensor_valid_mask' in r:
            vm = str(r.get('sensor_valid_mask', '')).strip().lower()
            if vm not in ('true', '1', '1.0'):
                continue
        y_raw = r.get('y_true')
        s_raw = r.get('decision_signal')
        if s_raw in (None, ''):
            s_raw = r.get('normalized_decision_score')
        if s_raw in (None, ''):
            s_raw = r.get('decision_score')
        if not sig_type:
            sig_type = str(r.get('decision_signal_type', '')).strip()
        if y_raw in (None, '') or s_raw in (None, ''):
            continue
        try:
            yi = int(float(y_raw))
            sf = float(s_raw)
        except (ValueError, TypeError):
            continue
        if not math.isfinite(sf):
            continue
        subj = str(r.get('subject_id', '')).strip() or 'ALL'
        if subj not in by_subj:
            by_subj[subj] = ([], [])
        by_subj[subj][0].append(yi)
        by_subj[subj][1].append(sf)
        y_all.append(yi)
        s_all.append(sf)

    if len(y_all) == 0 or len(set(y_all)) < 2:
        return {}

    mean_fpr = np.linspace(0.0, 1.0, n_grid)
    interp_tprs = []
    per_subject_auc: dict[str, float | None] = {}
    per_subject_ap: dict[str, float | None] = {}

    for subj in sorted(by_subj):
        ys = np.asarray(by_subj[subj][0], dtype=int)
        ss = np.asarray(by_subj[subj][1], dtype=float)
        if np.unique(ys).size < 2:
            per_subject_auc[subj] = None
            per_subject_ap[subj] = None
            continue
        fpr, tpr, _ = roc_curve(ys, ss)
        tpr_i = np.interp(mean_fpr, fpr, tpr)
        tpr_i[0] = 0.0
        interp_tprs.append(tpr_i)
        per_subject_auc[subj] = float(roc_auc_score(ys, ss))
        per_subject_ap[subj] = float(average_precision_score(ys, ss))

    if interp_tprs:
        tprs_arr = np.vstack(interp_tprs)
        mean_tpr = tprs_arr.mean(axis=0)
        mean_tpr[-1] = 1.0
        std_tpr = tprs_arr.std(axis=0, ddof=1) if len(interp_tprs) > 1 else np.zeros_like(mean_tpr)
    else:
        mean_tpr = np.full_like(mean_fpr, np.nan)
        std_tpr = np.zeros_like(mean_fpr)

    y_all_arr = np.asarray(y_all, dtype=int)
    s_all_arr = np.asarray(s_all, dtype=float)
    pooled_fpr, pooled_tpr, _ = roc_curve(y_all_arr, s_all_arr)
    pooled_auc = float(roc_auc_score(y_all_arr, s_all_arr))
    pooled_ap = float(average_precision_score(y_all_arr, s_all_arr))

    valid_aucs = [v for v in per_subject_auc.values() if v is not None]
    valid_aps = [v for v in per_subject_ap.values() if v is not None]

    return {
        'source': 'predictions_csv',
        'signal_type': sig_type or 'decision_signal',
        'n_valid_windows': len(y_all_arr),
        'n_defined_subjects': len(valid_aucs),
        'macro_roc_auc': float(np.mean(valid_aucs)) if valid_aucs else float('nan'),
        'std_roc_auc': float(np.std(valid_aucs, ddof=1)) if len(valid_aucs) > 1 else 0.0,
        'median_roc_auc': float(np.median(valid_aucs)) if valid_aucs else float('nan'),
        'macro_pr_auc': float(np.mean(valid_aps)) if valid_aps else float('nan'),
        'pooled_roc_auc': pooled_auc,
        'pooled_pr_auc': pooled_ap,
        'mean_fpr': mean_fpr,
        'mean_tpr': mean_tpr,
        'std_tpr': std_tpr,
        'pooled_fpr': pooled_fpr,
        'pooled_tpr': pooled_tpr,
        'per_subject_auc': per_subject_auc,
        'per_subject_ap': per_subject_ap,
    }


def _load_hybrid_run(name, parent, root, summary, read_json, read_bytes, path, archive):
    pooled = summary.get('outer_window_metrics_pooled_confusion') or {}
    if not all(k in pooled for k in ('tp', 'tn', 'fp', 'fn')):
        raise ValueError(f'{name}: thiếu số liệu tp / fp / fn / tn.')
    counts = {'TP': int(pooled['tp']), 'TN': int(pooled['tn']), 'FP': int(pooled['fp']), 'FN': int(pooled['fn'])}
    values = metrics(counts)
    warnings = []
    if summary.get('status', 'completed') != 'completed':
        warnings.append('Kết quả train chưa hoàn tất.')
    t_cfg = summary.get('trainer_config') or {}
    c_cfg = summary.get('cnn_config') or {}
    settings = {
        'model_type': 'hybrid_cnn_svm',
        'model_name': f"FoG-STAR Hybrid ({summary.get('trainer_version', '0.1.3')})",
        'evaluation': 'loso',
        'trainer_version': summary.get('trainer_version'),
        'cfs': True,
        **t_cfg,
        **{f'cnn_{k}': v for k, v in c_cfg.items()},
    }
    config = {
        'dataset_version': summary.get('dataset_version'),
        'dataset_sha256': summary.get('dataset_sha256'),
        'n_features': summary.get('n_features'),
        'n_sensor_valid_windows': summary.get('n_sensor_valid_windows_total'),
    }
    title = PurePosixPath(parent).name if root else path.stem

    inner_best = {}
    try:
        raw_tune = read_bytes(root + 'nested_inner_tuning_all_folds.csv').decode('utf-8-sig')
        for r in csv.DictReader(io.StringIO(raw_tune)):
            subj = str(r.get('held_out_subject', '')).strip()
            if subj and subj not in inner_best:
                inner_best[subj] = (_safe_float(r.get('mean_inner_fold_gm')), _safe_float(r.get('inner_oof_gm_from_counts')))
    except Exception:
        pass

    fold_infos, feat_names = [], []
    med_sizes = []
    try:
        raw_folds = read_bytes(root + 'outer_loso_fold_metrics.csv').decode('utf-8-sig')
        # Đọc danh sách đặc trưng CFS trực tiếp từ fold_metrics_partial.json (chạy được cả với ZIP và thư mục)
        partial_cfs_by_subj = {}
        try:
            raw_partial = read_bytes(root + 'fold_metrics_partial.json').decode('utf-8-sig')
            partial_list = json.loads(raw_partial)
            if isinstance(partial_list, list):
                for entry in partial_list:
                    s_id = str(entry.get('held_out_subject', '')).strip()
                    meta = entry.get('model_metadata') or {}
                    sel_names = meta.get('selected_feature_names')
                    if s_id and isinstance(sel_names, list) and sel_names:
                        partial_cfs_by_subj[s_id] = [str(x) for x in sel_names]
        except Exception:
            pass
        for r in csv.DictReader(io.StringIO(raw_folds)):
            fold_no = int(float(r.get('outer_fold', 0) or 0))
            subj = str(r.get('held_out_subject', '')).strip()
            fold_dir = f'fold_{fold_no:02d}_{subj}' if fold_no else subj
            sens, spec = _safe_float(r.get('sensitivity')), _safe_float(r.get('specificity'))
            gm_val = _safe_float(r.get('geometric_mean'))
            if gm_val is None and sens is not None and spec is not None:
                gm_val = math.sqrt(sens * spec)
            bacc = (sens + spec) / 2.0 if (sens is not None and spec is not None) else None
            sel_params = {}
            params_raw = str(r.get('best_params', '')).strip()
            if params_raw:
                try:
                    sel_params = ast.literal_eval(params_raw)
                except Exception:
                    sel_params = {}
            k_val = int(sel_params.get('k', 0) or 0)
            med_val = sel_params.get('median_filter_size')
            if med_val is not None:
                try:
                    med_val = int(med_val)
                    med_sizes.append(med_val)
                except (ValueError, TypeError):
                    med_val = None

            cfs_features = list(partial_cfs_by_subj.get(subj, []))
            if not cfs_features and archive is None:
                jb_path = (path / root / 'models' / f'outer_{fold_no:02d}_{subj}.joblib') if root else (path / 'models' / f'outer_{fold_no:02d}_{subj}.joblib')
                if jb_path.is_file():
                    try:
                        import joblib
                        bundle = joblib.load(jb_path)
                        cfs_features = list(bundle.get('selected_feature_names', []))
                        if not feat_names and 'imputer' in bundle and hasattr(bundle['imputer'], 'feature_names_in_'):
                            feat_names = list(bundle['imputer'].feature_names_in_)
                    except Exception:
                        pass

            in_mean, in_pool = inner_best.get(subj, (None, None))
            fold_infos.append(FoldInfo(
                fold_name=fold_dir,
                subject=subj,
                sensitivity=sens,
                specificity=spec,
                geometric_mean=gm_val,
                balanced_accuracy=bacc,
                fog_f1=_safe_float(r.get('f1')),
                ppv=_safe_float(r.get('precision_ppv')),
                roc_auc=_safe_float(r.get('roc_auc')),
                pr_auc=_safe_float(r.get('average_precision')),
                c_val=_safe_float(sel_params.get('C')),
                gamma_val=sel_params.get('gamma'),
                threshold=_safe_float(r.get('applied_decision_threshold', sel_params.get('threshold'))),
                median_filter_size=med_val,
                inner_gm_fold_mean=in_mean,
                inner_gm_pooled=in_pool,
                cfs_enabled=(0 < k_val < int(summary.get('n_features', 944) or 944)),
                cfs_features=cfs_features,
            ))
    except Exception as exc:
        warnings.append(f'Không đọc được outer_loso_fold_metrics.csv: {exc}')

    if med_sizes:
        unique_meds = sorted(set(med_sizes))
        settings['median_filter_summary'] = '/'.join(str(m) for m in unique_meds) + ' (inner-CV)'
    elif t_cfg.get('median_filter_grid'):
        settings['median_filter_summary'] = '/'.join(str(m) for m in t_cfg['median_filter_grid']) + ' (grid)'

    # Đọc ROC & AUC từ outer_loso_predictions.csv
    roc_data = {}
    try:
        raw_preds = read_bytes(root + 'outer_loso_predictions.csv').decode('utf-8-sig')
        roc_data = _compute_roc_from_predictions_csv(raw_preds)
    except Exception:
        roc_data = {}

    if roc_data:
        values['macro_roc_auc'] = roc_data.get('macro_roc_auc', float('nan'))
        values['median_roc_auc'] = roc_data.get('median_roc_auc', float('nan'))
        values['pooled_roc_auc'] = roc_data.get('pooled_roc_auc', float('nan'))
        values['macro_pr_auc'] = roc_data.get('macro_pr_auc', float('nan'))
        values['pooled_pr_auc'] = roc_data.get('pooled_pr_auc', float('nan'))
    else:
        macro_sum = summary.get('outer_window_metrics_macro_subject') or {}
        m_auc = _safe_float(macro_sum.get('mean_subject_roc_auc_both_classes_only'))
        if m_auc is not None:
            values['macro_roc_auc'] = m_auc
        valid_aucs = [fi.roc_auc for fi in fold_infos if fi.roc_auc is not None]
        valid_aps = [fi.pr_auc for fi in fold_infos if fi.pr_auc is not None]
        if valid_aucs:
            values['macro_roc_auc'] = float(np.mean(valid_aucs))
            values['median_roc_auc'] = float(np.median(valid_aucs))
        if valid_aps:
            values['macro_pr_auc'] = float(np.mean(valid_aps))

    return Run(title, str(path.resolve()), root, values, settings, config, warnings, [], fold_infos, feat_names, roc_data)


def load_runs(path):
    path = Path(path)
    archive = None
    try:
        if path.is_file() and path.suffix.lower() == '.zip':
            archive = zipfile.ZipFile(path)
            archive_names = {n.replace(chr(92), '/'): n for n in archive.namelist()}
            if len(archive_names) != len(archive.namelist()):
                raise ValueError('ZIP có đường dẫn trùng sau chuẩn hóa.')
            names = [n for n in archive_names if n.endswith('.json') and '__MACOSX/' not in n]
        elif path.is_dir():
            names = [p.relative_to(path).as_posix() for p in path.rglob('*.json')]
        else:
            raise ValueError('Chọn file ZIP hoặc thư mục kết quả train.')

        def read_bytes(name):
            if archive:
                if archive.getinfo(archive_names[name]).file_size > 256 * 1024 * 1024:
                    raise ValueError('File quá lớn (>256 MB).')
                return archive.read(archive_names[name])
            return (path / name).read_bytes()

        def read_json(name, default=None):
            if name not in names:
                return default
            if archive:
                if archive.getinfo(archive_names[name]).file_size > 16 * 1024 * 1024:
                    raise ValueError(f'File JSON quá lớn: {name}')
                raw = archive.read(archive_names[name])
            else:
                raw = (path / name).read_bytes()
            return json.loads(raw.decode('utf-8-sig'))

        summaries = [n for n in names if PurePosixPath(n).name in ('loso_summary.json', 'training_summary.json')]
        if not summaries:
            summaries = [
                n for n in names if PurePosixPath(n).name == 'metrics.json'
                and not any(p.startswith('fold_') for p in PurePosixPath(n).parts[:-1])
            ]
        if not summaries:
            raise ValueError('Không tìm thấy loso_summary.json, training_summary.json hoặc metrics.json ở gốc kết quả.')

        runs = []
        for name in sorted(summaries):
            parent = str(PurePosixPath(name).parent)
            root = '' if parent == '.' else parent + '/'
            summary = read_json(name)
            if PurePosixPath(name).name == 'training_summary.json':
                runs.append(_load_hybrid_run(name, parent, root, summary, read_json, read_bytes, path, archive))
                continue
            saved = summary.get('pooled_metrics', summary)
            counts = saved.get('confusion_counts')
            if counts is None:
                if 'confusion_matrix' in saved:
                    matrix = np.asarray(saved['confusion_matrix'])
                    if matrix.shape != (2, 2):
                        raise ValueError('Confusion matrix phải có kích thước 2 × 2.')
                    counts = dict(zip(['TN', 'FP', 'FN', 'TP'], matrix.reshape(-1)))
                elif all(k in saved for k in COUNTS):
                    counts = saved
                else:
                    raise ValueError(f'{name}: thiếu số liệu TP / FP / FN / TN.')
            values = metrics(counts)
            warnings = []
            if summary.get('status', 'completed') != 'completed':
                warnings.append('Kết quả train chưa hoàn tất.')
            settings = read_json(root + 'run_settings.json', summary.get('settings', {})) or {}
            config = read_json(root + 'dataset_info.json', {}) or {}
            configs = [c for c in config.get('configurations', []) if isinstance(c, dict)]
            config = configs[0] if len(configs) == 1 else {'configurations': configs}
            title = PurePosixPath(parent).name if root else path.stem
            feat_names = read_json(root + 'feature_names.json', []) or []

            shap_data = []
            for entry in sorted(n for n in names if n.startswith(root + 'fold_') and n.endswith('/shap/manifest.json')):
                try:
                    shap_data.append(read_shap_data(entry, read_json(entry), read_bytes, feat_names))
                except (ValueError, OSError, KeyError, TypeError) as exc:
                    warnings.append('Không đọc SHAP ' + entry + ': ' + str(exc))

            fold_infos = []
            fold_metric_files = sorted(
                n for n in names
                if n.startswith(root + 'fold_') and PurePosixPath(n).name == 'metrics.json'
                and len(PurePosixPath(n).relative_to(root if root else '.').parts) == 2
            )
            for fm_path in fold_metric_files:
                fm = read_json(fm_path, {}) or {}
                fold_dir = PurePosixPath(fm_path).parent.name
                subj = str(fm.get('test_subject') or fold_dir.split('_')[-1])
                sens = _safe_float(fm.get('sensitivity'))
                spec = _safe_float(fm.get('specificity'))
                gm_val = _safe_float(fm.get('geometric_mean'))
                if gm_val is None and sens is not None and spec is not None:
                    gm_val = math.sqrt(sens * spec)
                bacc = _safe_float(fm.get('balanced_accuracy'))
                if bacc is None and sens is not None and spec is not None:
                    bacc = (sens + spec) / 2.0
                sel_params = fm.get('selected_parameters') or {}
                cfs_list = fm.get('cfs_selected_features')
                cfs_enabled = bool(fm.get('cfs_enabled') or settings.get('cfs') or (isinstance(cfs_list, list) and len(cfs_list) > 0))

                fold_infos.append(FoldInfo(
                    fold_name=fold_dir,
                    subject=subj,
                    sensitivity=sens,
                    specificity=spec,
                    geometric_mean=gm_val,
                    balanced_accuracy=bacc,
                    fog_f1=_safe_float(fm.get('fog_f1')),
                    ppv=_safe_float(fm.get('ppv')),
                    roc_auc=_safe_float(fm.get('roc_auc')),
                    pr_auc=_safe_float(fm.get('average_precision', fm.get('pr_auc'))),
                    c_val=_safe_float(sel_params.get('C')),
                    gamma_val=sel_params.get('gamma'),
                    threshold=_safe_float(fm.get('decision_threshold', sel_params.get('decision_threshold'))),
                    inner_gm_fold_mean=_safe_float(sel_params.get('inner_gm_fold_mean')),
                    inner_gm_pooled=_safe_float(sel_params.get('inner_gm_pooled')),
                    cfs_enabled=cfs_enabled,
                    cfs_features=list(cfs_list) if isinstance(cfs_list, list) else [],
                ))

            valid_aucs = [fi.roc_auc for fi in fold_infos if fi.roc_auc is not None]
            valid_aps = [fi.pr_auc for fi in fold_infos if fi.pr_auc is not None]
            if valid_aucs:
                values['macro_roc_auc'] = float(np.mean(valid_aucs))
                values['median_roc_auc'] = float(np.median(valid_aucs))
            if valid_aps:
                values['macro_pr_auc'] = float(np.mean(valid_aps))
            saved_auc = _safe_float(saved.get('roc_auc'))
            if saved_auc is not None:
                values['pooled_roc_auc'] = saved_auc

            runs.append(Run(title, str(path.resolve()), root, values, settings, config, warnings, shap_data, fold_infos, feat_names))
        return runs
    finally:
        if archive:
            archive.close()


@dataclass
class ShapData:
    name: str
    manifest: dict
    names: list
    phi: np.ndarray
    values: np.ndarray
    scores: np.ndarray
    thresholds: np.ndarray
    base: float
    weights: np.ndarray
    samples: list


def read_shap_data(name, manifest, read_bytes, expected_names):
    if manifest.get('schema') != 'fog-shap-v1' or manifest.get('status') != 'completed':
        raise ValueError('SHAP chưa hoàn tất hoặc schema không được hỗ trợ.')
    folder = name.rsplit('/', 1)[0] + '/'
    with np.load(io.BytesIO(read_bytes(folder + 'values.npz')), allow_pickle=False) as z:
        required = {'feature_names', 'shap_values', 'feature_values', 'scores', 'thresholds', 'base_value', 'sample_weights', 'dataset_rows', 'schema'}
        if not required.issubset(z.files) or str(z['schema'].item()) != 'fog-shap-v1':
            raise ValueError('Thiếu trường hoặc sai schema SHAP.')
        names = z['feature_names'].astype(str).tolist()
        phi = np.array(z['shap_values'], float)
        values = np.array(z['feature_values'], float)
        scores = np.array(z['scores'], float)
        thresholds = np.array(z['thresholds'], float)
        base = float(z['base_value'].item())
        weights = np.array(z['sample_weights'], float)
        rows = np.array(z['dataset_rows'], int)
    samples = list(csv.DictReader(io.StringIO(read_bytes(folder + 'samples.csv').decode('utf-8-sig'))))
    if expected_names != names or len(set(names)) != len(names):
        raise ValueError('SHAP feature names không khớp kết quả train.')
    n = len(samples)
    if len(np.unique(rows)) != len(rows):
        raise ValueError('Dataset_Row SHAP bị trùng.')
    if not n or phi.shape != (n, len(names)) or values.shape != phi.shape:
        raise ValueError('Sai kích thước SHAP.')
    if any(a.shape != (n,) for a in [scores, thresholds, weights, rows]):
        raise ValueError('Sai kích thước metadata SHAP.')
    if not all(np.isfinite(a).all() for a in [phi, scores, thresholds, weights]) or not np.isfinite(base) or np.isinf(values).any() or np.any(weights <= 0):
        raise ValueError('Giá trị SHAP không hợp lệ.')
    if not np.allclose(base + phi.sum(axis=1), scores, rtol=1e-5, atol=1e-5):
        raise ValueError('SHAP không cộng về decision score.')
    if set(manifest.get('background_subjects', [])) & set(manifest.get('test_subjects', [])):
        raise ValueError('Background SHAP lẫn người test.')
    for i, sample in enumerate(samples):
        y = int(sample['Binary_Label'])
        raw_col = 'Raw_Prediction' if 'Raw_Prediction' in sample else 'Prediction'
        p_raw = int(sample[raw_col])
        p = int(sample['Prediction'])
        outcome = 'TP' if y == 1 and p == 1 else 'FN' if y == 1 else 'FP' if p == 1 else 'TN'
        if y not in (0, 1) or p not in (0, 1) or sample['Outcome'] != outcome or p_raw != int(scores[i] > thresholds[i]) or int(sample['Dataset_Row']) != rows[i]:
            raise ValueError('Metadata cửa sổ SHAP không khớp score.')
    return ShapData(manifest.get('fold', name), manifest, names, phi, values, scores, thresholds, base, weights, samples)


def shap_indices(data, outcome='All'):
    return np.asarray([i for i, s in enumerate(data.samples) if outcome == 'All' or s['Outcome'] == outcome], int)


def shap_importance(data, indices):
    return np.average(np.abs(data.phi[indices]), axis=0, weights=data.weights[indices])


def shap_units(data):
    return data.manifest.get('score_units', 'SVM decision score')


def model_label(run, compact=False):
    raw_name = run.settings.get('model_name') or ('Random Forest' if run.settings.get('model_type') == 'rf' else 'SVM')
    if compact and raw_name.startswith('FoG-STAR Hybrid'):
        ver = run.settings.get('trainer_version') or ''
        ver_short = ver.rsplit('-', 1)[-1] if '-' in ver else ver
        base = f'Hybrid {ver_short}'.strip()
    else:
        base = raw_name

    extras = []
    if run.settings.get('calibration_mode'):
        extras.append(str(run.settings['calibration_mode']))
    if run.settings.get('k_grid'):
        kg = [str(k) for k in run.settings['k_grid']]
        if compact and len(kg) >= 3:
            extras.append(f'k={kg[0]}–{kg[-1]}')
        else:
            extras.append('k=' + '/'.join(kg))
    elif run.settings.get('cfs'):
        extras.append(f"CFS≤{run.settings.get('cfs_max_features', 30)}")
    if run.settings.get('selection_metric'):
        extras.append(str(run.settings['selection_metric']).upper())
    med_sum = run.settings.get('median_filter_summary')
    med = run.settings.get('median_filter_window') or (run.settings.get('versions') or {}).get('median_filter')
    if med_sum:
        med_txt = str(med_sum).replace(' (inner-CV)', '').replace(' (grid)', '') if compact else str(med_sum)
        extras.append(f'Med {med_txt}')
    elif med and int(med) > 1:
        extras.append(f'Med{int(med)}')
    return base + (' [' + ', '.join(extras) + ']' if extras else '')


def fig_base(title):
    f = Figure(figsize=(11.5, 4.8), dpi=100, layout='constrained', facecolor='#ffffff')
    f.suptitle(title, fontsize=13, fontweight='bold', color='#183153')
    return f


def shap_bar(data, indices, k, sort_order='High → Low'):
    importance = shap_importance(data, indices)
    ranked = np.argsort(importance, kind='stable')
    order = ranked[:k] if sort_order == 'Low → High' else ranked[::-1][:k]
    f = fig_base('SHAP Importance • ' + data.name)
    f.set_size_inches(12, max(4.2, len(order) * 0.32 + 1.2))
    ax = f.subplots()
    y = np.arange(len(order))
    bars = ax.barh(y, importance[order], color='#2563eb', height=0.68, label=data.name)
    ax.set_yticks(y, [data.names[j] for j in order], fontsize=9)
    ax.set_ylim(len(order) - 0.5, -0.5)
    for bar, v in zip(bars, importance[order]):
        ax.annotate(f'{v:.4g}', (v, bar.get_y() + bar.get_height() / 2), xytext=(5, 0), textcoords='offset points', va='center', fontsize=9)
    ax.set_xlabel('mean(|SHAP value|) • ' + shap_units(data))
    ax.set_ylabel('Feature')
    right = max(float(importance[order].max() if len(order) else 0.0) * 1.22, 1e-6)
    ax.set_xlim(0, right)
    ax.grid(axis='x', alpha=0.2)
    ax.set_axisbelow(True)
    return f


def shap_beeswarm(data, indices, k, sort_order='High → Low'):
    from matplotlib.colors import Normalize
    from matplotlib.cm import ScalarMappable
    importance = shap_importance(data, indices)
    ranked = np.argsort(importance, kind='stable')
    order = ranked[:k] if sort_order == 'Low → High' else ranked[::-1][:k]
    f = fig_base('SHAP Beeswarm • ' + data.name)
    f.set_size_inches(12, max(4.2, len(order) * 0.36 + 1.3))
    ax = f.subplots()
    for row, j in enumerate(order):
        v = data.phi[indices, j]
        raw = data.values[indices, j]
        finite = np.isfinite(raw)
        colors = np.full(len(v), 0.5)
        if finite.any():
            lo, hi = np.quantile(raw[finite], [0.05, 0.95])
            colors[finite] = np.clip((raw[finite] - lo) / (hi - lo), 0, 1) if hi > lo else 0.5
        bins = np.digitize(v, np.linspace(float(v.min()), float(v.max()) + 1e-12, 24))
        offset = np.zeros(len(v))
        for b in np.unique(bins):
            ids = np.flatnonzero(bins == b)
            count = len(ids)
            offset[ids] = (np.arange(count) - (count - 1) / 2) * min(0.11, 0.65 / max(count, 1))
        ax.scatter(v[finite], row + offset[finite], c=colors[finite], cmap='coolwarm', vmin=0, vmax=1, s=22, alpha=0.8)
        if (~finite).any():
            ax.scatter(v[~finite], row + offset[~finite], color='#94a3b8', marker='x', s=25)
    ax.set_yticks(np.arange(len(order)), [data.names[j] for j in order], fontsize=9)
    ax.set_ylim(len(order) - 0.5, -0.5)
    ax.axvline(0, color='#64748b', linewidth=1)
    ax.set_xlabel('SHAP value • ' + shap_units(data) + ' • âm: Non-FOG ← → dương: FOG')
    ax.set_ylabel('Feature')
    cbar = f.colorbar(ScalarMappable(norm=Normalize(0, 1), cmap='coolwarm'), ax=ax, pad=0.02)
    cbar.set_ticks([0, 1], labels=['Low', 'High'])
    cbar.set_label('Feature value • scaled separately per feature')
    return f


def shap_waterfall(data, index, k):
    phi = data.phi[index]
    order = np.argsort(-np.abs(phi), kind='stable')[:k]
    labels = []
    changes = []
    for j in order:
        raw = data.values[index, j]
        text = f'{raw:.4g}' if np.isfinite(raw) else 'NaN → imputer'
        labels.append(data.names[j] + ' = ' + text)
        changes.append(float(phi[j]))
    if len(order) < len(phi):
        labels.append(f'Other {len(phi) - len(order)} features')
        changes.append(float(phi.sum() - phi[order].sum()))
    sample = data.samples[index]
    f = fig_base('SHAP Waterfall • ' + data.name + ' • ' + sample['Outcome'])
    f.set_size_inches(12, max(4.2, len(labels) * 0.36 + 1.4))
    ax = f.subplots()
    current = data.base
    for y, delta in enumerate(changes):
        next_value = current + delta
        left = min(current, next_value)
        ax.barh(y, abs(delta), left=left, color='#dc2626' if delta >= 0 else '#2563eb', height=0.65)
        ax.annotate(f'{delta:+.4g}', (next_value, y), xytext=(5 if delta >= 0 else -5, 0), textcoords='offset points', ha='left' if delta >= 0 else 'right', va='center', fontsize=8)
        if y < len(changes) - 1:
            ax.plot([next_value, next_value], [y + 0.33, y + 0.67], color='#94a3b8', linewidth=0.8)
        current = next_value
    ax.set_yticks(np.arange(len(labels)), labels, fontsize=9)
    ax.set_ylim(len(labels) - 0.5, -0.5)
    ax.axvline(data.base, color='#64748b', linestyle='--', label=f'Base = {data.base:.4g}')
    ax.axvline(data.thresholds[index], color='#111827', linestyle=':', label=f'Threshold = {data.thresholds[index]:.4g}')
    ax.axvline(data.scores[index], color='#059669', linestyle='--', label=f'Score = {data.scores[index]:.4g}')
    ax.set_xlabel(shap_units(data) + ' • đỏ: tăng đầu ra về FOG; xanh: giảm đầu ra về Non-FOG')
    ax.set_title(f"{sample['Recording_ID']} | window {sample['Window_ID']} | {float(sample['Start_Time']):.3f}–{float(sample['End_Time']):.3f}s | True={sample['Binary_Label']} Pred={sample['Prediction']}", fontsize=10)
    ax.margins(x=0.22)
    ax.grid(axis='x', alpha=0.15)
    ax.legend(fontsize=8, loc='upper left', bbox_to_anchor=(1.01, 1))
    return f


def shap_stability(datasets, outcome, k, sort_order='High → Low'):
    valid = [(d, shap_indices(d, outcome)) for d in datasets]
    valid = [(d, i) for d, i in valid if len(i)]
    if len(valid) < 2:
        raise ValueError('Cần ít nhất 2 fold có dữ liệu để xem độ ổn định.')
    names = valid[0][0].names
    if any(d.names != names for d, _ in valid):
        raise ValueError('Không tổng hợp fold có feature schema khác nhau.')
    counts = np.zeros(len(names), int)
    for d, idx in valid:
        importance = shap_importance(d, idx)
        order = np.argsort(-importance, kind='stable')[:k]
        counts[order[importance[order] > 1e-12]] += 1
    ranked = np.argsort(counts, kind='stable')
    order = ranked[:k] if sort_order == 'Low → High' else ranked[::-1][:k]
    f = fig_base(f'Stability • top-{k} • {len(valid)} folds có dữ liệu')
    f.set_size_inches(12, max(4.2, len(order) * 0.32 + 1.2))
    ax = f.subplots()
    values = counts[order] / len(valid) * 100
    ax.barh(np.arange(len(order)), values, color='#059669', height=0.68)
    ax.set_yticks(np.arange(len(order)), [names[j] for j in order], fontsize=9)
    ax.set_ylim(len(order) - 0.5, -0.5)
    for y, j in enumerate(order):
        ax.text(values[y] + 1, y, f'{counts[j]}/{len(valid)}', va='center', fontsize=9)
    ax.set_xlim(0, 115)
    ax.set_xlabel('Tần suất xuất hiện trong top-k (%) • không cộng SHAP thô giữa các model')
    ax.set_ylabel('Feature')
    return f


def grouped_chart(runs, keys, title, percent=False, delta=False, baseline=None):
    f = fig_base(title)
    ax = f.subplots()
    n = max(len(runs), 1)
    width = 0.8 / n
    x = np.arange(len(keys))
    for i, r in enumerate(runs):
        v = np.array([r.values.get(k, float('nan')) for k in keys], float)
        if delta and baseline:
            v -= np.array([baseline.values.get(k, float('nan')) for k in keys], float)
        if percent:
            v *= 100
        bars = ax.bar(x - 0.4 + width / 2 + i * width, np.nan_to_num(v, nan=0.0), width, label=r.name, color=COLORS[i % len(COLORS)])
        if n <= 6:
            for bar, value in zip(bars, v):
                if np.isfinite(value):
                    ax.annotate(
                        f'{value:+.1f}' if delta else (f'{value:.1f}' if percent else f'{value:,.0f}'),
                        (bar.get_x() + bar.get_width() / 2, value),
                        xytext=(0, 4 if value >= 0 else -12),
                        textcoords='offset points', ha='center', fontsize=8,
                    )
    ax.set_xticks(x, [LABELS.get(k, k) for k in keys], rotation=20 if len(keys) > 5 else 0, ha='right' if len(keys) > 5 else 'center')
    ax.set_ylabel('Percentage points' if percent and delta else ('Percent (%)' if percent else 'Windows'))
    if percent and not delta:
        ax.set_ylim(min(-5, ax.get_ylim()[0]), 110)
    ax.axhline(0, color='#94a3b8', linewidth=0.7)
    ax.grid(axis='y', alpha=0.2)
    ax.set_axisbelow(True)
    ax.legend(loc='upper left', bbox_to_anchor=(1.01, 1), fontsize=9)
    return f


def roc_comparison_chart(runs, mode='mean_loso', show_std=True):
    from sklearn.metrics import roc_curve, auc

    if mode == 'per_subject':
        subjects = sorted({fi.subject for r in runs for fi in r.fold_infos if fi.roc_auc is not None})
        if not subjects:
            return fig_base('Chưa có dữ liệu ROC-AUC theo từng bệnh nhân')
        f = fig_base('So sánh ROC-AUC theo từng bệnh nhân (các đối tượng có cả FOG & Non-FOG)')
        ax = f.subplots()
        n = max(len(runs), 1)
        width = 0.8 / n
        x = np.arange(len(subjects))
        for i, r in enumerate(runs):
            by_sub = {fi.subject: fi.roc_auc for fi in r.fold_infos}
            v = np.array([by_sub.get(s) if by_sub.get(s) is not None else np.nan for s in subjects], float)
            bars = ax.bar(x - 0.4 + width / 2 + i * width, np.nan_to_num(v, nan=0.0), width, label=r.name, color=COLORS[i % len(COLORS)])
            if n <= 4:
                for bar, val in zip(bars, v):
                    if np.isfinite(val):
                        ax.annotate(f'{val:.2f}', (bar.get_x() + bar.get_width() / 2, val), xytext=(0, 3), textcoords='offset points', ha='center', fontsize=7.5)
        ax.axhline(0.85, color='#64748b', linestyle='--', linewidth=1.0, alpha=0.7)
        ax.set_xticks(x, subjects)
        ax.set_ylabel('ROC-AUC')
        ax.set_ylim(0.45, 1.05)
        ax.grid(axis='y', alpha=0.25)
        ax.set_axisbelow(True)
        ax.legend(loc='upper left', bbox_to_anchor=(1.01, 1), fontsize=9)
        return f

    title = (
        'Mean LOSO ROC Curve (±1 SD trên các bệnh nhân có FOG)'
        if mode == 'mean_loso'
        else 'Pooled ROC Curve (trên toàn bộ cửa sổ sensor-valid)'
    )
    f = fig_base(title)
    ax = f.subplots()
    plotted = 0
    for i, r in enumerate(runs):
        color = COLORS[i % len(COLORS)]
        rd = r.roc_data
        if rd:
            if mode == 'mean_loso' and np.isfinite(rd['mean_tpr']).any():
                ax.plot(
                    rd['mean_fpr'], rd['mean_tpr'], color=color, linewidth=2.2,
                    label=f"{r.name} (Mean={rd['macro_roc_auc']:.4f} ± {rd['std_roc_auc']:.4f}, Med={rd['median_roc_auc']:.4f})",
                )
                if show_std and np.isfinite(rd['std_tpr']).any():
                    hi = np.minimum(rd['mean_tpr'] + rd['std_tpr'], 1.0)
                    lo = np.maximum(rd['mean_tpr'] - rd['std_tpr'], 0.0)
                    ax.fill_between(rd['mean_fpr'], lo, hi, color=color, alpha=0.12)
                plotted += 1
            elif mode == 'pooled' and len(rd.get('pooled_fpr', [])) > 0:
                ax.plot(
                    rd['pooled_fpr'], rd['pooled_tpr'], color=color, linewidth=2.2,
                    label=f"{r.name} (Pooled AUC={rd['pooled_roc_auc']:.4f}, PR-AUC={rd['pooled_pr_auc']:.4f})",
                )
                plotted += 1
        elif r.shap_data:
            y_true, scores = [], []
            for data in r.shap_data:
                for sample, score in zip(data.samples, data.scores):
                    y_true.append(int(sample['Binary_Label']))
                    scores.append(float(score))
            if len(set(y_true)) >= 2:
                fpr, tpr, _ = roc_curve(np.asarray(y_true, int), np.asarray(scores, float))
                ax.plot(fpr, tpr, color=color, linewidth=2.0, linestyle='-.', label=f'{r.name} [SHAP] (AUC={auc(fpr, tpr):.4f})')
                plotted += 1

    if plotted == 0:
        return fig_base('Chưa có dữ liệu outer_loso_predictions.csv hoặc SHAP đủ 2 lớp để vẽ ROC')

    ax.plot([0, 1], [0, 1], linestyle='--', color='#64748b', linewidth=1.2, label='Random (AUC = 0.5000)')
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.02)
    ax.set_xlabel('False Positive Rate (1 − Specificity)')
    ax.set_ylabel('True Positive Rate (Sensitivity)')
    ax.grid(alpha=0.25)
    ax.set_axisbelow(True)
    ax.legend(loc='lower right', fontsize=8.5, facecolor='#ffffff', framealpha=0.92)
    return f


def confusion_chart(runs, normalize=False):
    f = fig_base('Confusion matrix • ' + ('row normalized (%)' if normalize else 'window counts'))
    cols = min(3, len(runs))
    rows = math.ceil(len(runs) / cols)
    f.set_size_inches(12, max(5, rows * 3.8))
    axs = f.subplots(rows, cols, squeeze=False)
    vmax = 100 if normalize else max(max(r.values[k] for k in COUNTS) for r in runs)
    for ax, r in zip(axs.flat, runs):
        c = r.values
        raw = np.array([[c['TN'], c['FP']], [c['FN'], c['TP']]])
        totals = raw.sum(axis=1, keepdims=True)
        values = np.divide(raw * 100, totals, out=np.full((2, 2), np.nan), where=totals != 0) if normalize else raw
        ax.imshow(values, cmap='Blues', vmin=0, vmax=max(vmax, 1))
        for (i, j), v in np.ndenumerate(values):
            text = f'{v:.1f}%\n(n={raw[i, j]:,})' if normalize and np.isfinite(v) else ('N/A' if not np.isfinite(v) else f'{int(v):,}')
            ax.text(j, i, [['TN', 'FP'], ['FN', 'TP']][i][j] + '\n' + text, ha='center', va='center', fontsize=11, color='white' if v > vmax * 0.55 else '#183153')
        ax.set_xticks([0, 1], ['Non-FOG', 'FOG'])
        ax.set_yticks([0, 1], ['Non-FOG', 'FOG'])
        ax.set_xlabel('Predicted')
        ax.set_ylabel('Actual')
        ax.set_title(r.name, fontsize=10, wrap=True)
    for ax in list(axs.flat)[len(runs):]:
        ax.set_visible(False)
    return f


def gm_subject_chart(runs):
    subjects = sorted({fi.subject for r in runs for fi in r.fold_infos})
    if not subjects:
        return fig_base('Chưa có dữ liệu fold_xx/metrics.json để vẽ GM theo từng bệnh nhân')
    f = fig_base('Outer-Test Geometric Mean (GM) theo từng bệnh nhân (%)')
    ax = f.subplots()
    n = max(len(runs), 1)
    width = 0.8 / n
    x = np.arange(len(subjects))
    for i, r in enumerate(runs):
        by_sub = {fi.subject: fi.geometric_mean for fi in r.fold_infos}
        v = np.array([by_sub.get(s, np.nan) if by_sub.get(s) is not None else np.nan for s in subjects], float) * 100.0
        bars = ax.bar(x - 0.4 + width / 2 + i * width, np.nan_to_num(v, nan=0.0), width, label=r.name, color=COLORS[i % len(COLORS)])
        for bar, val in zip(bars, v):
            if np.isfinite(val):
                ax.annotate(f'{val:.1f}', (bar.get_x() + bar.get_width() / 2, val), xytext=(0, 3), textcoords='offset points', ha='center', fontsize=8)
            else:
                ax.annotate('N/A', (bar.get_x() + bar.get_width() / 2, 1.0), ha='center', fontsize=7, color='#64748b')
    ax.set_xticks(x, subjects)
    ax.set_ylabel('Geometric Mean (%)')
    ax.set_ylim(0, 112)
    ax.grid(axis='y', alpha=0.2)
    ax.set_axisbelow(True)
    ax.legend(loc='upper left', bbox_to_anchor=(1.01, 1), fontsize=9)
    return f


def gm_inner_vs_outer_chart(run):
    valid = [fi for fi in run.fold_infos if fi.inner_gm_fold_mean is not None or fi.geometric_mean is not None]
    if not valid:
        return fig_base(f'{run.name} • Chưa có thông tin GM trong các fold')
    f = fig_base(f'{run.name} • Đối chứng Inner SGKF GM (Bước 4–5) và Outer Test GM (Bước 6)')
    ax = f.subplots()
    subjects = [fi.subject for fi in valid]
    x = np.arange(len(subjects))
    width = 0.26
    inner_fold_gm = np.array([fi.inner_gm_fold_mean * 100 if fi.inner_gm_fold_mean is not None else np.nan for fi in valid], float)
    inner_pool_gm = np.array([fi.inner_gm_pooled * 100 if fi.inner_gm_pooled is not None else np.nan for fi in valid], float)
    outer_gm = np.array([fi.geometric_mean * 100 if fi.geometric_mean is not None else np.nan for fi in valid], float)

    for offset, arr, label, color in [
        (-width, inner_fold_gm, 'Inner GM (Fold-Mean • Bước 4)', '#2563eb'),
        (0.0, inner_pool_gm, 'Inner GM (Pooled OOF)', '#f97316'),
        (width, outer_gm, 'Outer Test GM (Bước 6)', '#059669'),
    ]:
        if np.isfinite(arr).any():
            bars = ax.bar(x + offset, np.nan_to_num(arr, nan=0.0), width, label=label, color=color)
            for bar, val in zip(bars, arr):
                if np.isfinite(val):
                    ax.annotate(f'{val:.1f}', (bar.get_x() + bar.get_width() / 2, val), xytext=(0, 3), textcoords='offset points', ha='center', fontsize=8)
    ax.set_xticks(x, subjects)
    ax.set_ylabel('Geometric Mean (%)')
    ax.set_ylim(0, 115)
    ax.grid(axis='y', alpha=0.2)
    ax.set_axisbelow(True)
    ax.legend(loc='upper left', bbox_to_anchor=(1.01, 1), fontsize=9)
    return f


def cfs_frequency_chart(run, top_k=30, sort_order='High → Low'):
    folds_with_cfs = [fi for fi in run.fold_infos if fi.cfs_features]
    if not folds_with_cfs:
        return fig_base(f'{run.name} • Chưa có danh sách cfs_selected_features (Hãy giải nén thư mục có models/*.joblib hoặc bật --cfs)')
    counts = {}
    for fi in folds_with_cfs:
        for feat in fi.cfs_features:
            counts[feat] = counts.get(feat, 0) + 1
    items = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    if sort_order == 'Low → High':
        items = list(reversed(items))
    items = items[:top_k]
    names = [k for k, _ in items]
    vals = np.array([v for _, v in items], float)
    pct = vals / len(folds_with_cfs) * 100.0
    f = fig_base(f'{run.name} • Tần suất đặc trưng được CFS chọn qua {len(folds_with_cfs)} LOSO folds (Top {len(items)})')
    f.set_size_inches(12, max(4.2, len(items) * 0.34 + 1.2))
    ax = f.subplots()
    y = np.arange(len(items))
    bars = ax.barh(y, pct, color='#0891b2', height=0.68)
    ax.set_yticks(y, names, fontsize=9)
    ax.set_ylim(len(items) - 0.5, -0.5)
    for bar, c_val, p_val in zip(bars, vals, pct):
        ax.annotate(f'{int(c_val)}/{len(folds_with_cfs)} ({p_val:.0f}%)', (p_val, bar.get_y() + bar.get_height() / 2), xytext=(5, 0), textcoords='offset points', va='center', fontsize=9)
    ax.set_xlim(0, 118)
    ax.set_xlabel('Tỷ lệ xuất hiện trong tập đặc trưng tối ưu CFS (%)')
    ax.set_ylabel('Feature (Sensor_Axis_Feature)')
    ax.grid(axis='x', alpha=0.2)
    ax.set_axisbelow(True)
    return f


class Loader(QThread):
    loaded = Signal(object, object)

    def __init__(self, paths):
        super().__init__()
        self.paths = paths

    def run(self):
        runs, errors = [], []
        for path in self.paths:
            try:
                runs.extend(load_runs(path))
            except Exception as exc:
                errors.append(f'{Path(path).name}: {exc}')
        self.loaded.emit(runs, errors)


class ViewToolbar(NavigationToolbar2QT):
    toolitems = tuple(item for item in NavigationToolbar2QT.toolitems if item[0] != 'Save')


class PlotPane(QWidget):
    def __init__(self):
        super().__init__()
        self._layout = QVBoxLayout(self)
        self._layout.setContentsMargins(0, 0, 0, 0)
        self.figure = None

    def show_figure(self, figure):
        while self._layout.count():
            item = self._layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.hide()
                widget.setParent(None)
                widget.deleteLater()
        if self.figure:
            self.figure.clear()
        self.figure = figure
        canvas = FigureCanvasQTAgg(figure)
        dpi = figure.get_dpi()
        min_h = int(figure.get_figheight() * dpi * (0.68 if figure.get_figheight() <= 6.2 else 1.0))
        canvas.setMinimumSize(int(figure.get_figwidth() * dpi * 0.65), min_h)
        self._layout.addWidget(ViewToolbar(canvas, self))
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setAlignment(Qt.AlignTop | Qt.AlignLeft)
        scroll.setWidget(canvas)
        self._layout.addWidget(scroll, 1)
        canvas.draw()
        scroll.verticalScrollBar().setValue(0)


class NumericItem(QTableWidgetItem):
    def __init__(self, text, number=None):
        super().__init__(text)
        if number is not None:
            try:
                f = float(number)
                self.number = f if math.isfinite(f) else None
            except (ValueError, TypeError):
                self.number = None
        else:
            self.number = None

    def __lt__(self, other):
        if isinstance(other, NumericItem):
            a, b = self.number, other.number
            if a is not None and b is not None:
                return a < b
            if a is not None and b is None:
                return True
            if a is None and b is not None:
                return False
        other_text = other.text() if isinstance(other, QTableWidgetItem) else str(other)
        return self.text().lower() < other_text.lower()


class FrozenTableWidget(QTableWidget):
    """QTableWidget đóng băng n_frozen cột đầu (ví dụ: cột 'Kết quả')."""

    def __init__(self, n_frozen: int = 1, parent=None):
        super().__init__(parent)
        self.n_frozen = n_frozen
        self.setAlternatingRowColors(True)
        self.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.setWordWrap(True)
        self.setVerticalScrollMode(QAbstractItemView.ScrollPerPixel)
        self.setHorizontalScrollMode(QAbstractItemView.ScrollPerPixel)

        self.frozen_view = QTableView(self)
        self.frozen_view.setModel(self.model())
        self.frozen_view.setSelectionModel(self.selectionModel())
        self.frozen_view.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.frozen_view.setFocusPolicy(Qt.NoFocus)
        self.frozen_view.setAlternatingRowColors(True)
        self.frozen_view.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.frozen_view.setWordWrap(True)
        self.frozen_view.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.frozen_view.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.frozen_view.setVerticalScrollMode(QAbstractItemView.ScrollPerPixel)
        self.frozen_view.setStyleSheet(
            'QTableView { background-color: #ffffff; alternate-background-color: #f1f5f9; '
            'color: #0f172a; border: none; border-right: 2px solid #94a3b8; }'
        )

        self.frozen_view.verticalHeader().hide()
        self.frozen_view.horizontalHeader().setSectionResizeMode(QHeaderView.Fixed)
        self.frozen_view.horizontalHeader().setSectionsClickable(True)
        self.frozen_view.horizontalHeader().setSortIndicatorShown(True)
        self.frozen_view.horizontalHeader().sectionClicked.connect(self._on_frozen_header_clicked)

        self.viewport().stackUnder(self.frozen_view)

        self.horizontalHeader().sectionResized.connect(self._update_section_width)
        self.horizontalHeader().geometriesChanged.connect(self._sync_frozen_geometry)
        self.verticalHeader().sectionResized.connect(self._update_section_height)
        self.frozen_view.verticalScrollBar().valueChanged.connect(self.verticalScrollBar().setValue)
        self.verticalScrollBar().valueChanged.connect(self.frozen_view.verticalScrollBar().setValue)
        self.horizontalHeader().sortIndicatorChanged.connect(self._sync_sort_indicator)
        self.frozen_view.hide()

    def _on_frozen_header_clicked(self, logical_index: int):
        if not self.isSortingEnabled():
            return
        cur_col = self.horizontalHeader().sortIndicatorSection()
        cur_order = self.horizontalHeader().sortIndicatorOrder()
        new_order = (
            Qt.DescendingOrder
            if (cur_col == logical_index and cur_order == Qt.AscendingOrder)
            else Qt.AscendingOrder
        )
        self.sortItems(logical_index, new_order)
        self.horizontalHeader().setSortIndicator(logical_index, new_order)

    def _sync_sort_indicator(self, logical_index: int, order):
        hdr = self.frozen_view.horizontalHeader()
        hdr.blockSignals(True)
        hdr.setSortIndicator(logical_index, order)
        hdr.blockSignals(False)
        QTimer.singleShot(0, self._sync_frozen_geometry)

    def _update_section_width(self, logical_index: int, _old_size: int, new_size: int):
        if logical_index < self.n_frozen:
            self.frozen_view.setColumnWidth(logical_index, new_size)
            self._sync_frozen_geometry()

    def _update_section_height(self, logical_index: int, _old_size: int, new_size: int):
        self.frozen_view.setRowHeight(logical_index, new_size)

    def sync_frozen(self):
        col_count = self.columnCount()
        row_count = self.rowCount()
        if col_count == 0 or row_count == 0:
            self.frozen_view.hide()
            return
        n_keep = min(self.n_frozen, col_count)
        self.frozen_view.horizontalHeader().setDefaultAlignment(
            self.horizontalHeader().defaultAlignment()
        )
        for col in range(col_count):
            self.frozen_view.setColumnHidden(col, col >= n_keep)
        for col in range(n_keep):
            self.frozen_view.setColumnWidth(col, self.columnWidth(col))
        self.frozen_view.show()
        self._sync_frozen_geometry()

    def _sync_frozen_geometry(self):
        col_count = self.columnCount()
        row_count = self.rowCount()
        if col_count == 0 or row_count == 0:
            self.frozen_view.hide()
            return
        n_keep = min(self.n_frozen, col_count)
        hh = self.horizontalHeader().height()
        if hh > 0:
            self.frozen_view.horizontalHeader().setFixedHeight(hh)
        for r in range(row_count):
            self.frozen_view.setRowHeight(r, self.rowHeight(r))
        frozen_w = sum(self.columnWidth(c) for c in range(n_keep))
        self.frozen_view.setGeometry(
            self.verticalHeader().width() + self.frameWidth(),
            self.frameWidth(),
            frozen_w,
            self.viewport().height() + hh,
        )
        self.frozen_view.show()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._sync_frozen_geometry()

    def showEvent(self, event):
        super().showEvent(event)
        QTimer.singleShot(0, self._sync_frozen_geometry)

    def moveCursor(self, cursorAction, modifiers):
        current = super().moveCursor(cursorAction, modifiers)
        if (
            cursorAction == QAbstractItemView.MoveLeft
            and current.column() >= self.n_frozen
            and self.visualRect(current).topLeft().x() < self.frozen_view.width()
        ):
            new_value = (
                self.horizontalScrollBar().value()
                + self.visualRect(current).topLeft().x()
                - self.frozen_view.width()
            )
            self.horizontalScrollBar().setValue(new_value)
        return current

    def scrollTo(self, index, hint=QAbstractItemView.EnsureVisible):
        if index.column() >= self.n_frozen:
            super().scrollTo(index, hint)


def apply_light_theme(app: QApplication):
    """Khóa bảng màu sáng đồng bộ để không bị xung đột với Windows Dark Mode."""
    app.setStyle('Fusion')
    palette = QPalette()
    palette.setColor(QPalette.Window, QColor('#f4f7fb'))
    palette.setColor(QPalette.WindowText, QColor('#0f172a'))
    palette.setColor(QPalette.Base, QColor('#ffffff'))
    palette.setColor(QPalette.AlternateBase, QColor('#f1f5f9'))
    palette.setColor(QPalette.ToolTipBase, QColor('#ffffff'))
    palette.setColor(QPalette.ToolTipText, QColor('#0f172a'))
    palette.setColor(QPalette.Text, QColor('#0f172a'))
    palette.setColor(QPalette.Button, QColor('#ffffff'))
    palette.setColor(QPalette.ButtonText, QColor('#0f172a'))
    palette.setColor(QPalette.BrightText, QColor('#dc2626'))
    palette.setColor(QPalette.Highlight, QColor('#2563eb'))
    palette.setColor(QPalette.HighlightedText, QColor('#ffffff'))
    palette.setColor(QPalette.PlaceholderText, QColor('#64748b'))
    app.setPalette(palette)


LIGHT_QSS = """
QMainWindow, QWidget {
    background-color: #f4f7fb;
    color: #0f172a;
    font-size: 13px;
}
QLabel {
    color: #0f172a;
    background: transparent;
}
QPushButton {
    background-color: #ffffff;
    color: #0f172a;
    border: 1px solid #cbd5e1;
    border-radius: 6px;
    padding: 8px 10px;
    text-align: left;
    font-weight: 500;
}
QPushButton:hover {
    background-color: #eff6ff;
    border-color: #93c5fd;
}
QPushButton:pressed {
    background-color: #dbeafe;
}
QPushButton:disabled {
    background-color: #f1f5f9;
    color: #94a3b8;
}
QListWidget {
    background-color: #ffffff;
    color: #0f172a;
    border: 1px solid #cbd5e1;
    border-radius: 6px;
    padding: 4px;
}
QListWidget::item {
    padding: 5px 6px;
    border-radius: 4px;
    color: #0f172a;
}
QListWidget::item:selected {
    background-color: #dbeafe;
    color: #1e3a8a;
}
QComboBox, QSpinBox {
    background-color: #ffffff;
    color: #0f172a;
    border: 1px solid #cbd5e1;
    border-radius: 5px;
    padding: 5px 8px;
}
QComboBox QAbstractItemView {
    background-color: #ffffff;
    color: #0f172a;
    selection-background-color: #dbeafe;
    selection-color: #1e3a8a;
}
QCheckBox {
    color: #0f172a;
    spacing: 6px;
}
QTabWidget::pane {
    background-color: #ffffff;
    border: 1px solid #cbd5e1;
    border-radius: 6px;
    top: -1px;
}
QTabBar::tab {
    background-color: #e2e8f0;
    color: #334155;
    border: 1px solid #cbd5e1;
    border-bottom: none;
    border-top-left-radius: 6px;
    border-top-right-radius: 6px;
    padding: 7px 13px;
    margin-right: 2px;
    font-weight: 500;
}
QTabBar::tab:selected {
    background-color: #ffffff;
    color: #1d4ed8;
    font-weight: 700;
}
QTabBar::tab:hover:!selected {
    background-color: #edf2f7;
    color: #0f172a;
}
QTableWidget, QTableView {
    background-color: #ffffff;
    alternate-background-color: #f1f5f9;
    color: #0f172a;
    font-size: 12px;
    gridline-color: #e2e8f0;
    border: 1px solid #cbd5e1;
    selection-background-color: #dbeafe;
    selection-color: #1e3a8a;
}
QHeaderView::section {
    background-color: #e2e8f0;
    color: #0f172a;
    font-size: 12px;
    font-weight: 600;
    padding: 5px 6px;
    border: none;
    border-right: 1px solid #cbd5e1;
    border-bottom: 1px solid #cbd5e1;
}
QTableCornerButton::section {
    background-color: #e2e8f0;
    border: none;
    border-right: 1px solid #cbd5e1;
    border-bottom: 1px solid #cbd5e1;
}
QScrollArea {
    background-color: #ffffff;
    border: none;
}
"""


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.loading = False
        self.loader = None
        self.setWindowTitle('FOG Compare — GM, CFS & ROC-AUC Edition')
        self.resize(1540, 880)
        self.setAcceptDrops(True)
        root = QWidget()
        self.setCentralWidget(root)
        layout = QVBoxLayout(root)
        title = QLabel('FOG Compare')
        title.setStyleSheet('font-size:22px;font-weight:700;color:#183153;')
        layout.addWidget(title)
        split = QSplitter()
        layout.addWidget(split, 1)
        left = QWidget()
        left.setMinimumWidth(230)
        left.setMaximumWidth(285)
        sidebar = QVBoxLayout(left)
        self.zipbutton = QPushButton('+ Thêm ZIP')
        self.zipbutton.clicked.connect(self.add_zip)
        sidebar.addWidget(self.zipbutton)
        self.folderbutton = QPushButton('+ Thêm thư mục')
        self.folderbutton.clicked.connect(self.add_folder)
        sidebar.addWidget(self.folderbutton)
        lbl_pick = QLabel('Chọn kết quả cần xem:')
        lbl_pick.setStyleSheet('font-weight:600;color:#1e293b;margin-top:6px;')
        sidebar.addWidget(lbl_pick)
        self.list = QListWidget()
        self.list.setTextElideMode(Qt.ElideMiddle)
        self.list.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.list.itemChanged.connect(self.refresh)
        sidebar.addWidget(self.list, 1)
        remove = QPushButton('Bỏ mục đang chọn')
        remove.clicked.connect(self.remove)
        sidebar.addWidget(remove)
        lbl_base = QLabel('Baseline:')
        lbl_base.setStyleSheet('font-weight:600;color:#1e293b;margin-top:6px;')
        sidebar.addWidget(lbl_base)
        self.baseline = QComboBox()
        self.baseline.currentIndexChanged.connect(self.refresh)
        sidebar.addWidget(self.baseline)
        split.addWidget(left)
        right = QWidget()
        content = QVBoxLayout(right)
        self.summary = QLabel('Thêm ZIP hoặc thư mục kết quả train.')
        self.summary.setWordWrap(True)
        self.summary.setStyleSheet(
            'padding:10px 12px;background-color:#e0edff;color:#1e3a8a;'
            'border:1px solid #bfdbfe;border-radius:6px;font-weight:500;'
        )
        content.addWidget(self.summary)
        self.tabs = QTabWidget()
        content.addWidget(self.tabs, 1)

        self.table = FrozenTableWidget(n_frozen=1)
        self.table.setWordWrap(True)
        self.tabs.addTab(self.table, 'Bảng số liệu')

        self.metricsplot = PlotPane()
        self.tabs.addTab(self.metricsplot, 'Chỉ số')

        matrix = QWidget()
        matrixlayout = QVBoxLayout(matrix)
        self.normalize = QCheckBox('Hiển thị tỷ lệ theo nhãn thực tế (%)')
        self.normalize.toggled.connect(self.refresh)
        matrixlayout.addWidget(self.normalize)
        self.cmplot = PlotPane()
        matrixlayout.addWidget(self.cmplot)
        self.tabs.addTab(matrix, 'Confusion matrix')

        delta = QWidget()
        deltalayout = QVBoxLayout(delta)
        self.deltakind = QComboBox()
        self.deltakind.addItems(['Chênh lệch FP / FN / TP / TN', 'Chênh lệch chỉ số (điểm %)'])
        self.deltakind.currentIndexChanged.connect(self.refresh)
        deltalayout.addWidget(self.deltakind)
        self.deltaplot = PlotPane()
        deltalayout.addWidget(self.deltaplot)
        self.tabs.addTab(delta, 'So với baseline')

        split.addWidget(right)
        split.setStretchFactor(1, 1)
        self.setStyleSheet(LIGHT_QSS)

        self.create_gm_tab()
        self.create_cfs_tab()
        self.create_shap_tab()
        self.create_roc_tab()
        self.create_subject_metrics_tab()
        self.refresh()

    def create_roc_tab(self):
        rocpage = QWidget()
        roclayout = QVBoxLayout(rocpage)

        controls = QHBoxLayout()
        self.rocmode = QComboBox()
        self.rocmode.addItems([
            '1. Mean LOSO ROC (±1 SD, 16 bệnh nhân có FOG)',
            '2. Pooled Decision-Signal ROC (toàn bộ cửa sổ sạch)',
            '3. So sánh ROC-AUC theo từng bệnh nhân (Bar)',
        ])
        self.roc_std_cb = QCheckBox('Hiện dải ±1 SD')
        self.roc_std_cb.setChecked(True)
        controls.addWidget(QLabel('Chế độ ROC:'))
        controls.addWidget(self.rocmode, 2)
        controls.addWidget(self.roc_std_cb)
        roclayout.addLayout(controls)

        self.roc_note = QLabel()
        self.roc_note.setWordWrap(True)
        self.roc_note.setStyleSheet(
            'color:#92400e;padding:8px 10px;background-color:#fff7ed;'
            'border:1px solid #fed7aa;border-radius:5px;'
        )
        roclayout.addWidget(self.roc_note)

        splitter = QSplitter(Qt.Vertical)
        self.rocplot = PlotPane()
        splitter.addWidget(self.rocplot)
        self.roctable = FrozenTableWidget(n_frozen=1)
        splitter.addWidget(self.roctable)
        splitter.setStretchFactor(0, 5)
        splitter.setStretchFactor(1, 2)
        roclayout.addWidget(splitter, 1)

        self.tabs.addTab(rocpage, 'ROC curve & AUC')

        self.rocmode.currentIndexChanged.connect(self.draw_roc)
        self.roc_std_cb.toggled.connect(self.draw_roc)

    def create_subject_metrics_tab(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        controls = QHBoxLayout()

        self.subj_run_combo = QComboBox()
        controls.addWidget(QLabel('Chọn kết quả:'))
        controls.addWidget(self.subj_run_combo, 1)
        layout.addLayout(controls)

        self.subj_note = QLabel()
        self.subj_note.setWordWrap(True)
        self.subj_note.setStyleSheet(
            'color:#4c1d95;padding:8px 10px;background-color:#f3e8ff;'
            'border:1px solid #ddd6fe;border-radius:5px;'
        )
        layout.addWidget(self.subj_note)

        self.subj_table = QTableWidget()
        self.subj_table.setAlternatingRowColors(True)
        self.subj_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        layout.addWidget(self.subj_table, 1)

        self.tabs.addTab(page, 'Chỉ số Bệnh nhân')
        self.subj_run_combo.currentIndexChanged.connect(self.draw_subject_metrics)

    def draw_subject_metrics(self, *_):
        runs = getattr(self, '_active_runs', [])
        idx = self.subj_run_combo.currentIndex()
        run = runs[idx] if 0 <= idx < len(runs) else None

        if not run:
            self.subj_note.setText('Thêm kết quả train để xem chi tiết chỉ số từng bệnh nhân.')
            self.subj_table.setRowCount(0)
            return

        best_run, max_gm = None, -1.0
        for r in runs:
            gm = r.values.get('geometric_mean', -1.0)
            if math.isfinite(gm) and gm > max_gm:
                max_gm = gm
                best_run = r

        def _med_text(r):
            if r is None:
                return 'N/A'
            ms = r.settings.get('median_filter_summary')
            if ms:
                return str(ms)
            mv = r.settings.get('median_filter_window') or (r.settings.get('versions') or {}).get('median_filter')
            return str(mv) if mv else 'Không dùng'

        macro_auc = run.values.get('macro_roc_auc', float('nan'))
        med_auc = run.values.get('median_roc_auc', float('nan'))
        auc_txt = f'Macro ROC-AUC = {macro_auc:.4f} (Median = {med_auc:.4f})' if math.isfinite(macro_auc) else 'ROC-AUC = N/A'

        self.subj_note.setText(
            f'Đang xem: {run.name} · Median filter: {_med_text(run)} · {auc_txt}.\n'
            f'GM cao nhất trong danh sách: {best_run.name if best_run else "N/A"} '
            f'(Median filter: {_med_text(best_run)} · Pooled GM = {max_gm * 100:.2f}%).'
        )

        headers = ['Subject', 'Sensitivity (%)', 'Specificity (%)', 'GM (%)', 'PPV (%)', 'F1-Score (%)', 'ROC-AUC', 'PR-AUC (AP)', 'Median Win']
        self.subj_table.setSortingEnabled(False)
        self.subj_table.setRowCount(len(run.fold_infos))
        self.subj_table.setColumnCount(len(headers))
        self.subj_table.setHorizontalHeaderLabels(headers)

        for i, fi in enumerate(run.fold_infos):
            row_data = [
                (fi.subject, None, 'str'),
                (fi.sensitivity, 100, 'pct'),
                (fi.specificity, 100, 'pct'),
                (fi.geometric_mean, 100, 'pct'),
                (fi.ppv, 100, 'pct'),
                (fi.fog_f1, 100, 'pct'),
                (fi.roc_auc, 1, 'auc'),
                (fi.pr_auc, 1, 'auc'),
                (fi.median_filter_size, 1, 'int'),
            ]

            for j, (val, multiplier, kind) in enumerate(row_data):
                if kind == 'str':
                    item = NumericItem(str(val))
                    item.setTextAlignment(Qt.AlignLeft | Qt.AlignVCenter)
                elif val is not None and math.isfinite(float(val)):
                    num = float(val) * multiplier
                    if kind == 'pct':
                        text = f'{num:.2f}'
                    elif kind == 'auc':
                        text = f'{num:.4f}'
                    else:
                        text = f'{int(num)}'
                    item = NumericItem(text, num)
                    item.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
                else:
                    item = NumericItem('N/A')
                    item.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
                self.subj_table.setItem(i, j, item)

        self.subj_table.resizeColumnsToContents()
        self.subj_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.subj_table.setSortingEnabled(True)

    def create_gm_tab(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        controls = QHBoxLayout()
        self.gmmode = QComboBox()
        self.gmmode.addItems([
            '1. Tổng hợp Pooled GM vs Sensitivity, Specificity & ROC-AUC (%)',
            '2. Outer-Test GM theo từng bệnh nhân (%)',
            '3. Đối chứng Inner SGKF GM (Bước 4–5) vs Outer Test GM (Bước 6)',
        ])
        self.gmrun = QComboBox()
        controls.addWidget(QLabel('Chế độ hiển thị GM:'))
        controls.addWidget(self.gmmode, 2)
        controls.addWidget(QLabel('Kết quả (cho chế độ 3):'))
        controls.addWidget(self.gmrun, 1)
        layout.addLayout(controls)

        self.gmnote = QLabel()
        self.gmnote.setWordWrap(True)
        self.gmnote.setStyleSheet(
            'color:#1e3a8a;padding:8px 10px;background-color:#eff6ff;'
            'border:1px solid #bfdbfe;border-radius:5px;'
        )
        layout.addWidget(self.gmnote)

        splitter = QSplitter(Qt.Vertical)
        self.gmplot = PlotPane()
        splitter.addWidget(self.gmplot)
        self.gmtable = FrozenTableWidget(n_frozen=2)
        splitter.addWidget(self.gmtable)
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 2)
        layout.addWidget(splitter, 1)

        self.tabs.addTab(page, 'Geometric Mean (GM)')
        self.gmmode.currentIndexChanged.connect(self.draw_gm)
        self.gmrun.currentIndexChanged.connect(self.draw_gm)

    def create_cfs_tab(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        controls = QHBoxLayout()
        self.cfsrun = QComboBox()
        self.cfsmode = QComboBox()
        self.cfsmode.addItems([
            'Tần suất đặc trưng được CFS chọn qua các LOSO folds',
            'Danh sách đặc trưng CFS chi tiết theo từng fold / bệnh nhân',
        ])
        self.cfsfold = QComboBox()
        self.cfstop = QSpinBox()
        self.cfstop.setRange(1, 500)
        self.cfstop.setValue(30)
        self.cfssort = QComboBox()
        self.cfssort.addItems(['High → Low', 'Low → High'])

        for label, widget, stretch in [
            ('Kết quả:', self.cfsrun, 1),
            ('Chế độ:', self.cfsmode, 2),
            ('Fold:', self.cfsfold, 1),
            ('Top k:', self.cfstop, 0),
            ('Sắp xếp:', self.cfssort, 0),
        ]:
            controls.addWidget(QLabel(label))
            controls.addWidget(widget, stretch)
        layout.addLayout(controls)

        self.cfsnote = QLabel()
        self.cfsnote.setWordWrap(True)
        self.cfsnote.setStyleSheet(
            'color:#065f46;padding:8px 10px;background-color:#ecfdf5;'
            'border:1px solid #a7f3d0;border-radius:5px;'
        )
        layout.addWidget(self.cfsnote)

        splitter = QSplitter(Qt.Vertical)
        self.cfsplot = PlotPane()
        splitter.addWidget(self.cfsplot)
        self.cfstable = QTableWidget()
        self.cfstable.setAlternatingRowColors(True)
        self.cfstable.setEditTriggers(QAbstractItemView.NoEditTriggers)
        splitter.addWidget(self.cfstable)
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 2)
        layout.addWidget(splitter, 1)

        self.tabs.addTab(page, 'CFS Features')
        self.cfsrun.currentIndexChanged.connect(self.cfs_run_changed)
        self.cfsmode.currentIndexChanged.connect(self.draw_cfs)
        self.cfsfold.currentIndexChanged.connect(self.draw_cfs)
        self.cfstop.valueChanged.connect(self.draw_cfs)
        self.cfssort.currentIndexChanged.connect(self.draw_cfs)

    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event):
        self.load([u.toLocalFile() for u in event.mimeData().urls() if u.isLocalFile()])

    def add_zip(self):
        paths, _ = QFileDialog.getOpenFileNames(self, 'Chọn ZIP kết quả', '', 'ZIP (*.zip)')
        if paths:
            self.load(paths)

    def add_folder(self):
        path = QFileDialog.getExistingDirectory(self, 'Chọn thư mục kết quả')
        if path:
            self.load([path])

    def load(self, paths):
        if self.loading or not paths:
            return
        self.loading = True
        self.zipbutton.setEnabled(False)
        self.folderbutton.setEnabled(False)
        self.summary.setText('Đang đọc kết quả…')
        self.loader = Loader(paths)
        self.loader.loaded.connect(self.loaded)
        self.loader.finished.connect(self.load_finished)
        self.loader.start()

    def load_finished(self):
        self.loading = False
        self.zipbutton.setEnabled(True)
        self.folderbutton.setEnabled(True)

    def loaded(self, runs, errors):
        self.list.blockSignals(True)
        existing = [self.list.item(i).data(Qt.UserRole) for i in range(self.list.count())]
        for run in runs:
            duplicate = next(
                (self.list.item(i) for i in range(self.list.count())
                 if (self.list.item(i).data(Qt.UserRole).source, self.list.item(i).data(Qt.UserRole).root) == (run.source, run.root)),
                None,
            )
            if duplicate is not None:
                run.name = duplicate.text()
                duplicate.setData(Qt.UserRole, run)
                continue
            names = {r.name for r in existing}
            original, number = run.name, 2
            while run.name in names:
                run.name = f'{original} ({number})'
                number += 1
            item = QListWidgetItem(run.name)
            item.setFlags(item.flags() | Qt.ItemIsUserCheckable | Qt.ItemIsEditable)
            item.setCheckState(Qt.Checked)
            item.setData(Qt.UserRole, run)
            item.setToolTip(run.source)
            self.list.addItem(item)
            existing.append(run)
        self.list.blockSignals(False)
        self.refresh()
        if errors:
            QMessageBox.warning(self, 'Không đọc được kết quả', '\n\n'.join(errors))

    def selected(self):
        runs = []
        for i in range(self.list.count()):
            item = self.list.item(i)
            run = item.data(Qt.UserRole)
            run.name = item.text().strip() or f'Run {i + 1}'
            if item.checkState() == Qt.Checked:
                runs.append(run)
        return runs

    def remove(self):
        self.list.blockSignals(True)
        for item in self.list.selectedItems():
            self.list.takeItem(self.list.row(item))
        self.list.blockSignals(False)
        self.refresh()

    def refresh(self, *_):
        runs = self.selected()
        self.refresh_shap_runs(runs)
        self.refresh_gm_and_cfs_runs(runs)
        old = self.baseline.currentData()
        self.baseline.blockSignals(True)
        self.baseline.clear()
        for r in runs:
            self.baseline.addItem(r.name, r.source + '::' + r.root)
        index = self.baseline.findData(old) if old is not None else -1
        if index >= 0:
            self.baseline.setCurrentIndex(index)
        self.baseline.blockSignals(False)
        if not runs:
            self.summary.setText('Thêm ZIP hoặc thư mục kết quả train.')
            self.table.setRowCount(0)
            self.table.sync_frozen()
            for pane in [self.metricsplot, self.cmplot, self.deltaplot]:
                pane.show_figure(fig_base('Chọn kết quả để xem'))
            self.draw_roc()
            return
        base = runs[max(0, self.baseline.currentIndex())]
        m_auc = base.values.get('macro_roc_auc', float('nan'))
        p_auc = base.values.get('pooled_roc_auc', float('nan'))
        auc_parts = []
        if math.isfinite(m_auc):
            auc_parts.append(f'Macro AUC: {m_auc:.4f}')
        if math.isfinite(p_auc):
            auc_parts.append(f'Pooled AUC: {p_auc:.4f}')
        auc_str = (' · ' + ' · '.join(auc_parts)) if auc_parts else ''
        notes = [f'{len(runs)} kết quả · Baseline: {base.name} · {base.n:,} cửa sổ · Pooled GM: {base.values["geometric_mean"] * 100:.2f}%{auc_str}']
        for run in runs:
            notes.extend(f'{run.name}: {warning}' for warning in run.warnings)
        if any(r.n != base.n for r in runs):
            notes.append('Số cửa sổ khác nhau: cần so sánh thêm các chỉ số tỷ lệ.')
        different = any(
            any(r.settings.get(k) != base.settings.get(k) for k in
                ['model_type', 'evaluation', 'calibration_mode', 'fixed_C', 'fixed_gamma', 'tune', 'class_weight', 'cfs', 'selection_metric'])
            or any(r.config.get(k) != base.config.get(k) for k in
                   ['dataset_version', 'controls', 'selection', 'excluded_regions', 'label_mapping'])
            for r in runs
        )
        if different:
            notes.append('Các kết quả có cấu hình train hoặc phiên bản dữ liệu khác nhau.')
        self.summary.setText('\n'.join(notes))
        self.fill_table(runs, base)
        self.metricsplot.show_figure(grouped_chart(runs, RATE_METRICS, 'Chỉ số tổng hợp & ROC-AUC (%)', percent=True))
        self.cmplot.show_figure(confusion_chart(runs, self.normalize.isChecked()))
        israte = self.deltakind.currentIndex() == 1
        self.deltaplot.show_figure(grouped_chart(
            runs, RATE_METRICS if israte else ['FP', 'FN', 'TP', 'TN'],
            f'Chênh lệch so với {base.name}', percent=israte, delta=True, baseline=base))
        self.draw_roc()

    def fill_table(self, runs, base):
        columns = ['Run', 'Model', 'N_Windows', 'N_Features'] + COUNTS + RATE_METRICS + [
            'Delta_FP', 'Delta_FN', 'Delta_GM', 'Delta_AUC', 'Delta_sensitivity', 'FP_reduction_percent']
        titles = {
            'Run': 'Kết quả',
            'Model': 'Model',
            'N_Windows': 'Cửa sổ\n(N)',
            'N_Features': 'Features\n(Gốc → CFS)',
            'sensitivity': 'Sens /\nRecall (%)',
            'specificity': 'Spec\n(%)',
            'geometric_mean': 'GM\n(%)',
            'ppv': 'PPV /\nPrec (%)',
            'npv': 'NPV\n(%)',
            'accuracy': 'Acc\n(%)',
            'fog_f1': 'FOG F1\n(%)',
            'balanced_accuracy': 'Bal. Acc\n(%)',
            'youden_index': 'Youden\n(%)',
            'macro_roc_auc': 'Macro\nAUC (%)',
            'pooled_roc_auc': 'Pooled\nAUC (%)',
            'Delta_FP': 'ΔFP',
            'Delta_FN': 'ΔFN',
            'Delta_GM': 'ΔGM\n(điểm %)',
            'Delta_AUC': 'ΔAUC\n(điểm %)',
            'Delta_sensitivity': 'ΔSens\n(điểm %)',
            'FP_reduction_percent': 'Giảm FP\n(%)',
        }
        self.table.setSortingEnabled(False)
        self.table.setRowCount(len(runs))
        self.table.setColumnCount(len(columns))
        self.table.setHorizontalHeaderLabels([titles.get(c, LABELS.get(c, c)) for c in columns])
        self.table.horizontalHeader().setDefaultAlignment(Qt.AlignCenter)

        for i, run in enumerate(runs):
            n_feat_raw = run.config.get('n_features') or run.settings.get('n_features') or len(run.feature_names)
            cfs_counts = [len(fi.cfs_features) for fi in run.fold_infos if fi.cfs_features]
            if cfs_counts:
                mean_cfs = np.mean(cfs_counts)
                feat_text = f'{n_feat_raw} → {mean_cfs:.1f}'
            elif run.settings.get('k_grid'):
                feat_text = f"{n_feat_raw} → k∈{run.settings['k_grid']}"
            else:
                feat_text = f'{n_feat_raw}' if n_feat_raw else 'N/A'

            full_model = model_label(run, compact=False)
            short_model = model_label(run, compact=True)
            row = dict(
                run.values,
                Run=run.name,
                Model=short_model,
                N_Windows=run.n,
                N_Features=feat_text,
                Delta_FP=run.values['FP'] - base.values['FP'],
                Delta_FN=run.values['FN'] - base.values['FN'],
                Delta_GM=run.values['geometric_mean'] - base.values['geometric_mean'],
                Delta_AUC=run.values.get('macro_roc_auc', float('nan')) - base.values.get('macro_roc_auc', float('nan')),
                Delta_sensitivity=run.values['sensitivity'] - base.values['sensitivity'],
                FP_reduction_percent=(base.values['FP'] - run.values['FP']) / base.values['FP'] * 100
                if base.values['FP'] else float('nan'),
            )
            for j, column in enumerate(columns):
                value = row.get(column)
                number = None
                if column in ('Run', 'Model', 'N_Features'):
                    text = str(value)
                elif value is None or not math.isfinite(float(value)):
                    text = 'N/A'
                else:
                    scale = 100 if column in RATE_METRICS or column in ('Delta_sensitivity', 'Delta_GM', 'Delta_AUC') else 1
                    number = float(value) * scale
                    if column in COUNTS + ['N_Windows', 'Delta_FP', 'Delta_FN']:
                        text = f'{number:+,.0f}' if column.startswith('Delta_') else f'{number:,.0f}'
                    else:
                        text = f'{number:+.2f}' if column.startswith('Delta_') else f'{number:.2f}'
                item = NumericItem(text, number)
                if column == 'Run':
                    item.setToolTip(f'{run.name}\n{run.source}')
                elif column == 'Model':
                    item.setToolTip(full_model)
                elif column == 'N_Features':
                    item.setToolTip(feat_text)
                item.setTextAlignment(
                    Qt.AlignLeft | Qt.AlignVCenter if column in ('Run', 'Model', 'N_Features') else Qt.AlignRight | Qt.AlignVCenter
                )
                if column in ['Delta_FP', 'Delta_FN', 'Delta_GM', 'Delta_AUC', 'Delta_sensitivity'] and number is not None and number != 0:
                    good = number < 0 if column in ['Delta_FP', 'Delta_FN'] else number > 0
                    item.setForeground(QColor('#047857' if good else '#b91c1c'))
                self.table.setItem(i, j, item)

        self.table.resizeColumnsToContents()
        for j, column in enumerate(columns):
            w = self.table.columnWidth(j)
            if column == 'Run':
                self.table.setColumnWidth(j, min(max(w + 12, 180), 250))
            elif column == 'Model':
                self.table.setColumnWidth(j, min(max(w + 12, 165), 220))
            elif column == 'N_Features':
                self.table.setColumnWidth(j, min(max(w + 10, 95), 125))
            elif column in COUNTS:
                self.table.setColumnWidth(j, max(w + 8, 50))
            else:
                self.table.setColumnWidth(j, min(max(w + 10, 66), 92))

        self.table.resizeRowsToContents()
        self.table.setSortingEnabled(True)
        self.table.sync_frozen()
        QTimer.singleShot(0, self.table.sync_frozen)

    def refresh_gm_and_cfs_runs(self, runs):
        self._active_runs = runs
        for combo in (self.gmrun, self.cfsrun, self.subj_run_combo):
            old = combo.currentData()
            combo.blockSignals(True)
            combo.clear()
            for r in runs:
                combo.addItem(r.name, r.source + '::' + r.root)
            idx = combo.findData(old)
            if idx >= 0:
                combo.setCurrentIndex(idx)
            combo.blockSignals(False)
        self.draw_gm()
        self.cfs_run_changed()
        self.draw_subject_metrics()

    def draw_gm(self, *_):
        runs = getattr(self, '_active_runs', [])
        if not runs:
            self.gmnote.setText('Thêm kết quả train để đối chứng Geometric Mean (GM = sqrt(Sensitivity × Specificity)).')
            self.gmplot.show_figure(fig_base('Chưa có dữ liệu GM'))
            self.gmtable.setRowCount(0)
            self.gmtable.sync_frozen()
            return

        mode = self.gmmode.currentIndex()
        self.gmrun.setEnabled(mode == 2)
        if mode == 0:
            self.gmnote.setText(
                'Chế độ 1: Đối chứng Pooled Geometric Mean (GM), Sensitivity, Specificity, Balanced Accuracy, FOG F1 và ROC-AUC giữa các mô hình.'
            )
            self.gmplot.show_figure(grouped_chart(
                runs,
                ['geometric_mean', 'sensitivity', 'specificity', 'balanced_accuracy', 'fog_f1', 'macro_roc_auc', 'pooled_roc_auc'],
                'Geometric Mean (GM), ROC-AUC & Các chỉ số liên quan (%)',
                percent=True,
            ))
        elif mode == 1:
            self.gmnote.setText(
                'Chế độ 2: Geometric Mean (GM) tính riêng trên từng bệnh nhân Outer Test (Bước 6). '
                'Bệnh nhân không có mẫu FOG thực tế (TP+FN=0) sẽ hiển thị N/A.'
            )
            self.gmplot.show_figure(gm_subject_chart(runs))
        else:
            idx = max(0, self.gmrun.currentIndex())
            run = runs[idx]
            self.gmnote.setText(
                f'Chế độ 3 ({run.name}): Đối chứng giữa Inner SGKF GM_Fold_Mean, Inner GM_Pooled và Outer Test GM cùng siêu tham số (C, gamma).'
            )
            self.gmplot.show_figure(gm_inner_vs_outer_chart(run))

        rows = []
        for r in runs:
            valid_gms = [fi.geometric_mean for fi in r.fold_infos if fi.geometric_mean is not None]
            macro_gm = float(np.mean(valid_gms)) if valid_gms else None
            for fi in r.fold_infos:
                rows.append((
                    r.name,
                    fi.subject,
                    r.settings.get('class_weight', 'balanced'),
                    r.settings.get('calibration_mode', r.settings.get('selection_metric', 'gm')),
                    fi.c_val,
                    fi.gamma_val,
                    fi.inner_gm_fold_mean,
                    fi.inner_gm_pooled,
                    fi.sensitivity,
                    fi.specificity,
                    fi.geometric_mean,
                    fi.roc_auc,
                    macro_gm,
                    r.values.get('geometric_mean'),
                ))
        headers = [
            'Kết quả', 'Subject', 'Class Weight', 'Mode', 'Selected C', 'Selected Gamma',
            'Inner GM (Fold-Mean %)', 'Inner GM (Pooled %)', 'Outer Sens (%)', 'Outer Spec (%)',
            'Outer Subject GM (%)', 'Outer ROC-AUC', 'Macro Mean GM (%)', 'Pooled Run GM (%)',
        ]
        self.gmtable.setSortingEnabled(False)
        self.gmtable.setRowCount(len(rows))
        self.gmtable.setColumnCount(len(headers))
        self.gmtable.setHorizontalHeaderLabels(headers)
        for i, row in enumerate(rows):
            for j, val in enumerate(row):
                if j < 4 or j == 5:
                    text = 'N/A' if val is None else str(val)
                    item = NumericItem(text)
                elif j == 4:
                    num = _safe_float(val)
                    item = NumericItem(f'{num:g}' if num is not None else 'N/A', num)
                elif j == 11:
                    num = _safe_float(val)
                    item = NumericItem(f'{num:.4f}' if num is not None else 'N/A', num)
                else:
                    num = _safe_float(val)
                    pct = num * 100.0 if num is not None else None
                    item = NumericItem(f'{pct:.2f}' if pct is not None else 'N/A', pct)
                item.setTextAlignment(Qt.AlignLeft | Qt.AlignVCenter if j < 4 else Qt.AlignRight | Qt.AlignVCenter)
                self.gmtable.setItem(i, j, item)
        self.gmtable.resizeColumnsToContents()
        self.gmtable.setColumnWidth(0, min(max(self.gmtable.columnWidth(0) + 12, 160), 250))
        self.gmtable.setColumnWidth(1, max(self.gmtable.columnWidth(1) + 8, 62))
        self.gmtable.resizeRowsToContents()
        self.gmtable.setSortingEnabled(True)
        self.gmtable.sync_frozen()
        QTimer.singleShot(0, self.gmtable.sync_frozen)

    def cfs_run_changed(self, *_):
        runs = getattr(self, '_active_runs', [])
        idx = self.cfsrun.currentIndex()
        run = runs[idx] if 0 <= idx < len(runs) else None
        self.cfsfold.blockSignals(True)
        self.cfsfold.clear()
        if run:
            for fi in run.fold_infos:
                self.cfsfold.addItem(f'{fi.fold_name} ({len(fi.cfs_features)} features)', fi.fold_name)
        self.cfsfold.blockSignals(False)
        self.draw_cfs()

    def draw_cfs(self, *_):
        runs = getattr(self, '_active_runs', [])
        idx = self.cfsrun.currentIndex()
        run = runs[idx] if 0 <= idx < len(runs) else None
        mode = self.cfsmode.currentIndex()
        self.cfsfold.setEnabled(mode == 1)
        self.cfstop.setEnabled(mode == 0)
        self.cfssort.setEnabled(mode == 0)

        if run is None:
            self.cfsnote.setText('Thêm kết quả train có bật --cfs để xem danh sách đặc trưng được chọn.')
            self.cfsplot.show_figure(fig_base('Chưa có dữ liệu CFS'))
            self.cfstable.setRowCount(0)
            return

        folds_with_cfs = [fi for fi in run.fold_infos if fi.cfs_features]
        total_raw = run.config.get('n_features') or run.settings.get('n_features') or len(run.feature_names)
        if not folds_with_cfs:
            self.cfsnote.setText(
                f'{run.name}: Chưa đọc được danh sách tên đặc trưng CFS (với gói Hybrid, hãy nạp trực tiếp thư mục đã giải nén chứa models/*.joblib; tổng đặc trưng đầu vào: {total_raw}).'
            )
            self.cfsplot.show_figure(fig_base(f'{run.name} • Chưa có danh sách đặc trưng CFS'))
            self.cfstable.setRowCount(0)
            return

        counts = {}
        fold_map = {}
        for fi in folds_with_cfs:
            for feat in fi.cfs_features:
                counts[feat] = counts.get(feat, 0) + 1
                fold_map.setdefault(feat, []).append(fi.subject)

        mean_selected = np.mean([len(fi.cfs_features) for fi in folds_with_cfs])
        self.cfsnote.setText(
            f'{run.name} • CFS: Giảm chiều từ {total_raw} đặc trưng gốc xuống trung bình '
            f'{mean_selected:.1f} đặc trưng/fold trên {len(folds_with_cfs)} LOSO folds. '
            f'Tổng số đặc trưng khác nhau xuất hiện ít nhất 1 fold: {len(counts)}.'
        )
        self.cfsplot.show_figure(cfs_frequency_chart(run, self.cfstop.value(), self.cfssort.currentText()))

        self.cfstable.setSortingEnabled(False)
        if mode == 0:
            items = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
            headers = ['Hạng', 'Tên đặc trưng (Feature)', 'Số fold được chọn', 'Tỷ lệ xuất hiện (%)', 'Các fold (Subject) đã chọn']
            self.cfstable.setRowCount(len(items))
            self.cfstable.setColumnCount(len(headers))
            self.cfstable.setHorizontalHeaderLabels(headers)
            for row_idx, (feat, cnt) in enumerate(items):
                pct = cnt / len(folds_with_cfs) * 100.0
                subjects_str = ', '.join(fold_map.get(feat, []))
                row_items = [
                    NumericItem(str(row_idx + 1), row_idx + 1),
                    NumericItem(feat),
                    NumericItem(f'{cnt}/{len(folds_with_cfs)}', cnt),
                    NumericItem(f'{pct:.1f}%', pct),
                    NumericItem(subjects_str),
                ]
                for col_idx, it in enumerate(row_items):
                    it.setTextAlignment(Qt.AlignLeft | Qt.AlignVCenter if col_idx in (1, 4) else Qt.AlignRight | Qt.AlignVCenter)
                    self.cfstable.setItem(row_idx, col_idx, it)
        else:
            f_idx = max(0, self.cfsfold.currentIndex())
            fi = run.fold_infos[f_idx] if f_idx < len(run.fold_infos) else folds_with_cfs[0]
            headers = ['STT trong Fold', 'Fold / Test Subject', 'Tên đặc trưng được CFS chọn', 'Tần suất chung toàn LOSO']
            self.cfstable.setRowCount(len(fi.cfs_features))
            self.cfstable.setColumnCount(len(headers))
            self.cfstable.setHorizontalHeaderLabels(headers)
            for row_idx, feat in enumerate(fi.cfs_features):
                cnt = counts.get(feat, 1)
                pct = cnt / len(folds_with_cfs) * 100.0
                row_items = [
                    NumericItem(str(row_idx + 1), row_idx + 1),
                    NumericItem(f'{fi.fold_name} ({fi.subject})'),
                    NumericItem(feat),
                    NumericItem(f'{cnt}/{len(folds_with_cfs)} ({pct:.1f}%)', pct),
                ]
                for col_idx, it in enumerate(row_items):
                    it.setTextAlignment(Qt.AlignLeft | Qt.AlignVCenter if col_idx in (1, 2) else Qt.AlignRight | Qt.AlignVCenter)
                    self.cfstable.setItem(row_idx, col_idx, it)
        self.cfstable.resizeColumnsToContents()
        self.cfstable.setSortingEnabled(True)

    def create_shap_tab(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        first = QHBoxLayout()
        second = QHBoxLayout()
        self.shaprun = QComboBox()
        self.shapfold = QComboBox()
        self.shapmode = QComboBox()
        self.shapmode.addItems(['Importance', 'Beeswarm', 'Waterfall', 'Fold stability'])
        self.shaptop = QSpinBox()
        self.shaptop.setRange(1, 500)
        self.shaptop.setValue(20)
        self.shapsort = QComboBox()
        self.shapsort.addItems(['High → Low', 'Low → High'])
        self.shapoutcome = QComboBox()
        self.shapoutcome.addItems(['All', 'TP', 'FP', 'FN', 'TN'])
        self.shapwindow = QComboBox()
        for title, control in [('Kết quả', self.shaprun), ('Fold / người', self.shapfold), ('Biểu đồ', self.shapmode)]:
            first.addWidget(QLabel(title))
            first.addWidget(control, 1)
        for title, control in [('Số features', self.shaptop), ('Sắp xếp', self.shapsort), ('Nhóm', self.shapoutcome), ('Cửa sổ', self.shapwindow)]:
            second.addWidget(QLabel(title))
            second.addWidget(control, 2 if control is self.shapwindow else 0)
        layout.addLayout(first)
        layout.addLayout(second)
        self.shapnote = QLabel()
        self.shapnote.setWordWrap(True)
        self.shapnote.setStyleSheet('color:#334155;padding:6px;background-color:#f8fafc;border:1px solid #e2e8f0;border-radius:4px;')
        layout.addWidget(self.shapnote)
        self.shapplot = PlotPane()
        layout.addWidget(self.shapplot, 1)
        self.tabs.addTab(page, 'SHAP')
        self.shaprun.currentIndexChanged.connect(self.shap_run_changed)
        self.shapfold.currentIndexChanged.connect(self.shap_fold_changed)
        self.shapoutcome.currentIndexChanged.connect(self.shap_fold_changed)
        self.shapwindow.currentIndexChanged.connect(self.draw_shap)
        self.shapmode.currentIndexChanged.connect(self.draw_shap)
        self.shaptop.valueChanged.connect(self.draw_shap)
        self.shapsort.currentIndexChanged.connect(self.draw_shap)

    def refresh_shap_runs(self, runs):
        old = self.shaprun.currentData()
        self.shaprun.blockSignals(True)
        self.shaprun.clear()
        self.shap_runs = runs
        for run in runs:
            self.shaprun.addItem(run.name, run.source + '::' + run.root)
        idx = self.shaprun.findData(old)
        if idx >= 0:
            self.shaprun.setCurrentIndex(idx)
        self.shaprun.blockSignals(False)
        self.shap_run_changed()

    def shap_run_changed(self, *_):
        old = self.shapfold.currentText()
        self.shapfold.blockSignals(True)
        self.shapfold.clear()
        idx = self.shaprun.currentIndex()
        self.current_shaps = self.shap_runs[idx].shap_data if 0 <= idx < len(self.shap_runs) else []
        for data in self.current_shaps:
            self.shapfold.addItem(data.name)
        previous = self.shapfold.findText(old)
        if previous >= 0:
            self.shapfold.setCurrentIndex(previous)
        self.shapfold.blockSignals(False)
        self.shap_fold_changed()

    def shap_fold_changed(self, *_):
        self.shapwindow.blockSignals(True)
        self.shapwindow.clear()
        idx = self.shapfold.currentIndex()
        data = self.current_shaps[idx] if 0 <= idx < len(self.current_shaps) else None
        if data:
            for i in shap_indices(data, self.shapoutcome.currentText()):
                sample = data.samples[i]
                self.shapwindow.addItem(f"{sample['Recording_ID']} · W{sample['Window_ID']} · {float(sample['Start_Time']):.3f}s · {sample['Outcome']}", int(i))
        self.shapwindow.blockSignals(False)
        self.draw_shap()

    def draw_shap(self, *_):
        mode = self.shapmode.currentIndex()
        self.shapwindow.setEnabled(mode == 2)
        self.shapfold.setEnabled(mode != 3)
        self.shapsort.setEnabled(mode != 2)
        idx = self.shapfold.currentIndex()
        data = self.current_shaps[idx] if 0 <= idx < len(self.current_shaps) else None
        if data is None:
            self.shapnote.setText('Chưa có kết quả SHAP hợp lệ. Chạy shap_fog.py với model và NPZ gốc, rồi nạp lại thư mục kết quả hoặc ZIP chứa SHAP.')
            self.shapplot.show_figure(fig_base('Chưa có dữ liệu SHAP'))
            return
        indices = shap_indices(data, self.shapoutcome.currentText())
        k = min(self.shaptop.value(), len(data.names))
        manifest = data.manifest
        self.shapnote.setText(
            f"{manifest.get('explainer', 'KernelExplainer')} · {shap_units(data)} · Lọc {len(indices)}/{len(data.samples)} mẫu SHAP; "
            f"outer test có {manifest.get('n_test_windows', '?')} cửa sổ · background {manifest.get('n_background', '?')} mẫu train · "
            f"sampling={manifest.get('sampling', '?')} · nsamples={manifest.get('nsamples', '?')} · l1_reg={manifest.get('l1_reg', '?')}."
        )
        try:
            if mode == 3:
                f = shap_stability(self.current_shaps, self.shapoutcome.currentText(), k, self.shapsort.currentText())
            elif not len(indices):
                f = fig_base('Không có mẫu thuộc nhóm đã chọn; tăng --explain hoặc dùng --sampling errors-balanced.')
            elif mode == 0:
                f = shap_bar(data, indices, k, self.shapsort.currentText())
            elif mode == 1:
                f = shap_beeswarm(data, indices, k, self.shapsort.currentText())
            else:
                f = shap_waterfall(data, int(self.shapwindow.currentData()), k)
            if f._suptitle is not None:
                f.suptitle(self.shaprun.currentText() + ' | ' + f._suptitle.get_text(), fontsize=13, fontweight='bold', color='#183153')
            self.shapplot.show_figure(f)
        except (ValueError, TypeError, IndexError) as exc:
            self.shapplot.show_figure(fig_base(str(exc)))

    def draw_roc(self, *_):
        runs = getattr(self, '_active_runs', [])
        mode_idx = self.rocmode.currentIndex()
        mode_key = ('mean_loso', 'pooled', 'per_subject')[mode_idx]
        self.roc_std_cb.setEnabled(mode_key == 'mean_loso')

        if not runs:
            self.roc_note.setText('Thêm ZIP hoặc thư mục kết quả train để vẽ đường cong ROC và so sánh AUC.')
            self.rocplot.show_figure(fig_base('Chưa có dữ liệu ROC'))
            self.roctable.setRowCount(0)
            self.roctable.sync_frozen()
            return
        try:
            fig = roc_comparison_chart(runs, mode=mode_key, show_std=self.roc_std_cb.isChecked())
            self.rocplot.show_figure(fig)

            if mode_key == 'mean_loso':
                self.roc_note.setText(
                    'Chế độ 1 (Chuẩn LOSO): Nội suy đường ROC riêng cho từng bệnh nhân có cả FOG & Non-FOG (16 đối tượng) rồi lấy trung bình ± 1 SD.'
                )
            elif mode_key == 'pooled':
                self.roc_note.setText(
                    'Chế độ 2 (Pooled): Vẽ đường ROC gộp trên toàn bộ cửa sổ sensor-valid bằng decision_signal (xác suất Platt hoặc normalized margin).'
                )
            else:
                self.roc_note.setText(
                    'Chế độ 3: Đối chiếu ROC-AUC từng bệnh nhân giữa các mô hình (đường nét đứt tại 0.85 làm mốc tham khảo).'
                )

            headers = [
                'Kết quả', 'Signal Type', 'Subjects (2 lớp)',
                'Macro ROC-AUC', 'Std ROC-AUC', 'Median ROC-AUC',
                'Macro PR-AUC', 'Pooled ROC-AUC', 'Pooled PR-AUC',
            ]
            self.roctable.setSortingEnabled(False)
            self.roctable.setRowCount(len(runs))
            self.roctable.setColumnCount(len(headers))
            self.roctable.setHorizontalHeaderLabels(headers)
            for i, r in enumerate(runs):
                rd = r.roc_data
                row_vals = [
                    (r.name, 'str'),
                    (rd.get('signal_type', 'N/A') if rd else 'N/A', 'str'),
                    (rd.get('n_defined_subjects') if rd else sum(1 for fi in r.fold_infos if fi.roc_auc is not None), 'int'),
                    (r.values.get('macro_roc_auc'), 'auc'),
                    (rd.get('std_roc_auc') if rd else float('nan'), 'auc'),
                    (r.values.get('median_roc_auc'), 'auc'),
                    (r.values.get('macro_pr_auc'), 'auc'),
                    (r.values.get('pooled_roc_auc'), 'auc'),
                    (r.values.get('pooled_pr_auc'), 'auc'),
                ]
                for j, (val, kind) in enumerate(row_vals):
                    if kind == 'str':
                        item = NumericItem(str(val))
                        item.setTextAlignment(Qt.AlignLeft | Qt.AlignVCenter)
                    elif val is not None and math.isfinite(float(val)):
                        num = float(val)
                        text = f'{int(num)}' if kind == 'int' else f'{num:.4f}'
                        item = NumericItem(text, num)
                        item.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
                    else:
                        item = NumericItem('N/A')
                        item.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
                    self.roctable.setItem(i, j, item)
            self.roctable.horizontalHeader().setSectionResizeMode(QHeaderView.Interactive)
            self.roctable.resizeColumnsToContents()
            self.roctable.setColumnWidth(0, min(max(self.roctable.columnWidth(0) + 12, 180), 270))
            for col_i in range(1, len(headers)):
                self.roctable.setColumnWidth(col_i, max(self.roctable.columnWidth(col_i) + 10, 92))
            self.roctable.resizeRowsToContents()
            self.roctable.setSortingEnabled(True)
            self.roctable.sync_frozen()
            QTimer.singleShot(0, self.roctable.sync_frozen)
        except Exception as exc:
            self.roc_note.setText('Không thể tính ROC: ' + str(exc))
            self.rocplot.show_figure(fig_base('Không thể tính ROC'))
            self.roctable.setRowCount(0)
            self.roctable.sync_frozen()

    def closeEvent(self, event):
        if self.loading:
            event.ignore()
        else:
            event.accept()


def main():
    app = QApplication(sys.argv)
    apply_light_theme(app)
    window = MainWindow()
    window.show()
    paths = [arg for arg in sys.argv[1:] if not arg.startswith('--')]
    if paths:
        QTimer.singleShot(100, lambda: window.load(paths))
    sys.exit(app.exec())


if __name__ == '__main__':
    main()