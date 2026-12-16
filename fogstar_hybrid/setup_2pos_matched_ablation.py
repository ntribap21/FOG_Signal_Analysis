import ast
import hashlib
import json
import re
import shutil
from pathlib import Path
import numpy as np

train_path = Path(r".\fogstar_hybrid\train_fog_hybrid.py")
backup_path = Path(r".\fogstar_hybrid\train_fog_hybrid.py.bak")
matched_ver = "fogstar-sensor-quality-dataset-2pos-matched-v2.1.0"

# 1. Khôi phục train_fog_hybrid.py từ bản gốc .bak
if backup_path.exists():
    shutil.copy2(backup_path, train_path)
else:
    shutil.copy2(train_path, backup_path)

src = train_path.read_text(encoding="utf-8")

# 2. Tìm hằng số gán bằng "fogstar-sensor-quality-dataset-v1.0.2"
tree0 = ast.parse(src)
v102_const_names = set()
for node in ast.walk(tree0):
    if (
        isinstance(node, ast.Assign)
        and isinstance(node.value, ast.Constant)
        and node.value.value == "fogstar-sensor-quality-dataset-v1.0.2"
    ):
        for tgt in node.targets:
            if isinstance(tgt, ast.Name):
                v102_const_names.add(tgt.id)

# 3. Trích xuất tên biến dataset_version thực tế
m_ver_var = re.search(
    r"Dataset version không khớp:.*?nhận\s*'?\{(\w+)(?:![rsa])?\}",
    src,
    flags=re.DOTALL,
)
ver_var = m_ver_var.group(1) if m_ver_var else "dataset_version"

# 4. Thêm matched_ver vào Tuple/List/Set phiên bản hợp lệ
lines_raw = src.splitlines(keepends=True)
line_starts = [0]
for line in lines_raw:
    line_starts.append(line_starts[-1] + len(line))


def to_idx(lineno: int, byte_col: int) -> int:
    line = lines_raw[lineno - 1]
    char_col = len(line.encode("utf-8")[:byte_col].decode("utf-8"))
    return line_starts[lineno - 1] + char_col


edits = []
for node in ast.walk(tree0):
    if isinstance(node, (ast.Tuple, ast.List, ast.Set)):
        if any(isinstance(e, ast.Constant) and e.value == matched_ver for e in node.elts):
            continue
        for elt in node.elts:
            is_v102_lit = (
                isinstance(elt, ast.Constant)
                and elt.value == "fogstar-sensor-quality-dataset-v1.0.2"
            )
            is_v102_const = isinstance(elt, ast.Name) and elt.id in v102_const_names
            if is_v102_lit or is_v102_const:
                pos = to_idx(elt.end_lineno, elt.end_col_offset)
                edits.append((pos, pos, f', "{matched_ver}"'))
                break

for s_idx, e_idx, rep in sorted(edits, key=lambda x: x[0], reverse=True):
    src = src[:s_idx] + rep + src[e_idx:]

# 5. Khóa cứng is_canonical_2pos = False khi dùng matched_ver (bỏ qua khối check 1132 của v1.0.2)
src = re.sub(
    r"^([ \t]*is_canonical_2pos\s*=\s*)(.+)$",
    lambda m: f'{m.group(1)}({m.group(2).strip()}) and ({ver_var} != "{matched_ver}")',
    src,
    flags=re.MULTILINE,
)

# 6. Chèn kiểm tra riêng (valid=4775, A2=551, A3=0) cho matched_ver
tree = ast.parse(src)
lines = src.splitlines(keepends=True)

target_raise = None
target_if = None


def find_nodes(node, enclosing_if=None):
    global target_raise, target_if
    if isinstance(node, ast.If):
        enclosing_if = node
    if isinstance(node, ast.Raise):
        seg = "".join(lines[node.lineno - 1 : node.end_lineno])
        if "Sensor quality counts không khớp frozen v1.0.2 đã chốt:" in seg:
            target_raise = node
            target_if = enclosing_if
            return
    for child in ast.iter_child_nodes(node):
        find_nodes(child, enclosing_if)


find_nodes(tree)
assert target_raise is not None and target_if is not None, "Không tìm thấy khối if/raise của v1.0.2!"

raise_text = "".join(lines[target_raise.lineno - 1 : target_raise.end_lineno])
m_vars = re.search(
    r"valid=\{([^}]+)\}\s*,\s*A2=\{([^}]+)\}\s*,\s*A3=\{([^}]+)\}",
    raise_text,
    flags=re.DOTALL,
)
assert m_vars is not None, f"Không trích xuất được biểu thức valid/A2/A3 từ:\n{raise_text}"
v_expr, a2_expr, a3_expr = m_vars.group(1).strip(), m_vars.group(2).strip(), m_vars.group(3).strip()

if_line_idx = target_if.lineno - 1
orig_line = lines[if_line_idx]
m_kw = re.match(r"^([ \t]+)(el)?if(\b.*)$", orig_line, flags=re.DOTALL)
assert m_kw is not None, f"Dòng if không hợp lệ: {orig_line!r}"
ind, is_elif, rest = m_kw.group(1), bool(m_kw.group(2)), m_kw.group(3)
head_kw = "elif" if is_elif else "if"

lines[if_line_idx : if_line_idx + 1] = [
    f'{ind}{head_kw} {ver_var} == "{matched_ver}":\n',
    f"{ind}    if ({v_expr}) != 4775 or ({a2_expr}) != 551 or ({a3_expr}) != 0:\n",
    f"{ind}        raise ValueError(\n",
    f'{ind}            "Sensor quality counts không khớp 2pos-matched-v2.1.0: "\n',
    f'{ind}            f"valid={{{v_expr}}}, A2={{{a2_expr}}}, A3={{{a3_expr}}}."\n',
    f"{ind}        )\n",
    f"{ind}elif{rest}",
]

new_src = "".join(lines)
ast.parse(new_src)
train_path.write_text(new_src, encoding="utf-8")

print(f"Đã cập nhật thành công {train_path}")
print("--- Kiểm tra dòng is_canonical_2pos sau khi sửa ---")
print("".join(lines[max(0, if_line_idx - 2) : if_line_idx + 14]))

# 7. Xuất mới data\fogstar_2pos_matched_v2_1_0.npz (không cần chạy prepare_2pos_v210_matched.py nữa)
v102_path = Path(r".\data\fogstar_sensor_quality_dataset_v1_0_2.npz")
v210_path = Path(r".\data\fogstar_3pos_dataset_v2_1_0.npz")
out_path = Path(r".\data\fogstar_2pos_matched_v2_1_0.npz")

d102 = np.load(v102_path, allow_pickle=False)
d210 = np.load(v210_path, allow_pickle=False)

man102 = json.loads(str(d102["frozen_manifest_json"].item()))
man210 = json.loads(str(d210["frozen_manifest_json"].item()))

man102["dataset_name"] = "FoG-STAR Sensor Quality Dataset 2-Pos Matched v2.1.0"
man102["dataset_version"] = matched_ver
man102["ablation_matched_source"] = "fogstar-sensor-quality-dataset-3pos-v2.1.0"
man102["sensor_quality_summary"] = man210["sensor_quality_summary"]
man102["ground_truth_episode_audit"] = man210["ground_truth_episode_audit"]
man102["subject_breakdown"] = man210["subject_breakdown"]

x_feat = d102["X_features"].astype(np.float32)
valid_mask = d210["sensor_valid_mask"]
a2_mask = d210["sensor_quality_class"] == "A2_SENSOR_FAILURE"
a3_mask = d210["sensor_quality_class"] == "A3_UNCERTAIN"
invalid_mask = ~valid_mask

man102["dimensions_and_integrity"]["feature_nan_total"] = int(np.isnan(x_feat).sum())
man102["dimensions_and_integrity"]["feature_nan_in_sensor_valid_windows"] = int(np.isnan(x_feat[valid_mask]).sum())
man102["dimensions_and_integrity"]["feature_nan_in_a2_windows"] = int(np.isnan(x_feat[a2_mask]).sum())
man102["dimensions_and_integrity"]["feature_nan_in_a3_windows"] = int(np.isnan(x_feat[a3_mask]).sum())
man102["dimensions_and_integrity"]["feature_nan_in_sensor_invalid_windows"] = int(np.isnan(x_feat[invalid_mask]).sum())

out_arrays = {k: d102[k] for k in d102.files}
for mask_key in (
    "sensor_valid_mask",
    "original_sensor_valid_mask",
    "sensor_quality_class",
    "original_sensor_quality_class",
    "temporal_qa_status",
):
    out_arrays[mask_key] = d210[mask_key]

out_arrays["dataset_version"] = np.array(matched_ver)
out_arrays["feature_nan_count"] = np.isnan(x_feat).sum(axis=1).astype(np.int16)
out_arrays["frozen_manifest_json"] = np.array(json.dumps(man102))

np.savez_compressed(out_path, **out_arrays)
sha256 = hashlib.sha256(out_path.read_bytes()).hexdigest()
print(f"Đã xuất mới {out_path} | version={matched_ver} | valid={int(out_arrays['sensor_valid_mask'].sum())} | SHA-256={sha256}")