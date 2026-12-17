"""Render the single training results table from training_results.json."""
from __future__ import annotations
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "training_results.json"
README = HERE / "README.md"
START = "<!-- training-results-table:start -->"
END = "<!-- training-results-table:end -->"


def metric_text(row: dict, key: str, *, is_base: bool = False) -> str:
    metric = row.get("scores", {}).get(key)
    if not metric:
        return "不适用" if row.get("status", "").startswith("不直接适用") else "未测"
    if "status" in metric:
        status = metric["status"]
        if status.startswith("未测"):
            return "未测"
        if status.startswith("不适用"):
            return "不适用"
        return status
    base, after, total = metric["base"], metric["after"], metric["n"]
    if is_base:
        return f"{base}/{total}"
    gained, lost = metric.get("gained", 0), metric.get("lost", 0)
    return f"{after}/{total} (+{gained}/−{lost})"


DISPLAY_DATASET_NAMES = {
    "I62身份监督答案集": "身份 I62",
    "I62身份 prompts + null32约束": "身份 I62 + null32",
    "DPO chosen/rejected偏好对": "算术偏好对",
    "策略自生成rollout回放": "算术策略轨迹",
    "26题大数乘积/和差SFT监督": "大数算术监督",
    "MMLU辅助训练单数据集": "MMLU 辅助训练",
}

METHOD_ORDER = {"MeZO": 0, "反传": 1, "BaseRSI": 2}
ALGORITHM_ORDER = {"SFT": 0, "DPO": 1, "GRPO": 2, "GSPO": 3, "LUSPO": 4}

DISPLAY_METRIC_LABELS = {
    "quick_arith_hold32": "算术（32）",
    "id20": "身份（20）",
    "math_l45_24": "数学 L4–L5（24）",
    "sud6h_24": "6×6高难数独（24）",
}


def training_data_text(row: dict) -> str:
    data = row.get("training_data")
    if not data:
        return "—"
    source_name = data.get("name", "训练输入")
    return DISPLAY_DATASET_NAMES.get(source_name, source_name)


def result_sort_key(row: dict) -> tuple:
    """Group results by exact training input, then method, then objective.

    Checkpoint variants remain separate rows. Their config/evidence fields are
    tie breakers only; sorting never collapses rows that share the first three
    keys.
    """
    data = row.get("training_data") or {}
    name = data.get("name") or "\uffff"
    timing = row.get("time") or {}
    wall = timing.get("wall_s")
    return (
        name.casefold(),
        METHOD_ORDER.get(row.get("method"), len(METHOD_ORDER)),
        ALGORITHM_ORDER.get(row.get("algorithm"), len(ALGORITHM_ORDER)),
        str(data.get("count", "")),
        str(row.get("lora_config", "")),
        str(row.get("context_length", "")),
        float(wall) if wall is not None else -1.0,
        str(row.get("evidence", "")),
        str(row.get("checkpoint_sha256", "")),
    )


def training_effect_text(row: dict) -> str:
    """Show only the primary measured result on the row's training set."""
    value = row.get("training_effect", "—") or "—"
    if value in ("—", "不适用"):
        return value
    if "不支持DPO/RL目标" in value:
        return "不适用"
    if "完整答案归一化匹配" in value:
        match = re.search(r"完整答案归一化匹配\s*(\d+/\d+)", value)
        target = re.search(r"目标串\s*(\d+/\d+)", value)
        if match and target:
            return f"目标{target.group(1)}；全文{match.group(1)}"
    if "目标串命中" in value or "目标串" in value:
        match = re.search(r"目标串(?:命中)?\s*[:：]?\s*(\d+/\d+)", value)
        if match:
            return f"身份{match.group(1)}"
    if "未测" in value or "未对训练集" in value:
        return "未测"
    match = re.search(r"实际训练prompt\s*(\d+/\d+)", value)
    if match:
        return match.group(1)
    match = re.search(r"(?:seen26|算术)[^：:]*[:：]\s*(\d+/\d+)", value)
    if not match:
        match = re.search(r"所训练seen26\s*[:：]\s*(\d+/\d+)", value)
    if match:
        return f"算术{match.group(1)}"
    return "未测"


def lora_text(row: dict, *, is_base: bool = False) -> str:
    if is_base:
        return "不使用"
    value = str(row.get("lora_config", ""))
    if value in ("", "—", "不适用"):
        return "不使用"
    return "全部层"


def max_context_text(row: dict) -> str:
    value = str(row.get("context_length", ""))
    matches = re.findall(r"\d+", value)
    return str(max(map(int, matches))) if matches else "未测"


def duration_text(seconds) -> str:
    if seconds is None:
        return "未测"
    total = float(seconds)
    hours = int(total // 3600)
    minutes = int((total - hours * 3600) // 60)
    secs = total - hours * 3600 - minutes * 60
    parts = []
    if hours:
        parts.append(f"{hours}h")
    if minutes:
        parts.append(f"{minutes}m")
    if secs or not parts:
        parts.append(f"{secs:.1f}".rstrip("0").rstrip(".") + "s")
    return " ".join(parts)


def gpu_text(row: dict) -> str:
    value = row.get("resources")
    if not value:
        return "—"
    if value.get("gpu_memory_used_gib") is None:
        return "未测"
    return f"{value['gpu_memory_used_gib']:.2f} GiB"


def cpu_memory_text(row: dict) -> str:
    value = row.get("resources")
    if not value or value.get("cpu_memory_required_gib") is None:
        return "未测"
    return f"{value['cpu_memory_required_gib']:.2f} GiB"


def validate_data(data: dict) -> None:
    if data.get("schema") != "training-result-matrix-v1":
        raise ValueError("Unknown results JSON schema")
    keys = [item["key"] for item in data.get("dataset_keys", [])]
    expected_keys = ["quick_arith_hold32", "id20", "math_l45_24", "sud6h_24"]
    if keys != expected_keys:
        raise ValueError(f"Dataset keys/order are fixed: expected {expected_keys}, got {keys}")

    expected_pairs = {
        (algorithm, method)
        for algorithm in ("SFT", "DPO", "GRPO", "GSPO", "LUSPO")
        for method in ("MeZO", "反传", "BaseRSI")
    }
    rows = data.get("rows", [])
    canonical_pairs = [(row.get("algorithm"), row.get("method")) for row in rows[:15]]
    if len(rows) < 15 or len(canonical_pairs) != 15 or set(canonical_pairs) != expected_pairs:
        raise ValueError("The first 15 rows must preserve all fixed objective×method combinations exactly once")

    fingerprints = [json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":")) for row in rows]
    if len(set(fingerprints)) != len(fingerprints):
        raise ValueError("Duplicate result row: preserve distinct checkpoints, but do not repeat an identical record")

    totals = {item["key"]: item["total"] for item in data["dataset_keys"]}
    for index, row in enumerate(rows):
        pair = (row.get("algorithm"), row.get("method"))
        if pair not in expected_pairs:
            raise ValueError(f"Row {index + 1}: unsupported objective×method pair {pair}")
        if index >= 15 and (not row.get("evidence") or not row.get("lora_config")):
            raise ValueError(f"Additional checkpoint row {index + 1} needs explicit configuration and evidence")
        resources = row.get("resources")
        if not isinstance(resources, dict) or "gpu_memory_used_gib" not in resources or "cpu_memory_required_gib" not in resources:
            raise ValueError(f"Row {index + 1}: resources must state GPU use and CPU memory requirement")
        for field in ("gpu_memory_used_gib", "cpu_memory_required_gib"):
            value = resources[field]
            if value is not None and (not isinstance(value, (int, float)) or value < 0):
                raise ValueError(f"Row {index + 1}: {field} must be a nonnegative number or null")
        scores = row.get("scores", {})
        if set(scores) != set(expected_keys):
            raise ValueError(f"Row {index + 1}: scores must use exactly the fixed dataset keys")
        for key, metric in scores.items():
            if "status" in metric:
                continue
            required = {"base", "after", "n", "gained", "lost"}
            if not required.issubset(metric):
                raise ValueError(f"Row {index + 1} {key}: measured score needs base/after/n/gained/lost")
            if metric["n"] != totals[key]:
                raise ValueError(f"Row {index + 1} {key}: expected n={totals[key]}, got {metric['n']}")
            if metric["after"] - metric["base"] != metric["gained"] - metric["lost"]:
                raise ValueError(f"Row {index + 1} {key}: gained/lost do not reconcile with base and after")


def render_table(data: dict) -> str:
    keys = data["dataset_keys"]
    header = ["训练数据集", "训练方式", "训练算法", "基座模型", "LoRA配置", "训练集效果"]
    header += [DISPLAY_METRIC_LABELS[item["key"]] for item in keys]
    header += ["最大上下文", "训练总用时", "训练/推理", "GPU显存实耗", "CPU内存需求"]
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    rows = [(data["baseline"], True)]
    rows.extend((row, False) for row in sorted(data["rows"], key=result_sort_key))
    for row, is_base in rows:
        cells = [training_data_text(row), "—" if is_base else row["method"], "未训练基线" if is_base else row["algorithm"], row.get("model", data.get("model_stage", "未注明")), lora_text(row, is_base=is_base), training_effect_text(row)]
        cells += [metric_text(row, item["key"], is_base=is_base) for item in keys]
        timing = row.get("time")
        resources = row.get("resources")
        context = max_context_text(row)
        wall = duration_text(timing.get("wall_s")) if timing else "未测"
        ratio = f"{timing['ratio']:.2f}×" if timing and timing.get("ratio") is not None else "未测"
        gpu = gpu_text(row)
        ram = cpu_memory_text(row)
        cells += [context, wall, ratio, gpu, ram]
        if len(cells) != len(header):
            raise ValueError(f"Row has {len(cells)} cells, expected {len(header)}")
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main() -> None:
    data = json.loads(SOURCE.read_text(encoding="utf-8"))
    validate_data(data)
    table = render_table(data)
    doc = README.read_text(encoding="utf-8")
    start_count, end_count = doc.count(START), doc.count(END)
    if start_count == end_count == 0:
        old_lines = doc.splitlines()
        bars = [i for i, line in enumerate(old_lines) if line.startswith("| 目标 × 方式 |")]
        if len(bars) != 1:
            raise ValueError("Expected one prior results table to replace")
        lo = bars[0]
        hi = lo
        while hi + 1 < len(old_lines) and old_lines[hi + 1].startswith("|"):
            hi += 1
        old_lines[lo:hi + 1] = [START, table, END]
        doc = "\n".join(old_lines) + "\n"
    elif start_count == end_count == 1:
        lo, hi = doc.index(START), doc.index(END)
        hi += len(END)
        doc = doc[:lo] + START + "\n" + table + "\n" + END + doc[hi:]
    else:
        raise ValueError("Unmatched or duplicate generated-table markers")
    README.write_text(doc, encoding="utf-8")
    print(f"Rendered {1 + len(data['rows'])} rows from {SOURCE.name} into {README.name}")


if __name__ == "__main__":
    main()
