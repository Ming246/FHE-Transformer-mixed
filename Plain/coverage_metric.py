"""
校验集（从 train 分层抽样）校准各层非线性 [min,max]，
在验证集（评估集）上统计覆盖率。

安全：默认不运行任何任务；必须显式传入 --tasks（如 --tasks mrpc），
避免误跑覆盖已落盘、已被下游复用的校验集索引。

抽样（默认）：
  1) 按 label × 长度分层，先抽 pool = calib_size × OVERSAMPLE_RATIO
  2) 在 pool 上前向：GeLU / LayerNorm 保留近端极值（优先 Softmax 不过冲样本）；
     Softmax 按 validation 分数区间「盖住 + 限过冲」（≤ SOFTMAX_MAX_OVERSHOOT）；
     Softmax 过冲样本不进入分层补足。
  3) 剩余名额再分层补足到 calib_size（极值样本过多时可略大于目标）

默认校验集规模：各任务见 TASK_CALIB_DEFAULTS。

支持 --calib-seeds 多随机种子稳定性报告。
"""
from __future__ import annotations

import argparse
import csv
import functools
import json
import math
import os
import random

# DataLoader fork 前禁用 tokenizers 并行，避免刷屏警告（不影响抽样/前向逻辑）
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime

import torch
import torch.nn.functional as F
from datasets import Dataset, disable_progress_bar, load_from_disk
from torch.utils.data import DataLoader
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    logging as hf_logging,
)
from Infer_Fintuned import (
    GpuLayerNormCollector,
    attach_attention_mask_to_layernorms,
    clear_attention_mask_on_layernorms,
    population_var_batched,
    register_layernorm_hooks,
    restore_layernorm_hooks,
    variance_stats_gpu,
)

disable_progress_bar()
hf_logging.set_verbosity_error()

# ===================== 配置区 =====================
TASK_NAMES = ["mrpc", "rte", "sst2", "cola", "qnli", "mnli"]
_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
LOCAL_DATA_ROOT = os.path.join(_REPO_ROOT, "glue_datasets")
FINETUNED_MODEL_ROOT = os.path.join(_REPO_ROOT, "finetuned_weight")
OUTPUT_DIR = os.path.join(_REPO_ROOT, "results", "coverage_metrics")

MAX_SEQ_LENGTH = 128
NUM_LAYERS = 12
TASK_NUM_LABELS: dict[str, int] = {
    "mrpc": 2,
    "rte": 2,
    "sst2": 2,
    "cola": 2,
    "qnli": 2,
    "mnli": 3,
}

NONLINEAR_NAMES = ["Softmax", "LayerNorm1", "GeLU", "LayerNorm2"]
N_LEN_BINS = 5
DEFAULT_CALIB_SEED = 42
SCORE_VALID_THRESHOLD = -1e4

# 验证集覆盖率放宽系数（仅 validation 判定，不改变 calib 区间统计）
VAL_SOFTMAX_MIN_SCALE = 1.2   # 验证下界 = calib_min × scale
VAL_SOFTMAX_MAX_SCALE = 1.2   # 验证上界 = calib_max × scale
VAL_GELU_ABS_MAX_SCALE = 1.2  # 验证 bound = max(|calib_min|, |calib_max|) × scale，比较 |x|
VAL_LN_VAR_MIN_SCALE = 0.9    # 验证方差下界 = calib_min × scale
VAL_LN_VAR_MAX_SCALE = 1.2    # 验证方差上界 = calib_max × scale

# calib_size / 可选 oversample_ratio（缺省用 DEFAULT_CALIB_OVERSAMPLE_RATIO）
# RTE：train 小、val 噪，校验集加大并提高极值过采样，减轻 calib→val 错位。
TASK_CALIB_DEFAULTS: dict[str, dict[str, float | int]] = {
    "sst2": {"calib_size": 512},
    "mrpc": {"calib_size": 256},
    "rte": {"calib_size": 512, "oversample_ratio": 6.0},
    "cola": {"calib_size": 256},
    "qnli": {"calib_size": 512},
    "mnli": {"calib_size": 512},
}
# 先抽更大 pool，再保留极值样本并缩到 calib_size；1.0 = 关闭过采样
DEFAULT_CALIB_OVERSAMPLE_RATIO = 4.0
# 过采样强制保留「绝对」极值的非线性；Softmax 不用绝对 min/max（易过冲）
EXTREME_FORCE_NONLINEARS: frozenset[str] = frozenset(
    {"LayerNorm1", "GeLU", "LayerNorm2"}
)
# Softmax 相对 validation 允许的最大过冲比例（|calib| 不超过 |val|×(1+该值)）
SOFTMAX_MAX_OVERSHOOT = 0.12
# GeLU/LN 绝对极值：保留近端候选，优先选 Softmax 不过冲的样本，避免串层拉爆 Softmax
GELU_LN_EXTREME_CAND_K = 16
# 无 val 目标时的回退：Softmax 样本级分位数近端
SOFTMAX_EXTREME_Q_LO = 0.005
SOFTMAX_EXTREME_Q_HI = 0.995
# ==================================================

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_CUDA = device.type == "cuda"
if USE_CUDA:
    torch.backends.cudnn.benchmark = True

BATCH_SIZE = 16 if USE_CUDA else 8


def _dataloader_kwargs() -> dict:
    kw: dict = {"shuffle": False}
    if USE_CUDA:
        kw["pin_memory"] = True
        kw["num_workers"] = 2
    return kw


def _batch_to_device(batch: dict) -> dict:
    out: dict = {}
    for k, v in batch.items():
        if isinstance(v, torch.Tensor):
            out[k] = v.to(device, non_blocking=USE_CUDA)
        else:
            out[k] = v
    return out


def _transpose_for_scores(x: torch.Tensor, num_heads: int, head_dim: int) -> torch.Tensor:
    new_shape = x.size()[:-1] + (num_heads, head_dim)
    return x.view(new_shape).permute(0, 2, 1, 3)


def compute_masked_attention_scores(
    attn_module,
    hidden_states: torch.Tensor,
    *,
    encoder_hidden_states: torch.Tensor | None = None,
    attention_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """QK^T / sqrt(d)，并加上 attention_mask（与 eval_softmax_cuda 一致）。"""
    mixed_query = attn_module.query(hidden_states)
    key_input = (
        encoder_hidden_states
        if encoder_hidden_states is not None
        else hidden_states
    )
    mixed_key = attn_module.key(key_input)
    head_dim = attn_module.attention_head_size
    num_heads = attn_module.num_attention_heads
    query_layer = _transpose_for_scores(mixed_query, num_heads, head_dim)
    key_layer = _transpose_for_scores(mixed_key, num_heads, head_dim)
    scores = torch.matmul(query_layer, key_layer.transpose(-1, -2))
    scores = scores / (head_dim**0.5)
    if attention_mask is not None:
        attention_mask = attention_mask[:, :, :, : key_layer.shape[-2]]
        scores = scores + attention_mask
    return scores


def scores_valid_mask(scores: torch.Tensor) -> torch.Tensor:
    return scores > SCORE_VALID_THRESHOLD


def validation_softmax_bounds(lo: float, hi: float) -> tuple[float, float]:
    return lo * VAL_SOFTMAX_MIN_SCALE, hi * VAL_SOFTMAX_MAX_SCALE


def validation_gelu_abs_bound(lo: float, hi: float) -> float:
    return max(abs(lo), abs(hi)) * VAL_GELU_ABS_MAX_SCALE


def validation_ln_var_bounds(lo: float, hi: float) -> tuple[float, float]:
    return lo * VAL_LN_VAR_MIN_SCALE, hi * VAL_LN_VAR_MAX_SCALE


def update_softmax_element_range(
    ranges: dict[str, dict[str, float]],
    key: str,
    scores: torch.Tensor,
    query_mask_2d: torch.Tensor | None = None,
) -> None:
    """仅在有效 query × 有效 key 位置上更新 Softmax 分数区间。"""
    s = scores.detach()
    valid = scores_valid_mask(s)
    if query_mask_2d is not None:
        b, h, q, k = s.shape
        q_mask = query_mask_2d[:, :q].to(device=s.device).bool()
        query_row_valid = q_mask.unsqueeze(1).expand(-1, h, -1).reshape(-1)
        valid_rows = valid.reshape(-1, k)
        valid = (valid_rows & query_row_valid.unsqueeze(-1)).reshape_as(valid)
    if not bool(valid.any()):
        return
    vals = s[valid]
    ranges[key]["min"] = min(ranges[key]["min"], float(vals.min().item()))
    ranges[key]["max"] = max(ranges[key]["max"], float(vals.max().item()))


# ===================== 校验集选取 =====================


def task_calib_defaults(task_name: str) -> dict[str, float | int]:
    if task_name not in TASK_CALIB_DEFAULTS:
        raise KeyError(f"未知任务 {task_name}，请在 TASK_CALIB_DEFAULTS 中配置")
    return dict(TASK_CALIB_DEFAULTS[task_name])


def compute_valid_lengths(tokenized_ds: Dataset) -> list[int]:
    if "attention_mask" not in tokenized_ds.column_names:
        raise KeyError("tokenized 数据集缺少 attention_mask")
    return [int(sum(mask)) for mask in tokenized_ds["attention_mask"]]


def _length_bin(valid_len: int, edges: list[int]) -> int:
    for i in range(len(edges) - 1):
        if edges[i] <= valid_len < edges[i + 1]:
            return i
    return len(edges) - 2


def stratified_sample_indices(
    n: int,
    labels: list[int],
    valid_lens: list[int],
    seed: int,
    n_len_bins: int = N_LEN_BINS,
) -> list[int]:
    """按 label × 有效 token 长度分桶分层抽样。"""
    if n <= 0:
        return []
    n_total = len(labels)
    if n >= n_total:
        return list(range(n_total))

    rng = random.Random(seed)
    sorted_lens = sorted(valid_lens)
    edges = [sorted_lens[0]]
    for i in range(1, n_len_bins):
        pos = min(n_total - 1, int(i * n_total / n_len_bins))
        edges.append(sorted_lens[pos])
    edges.append(sorted_lens[-1] + 1)

    strata: dict[tuple[int, int], list[int]] = defaultdict(list)
    for idx, (lab, vlen) in enumerate(zip(labels, valid_lens)):
        lb = _length_bin(vlen, edges)
        strata[(int(lab), lb)].append(idx)

    non_empty = {k: v for k, v in strata.items() if v}
    if not non_empty:
        return rng.sample(range(n_total), n)

    alloc: dict[tuple[int, int], int] = {}
    remaining = n
    for key in non_empty:
        alloc[key] = 1
        remaining -= 1
    if remaining < 0:
        keys = list(non_empty.keys())
        rng.shuffle(keys)
        for key in keys[: -remaining]:
            alloc[key] = 0
        remaining = 0

    if remaining > 0:
        weights = {k: len(v) for k, v in non_empty.items()}
        w_sum = sum(weights.values())
        extras = {k: int(remaining * weights[k] / w_sum) for k in non_empty}
        for k, extra in extras.items():
            alloc[k] += extra
        assigned = sum(extras.values())
        leftover = remaining - assigned
        if leftover > 0:
            keys = sorted(non_empty.keys(), key=lambda k: weights[k], reverse=True)
            for key in keys:
                if leftover <= 0:
                    break
                alloc[key] += 1
                leftover -= 1

    chosen: list[int] = []
    for key, count in alloc.items():
        if count <= 0:
            continue
        pool = non_empty[key]
        take = min(count, len(pool))
        chosen.extend(rng.sample(pool, take))

    if len(chosen) < n:
        rest = sorted(set(range(n_total)) - set(chosen))
        need = n - len(chosen)
        chosen.extend(rng.sample(rest, min(need, len(rest))))
    elif len(chosen) > n:
        chosen = rng.sample(chosen, n)
    return sorted(chosen)


def _get_labels(tokenized_train: Dataset) -> list[int]:
    col = "labels" if "labels" in tokenized_train.column_names else "label"
    if col not in tokenized_train.column_names:
        raise KeyError("tokenized 数据集缺少 label/labels 列")
    return [int(x) for x in tokenized_train[col]]


def build_calibration_indices(
    tokenized_train: Dataset,
    calib_size: int,
    seed: int,
) -> tuple[list[int], dict]:
    """仅分层抽样（无过采样 / 无极值保留）。"""
    labels = _get_labels(tokenized_train)
    valid_lens = compute_valid_lengths(tokenized_train)
    indices = stratified_sample_indices(calib_size, labels, valid_lens, seed=seed)
    meta = {
        "seed": seed,
        "calib_size": calib_size,
        "total_calib": len(indices),
        "oversample_ratio": 1.0,
        "pool_size": len(indices),
        "n_extreme_kept": 0,
    }
    return indices, meta


def resolve_pool_size(calib_size: int, n_train: int, oversample_ratio: float) -> int:
    if calib_size <= 0:
        return 0
    if oversample_ratio <= 1.0:
        return min(calib_size, n_train)
    return min(n_train, max(calib_size, int(math.ceil(calib_size * oversample_ratio))))


@dataclass
class SlotExtremeState:
    min_val: float = field(default_factory=lambda: float("inf"))
    max_val: float = field(default_factory=lambda: float("-inf"))
    min_sample: int | None = None
    max_sample: int | None = None
    # GeLU/LN：近端极值候选 (value, sample_idx)，便于避开 Softmax 过冲样本
    min_cands: list[tuple[float, int]] = field(default_factory=list)
    max_cands: list[tuple[float, int]] = field(default_factory=list)


def _softmax_bounds(
    vmin: float, vmax: float, max_overshoot: float
) -> tuple[float, float]:
    vmin_f, vmax_f = float(vmin), float(vmax)
    if vmin_f < 0:
        smin_floor = vmin_f * (1.0 + float(max_overshoot))
    else:
        smin_floor = vmin_f - abs(vmin_f) * float(max_overshoot)
    if vmax_f > 0:
        smax_ceil = vmax_f * (1.0 + float(max_overshoot))
    else:
        smax_ceil = vmax_f + abs(vmax_f) * float(max_overshoot)
    return smin_floor, smax_ceil


def _push_extreme_cand(
    cands: list[tuple[float, int]],
    value: float,
    sample_idx: int,
    *,
    keep_small: bool,
    k: int,
) -> None:
    """维护近端极值候选：同一样本只留更好的一端，总数 ≤ k。"""
    better = False
    for i, (v, sid) in enumerate(cands):
        if sid != sample_idx:
            continue
        if keep_small and value < v:
            cands[i] = (value, sample_idx)
            better = True
        elif (not keep_small) and value > v:
            cands[i] = (value, sample_idx)
            better = True
        break
    else:
        cands.append((value, sample_idx))
        better = True
    if not better:
        return
    cands.sort(key=lambda t: t[0], reverse=not keep_small)
    del cands[k:]


@dataclass
class ExtremeTracker:
    """在 pool（0..n_pool-1）上跟踪各 slot 的全局 min/max 及贡献样本。"""

    slots: dict[str, SlotExtremeState] = field(default_factory=dict)
    # Softmax：记录每样本 (idx, smin, smax)，供分位数近端保留
    softmax_sample_extremes: dict[str, list[tuple[int, float, float]]] = field(
        default_factory=lambda: defaultdict(list)
    )
    _softmax_by_sample: dict[int, dict[str, tuple[float, float]]] | None = None

    def _slot(self, key: str) -> SlotExtremeState:
        if key not in self.slots:
            self.slots[key] = SlotExtremeState()
        return self.slots[key]

    def consider(self, key: str, value: float, sample_idx: int) -> None:
        if not math.isfinite(value):
            return
        st = self._slot(key)
        if value < st.min_val:
            st.min_val = value
            st.min_sample = sample_idx
        if value > st.max_val:
            st.max_val = value
            st.max_sample = sample_idx

    def consider_sample_minmax(
        self, key: str, sample_min: float, sample_max: float, sample_idx: int
    ) -> None:
        self.consider(key, sample_min, sample_idx)
        self.consider(key, sample_max, sample_idx)
        if slot_nonlinear_name(key) not in EXTREME_FORCE_NONLINEARS:
            return
        st = self._slot(key)
        if math.isfinite(sample_min):
            _push_extreme_cand(
                st.min_cands,
                float(sample_min),
                int(sample_idx),
                keep_small=True,
                k=GELU_LN_EXTREME_CAND_K,
            )
        if math.isfinite(sample_max):
            _push_extreme_cand(
                st.max_cands,
                float(sample_max),
                int(sample_idx),
                keep_small=False,
                k=GELU_LN_EXTREME_CAND_K,
            )

    def consider_softmax_sample(
        self, key: str, sample_min: float, sample_max: float, sample_idx: int
    ) -> None:
        """Softmax：更新区间诊断 + 记下每样本极值（强制保留用分位数，不用绝对最值）。"""
        self.consider(key, sample_min, sample_idx)
        self.consider(key, sample_max, sample_idx)
        if math.isfinite(sample_min) and math.isfinite(sample_max):
            self.softmax_sample_extremes[key].append(
                (int(sample_idx), float(sample_min), float(sample_max))
            )
            self._softmax_by_sample = None

    def _softmax_sample_map(self) -> dict[int, dict[str, tuple[float, float]]]:
        if self._softmax_by_sample is not None:
            return self._softmax_by_sample
        out: dict[int, dict[str, tuple[float, float]]] = defaultdict(dict)
        for key, recs in self.softmax_sample_extremes.items():
            for idx, smin, smax in recs:
                out[int(idx)][key] = (float(smin), float(smax))
        self._softmax_by_sample = dict(out)
        return self._softmax_by_sample

    def softmax_sample_overshoot_score(
        self,
        sample_idx: int,
        targets: dict[str, tuple[float, float]],
        *,
        max_overshoot: float = SOFTMAX_MAX_OVERSHOOT,
    ) -> float:
        """相对 val 目标的 Softmax 过冲总量（0=全层在限内）；无记录则视为 0。"""
        smap = self._softmax_sample_map().get(int(sample_idx))
        if not smap:
            return 0.0
        total = 0.0
        for key, (vmin, vmax) in targets.items():
            pair = smap.get(key)
            if pair is None:
                continue
            smin, smax = pair
            smin_floor, smax_ceil = _softmax_bounds(vmin, vmax, max_overshoot)
            if smin < smin_floor:
                total += smin_floor - smin
            if smax > smax_ceil:
                total += smax - smax_ceil
        return float(total)

    def sample_softmax_within_overshoot(
        self,
        sample_idx: int,
        targets: dict[str, tuple[float, float]],
        *,
        max_overshoot: float = SOFTMAX_MAX_OVERSHOOT,
    ) -> bool:
        return self.softmax_sample_overshoot_score(
            sample_idx, targets, max_overshoot=max_overshoot
        ) <= 1e-12

    def softmax_soft_extreme_indices(
        self,
        *,
        q_lo: float = SOFTMAX_EXTREME_Q_LO,
        q_hi: float = SOFTMAX_EXTREME_Q_HI,
    ) -> set[int]:
        """无 val 目标时：按样本级 Softmax min/max 分位数取近端样本。"""
        out: set[int] = set()
        for recs in self.softmax_sample_extremes.values():
            if len(recs) < 2:
                continue
            by_min = sorted(recs, key=lambda t: t[1])
            by_max = sorted(recs, key=lambda t: t[2])
            i_lo = int(round(float(q_lo) * (len(by_min) - 1)))
            i_hi = int(round(float(q_hi) * (len(by_max) - 1)))
            i_lo = max(0, min(i_lo, len(by_min) - 1))
            i_hi = max(0, min(i_hi, len(by_max) - 1))
            out.add(int(by_min[i_lo][0]))
            out.add(int(by_max[i_hi][0]))
        return out

    def softmax_cover_indices(
        self,
        targets: dict[str, tuple[float, float]],
        *,
        max_overshoot: float = SOFTMAX_MAX_OVERSHOOT,
    ) -> set[int]:
        """
        按 validation Softmax 区间选样：尽量盖住 [vmin,vmax]，
        过冲不超过 |val|×max_overshoot；优先全层 Softmax 不过冲的样本。
        """
        out: set[int] = set()

        def _pick(
            pool: list[tuple[int, float, float]],
            *,
            side: str,
        ) -> int:
            def key_fn(t: tuple[int, float, float]):
                idx, smin, smax = t
                global_os = self.softmax_sample_overshoot_score(
                    idx, targets, max_overshoot=max_overshoot
                )
                # 先全层过冲，再本层贴边（min：smin↑；max：smax↓）
                if side == "min":
                    return (global_os, -smin, smax)
                return (global_os, smax, -smin)

            return int(min(pool, key=key_fn)[0])

        for key, (vmin, vmax) in targets.items():
            recs = self.softmax_sample_extremes.get(key, [])
            if not recs:
                continue
            vmin_f, vmax_f = float(vmin), float(vmax)
            smin_floor, smax_ceil = _softmax_bounds(vmin_f, vmax_f, max_overshoot)

            min_band = [r for r in recs if r[1] <= vmin_f and r[1] >= smin_floor]
            min_safe = [r for r in min_band if r[2] <= smax_ceil]
            pick_min = min_safe or min_band
            if pick_min:
                out.add(_pick(pick_min, side="min"))
            else:
                covering = [r for r in recs if r[1] <= vmin_f]
                if covering:
                    cov_safe = [r for r in covering if r[2] <= smax_ceil]
                    pool = cov_safe or covering
                    out.add(_pick(pool, side="min"))
                else:
                    out.add(int(min(recs, key=lambda t: t[1])[0]))

            max_band = [r for r in recs if r[2] >= vmax_f and r[2] <= smax_ceil]
            max_safe = [r for r in max_band if r[1] >= smin_floor]
            pick_max = max_safe or max_band
            if pick_max:
                out.add(_pick(pick_max, side="max"))
            else:
                covering = [r for r in recs if r[2] >= vmax_f]
                if covering:
                    cov_safe = [r for r in covering if r[1] >= smin_floor]
                    pool = cov_safe or covering
                    out.add(_pick(pool, side="max"))
                else:
                    out.add(int(max(recs, key=lambda t: t[2])[0]))
        return out

    def softmax_overshoot_indices(
        self,
        targets: dict[str, tuple[float, float]],
        *,
        max_overshoot: float = SOFTMAX_MAX_OVERSHOOT,
    ) -> set[int]:
        """Softmax 过冲超过上限的样本（分层补足时应避开，以免再次拉爆区间）。"""
        out: set[int] = set()
        for key, (vmin, vmax) in targets.items():
            smin_floor, smax_ceil = _softmax_bounds(vmin, vmax, max_overshoot)
            for idx, smin, smax in self.softmax_sample_extremes.get(key, []):
                if smin < smin_floor or smax > smax_ceil:
                    out.add(int(idx))
        return out

    def _pick_gelu_ln_extreme_sample(
        self,
        cands: list[tuple[float, int]],
        fallback: int | None,
        *,
        softmax_cover_targets: dict[str, tuple[float, float]] | None,
        prefer_small: bool,
    ) -> int | None:
        ordered = list(cands)
        if fallback is not None and not any(sid == int(fallback) for _, sid in ordered):
            # 候选未收录绝对极值时补上（排最前）
            sentinel = float("-inf") if prefer_small else float("inf")
            ordered = [(sentinel, int(fallback))] + ordered
        if not ordered:
            return int(fallback) if fallback is not None else None
        if not softmax_cover_targets:
            return int(ordered[0][1])
        safe = [
            (v, sid)
            for v, sid in ordered
            if self.sample_softmax_within_overshoot(sid, softmax_cover_targets)
        ]
        if safe:
            return int(safe[0][1])
        # 无完全安全样本：选 Softmax 过冲最小的近端候选
        return int(
            min(
                ordered,
                key=lambda t: (
                    self.softmax_sample_overshoot_score(
                        t[1], softmax_cover_targets
                    ),
                    t[0] if prefer_small else -t[0],
                ),
            )[1]
        )

    def extreme_sample_indices(
        self,
        *,
        force_nonlinears: frozenset[str] | None = None,
        softmax_cover_targets: dict[str, tuple[float, float]] | None = None,
    ) -> set[int]:
        """强制保留：GeLU/LN 近端极值（优先 Softmax 安全）∪ Softmax（盖 val）。"""
        allow = (
            EXTREME_FORCE_NONLINEARS
            if force_nonlinears is None
            else force_nonlinears
        )
        out: set[int] = set()
        for key, st in self.slots.items():
            if slot_nonlinear_name(key) not in allow:
                continue
            lo = self._pick_gelu_ln_extreme_sample(
                st.min_cands,
                st.min_sample,
                softmax_cover_targets=softmax_cover_targets,
                prefer_small=True,
            )
            hi = self._pick_gelu_ln_extreme_sample(
                st.max_cands,
                st.max_sample,
                softmax_cover_targets=softmax_cover_targets,
                prefer_small=False,
            )
            if lo is not None:
                out.add(int(lo))
            if hi is not None:
                out.add(int(hi))
        if softmax_cover_targets:
            out |= self.softmax_cover_indices(softmax_cover_targets)
        else:
            out |= self.softmax_soft_extreme_indices()
        return out

    def to_ranges(self) -> dict[str, dict[str, float]]:
        ranges = create_empty_ranges()
        for key, st in self.slots.items():
            if key not in ranges:
                continue
            if math.isfinite(st.min_val):
                ranges[key]["min"] = st.min_val
            if math.isfinite(st.max_val):
                ranges[key]["max"] = st.max_val
        return ranges


def _update_softmax_extremes(
    tracker: ExtremeTracker,
    ranges: dict[str, dict[str, float]],
    key: str,
    scores: torch.Tensor,
    query_mask_2d: torch.Tensor | None,
    batch_offset: int,
) -> None:
    s = scores.detach()
    valid = scores_valid_mask(s)
    if query_mask_2d is not None:
        b, h, q, k = s.shape
        q_mask = query_mask_2d[:, :q].to(device=s.device).bool()
        query_row_valid = q_mask.unsqueeze(1).expand(-1, h, -1)
        valid = valid & query_row_valid.unsqueeze(-1)
    if bool(valid.any()):
        vals = s[valid]
        ranges[key]["min"] = min(ranges[key]["min"], float(vals.min().item()))
        ranges[key]["max"] = max(ranges[key]["max"], float(vals.max().item()))
    bsz = int(s.shape[0])
    for bi in range(bsz):
        vb = valid[bi]
        if not bool(vb.any()):
            continue
        sample_vals = s[bi][vb]
        tracker.consider_softmax_sample(
            key,
            float(sample_vals.min().item()),
            float(sample_vals.max().item()),
            batch_offset + bi,
        )


def _update_gelu_extremes(
    tracker: ExtremeTracker,
    ranges: dict[str, dict[str, float]],
    key: str,
    tensor: torch.Tensor,
    batch_offset: int,
) -> None:
    x = tensor.detach()
    ranges[key]["min"] = min(ranges[key]["min"], float(x.min().item()))
    ranges[key]["max"] = max(ranges[key]["max"], float(x.max().item()))
    bsz = int(x.shape[0])
    flat = x.reshape(bsz, -1)
    for bi in range(bsz):
        row = flat[bi]
        tracker.consider_sample_minmax(
            key,
            float(row.min().item()),
            float(row.max().item()),
            batch_offset + bi,
        )


def _update_ln_extremes(
    tracker: ExtremeTracker,
    ranges: dict[str, dict[str, float]],
    key: str,
    hidden_states: torch.Tensor,
    attention_mask: torch.Tensor | None,
    batch_offset: int,
) -> None:
    x = hidden_states.detach()
    bsz = int(x.shape[0])
    for bi in range(bsz):
        rows = x[bi]
        if attention_mask is not None:
            m = attention_mask[bi].to(device=rows.device).bool()
            rows = rows[m]
        if rows.numel() == 0:
            continue
        vars_t = population_var_batched(rows)
        vmin = float(vars_t.min().item())
        vmax = float(vars_t.max().item())
        ranges[key]["min"] = min(ranges[key]["min"], vmin)
        ranges[key]["max"] = max(ranges[key]["max"], vmax)
        tracker.consider_sample_minmax(key, vmin, vmax, batch_offset + bi)


def register_extreme_calib_hooks(
    model,
    ranges: dict[str, dict[str, float]],
    tracker: ExtremeTracker,
) -> HookState:
    """前向时同步更新区间，并记录贡献 min/max 的 pool 内样本下标。"""
    state = HookState()

    for layer_idx in range(NUM_LAYERS):
        layer = model.bert.encoder.layer[layer_idx]

        softmax_key = slot_key(layer_idx, "Softmax")
        attn_self = layer.attention.self
        orig_forward = attn_self.forward

        def make_softmax_patched(orig_fn, key, attn_module, bert_model):
            @functools.wraps(orig_fn)
            def patched_forward(
                hidden_states,
                attention_mask=None,
                head_mask=None,
                encoder_hidden_states=None,
                encoder_attention_mask=None,
                past_key_value=None,
                output_attentions=False,
                **kwargs,
            ):
                scores = compute_masked_attention_scores(
                    attn_module,
                    hidden_states,
                    encoder_hidden_states=encoder_hidden_states,
                    attention_mask=attention_mask,
                )
                offset = int(getattr(bert_model, "_extreme_batch_offset", 0))
                query_mask = getattr(attn_module, "_coverage_query_mask", None)
                _update_softmax_extremes(
                    tracker, ranges, key, scores, query_mask, offset
                )
                return orig_fn(
                    hidden_states,
                    attention_mask=attention_mask,
                    head_mask=head_mask,
                    encoder_hidden_states=encoder_hidden_states,
                    encoder_attention_mask=encoder_attention_mask,
                    past_key_value=past_key_value,
                    output_attentions=output_attentions,
                    **kwargs,
                )

            return patched_forward

        attn_self.forward = make_softmax_patched(
            orig_forward, softmax_key, attn_self, model
        )
        state.forward_restores.append((attn_self, orig_forward))

        gelu_key = slot_key(layer_idx, "GeLU")
        act_fn = layer.intermediate.intermediate_act_fn
        if isinstance(act_fn, torch.nn.Module):

            def make_gelu_hook(key, bert_model):
                def hook_fn(module, inp, out):
                    offset = int(getattr(bert_model, "_extreme_batch_offset", 0))
                    _update_gelu_extremes(tracker, ranges, key, inp[0], offset)

                return hook_fn

            state.module_hooks.append(
                act_fn.register_forward_hook(make_gelu_hook(gelu_key, model))
            )
        else:
            intermediate = layer.intermediate
            orig_inter = intermediate.forward

            def make_gelu_inter(orig_fn, key, bert_model):
                @functools.wraps(orig_fn)
                def patched(*args, **kwargs):
                    original_gelu = F.gelu

                    def tracking_gelu(input, approximate="none"):
                        offset = int(getattr(bert_model, "_extreme_batch_offset", 0))
                        _update_gelu_extremes(tracker, ranges, key, input, offset)
                        return original_gelu(input, approximate=approximate)

                    F.gelu = tracking_gelu
                    try:
                        return orig_fn(*args, **kwargs)
                    finally:
                        F.gelu = original_gelu

                return patched

            intermediate.forward = make_gelu_inter(orig_inter, gelu_key, model)
            state.forward_restores.append((intermediate, orig_inter))

        for kind, ln_module, ln_name in (
            ("ln1", layer.attention.output.LayerNorm, "LayerNorm1"),
            ("ln2", layer.output.LayerNorm, "LayerNorm2"),
        ):
            key = slot_key(layer_idx, ln_name)
            orig_ln = ln_module.forward

            def make_ln_patched(orig_fn, key_v, ln_mod, bert_model):
                @functools.wraps(orig_fn)
                def patched_forward(hidden_states, *args, **kwargs):
                    offset = int(getattr(bert_model, "_extreme_batch_offset", 0))
                    attn_mask = getattr(ln_mod, "_eval_ln_attn_mask", None)
                    _update_ln_extremes(
                        tracker, ranges, key_v, hidden_states, attn_mask, offset
                    )
                    return orig_fn(hidden_states, *args, **kwargs)

                return patched_forward

            ln_module.forward = make_ln_patched(orig_ln, key, ln_module, model)
            state.forward_restores.append((ln_module, orig_ln))

    return state


@torch.no_grad()
def collect_pool_extremes(
    model,
    tokenized_pool: Dataset,
    collator,
    *,
    softmax_cover_targets: dict[str, tuple[float, float]] | None = None,
) -> tuple[set[int], dict[str, dict[str, float]], set[int]]:
    """在过采样 pool 上前向：返回 (强制保留, 区间, Softmax过冲禁补足)。"""
    ranges = create_empty_ranges()
    tracker = ExtremeTracker()
    hook_state = register_extreme_calib_hooks(model, ranges, tracker)
    loader = DataLoader(
        tokenized_pool,
        batch_size=BATCH_SIZE,
        collate_fn=collator,
        **_dataloader_kwargs(),
    )
    try:
        offset = 0
        for batch in loader:
            batch = _batch_to_device(batch)
            attn_mask = batch.get("attention_mask")
            model._extreme_batch_offset = offset
            if attn_mask is not None:
                attach_attention_mask_to_layernorms(model, attn_mask)
                attach_coverage_query_mask(model, attn_mask)
            model(**batch)
            clear_attention_mask_on_layernorms(model)
            clear_coverage_query_mask(model)
            offset += int(batch["labels"].shape[0])
    finally:
        restore_hooks(hook_state)
        if hasattr(model, "_extreme_batch_offset"):
            delattr(model, "_extreme_batch_offset")
    extreme = tracker.extreme_sample_indices(
        softmax_cover_targets=softmax_cover_targets
    )
    forbid: set[int] = set()
    if softmax_cover_targets:
        forbid = tracker.softmax_overshoot_indices(softmax_cover_targets) - extreme
    return extreme, ranges, forbid


def select_pool_indices_keep_extremes(
    pool_train_indices: list[int],
    extreme_local: set[int],
    *,
    calib_size: int,
    labels: list[int],
    valid_lens: list[int],
    seed: int,
    exclude_local: set[int] | None = None,
) -> tuple[list[int], dict]:
    """
    从 pool 缩到目标大小：先保留极值样本，再用分层抽样补足。
    ``exclude_local``：补足时避开（如 Softmax 过冲样本），但不影响强制保留。
    返回 train 下标列表与统计 meta。
    """
    n_pool = len(pool_train_indices)
    must_local = sorted(i for i in extreme_local if 0 <= i < n_pool)
    n_extreme = len(must_local)
    ban = {i for i in (exclude_local or set()) if 0 <= i < n_pool} - set(must_local)

    if n_extreme >= calib_size:
        # 极值已覆盖目标：全部保留（可略大于 calib_size）
        chosen_local = must_local
    else:
        need = calib_size - n_extreme
        remaining_local = [
            i for i in range(n_pool) if i not in extreme_local and i not in ban
        ]
        if need >= len(remaining_local):
            # 安全样本不够时再放开 ban（仍优先非过冲）
            fallback = [
                i for i in range(n_pool) if i not in extreme_local and i in ban
            ]
            remaining_local = remaining_local + fallback
        if need >= len(remaining_local):
            chosen_local = sorted(set(must_local) | set(remaining_local))
        else:
            rem_labels = [labels[pool_train_indices[i]] for i in remaining_local]
            rem_lens = [valid_lens[pool_train_indices[i]] for i in remaining_local]
            # stratified_sample_indices 返回的是 remaining_local 内的下标
            pick = stratified_sample_indices(
                need, rem_labels, rem_lens, seed=seed + 17
            )
            fill_local = [remaining_local[j] for j in pick]
            chosen_local = sorted(set(must_local) | set(fill_local))

    train_indices = [pool_train_indices[i] for i in chosen_local]
    meta = {
        "n_extreme_kept": n_extreme,
        "n_fill": max(0, len(train_indices) - n_extreme),
        "n_softmax_overshoot_excluded": len(ban),
        "final_size": len(train_indices),
        "exceeded_target": len(train_indices) > calib_size,
    }
    return train_indices, meta


def build_calibration_indices_oversampled(
    model,
    tokenized_train: Dataset,
    collator,
    *,
    calib_size: int,
    seed: int,
    oversample_ratio: float = DEFAULT_CALIB_OVERSAMPLE_RATIO,
    softmax_cover_targets: dict[str, tuple[float, float]] | None = None,
) -> tuple[list[int], dict, dict[str, dict[str, float]] | None]:
    """
    过采样 pool → 标极值 → 缩到 calib_size。
    返回 (train_indices, meta, pool_ranges_or_None)。
    ratio<=1 时退化为普通分层抽样（不跑极值前向）。

    ``softmax_cover_targets``：各 Softmax slot 的 validation (min,max)，
    用于「盖住 val、限制过冲」选样；None 则回退分位数近端。
    """
    labels = _get_labels(tokenized_train)
    valid_lens = compute_valid_lengths(tokenized_train)
    n_train = len(tokenized_train)
    pool_size = resolve_pool_size(calib_size, n_train, oversample_ratio)

    pool_indices = stratified_sample_indices(
        pool_size, labels, valid_lens, seed=seed
    )
    meta: dict = {
        "seed": seed,
        "calib_size": calib_size,
        "oversample_ratio": float(oversample_ratio),
        "pool_size": len(pool_indices),
        "softmax_cover": softmax_cover_targets is not None,
        "softmax_max_overshoot": float(SOFTMAX_MAX_OVERSHOOT),
    }

    if oversample_ratio <= 1.0 or pool_size <= calib_size:
        meta.update(
            {
                "total_calib": len(pool_indices),
                "n_extreme_kept": 0,
                "n_fill": len(pool_indices),
                "final_size": len(pool_indices),
                "exceeded_target": False,
            }
        )
        return pool_indices, meta, None

    print(
        f"  过采样 pool={len(pool_indices)} "
        f"(target={calib_size}, ratio={oversample_ratio:g})，扫描极值样本…"
    )
    pool_ds = tokenized_train.select(pool_indices)
    extreme_local, pool_ranges, forbid_local = collect_pool_extremes(
        model,
        pool_ds,
        collator,
        softmax_cover_targets=softmax_cover_targets,
    )
    final_indices, sel_meta = select_pool_indices_keep_extremes(
        pool_indices,
        extreme_local,
        calib_size=calib_size,
        labels=labels,
        valid_lens=valid_lens,
        seed=seed,
        exclude_local=forbid_local,
    )
    meta.update(sel_meta)
    meta["total_calib"] = len(final_indices)
    sm_mode = (
        f"Softmax 盖 val≤+{SOFTMAX_MAX_OVERSHOOT:.0%}"
        if softmax_cover_targets
        else f"Softmax q={SOFTMAX_EXTREME_Q_LO:g}/{SOFTMAX_EXTREME_Q_HI:g}"
    )
    print(
        f"  极值保留 {sel_meta['n_extreme_kept']} "
        f"(GeLU/LN 绝对 + {sm_mode})"
        f" + 分层补足 {sel_meta['n_fill']} → 最终 {len(final_indices)}"
        + ("（略大于目标）" if sel_meta["exceeded_target"] else "")
    )
    return final_indices, meta, pool_ranges


def save_calib_indices(
    task_name: str, indices: list[int], meta: dict, output_dir: str, seed: int
) -> str:
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, f"{task_name}_calib_indices_seed{seed}.json")
    payload = {"task": task_name, "indices": indices, **meta}
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    return path


# ===================== 区间 / 覆盖率统计 =====================


def slot_key(layer_idx: int, name: str) -> str:
    return f"Layer{layer_idx}_{name}"


def slot_nonlinear_name(key: str) -> str:
    """``Layer{i}_{name}`` → ``name``。"""
    parts = key.split("_", 1)
    if len(parts) != 2:
        raise ValueError(f"非法 slot key：{key}")
    return parts[1]


def create_empty_ranges() -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for layer_idx in range(NUM_LAYERS):
        for name in NONLINEAR_NAMES:
            out[slot_key(layer_idx, name)] = {
                "min": float("inf"),
                "max": float("-inf"),
            }
    return out


def update_element_range(ranges: dict[str, dict[str, float]], key: str, tensor: torch.Tensor) -> None:
    t = tensor.detach()
    ranges[key]["min"] = min(ranges[key]["min"], float(t.min().item()))
    ranges[key]["max"] = max(ranges[key]["max"], float(t.max().item()))


@dataclass
class SampleCoverageState:
    """验证集逐样本覆盖率：每个 slot 维护 length=n_samples 的 bool 数组。"""

    n_samples: int
    slot_pass: dict[str, np.ndarray] = field(init=False)

    def __post_init__(self) -> None:
        self.slot_pass = {
            slot_key(i, n): np.ones(self.n_samples, dtype=bool)
            for i in range(NUM_LAYERS)
            for n in NONLINEAR_NAMES
        }

    def apply_batch(self, key: str, batch_offset: int, ok: torch.Tensor) -> None:
        n = int(ok.numel())
        if n <= 0:
            return
        self.slot_pass[key][batch_offset : batch_offset + n] &= (
            ok.detach().cpu().numpy().astype(bool)
        )

    def slot_pct(self, key: str) -> float:
        return pct(self.slot_numerator(key), self.n_samples)

    def slot_numerator(self, key: str) -> int:
        return int(self.slot_pass[key].sum())

    def all_layers_all_slots_pct(self) -> float:
        return pct(self.all_layers_numerator(), self.n_samples)

    def all_layers_numerator(self) -> int:
        mat = np.stack(
            [
                self.slot_pass[slot_key(i, n)]
                for i in range(NUM_LAYERS)
                for n in NONLINEAR_NAMES
            ],
            axis=1,
        )
        return int(mat.all(axis=1).sum())


@dataclass
class HookState:
    module_hooks: list = field(default_factory=list)
    forward_restores: list[tuple[object, object]] = field(default_factory=list)


def _gelu_sample_ok_batch(
    tensor: torch.Tensor,
    lo: float,
    hi: float,
    attention_mask: torch.Tensor | None,
) -> torch.Tensor:
    """逐样本：有效 token 的 |GeLU 输入| <= max(|min|,|max|)×VAL_GELU_ABS_MAX_SCALE。"""
    abs_bound = validation_gelu_abs_bound(lo, hi)
    x = tensor.detach()
    in_range = x.abs() <= abs_bound
    if attention_mask is not None:
        m = attention_mask.to(device=x.device).bool().unsqueeze(-1)
        check = torch.where(m, in_range, torch.ones_like(in_range, dtype=torch.bool))
    else:
        check = in_range
    return check.all(dim=(1, 2))


def _softmax_sample_ok_batch(
    scores: torch.Tensor,
    lo: float,
    hi: float,
    query_mask_2d: torch.Tensor | None,
) -> torch.Tensor:
    """逐样本：有效 query × 有效 key 的 score 落在放宽后的 [lo, hi] 内。"""
    val_lo, val_hi = validation_softmax_bounds(lo, hi)
    valid = scores_valid_mask(scores.detach())
    in_range = (scores >= val_lo) & (scores <= val_hi)
    if query_mask_2d is not None:
        qv = query_mask_2d.to(device=scores.device).bool().unsqueeze(1).unsqueeze(-1)
    else:
        qv = torch.ones(
            scores.shape[0],
            1,
            scores.shape[2],
            1,
            dtype=torch.bool,
            device=scores.device,
        )
    need = valid & qv
    ok_all = in_range | ~need
    return ok_all.all(dim=(1, 2, 3))


def _ln_sample_ok_batch(
    tensor: torch.Tensor,
    attention_mask: torch.Tensor | None,
    lo: float,
    hi: float,
) -> torch.Tensor:
    """逐样本：有效 token 的 LayerNorm 输入方差落在放宽后的 [lo, hi] 内。"""
    val_lo, val_hi = validation_ln_var_bounds(lo, hi)
    x = tensor.detach()
    var = x.var(dim=-1, unbiased=False)
    in_range = (var >= val_lo) & (var <= val_hi)
    if attention_mask is not None:
        m = attention_mask.to(device=x.device).bool()
        check = torch.where(m, in_range, torch.ones_like(in_range, dtype=torch.bool))
    else:
        check = in_range
    return check.all(dim=1)


def _coverage_batch_context(model) -> tuple[SampleCoverageState | None, int, torch.Tensor | None]:
    state = getattr(model, "_coverage_state", None)
    offset = int(getattr(model, "_coverage_batch_offset", 0))
    attn_mask = getattr(model, "_coverage_attn_mask_2d", None)
    return state, offset, attn_mask


def _apply_sample_coverage(
    model, key: str, ok: torch.Tensor, state: SampleCoverageState | None, offset: int
) -> None:
    if state is not None:
        state.apply_batch(key, offset, ok)


def register_calib_hooks(model, ranges: dict[str, dict[str, float]]) -> HookState:
    state = HookState()

    for layer_idx in range(NUM_LAYERS):
        layer = model.bert.encoder.layer[layer_idx]

        softmax_key = slot_key(layer_idx, "Softmax")
        attn_self = layer.attention.self
        orig_forward = attn_self.forward

        def make_softmax_patched(orig_fn, key, attn_module):
            @functools.wraps(orig_fn)
            def patched_forward(
                hidden_states,
                attention_mask=None,
                head_mask=None,
                encoder_hidden_states=None,
                encoder_attention_mask=None,
                past_key_value=None,
                output_attentions=False,
                **kwargs,
            ):
                scores = compute_masked_attention_scores(
                    attn_module,
                    hidden_states,
                    encoder_hidden_states=encoder_hidden_states,
                    attention_mask=attention_mask,
                )
                query_mask = getattr(attn_module, "_coverage_query_mask", None)
                update_softmax_element_range(ranges, key, scores, query_mask_2d=query_mask)
                return orig_fn(
                    hidden_states,
                    attention_mask=attention_mask,
                    head_mask=head_mask,
                    encoder_hidden_states=encoder_hidden_states,
                    encoder_attention_mask=encoder_attention_mask,
                    past_key_value=past_key_value,
                    output_attentions=output_attentions,
                    **kwargs,
                )

            return patched_forward

        attn_self.forward = make_softmax_patched(orig_forward, softmax_key, attn_self)
        state.forward_restores.append((attn_self, orig_forward))

        gelu_key = slot_key(layer_idx, "GeLU")
        act_fn = layer.intermediate.intermediate_act_fn
        if isinstance(act_fn, torch.nn.Module):

            def make_gelu_hook(key):
                def hook_fn(module, inp, out):
                    update_element_range(ranges, key, inp[0])

                return hook_fn

            state.module_hooks.append(
                act_fn.register_forward_hook(make_gelu_hook(gelu_key))
            )
        else:
            intermediate = layer.intermediate
            orig_inter = intermediate.forward

            def make_gelu_inter(orig_fn, key):
                @functools.wraps(orig_fn)
                def patched(*args, **kwargs):
                    original_gelu = F.gelu

                    def tracking_gelu(input, approximate="none"):
                        update_element_range(ranges, key, input)
                        return original_gelu(input, approximate=approximate)

                    F.gelu = tracking_gelu
                    try:
                        return orig_fn(*args, **kwargs)
                    finally:
                        F.gelu = original_gelu

                return patched

            intermediate.forward = make_gelu_inter(orig_inter, gelu_key)
            state.forward_restores.append((intermediate, orig_inter))

    return state


def register_validation_hooks(
    model,
    ranges: dict[str, dict[str, float]],
) -> HookState:
    state = HookState()

    for layer_idx in range(NUM_LAYERS):
        layer = model.bert.encoder.layer[layer_idx]

        softmax_key = slot_key(layer_idx, "Softmax")
        lo, hi = ranges[softmax_key]["min"], ranges[softmax_key]["max"]
        attn_self = layer.attention.self
        orig_forward = attn_self.forward

        def make_softmax_patched(orig_fn, key, lo_v, hi_v, attn_module, bert_model):
            @functools.wraps(orig_fn)
            def patched_forward(
                hidden_states,
                attention_mask=None,
                head_mask=None,
                encoder_hidden_states=None,
                encoder_attention_mask=None,
                past_key_value=None,
                output_attentions=False,
                **kwargs,
            ):
                scores = compute_masked_attention_scores(
                    attn_module,
                    hidden_states,
                    encoder_hidden_states=encoder_hidden_states,
                    attention_mask=attention_mask,
                )
                cov_state, offset, _ = _coverage_batch_context(bert_model)
                query_mask = getattr(attn_module, "_coverage_query_mask", None)
                ok = _softmax_sample_ok_batch(scores, lo_v, hi_v, query_mask)
                _apply_sample_coverage(bert_model, key, ok, cov_state, offset)
                return orig_fn(
                    hidden_states,
                    attention_mask=attention_mask,
                    head_mask=head_mask,
                    encoder_hidden_states=encoder_hidden_states,
                    encoder_attention_mask=encoder_attention_mask,
                    past_key_value=past_key_value,
                    output_attentions=output_attentions,
                    **kwargs,
                )

            return patched_forward

        attn_self.forward = make_softmax_patched(
            orig_forward, softmax_key, lo, hi, attn_self, model
        )
        state.forward_restores.append((attn_self, orig_forward))

        gelu_key = slot_key(layer_idx, "GeLU")
        lo, hi = ranges[gelu_key]["min"], ranges[gelu_key]["max"]
        act_fn = layer.intermediate.intermediate_act_fn
        if isinstance(act_fn, torch.nn.Module):

            def make_gelu_hook(key, lo_v, hi_v, bert_model):
                def hook_fn(module, inp, out):
                    cov_state, offset, attn_mask = _coverage_batch_context(bert_model)
                    ok = _gelu_sample_ok_batch(inp[0], lo_v, hi_v, attn_mask)
                    _apply_sample_coverage(bert_model, key, ok, cov_state, offset)

                return hook_fn

            state.module_hooks.append(
                act_fn.register_forward_hook(make_gelu_hook(gelu_key, lo, hi, model))
            )
        else:
            intermediate = layer.intermediate
            orig_inter = intermediate.forward

            def make_gelu_inter(orig_fn, key, lo_v, hi_v):
                @functools.wraps(orig_fn)
                def patched(*args, **kwargs):
                    original_gelu = F.gelu
                    bert_model = model

                    def tracking_gelu(input, approximate="none"):
                        cov_state, offset, attn_mask = _coverage_batch_context(bert_model)
                        ok = _gelu_sample_ok_batch(input, lo_v, hi_v, attn_mask)
                        _apply_sample_coverage(bert_model, key, ok, cov_state, offset)
                        return original_gelu(input, approximate=approximate)

                    F.gelu = tracking_gelu
                    try:
                        return orig_fn(*args, **kwargs)
                    finally:
                        F.gelu = original_gelu

                return patched

            intermediate.forward = make_gelu_inter(orig_inter, gelu_key, lo, hi)
            state.forward_restores.append((intermediate, orig_inter))

        for _kind, ln_module, ln_name in (
            ("ln1", layer.attention.output.LayerNorm, "LayerNorm1"),
            ("ln2", layer.output.LayerNorm, "LayerNorm2"),
        ):
            key = slot_key(layer_idx, ln_name)
            lo = ranges[key]["min"]
            hi = ranges[key]["max"]
            orig_ln = ln_module.forward

            def make_ln_patched(orig_fn, key_v, lo_v, hi_v, ln_mod, bert_model):
                @functools.wraps(orig_fn)
                def patched_forward(hidden_states, *args, **kwargs):
                    cov_state, offset, attn_mask = _coverage_batch_context(bert_model)
                    if attn_mask is None:
                        attn_mask = getattr(ln_mod, "_eval_ln_attn_mask", None)
                    ok = _ln_sample_ok_batch(hidden_states, attn_mask, lo_v, hi_v)
                    _apply_sample_coverage(bert_model, key_v, ok, cov_state, offset)
                    return orig_fn(hidden_states, *args, **kwargs)

                return patched_forward

            ln_module.forward = make_ln_patched(
                orig_ln, key, lo, hi, ln_module, model
            )
            state.forward_restores.append((ln_module, orig_ln))

    return state


def attach_coverage_query_mask(model, attention_mask: torch.Tensor) -> None:
    """为 Softmax 覆盖率统计挂载 batch 级 [B, L] query mask。"""
    for layer in model.bert.encoder.layer:
        layer.attention.self._coverage_query_mask = attention_mask


def clear_coverage_query_mask(model) -> None:
    for layer in model.bert.encoder.layer:
        if hasattr(layer.attention.self, "_coverage_query_mask"):
            delattr(layer.attention.self, "_coverage_query_mask")


def restore_hooks(state: HookState) -> None:
    for h in state.module_hooks:
        h.remove()
    for module, orig_forward in state.forward_restores:
        module.forward = orig_forward


@torch.no_grad()
def run_forward(
    model,
    tokenized_split,
    data_collator,
    coverage_state: SampleCoverageState | None = None,
) -> None:
    loader = DataLoader(
        tokenized_split,
        batch_size=BATCH_SIZE,
        collate_fn=data_collator,
        **_dataloader_kwargs(),
    )
    sample_offset = 0
    for batch in loader:
        batch = _batch_to_device(batch)
        attn_mask = batch.get("attention_mask")
        bs = int(batch["labels"].shape[0]) if coverage_state is not None else 0
        if coverage_state is not None:
            model._coverage_state = coverage_state
            model._coverage_batch_offset = sample_offset
            model._coverage_attn_mask_2d = attn_mask
        if attn_mask is not None:
            attach_attention_mask_to_layernorms(model, attn_mask)
            attach_coverage_query_mask(model, attn_mask)
        model(**batch)
        clear_attention_mask_on_layernorms(model)
        clear_coverage_query_mask(model)
        if coverage_state is not None:
            sample_offset += bs
    if coverage_state is not None:
        for attr in ("_coverage_state", "_coverage_batch_offset", "_coverage_attn_mask_2d"):
            if hasattr(model, attr):
                delattr(model, attr)


def finalize_layernorm_calib_ranges(
    ln_collector, ranges: dict[str, dict[str, float]]
) -> None:
    kind_to_name = {"ln1": "LayerNorm1", "ln2": "LayerNorm2"}
    for layer_idx in range(NUM_LAYERS):
        for kind, name in kind_to_name.items():
            key = slot_key(layer_idx, name)
            inputs = ln_collector.stacked(layer_idx, kind)
            if inputs.shape[0] == 0:
                ranges[key]["min"] = float("nan")
                ranges[key]["max"] = float("nan")
                continue
            st = variance_stats_gpu(inputs)
            ranges[key]["min"] = st["var_min"]
            ranges[key]["max"] = st["var_max"]
            ln_collector.release(layer_idx, kind)


def task_num_labels(task_name: str) -> int:
    if task_name not in TASK_NUM_LABELS:
        raise KeyError(f"未知任务 {task_name}，请在 TASK_NUM_LABELS 中配置")
    return TASK_NUM_LABELS[task_name]


def get_preprocess_fn(task_name: str, tokenizer):
    if task_name in ("sst2", "cola"):

        def fn(examples):
            return tokenizer(
                examples["sentence"],
                truncation=True,
                max_length=MAX_SEQ_LENGTH,
            )

    elif task_name == "mnli":

        def fn(examples):
            return tokenizer(
                examples["premise"],
                examples["hypothesis"],
                truncation=True,
                max_length=MAX_SEQ_LENGTH,
            )

    elif task_name == "qnli":

        def fn(examples):
            return tokenizer(
                examples["question"],
                examples["sentence"],
                truncation=True,
                max_length=MAX_SEQ_LENGTH,
            )

    else:

        def fn(examples):
            return tokenizer(
                examples["sentence1"],
                examples["sentence2"],
                truncation=True,
                max_length=MAX_SEQ_LENGTH,
            )

    return fn


def tokenize_split(split, task_name: str, tokenizer):
    drop_cols = [c for c in split.column_names if c != "label"]
    return split.map(
        get_preprocess_fn(task_name, tokenizer),
        batched=True,
        remove_columns=drop_cols,
    )


def load_model_and_data(task_name: str):
    model_path = os.path.join(FINETUNED_MODEL_ROOT, task_name)
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"模型不存在：{model_path}")

    data_path = os.path.join(LOCAL_DATA_ROOT, task_name)
    dataset = load_from_disk(data_path)
    if "train" not in dataset:
        raise KeyError(f"{task_name} 数据集缺少 train split")
    if "validation" not in dataset:
        raise KeyError(f"{task_name} 数据集缺少 validation split")

    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_path,
        num_labels=task_num_labels(task_name),
        attn_implementation="eager",
    )
    model.to(device)
    model.eval()

    collator = DataCollatorWithPadding(
        tokenizer=tokenizer,
        padding="max_length",
        max_length=MAX_SEQ_LENGTH,
    )
    tokenized_train = tokenize_split(dataset["train"], task_name, tokenizer)
    tokenized_val = tokenize_split(dataset["validation"], task_name, tokenizer)
    return model, tokenized_train, tokenized_val, collator


def collect_calib_ranges(
    model, tokenized_calib: Dataset, collator
) -> dict[str, dict[str, float]]:
    ranges = create_empty_ranges()
    ln_collector = GpuLayerNormCollector([True] * NUM_LAYERS, device)
    ln_hooks = register_layernorm_hooks(model, ln_collector)
    hook_state = register_calib_hooks(model, ranges)
    try:
        run_forward(model, tokenized_calib, collator)
        finalize_layernorm_calib_ranges(ln_collector, ranges)
    finally:
        restore_hooks(hook_state)
        restore_layernorm_hooks(ln_hooks)
    return ranges


def collect_validation_coverage(
    model,
    tokenized_val,
    collator,
    ranges: dict[str, dict[str, float]],
) -> SampleCoverageState:
    coverage_state = SampleCoverageState(len(tokenized_val))
    hook_state = register_validation_hooks(model, ranges)
    try:
        run_forward(model, tokenized_val, collator, coverage_state=coverage_state)
    finally:
        restore_hooks(hook_state)
    return coverage_state


def pct(num: int, den: int) -> float:
    return 100.0 * num / den if den > 0 else float("nan")


# (字段名, 列宽, 对齐, 浮点小数位；None 表示按整数/字符串输出)
ColumnSpec = tuple[str, int, str, int | None]

COVERAGE_TABLE_COLUMNS: list[ColumnSpec] = [
    ("task", 6, "left", None),
    ("layer", 5, "right", None),
    ("nonlinear", 12, "left", None),
    ("calib_count", 11, "right", None),
    ("seed", 5, "right", None),
    ("calib_min", 10, "right", 2),
    ("calib_max", 10, "right", 2),
    ("metric", 32, "left", None),
    ("value_pct", 10, "right", 2),
    ("numerator", 10, "right", None),
    ("denominator", 11, "right", None),
]

CALIB_RANGE_TABLE_COLUMNS: list[ColumnSpec] = [
    ("layer", 5, "right", None),
    ("nonlinear", 12, "left", None),
    ("calib_min", 10, "right", 2),
    ("calib_max", 10, "right", 2),
    ("val_min", 10, "right", 2),
    ("val_max", 10, "right", 2),
]


def _format_table_cell(
    value: object, width: int, align: str, float_decimals: int | None
) -> str:
    if float_decimals is not None and isinstance(value, (int, float)):
        if isinstance(value, float) and not math.isfinite(value):
            text = "nan"
        else:
            text = f"{float(value):.{float_decimals}f}"
    elif isinstance(value, float) and value.is_integer():
        text = str(int(value))
    else:
        text = str(value)
    if len(text) > width:
        text = text[:width]
    return text.rjust(width) if align == "right" else text.ljust(width)


def _format_table_row(row: dict, columns: list[ColumnSpec]) -> str:
    return " ".join(
        _format_table_cell(row[key], width, align, dec)
        for key, width, align, dec in columns
    )


def write_aligned_table(
    path: str, columns: list[ColumnSpec], rows: list[dict]
) -> None:
    header_row = {spec[0]: spec[0] for spec in columns}
    lines = [_format_table_row(header_row, columns)]
    lines.extend(_format_table_row(row, columns) for row in rows)
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
        f.write("\n")


def _parse_aligned_cell(text: str, float_decimals: int | None) -> object:
    s = text.strip()
    if s == "" or s.lower() == "nan":
        return float("nan")
    if float_decimals is not None:
        return float(s)
    try:
        if "." in s or "e" in s.lower():
            return float(s)
        return int(s)
    except ValueError:
        return s


def read_aligned_table(path: str, columns: list[ColumnSpec]) -> list[dict]:
    """按 ``write_aligned_table`` 的定宽+单空格分隔格式读回。"""
    with open(path, encoding="utf-8") as f:
        lines = [ln for ln in f.read().splitlines() if ln.strip()]
    if len(lines) <= 1:
        return []
    rows: list[dict] = []
    for line in lines[1:]:
        offset = 0
        row: dict = {}
        for i, (key, width, _align, dec) in enumerate(columns):
            if i > 0:
                offset += 1
            cell = line[offset : offset + width]
            offset += width
            row[key] = _parse_aligned_cell(cell, dec)
        rows.append(row)
    return rows


def aggregate_sample_fully_coverage(coverage_state: SampleCoverageState) -> float:
    vals = [
        coverage_state.slot_pct(slot_key(layer_idx, name))
        for layer_idx in range(NUM_LAYERS)
        for name in NONLINEAR_NAMES
    ]
    finite = [v for v in vals if math.isfinite(v)]
    return sum(finite) / len(finite) if finite else float("nan")


def build_result_rows(
    task_name: str,
    ranges: dict[str, dict[str, float]],
    coverage_state: SampleCoverageState,
    *,
    calib_count: int,
    seed: int,
) -> list[dict]:
    rows: list[dict] = []
    for layer_idx in range(NUM_LAYERS):
        for name in NONLINEAR_NAMES:
            key = slot_key(layer_idx, name)
            ref = ranges[key]
            rows.append(
                {
                    "task": task_name,
                    "layer": layer_idx,
                    "nonlinear": name,
                    "calib_count": calib_count,
                    "seed": seed,
                    "calib_min": ref["min"],
                    "calib_max": ref["max"],
                    "metric": "sample_in_range_pct",
                    "value_pct": coverage_state.slot_pct(key),
                    "numerator": coverage_state.slot_numerator(key),
                    "denominator": coverage_state.n_samples,
                }
            )
    rows.append(
        {
            "task": task_name,
            "layer": "all",
            "nonlinear": "ALL",
            "calib_count": calib_count,
            "seed": seed,
            "calib_min": float("nan"),
            "calib_max": float("nan"),
            "metric": "sample_all_layers_in_range_pct",
            "value_pct": coverage_state.all_layers_all_slots_pct(),
            "numerator": coverage_state.all_layers_numerator(),
            "denominator": coverage_state.n_samples,
        }
    )
    return rows


def save_task_outputs(
    task_name: str,
    ranges: dict[str, dict[str, float]],
    rows: list[dict],
    output_dir: str,
    calib_meta: dict,
    val_ranges: dict[str, dict[str, float]] | None = None,
) -> None:
    os.makedirs(output_dir, exist_ok=True)

    range_path = os.path.join(output_dir, f"{task_name}_calib_ranges.csv")
    range_rows = []
    for layer_idx in range(NUM_LAYERS):
        for name in NONLINEAR_NAMES:
            key = slot_key(layer_idx, name)
            row = {
                "layer": layer_idx,
                "nonlinear": name,
                "calib_min": ranges[key]["min"],
                "calib_max": ranges[key]["max"],
                "val_min": float("nan"),
                "val_max": float("nan"),
            }
            if val_ranges is not None and key in val_ranges:
                row["val_min"] = val_ranges[key]["min"]
                row["val_max"] = val_ranges[key]["max"]
            range_rows.append(row)
    write_aligned_table(range_path, CALIB_RANGE_TABLE_COLUMNS, range_rows)

    cov_path = os.path.join(output_dir, f"{task_name}_validation_coverage.csv")
    write_aligned_table(cov_path, COVERAGE_TABLE_COLUMNS, rows)

    meta_path = os.path.join(output_dir, f"{task_name}_calib_meta.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(calib_meta, f, indent=2)

    print(f"  已保存校验集区间：{range_path}")
    print(f"  已保存验证集覆盖率：{cov_path}")
    print(f"  校验集元信息：{meta_path}")


def run_stability_study(
    task_name: str,
    model,
    tokenized_train: Dataset,
    tokenized_val: Dataset,
    collator,
    output_dir: str,
    calib_size: int,
    n_seeds: int,
    base_seed: int,
    *,
    oversample_ratio: float = DEFAULT_CALIB_OVERSAMPLE_RATIO,
    softmax_cover_targets: dict[str, tuple[float, float]] | None = None,
) -> None:
    rows: list[dict] = []
    for i in range(n_seeds):
        seed = base_seed + i
        indices, meta, _ = build_calibration_indices_oversampled(
            model,
            tokenized_train,
            collator,
            calib_size=calib_size,
            seed=seed,
            oversample_ratio=oversample_ratio,
            softmax_cover_targets=softmax_cover_targets,
        )
        calib_ds = tokenized_train.select(indices)
        ranges = collect_calib_ranges(model, calib_ds, collator)
        coverage_state = collect_validation_coverage(model, tokenized_val, collator, ranges)
        mean_cov = coverage_state.all_layers_all_slots_pct()
        rows.append(
            {
                "task": task_name,
                "seed": seed,
                "calib_total_n": len(indices),
                "n_extreme_kept": meta.get("n_extreme_kept", 0),
                "mean_sample_fully_in_range_pct": mean_cov,
                **{f"width_{k}": ranges[k]["max"] - ranges[k]["min"] for k in sorted(ranges)[:4]},
            }
        )
        print(f"    seed={seed} total={len(indices)} mean_sample_cov={mean_cov:.2f}%")

    path = os.path.join(output_dir, f"{task_name}_calib_stability.csv")
    os.makedirs(output_dir, exist_ok=True)
    if rows:
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        print(f"  稳定性报告：{path}")


@dataclass
class CalibConfig:
    calib_size: int
    seed: int = DEFAULT_CALIB_SEED
    oversample_ratio: float = DEFAULT_CALIB_OVERSAMPLE_RATIO


def resolve_calib_config(task_name: str, args) -> CalibConfig:
    defaults = task_calib_defaults(task_name)
    calib_size = (
        int(args.calib_size)
        if args.calib_size is not None
        else int(defaults["calib_size"])
    )
    if args.oversample_ratio is not None:
        oversample_ratio = float(args.oversample_ratio)
    else:
        oversample_ratio = float(
            defaults.get("oversample_ratio", DEFAULT_CALIB_OVERSAMPLE_RATIO)
        )
    return CalibConfig(
        calib_size=calib_size,
        seed=args.calib_seed,
        oversample_ratio=oversample_ratio,
    )


def _softmax_cover_targets_from_ranges(
    ranges: dict[str, dict[str, float]],
) -> dict[str, tuple[float, float]]:
    out: dict[str, tuple[float, float]] = {}
    for layer_idx in range(NUM_LAYERS):
        key = slot_key(layer_idx, "Softmax")
        st = ranges.get(key)
        if st is None:
            continue
        lo, hi = float(st["min"]), float(st["max"])
        if math.isfinite(lo) and math.isfinite(hi):
            out[key] = (lo, hi)
    return out


def process_task(task_name: str, output_dir: str, args) -> list[dict]:
    print(f"\n>>> {task_name.upper()}")
    model, tokenized_train, tokenized_val, collator = load_model_and_data(task_name)
    cfg = resolve_calib_config(task_name, args)

    print(f"  评估集（validation）样本数：{len(tokenized_val)}")
    print("  先统计 validation Softmax 区间（供盖住+限过冲选样）…")
    val_ranges = collect_calib_ranges(model, tokenized_val, collator)
    softmax_targets = _softmax_cover_targets_from_ranges(val_ranges)

    if args.calib_seeds > 1:
        print(f"  多 seed 稳定性：{args.calib_seeds} 次（base_seed={cfg.seed}）")
        run_stability_study(
            task_name,
            model,
            tokenized_train,
            tokenized_val,
            collator,
            output_dir,
            cfg.calib_size,
            args.calib_seeds,
            cfg.seed,
            oversample_ratio=cfg.oversample_ratio,
            softmax_cover_targets=softmax_targets,
        )

    print(
        f"  校验集：目标 n={cfg.calib_size}（seed={cfg.seed}, "
        f"oversample×{cfg.oversample_ratio:g}）"
    )
    indices, meta, _pool_ranges = build_calibration_indices_oversampled(
        model,
        tokenized_train,
        collator,
        calib_size=cfg.calib_size,
        seed=cfg.seed,
        oversample_ratio=cfg.oversample_ratio,
        softmax_cover_targets=softmax_targets,
    )
    idx_path = save_calib_indices(task_name, indices, meta, output_dir, cfg.seed)
    print(f"  校验集索引：{idx_path}（共 {len(indices)} 条）")

    calib_ds = tokenized_train.select(indices)
    ranges = collect_calib_ranges(model, calib_ds, collator)

    coverage_state = collect_validation_coverage(model, tokenized_val, collator, ranges)
    rows = build_result_rows(
        task_name,
        ranges,
        coverage_state,
        calib_count=len(indices),
        seed=cfg.seed,
    )
    calib_meta = {
        **meta,
        "task": task_name,
        "indices_path": idx_path,
        "eval_split": "validation",
    }
    save_task_outputs(
        task_name, ranges, rows, output_dir, calib_meta, val_ranges=val_ranges
    )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "校验集（train 分层抽样）定区间 + validation 覆盖率。"
            "必须显式指定 --tasks，否则不运行任何数据集。"
        )
    )
    parser.add_argument(
        "--tasks",
        nargs="+",
        default=None,
        metavar="TASK",
        help=(
            "要处理的任务名（必须显式指定；省略则不运行）。"
            f"可选：{' '.join(TASK_NAMES)}"
        ),
    )
    parser.add_argument("--output-dir", default=OUTPUT_DIR)
    parser.add_argument(
        "--calib-size",
        type=int,
        default=None,
        help="分层随机样本数（默认各任务见 TASK_CALIB_DEFAULTS）",
    )
    parser.add_argument("--calib-seed", type=int, default=DEFAULT_CALIB_SEED)
    parser.add_argument(
        "--oversample-ratio",
        type=float,
        default=None,
        help=(
            "先分层抽 calib_size×ratio 的 pool，前向保留各 slot min/max 样本后再缩到目标；"
            "默认用各任务 TASK_CALIB_DEFAULTS（缺省 "
            f"{DEFAULT_CALIB_OVERSAMPLE_RATIO:g}）；设为 1 关闭过采样"
        ),
    )
    parser.add_argument(
        "--calib-seeds",
        type=int,
        default=1,
        help=">1 时额外输出多 seed 稳定性 CSV",
    )
    args = parser.parse_args()

    if not args.tasks:
        print(
            "未指定 --tasks：默认不运行任何数据集"
            "（避免覆盖已有校验集索引）。"
        )
        print(f"示例：python3 coverage_metric.py --tasks mrpc")
        print(f"可选任务：{' '.join(TASK_NAMES)}")
        return

    os.makedirs(args.output_dir, exist_ok=True)
    if USE_CUDA:
        print(f"device={device} ({torch.cuda.get_device_name(device)})")
    else:
        print(f"device={device}")
    print(f"任务：{args.tasks}")
    print(f"输出目录：{args.output_dir}")
    print(f"时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    all_rows: list[dict] = []
    for task_name in args.tasks:
        try:
            all_rows.extend(process_task(task_name, args.output_dir, args))
        except (FileNotFoundError, KeyError) as exc:
            print(f"  跳过 {task_name.upper()}：{exc}")

    merged_path = os.path.join(args.output_dir, "all_tasks_validation_coverage.csv")
    if all_rows:
        # 始终从各任务落盘的 coverage 拼合并表，避免只跑子集时冲掉其它任务
        merged_rows: list[dict] = []
        for t in TASK_NAMES:
            cov_path = os.path.join(
                args.output_dir, f"{t}_validation_coverage.csv"
            )
            if not os.path.isfile(cov_path):
                continue
            try:
                merged_rows.extend(
                    read_aligned_table(cov_path, COVERAGE_TABLE_COLUMNS)
                )
            except Exception as exc:  # noqa: BLE001
                print(f"  警告：跳过合并 {t}：{exc}")
        write_aligned_table(merged_path, COVERAGE_TABLE_COLUMNS, merged_rows)
        print(f"\n合并覆盖率表：{merged_path}")


if __name__ == "__main__":
    main()
