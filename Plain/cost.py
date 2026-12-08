"""
POLY_SCHEMES 方案 cost。

方案数组：长度 48 = 12 层 × (softmax, ln1, gelu, ln2)，元素 0/1=多项式档位（low/high），2=精确算子（深度=0）。

- ``compute_scheme_cost`` / ``total_depth``：微事件图上 **真实消耗的乘法深度和**
  \(\sum_e e.\mathrm{depth}\)（``build_bootstrap_events``，默认 phase C）。
  不含 bootstrap 后 level-up 扔掉的剩余深度。
- ``compute_scheme_bts`` / ``compute_f_cost(..., cost_mode='bts')``：
  DualRail DP 总 bts（``HE/bts_ops``；budget 默认 14）。
  ``join_mode``：``legacy``（默认，会合不刷）| ``joint``（会合可选主/旁/双刷）。
  仅代码控制：改 ``HE/bts_ops.DEFAULT_JOIN_MODE`` 或传 ``join_mode=``。
  旧策略入口：``dp_bts_count_legacy`` / ``optimize_bootstrap_events_legacy``。

深度公式（与 phase C 微事件 ``kind`` 和一致）：
  Softmax core:   ``softmax_he_depth`` = BASE + asor_σ×1 + Σy² asor×1
                  （pathway 另计；BASE=Stockmeyer4+δ1 square1；每轮 aSOR rem=1）
  GeLU:          ``gelu_he_depth`` = gelu_poly depth_he（PS-tree + 还原 +1）
  LayerNorm:      ``layernorm_he_depth`` = scale(1)+var(2)+enc_one(0)+2×iters+post(2)
"""
from __future__ import annotations

import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

from gelu_poly import gelu_config_for_layer
from layernorm_poly import (
    count_he_invsqrt_iters,
    layernorm_config_for_layer,
)
from softmax_poly import (
    LAYER_ASOR_MAX_ITERS_SIGMA_BY_TASK,
    LAYER_ASOR_MAX_ITERS_SUM_SQ_BY_TASK,
    LAYER_ASOR_MAX_ITERS_SUM_SQ2_BY_TASK,
    LAYER_EXP_DIV_BY_TASK,
    SOFTMAX_LEVEL_KEYS,
    layer_exp_div,
)

NUM_LAYERS = 12
SCHEME_ORIGINAL = 2
SCHEME_SLOTS_PER_LAYER = 4
SCHEME_LEN = NUM_LAYERS * SCHEME_SLOTS_PER_LAYER

# HE LayerNorm 微事件深度（与 HE/bts_ops phase C 一致）
DEPTH_LN_SCALE = 1
DEPTH_LN_VAR = 2
DEPTH_LN_ENC_ONE = 0
LN_INVSQRT_ITER_DEPTH = 2
DEPTH_LN_POST_INVSQRT = 2

# --cost-mode depth：f_cost = ceil(深度和 / COST_DEPTH_DIVISOR)
COST_DEPTH_DIVISOR = 1

# DualRail DP 的 bts 预算（与 HE/bts_ops.BOOTSTRAP_DEPTH_BUDGET 相同）。
BTS_DEPTH_BUDGET = 14
# thor exp：Stockmeyer(deg15) 关键路径 4（ct×ct；pt 系数乘在旁路不拉长关键路径）
# + δ1=2 的 1 次 square。旧值 7 为未精算占位。
SOFTMAX_DEPTH_BASE = 5
SOFTMAX_EXP_STOCKMEYER_DEPTH = 4
SOFTMAX_EXP_SQUARE_DEPTH = 1  # log2(THOR_DELTA1)；须与 SOFTMAX_DEPTH_BASE 之和一致
assert (
    SOFTMAX_EXP_STOCKMEYER_DEPTH + SOFTMAX_EXP_SQUARE_DEPTH == SOFTMAX_DEPTH_BASE
)
# Softmax aSOR 每轮 HE rem：1（DeltaCt 路径；明文 kn*b*b_temp 概念深度仍为 2）
SOFTMAX_ASOR_ITER_DEPTH = 1


def depth_sum_to_f_cost(depth: int) -> int:
    """乘法深度和 → 进化 f_cost（depth 占位模式）。"""
    return math.ceil(depth / COST_DEPTH_DIVISOR)


def depth_f_cost_label() -> str:
    return f"ceil(depth/{COST_DEPTH_DIVISOR})"


def f_cost_label(cost_mode: str) -> str:
    if cost_mode == "bts":
        return f"bts(budget={BTS_DEPTH_BUDGET}, DualRail DP)"
    if cost_mode == "depth":
        return depth_f_cost_label()
    raise ValueError(f"unknown cost_mode={cost_mode!r}")


def _thor_bts_ops():
    """Load ``HE/bts_ops`` by path (avoid ``HE.bts_ops`` / circular import)."""
    import importlib.util

    he_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "HE")
    path = os.path.join(he_dir, "bts_ops.py")
    if he_dir not in sys.path:
        sys.path.append(he_dir)
    cached = sys.modules.get("wsm_thor_bts_ops")
    if cached is not None:
        return cached
    spec = importlib.util.spec_from_file_location("wsm_thor_bts_ops", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load DualRail bts_ops from {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["wsm_thor_bts_ops"] = mod
    spec.loader.exec_module(mod)
    return mod


_BTS_MEMO: dict[tuple[str, tuple[int, ...], int, str, str], int] = {}


def _scheme_bts_cached(
    task_name: str,
    scheme: tuple[int, ...],
    budget: int,
    phase: str,
    join_mode: str | None = None,
) -> int:
    bts_ops = _thor_bts_ops()
    mode = bts_ops.resolve_join_mode(join_mode)
    key = (task_name, scheme, int(budget), phase, mode)
    hit = _BTS_MEMO.get(key)
    if hit is not None:
        return hit
    val = int(
        bts_ops.compute_scheme_bts(
            task_name,
            list(scheme),
            budget=int(budget),
            phase=phase,
            join_mode=mode,
        )
    )
    _BTS_MEMO[key] = val
    return val


def _f_cost_worker(
    item: tuple[str, tuple[int, ...], str, int | None, str, str | None],
) -> tuple[tuple[int, ...], int]:
    """进程池 worker：返回 (scheme, f_cost)。"""
    task_name, scheme, cost_mode, budget, phase, join_mode = item
    val = compute_f_cost(
        task_name,
        list(scheme),
        cost_mode=cost_mode,
        budget=budget,
        phase=phase,
        join_mode=join_mode,
    )
    return scheme, int(val)


_F_COST_POOL: ProcessPoolExecutor | None = None
_F_COST_POOL_N = 0


def default_bts_workers() -> int:
    n = os.cpu_count() or 1
    return max(1, int(n))


def compute_f_cost_many(
    task_name: str,
    schemes: list[list[int]] | list[tuple[int, ...]],
    *,
    cost_mode: str = "bts",
    budget: int | None = None,
    phase: str = "C",
    workers: int | None = None,
    join_mode: str | None = None,
) -> list[int]:
    """
    批量 ``f_cost``。相同 scheme 只算一次；``workers>1`` 时进程池并行 DP。
    DualRail 整数 DP 不适合 GPU，并行用 CPU 多核。
    """
    keys = [tuple(int(x) for x in sch) for sch in schemes]
    if not keys:
        return []
    unique: list[tuple[int, ...]] = list(dict.fromkeys(keys))
    n_workers = default_bts_workers() if workers is None else max(1, int(workers))
    bgt = BTS_DEPTH_BUDGET if budget is None else int(budget)
    bts_ops = _thor_bts_ops()
    mode = bts_ops.resolve_join_mode(join_mode)

    memo: dict[tuple[int, ...], int] = {}
    missing: list[tuple[int, ...]] = []
    if cost_mode == "bts":
        for sch in unique:
            hit = _BTS_MEMO.get((task_name, sch, bgt, phase, mode))
            if hit is None:
                missing.append(sch)
            else:
                memo[sch] = hit
    else:
        missing = list(unique)

    if not missing:
        return [memo[k] for k in keys]

    if n_workers <= 1 or len(missing) == 1:
        for sch in missing:
            memo[sch] = compute_f_cost(
                task_name,
                list(sch),
                cost_mode=cost_mode,
                budget=budget,
                phase=phase,
                join_mode=mode,
            )
        return [memo[k] for k in keys]

    global _F_COST_POOL, _F_COST_POOL_N
    if _F_COST_POOL is None or _F_COST_POOL_N != n_workers:
        if _F_COST_POOL is not None:
            _F_COST_POOL.shutdown(wait=False)
        _F_COST_POOL = ProcessPoolExecutor(max_workers=n_workers)
        _F_COST_POOL_N = n_workers

    payloads = [
        (task_name, sch, cost_mode, budget, phase, mode) for sch in missing
    ]
    for sch, val in _F_COST_POOL.map(_f_cost_worker, payloads, chunksize=1):
        memo[sch] = val
        if cost_mode == "bts":
            _BTS_MEMO[(task_name, sch, bgt, phase, mode)] = val
    return [memo[k] for k in keys]


def _require_poly_scheme(task_name: str, scheme: list[int]) -> None:
    """深度与 bts 只接受档位 0/1。"""
    validate_scheme(scheme, task_name)
    for idx, level in enumerate(scheme):
        if level not in (0, 1):
            raise ValueError(
                f"{task_name} cost 仅允许档位 0/1，"
                f"下标 {idx} 为 {level}（不支持 original）"
            )
    if task_name not in LAYER_EXP_DIV_BY_TASK:
        raise KeyError(f"未知任务：{task_name}")


@lru_cache(maxsize=4096)
def _scheme_event_depth_cached(
    task_name: str,
    scheme: tuple[int, ...],
    phase: str,
) -> int:
    """微事件图上 Σ event.depth（不含 bootstrap 丢掉的剩余深度）。"""
    bts_ops = _thor_bts_ops()
    events = bts_ops.build_bootstrap_events(
        task_name, list(scheme), phase=phase
    )
    return sum(int(e.depth) for e in events)


def compute_scheme_bts(
    task_name: str,
    scheme: list[int],
    *,
    budget: int | None = None,
    phase: str = "C",
    join_mode: str | None = None,
) -> int:
    """最优 DualRail bootstrap 放置下的 CT 加权 bts（档位仅 0/1）。"""
    _require_poly_scheme(task_name, scheme)
    bgt = BTS_DEPTH_BUDGET if budget is None else int(budget)
    return _scheme_bts_cached(
        task_name,
        tuple(int(x) for x in scheme),
        bgt,
        phase,
        join_mode=join_mode,
    )


def compute_f_cost(
    task_name: str,
    scheme: list[int],
    *,
    cost_mode: str = "bts",
    budget: int | None = None,
    phase: str = "C",
    join_mode: str | None = None,
) -> int:
    """进化目标 ``f_cost``：``bts`` = DP 总次数；``depth`` = ceil(深度和 / 除数)。"""
    if cost_mode == "bts":
        return compute_scheme_bts(
            task_name,
            scheme,
            budget=budget,
            phase=phase,
            join_mode=join_mode,
        )
    if cost_mode == "depth":
        return depth_sum_to_f_cost(int(compute_scheme_cost(task_name, scheme)))
    raise ValueError(f"cost_mode must be 'depth' or 'bts', got {cost_mode!r}")


def log2_ceil(n: float) -> int:
    """log2(n) 向上取整；n 须 > 0。"""
    if n <= 0:
        raise ValueError(f"log2_ceil 要求 n > 0，当前 n={n}")
    return math.ceil(math.log2(n))


def scheme_index(layer_idx: int, kind: str) -> int:
    slot = {
        "softmax": 0,
        "ln1": 1,
        "gelu": 2,
        "ln2": 3,
    }.get(kind)
    if slot is None:
        raise ValueError(f"未知 kind：{kind}")
    return layer_idx * SCHEME_SLOTS_PER_LAYER + slot


def validate_scheme(scheme: list[int], task_name: str = "") -> None:
    if len(scheme) != SCHEME_LEN:
        raise ValueError(
            f"{task_name} 方案长度应为 {SCHEME_LEN}，当前为 {len(scheme)}"
        )
    for idx, level in enumerate(scheme):
        if level not in (0, 1, SCHEME_ORIGINAL):
            raise ValueError(
                f"{task_name} 方案下标 {idx} 非法：{level}（仅允许 0/1/2）"
            )


def gelu_he_depth(layer_idx: int, level: int) -> int:
    """单层 GeLU Chebyshev 方案 HE 乘法深度；禁止档位抛错。"""
    cfg = gelu_config_for_layer(layer_idx, level)
    return int(cfg["depth_he"])


def softmax_he_depth(task_name: str, layer_idx: int, level: int) -> int:
    """单层 Softmax 乘法深度（不含 pathway）。aSOR 固定 max_iters（无 α）。

    aSOR 每轮按 ``SOFTMAX_ASOR_ITER_DEPTH``（HE 实测 rem=1）计，不是明文公式的 2。
    """
    level_key = SOFTMAX_LEVEL_KEYS[level]
    iters_sigma = LAYER_ASOR_MAX_ITERS_SIGMA_BY_TASK[task_name][level_key][
        layer_idx
    ]
    iters_sq = [
        LAYER_ASOR_MAX_ITERS_SUM_SQ_BY_TASK[task_name][level_key][layer_idx]
    ]
    n2 = log2_ceil(layer_exp_div(task_name, layer_idx, level_key))
    if n2 >= 2:
        iters_sq.append(
            LAYER_ASOR_MAX_ITERS_SUM_SQ2_BY_TASK[task_name][level_key][layer_idx]
        )
    if n2 > 2:
        raise ValueError(
            f"{task_name} 层{layer_idx} exp_div 对应 {n2} 轮 Σy²，暂只支持 ≤2"
        )
    d = SOFTMAX_ASOR_ITER_DEPTH
    return (
        SOFTMAX_DEPTH_BASE
        + int(iters_sigma) * d
        + sum(int(x) for x in iters_sq[:n2]) * d
    )


def layernorm_he_depth(
    task_name: str, layer_idx: int, kind: str, level: int
) -> int:
    """单层 HE LayerNorm 乘法深度（phase C 微事件和）。"""
    cfg = layernorm_config_for_layer(task_name, layer_idx, kind, level)
    iters = count_he_invsqrt_iters(cfg["invsqrt_max_iters"])
    return (
        DEPTH_LN_SCALE
        + DEPTH_LN_VAR
        + DEPTH_LN_ENC_ONE
        + iters * LN_INVSQRT_ITER_DEPTH
        + DEPTH_LN_POST_INVSQRT
    )


def compute_scheme_cost(
    task_name: str,
    scheme: list[int],
    *,
    phase: str = "C",
) -> int:
    """微事件图上的乘法深度和。档位仅 0/1。"""
    _require_poly_scheme(task_name, scheme)
    return _scheme_event_depth_cached(
        task_name, tuple(int(x) for x in scheme), phase
    )
