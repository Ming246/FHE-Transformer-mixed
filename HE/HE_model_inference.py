#!/usr/bin/env python3
"""
Plan-following DualRail ciphertext BERT.

Encrypts the embedding, runs all 12 encoder layers under the bootstrap
plan, then the ciphertext pooler and classifier. The head decrypts only
the logits. Progress logs stay at milestones (setup / per-layer / head).

End-to-end compute time covers L0–L11 ``_forward_layer`` plus ciphertext
head ``forward`` only. Excluded via ``ComputeTimer``: weight H2D (att/ff
separately when needed), ``empty_cache``/gc flushes, encrypt, decrypt, bind.

Usage::

  python3 HE/HE_model_inference.py --dataset mrpc --sample 0

By default writes ``results/he_timing/{dataset}_sample{N}_{stamp}.log``
(teed stdout/stderr) and a sibling ``.json`` with logits / e2e timings.
Pass ``--no-save`` to disable; or set ``--result-file`` / ``--log-file``.
"""
from __future__ import annotations

import argparse
import atexit
import json
import os
import pickle
import re
import sys
import time
from contextlib import contextmanager
from datetime import datetime, timezone

import numpy as np
import torch


class ComputeTimer:
    """Accumulates wall time; ``exclude()`` pauses during load / empty_cache."""

    __slots__ = ("elapsed", "_t0")

    def __init__(self) -> None:
        self.elapsed = 0.0
        self._t0: float | None = None

    def resume(self) -> None:
        if self._t0 is None:
            self._t0 = time.perf_counter()

    def pause(self) -> None:
        if self._t0 is not None:
            self.elapsed += time.perf_counter() - self._t0
            self._t0 = None

    @contextmanager
    def exclude(self):
        self.pause()
        try:
            yield
        finally:
            self.resume()


class _TeeStream:
    """Mirror writes to stdout/stderr and a durable log file."""

    def __init__(self, primary, log_fp) -> None:
        self._primary = primary
        self._log_fp = log_fp

    def write(self, data: str) -> int:
        n = self._primary.write(data)
        self._primary.flush()
        self._log_fp.write(data)
        self._log_fp.flush()
        return n

    def flush(self) -> None:
        self._primary.flush()
        self._log_fp.flush()

    def fileno(self) -> int:
        return self._primary.fileno()

    def isatty(self) -> bool:
        return self._primary.isatty()


def _default_run_stamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _default_result_paths(dataset: str, sample: int) -> tuple[str, str]:
    stamp = _default_run_stamp()
    out_dir = os.path.join(_REPO, "results", "he_timing")
    os.makedirs(out_dir, exist_ok=True)
    base = f"{dataset}_sample{sample}_{stamp}"
    return (
        os.path.join(out_dir, f"{base}.json"),
        os.path.join(out_dir, f"{base}.log"),
    )


def _write_result_file(path: str, payload: dict) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    tmp = f"{path}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
        f.write("\n")
    os.replace(tmp, path)
    print(f"result file: {path}", flush=True)

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.abspath(os.path.join(_HERE, ".."))
_PLAIN = os.path.join(_REPO, "Plain")
if _PLAIN not in sys.path:
    sys.path.insert(0, _PLAIN)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

from path_setup import ensure_thor_path

ensure_thor_path()

from ckks import (  # noqa: E402
    THOR_DEFAULT_PARAMS,
    create_engine,
    load_thor_keys,
)
from bert import (  # noqa: E402
    HeBertHead,
    ThorBertAttention,
    ThorBertFF,
    _forward_layer,
    _release_he_module_weights,
    _require_assets,
    _thor_paths,
    decrypt_logits_slot0,
)
from data import ThorDataEncryptor, encrypt_embedding_real8  # noqa: E402
from encode_weights import encoded_layer_pkl  # noqa: E402
from linear import ThorLinearEvaluator  # noqa: E402


def _gc_cuda() -> None:
    import gc

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _slim_encoded_pkl_to_temp(
    src_path: str, layers: list[int], *, label: str
) -> dict[int, str]:
    """Load full DualRail pkl in a **subprocess**; write one temp pkl per layer.

    Child exits after dump so the 9–19 GiB deserialize RSS returns to the OS
    before the next pkl / engine load (in-process GC is not enough on ~46 GiB).
    """
    import json
    import subprocess
    import tempfile

    out_dir = tempfile.mkdtemp(prefix=f"thor_{label}_slim_")
    manifest = os.path.join(out_dir, "manifest.json")
    worker = r"""
import json, os, pickle, sys, tempfile
src, out_dir, layers_json, label = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
layers = json.loads(layers_json)
with open(src, "rb") as f:
    weights = pickle.load(f)
paths = {}
for li in layers:
    needle = f".layer.{li}."
    layer_w = {k: weights.pop(k) for k in list(weights) if needle in k}
    if not layer_w:
        raise SystemExit(f"no keys for layer {li}")
    fd, dst = tempfile.mkstemp(prefix=f"thor_{label}_L{li}_", suffix=".pkl", dir=out_dir)
    os.close(fd)
    with open(dst, "wb") as f:
        pickle.dump(layer_w, f, protocol=pickle.HIGHEST_PROTOCOL)
    paths[str(li)] = {"path": dst, "n_keys": len(layer_w), "bytes": os.path.getsize(dst)}
    del layer_w
n_left = len(weights)
weights.clear()
del weights
with open(os.path.join(out_dir, "manifest.json"), "w", encoding="utf-8") as f:
    json.dump({"paths": paths, "n_left": n_left}, f)
"""
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            worker,
            src_path,
            out_dir,
            json.dumps(list(layers)),
            label,
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout or "").strip()
        raise RuntimeError(
            f"slim {label} subprocess failed (rc={proc.returncode}): {err[:2000]}"
        )
    with open(manifest, encoding="utf-8") as f:
        meta = json.load(f)
    out: dict[int, str] = {}
    for li_s, info in meta["paths"].items():
        li = int(li_s)
        dst = info["path"]
        # Move out of mkdtemp dir so atexit can unlink individually.
        final = os.path.join(
            tempfile.gettempdir(),
            f"thor_{label}_L{li}_{os.getpid()}_{li}.pkl",
        )
        os.replace(dst, final)
        out[li] = final
    try:
        os.rmdir(out_dir)
    except OSError:
        pass
    _gc_cuda()
    return out


def _extract_and_take_layer_weights(weights: dict, layer_idx: int) -> dict:
    """Move ``.layer.{idx}.`` keys out of ``weights`` (caller owns the rest)."""
    needle = f".layer.{layer_idx}."
    out = {}
    for k in list(weights.keys()):
        if needle in k:
            out[k] = weights.pop(k)
    if not out:
        raise KeyError(f"no encoded keys for layer {layer_idx}")
    return out


def _bind_poly(
    thor_attention,
    thor_ff,
    *,
    dataset: str,
    layer_idx: int,
    gelu_level: int,
    ln1_level: int,
    ln2_level: int,
    softmax_level: int,
    bts_hook,
) -> None:
    from gelu_poly import gelu_level_allowed
    from nonlinear.gelu import bind_ff_gelu_cheb
    from nonlinear.layernorm import bind_layer_layernorm
    from nonlinear.softmax import bind_attention_softmax

    ge_lv = int(gelu_level)
    if not gelu_level_allowed(layer_idx, ge_lv):
        raise ValueError(f"L{layer_idx} GeLU level={ge_lv} is not allowed")
    bind_ff_gelu_cheb(
        thor_ff,
        layer_idx=layer_idx,
        level=ge_lv,
        suppress_post_bts=True,
        bts_hook=bts_hook,
    )
    lv1 = int(ln1_level)
    lv2 = int(ln2_level)
    bind_layer_layernorm(
        thor_attention,
        thor_ff,
        task=dataset,
        layer_idx=layer_idx,
        level=lv1,
        level_ln2=lv2,
        bts_hook=bts_hook,
    )
    bind_attention_softmax(
        thor_attention,
        task=dataset,
        layer_idx=layer_idx,
        level=int(softmax_level),
        bts_hook=bts_hook,
    )


def _assert_layer_weights(weights: dict, layer_idx: int, *, kind: str) -> None:
    if kind == "att":
        keys = [
            f"bert.encoder.layer.{layer_idx}.attention.self.query.weight",
            f"bert.encoder.layer.{layer_idx}.attention.output.dense.weight",
            f"bert.encoder.layer.{layer_idx}.attention.output.LayerNorm.weight",
        ]
    else:
        keys = [
            f"bert.encoder.layer.{layer_idx}.intermediate.dense.weight",
            f"bert.encoder.layer.{layer_idx}.output.dense.weight",
            f"bert.encoder.layer.{layer_idx}.output.LayerNorm.weight",
        ]
    missing = [k for k in keys if weights.get(k) is None]
    if missing:
        raise RuntimeError(
            f"{kind} layer {layer_idx} weights missing/None: {missing}. "
            f"Encode with: python3 HE/encode_weights.py --layers {layer_idx}"
        )


def _poly_scheme_from_args(args) -> list[int]:
    from gelu_poly import gelu_level_allowed
    from cost import NUM_LAYERS, SCHEME_LEN, validate_scheme

    if args.scheme:
        import ast
        import json

        raw = str(args.scheme).strip()
        try:
            scheme = json.loads(raw)
        except json.JSONDecodeError:
            scheme = ast.literal_eval(raw)
        scheme = [int(x) for x in scheme]
        if len(scheme) != SCHEME_LEN:
            raise ValueError(
                f"--scheme length {len(scheme)} != {SCHEME_LEN}"
            )
        validate_scheme(scheme, args.dataset)
        for li in range(NUM_LAYERS):
            g = scheme[li * 4 + 2]
            if not gelu_level_allowed(li, g):
                raise ValueError(
                    f"--scheme L{li} gelu level={g} not allowed"
                )
        return scheme
    sm_lv = int(args.softmax_level)
    ln_lv = int(args.ln_level)
    ge_lv = int(args.gelu_level)
    scheme = []
    for li in range(NUM_LAYERS):
        if not gelu_level_allowed(li, ge_lv):
            raise ValueError(f"L{li} GeLU level={ge_lv} is not allowed")
        scheme.extend([sm_lv, ln_lv, ge_lv, ln_lv])
    return scheme


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="mrpc")
    ap.add_argument("--sample", type=int, default=0)
    ap.add_argument(
        "--he-head-c",
        type=float,
        default=5.0,
        help="pooler tanh scale C for p2(p1(z/C)); default 5",
    )
    ap.add_argument("--gelu-level", type=int, default=1)
    ap.add_argument("--ln-level", type=int, default=1)
    ap.add_argument("--softmax-level", type=int, default=1)
    ap.add_argument(
        "--scheme",
        type=str,
        default=None,
        help="48-int JSON/list (sm,ln1,gelu,ln2)×12; overrides --*-level",
    )
    ap.add_argument("--plan-discard", action="store_true")
    ap.add_argument("--encrypt-level", type=int, default=None)
    ap.add_argument(
        "--overlay-dir",
        action="append",
        default=[],
        help="dir named …/L{n} with ff.pkl+att.pkl for that layer",
    )
    ap.add_argument(
        "--result-file",
        type=str,
        default=None,
        help="JSON path for final logits/timings (default: results/he_timing/…)",
    )
    ap.add_argument(
        "--log-file",
        type=str,
        default=None,
        help="tee stdout/stderr here (default: sibling of --result-file)",
    )
    ap.add_argument(
        "--no-save",
        action="store_true",
        help="do not write result/log files",
    )
    args = ap.parse_args()

    from cost import NUM_LAYERS

    layers = list(range(NUM_LAYERS))

    scheme = _poly_scheme_from_args(args)

    result_file = args.result_file
    log_file = args.log_file
    log_fp = None
    if not args.no_save:
        if result_file is None and log_file is None:
            result_file, log_file = _default_result_paths(
                args.dataset, int(args.sample)
            )
        elif result_file is None:
            result_file = os.path.splitext(log_file)[0] + ".json"
        elif log_file is None:
            log_file = os.path.splitext(result_file)[0] + ".log"
        os.makedirs(
            os.path.dirname(os.path.abspath(log_file)) or ".", exist_ok=True
        )
        log_fp = open(log_file, "a", encoding="utf-8")  # noqa: SIM115

        def _close_log() -> None:
            try:
                sys.stdout = sys.__stdout__
                sys.stderr = sys.__stderr__
            except Exception:
                pass
            try:
                log_fp.flush()
                log_fp.close()
            except Exception:
                pass

        atexit.register(_close_log)
        sys.stdout = _TeeStream(sys.__stdout__, log_fp)  # type: ignore[assignment]
        sys.stderr = _TeeStream(sys.__stderr__, log_fp)  # type: ignore[assignment]
        print(f"log file: {log_file}", flush=True)
        print(f"result file (on finish): {result_file}", flush=True)

    paths = _thor_paths(args.dataset)
    overlay_by_layer: dict[int, str] = {}
    for raw in args.overlay_dir:
        d = os.path.abspath(raw)
        m = re.search(r"L(\d+)$", os.path.basename(d.rstrip(os.sep)))
        if not m:
            raise SystemExit(
                f"--overlay-dir must end with L{{n}} (got {raw!r})"
            )
        overlay_by_layer[int(m.group(1))] = d

    layer_ff_paths: dict[int, str] = {}
    layer_att_paths: dict[int, str] = {}
    for li in layers:
        if li in overlay_by_layer:
            d = overlay_by_layer[li]
            layer_ff_paths[li] = os.path.join(d, "ff.pkl")
            layer_att_paths[li] = os.path.join(d, "att.pkl")
        else:
            layer_ff_paths[li] = encoded_layer_pkl(
                args.dataset, "ff", li, gelu_level=scheme[li * 4 + 2]
            )
            layer_att_paths[li] = encoded_layer_pkl(
                args.dataset,
                "att",
                li,
                softmax_level=scheme[li * 4 + 0],
            )
    _require_assets(
        paths,
        layers=[li for li in layers if li not in overlay_by_layer],
        gelu_levels={li: scheme[li * 4 + 2] for li in layers},
        softmax_levels={li: scheme[li * 4 + 0] for li in layers},
    )
    for li in layers:
        for kind, p in (
            ("ff", layer_ff_paths[li]),
            ("att", layer_att_paths[li]),
        ):
            if not os.path.isfile(p):
                raise FileNotFoundError(
                    f"missing {kind} L{li}: {p}. "
                    "Encode with: python3 HE/encode_weights.py "
                    f"--layers {li}"
                )

    devices = [0]
    print(
        f"[1/4] engine + keys0  dataset={args.dataset} sample={args.sample}",
        flush=True,
    )
    t0 = time.time()
    engine = create_engine(dict(THOR_DEFAULT_PARAMS))
    keys = load_thor_keys(
        engine,
        with_bootstrap=True,
        with_rot_deltas=True,
    )
    sk, pk = keys["sk"], keys["pk"]
    print(f"      ready ({time.time() - t0:.1f}s)", flush=True)

    _repo = _REPO
    local_model = os.path.join(_repo, "finetuned_weight", args.dataset)
    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
    )

    _tok_orig = AutoTokenizer.from_pretrained

    def _tok_local(pretrained_model_name_or_path, *a, **k):
        if pretrained_model_name_or_path == "bert-base-uncased":
            pretrained_model_name_or_path = local_model
            k.setdefault("local_files_only", True)
        return _tok_orig(pretrained_model_name_or_path, *a, **k)

    AutoTokenizer.from_pretrained = _tok_local  # type: ignore[method-assign]
    import data as _data

    _data.AutoTokenizer.from_pretrained = _tok_local  # type: ignore[method-assign]
    model_plain = AutoModelForSequenceClassification.from_pretrained(
        local_model, local_files_only=True, output_hidden_states=True
    )
    model_plain.eval()
    device = torch.device("cpu")
    model_plain.to(device)

    evaluator = ThorLinearEvaluator(engine)

    from bootstrap import BootstrapHook
    from bts_ops import (
        BOOTSTRAP_DEPTH_BUDGET,
        DEFAULT_L0_ENTRY_REMAINING,
        optimize_bootstrap,
        remaining_to_level_calc,
    )
    bts_hook = BootstrapHook(engine, mode="always")
    # L0 入口：HE rem = num_levels − level_calc = initial_rem（8real 加密后再 pack）。
    plan_initial_rem = DEFAULT_L0_ENTRY_REMAINING
    thor_enc_level = remaining_to_level_calc(
        plan_initial_rem, int(engine.num_levels)
    )
    plan_result = optimize_bootstrap(
        args.dataset,
        scheme,
        budget=BOOTSTRAP_DEPTH_BUDGET,
        initial_level=plan_initial_rem,
        phase="C",
    )
    bts_hook.load_plan(
        plan_result, apply_discards=bool(args.plan_discard)
    )
    bts_hook.rem_guard = None

    print(
        f"[2/4] encrypt sample  plan={plan_result.summary()}",
        flush=True,
    )
    emb_model = model_plain.bert.embeddings
    data_encryptor = ThorDataEncryptor(
        args.dataset,
        paths["dataset"],
        embedding_model=emb_model,
        ckks_engine=engine,
        test=False,
    )
    batch = None
    for idx, b in enumerate(data_encryptor.eval_dataloader):
        if idx == args.sample:
            batch = b
            break
    if batch is None:
        raise RuntimeError(f"sample {args.sample} not in dataloader")

    last_layer = layers[-1]
    embed_ids = {
        k: v for k, v in batch.items() if k in ("input_ids", "token_type_ids")
    }
    attention_mask = batch["attention_mask"]
    del model_plain, emb_model, batch
    _gc_cuda()

    thor_attention_mask = data_encryptor.encode_attention_mask(
        attention_mask.cpu().numpy().squeeze(), level=15
    )
    embedding = data_encryptor.embed_data(embed_ids)
    enc_level = (
        int(args.encrypt_level)
        if args.encrypt_level is not None
        else thor_enc_level
    )
    enc_arr = np.asarray(embedding, dtype=np.float64)
    if enc_arr.ndim == 3:
        enc_arr = enc_arr.squeeze(0)
    x = encrypt_embedding_real8(engine, enc_arr, pk, level=enc_level)
    del data_encryptor, embedding, enc_arr, embed_ids, attention_mask
    _gc_cuda()
    print("      encrypt done", flush=True)

    he_vars_last = None
    timer = ComputeTimer()
    engine.compute_timer = timer
    layer_compute_s: dict[str, float] = {}
    # Keep bootstrap-side empty_cache for peak workspace; timer excludes it.
    engine.clear_cache_on_bootstrap = True
    print(f"[3/4] HE encoder L0–L{last_layer}", flush=True)
    for li in layers:
        print(f"      L{li} …", flush=True)
        with open(layer_att_paths[li], "rb") as f:
            att_w = pickle.load(f)
        with open(layer_ff_paths[li], "rb") as f:
            ff_w = pickle.load(f)
        _assert_layer_weights(att_w, li, kind="att")
        _assert_layer_weights(ff_w, li, kind="ff")
        att = ThorBertAttention(evaluator, att_w, li)
        ff = ThorBertFF(evaluator, ff_w, li)
        att_w.clear()
        ff_w.clear()
        del att_w, ff_w
        _gc_cuda()

        _bind_poly(
            att,
            ff,
            dataset=args.dataset,
            layer_idx=li,
            gelu_level=scheme[li * 4 + 2],
            ln1_level=scheme[li * 4 + 1],
            ln2_level=scheme[li * 4 + 3],
            softmax_level=scheme[li * 4 + 0],
            bts_hook=bts_hook,
        )

        # Att/FF H2D happens inside _forward_layer when each is first used;
        # ComputeTimer.exclude skips those loads and empty_cache flushes.
        t_before = timer.elapsed
        timer.resume()
        x, he_vars = _forward_layer(
            engine=engine,
            evaluator=evaluator,
            thor_attention=att,
            thor_ff=ff,
            layer_idx=li,
            x=x,
            thor_attention_mask=thor_attention_mask,
            devices=devices,
            bts_hook=bts_hook,
            rem_guard=None,
            compute_timer=timer,
        )
        timer.pause()
        dt_layer = timer.elapsed - t_before
        layer_compute_s[str(li)] = float(dt_layer)
        print(f"      L{li} compute {dt_layer:.1f}s", flush=True)
        if li == last_layer:
            he_vars_last = he_vars
        else:
            del he_vars
        _release_he_module_weights(att)
        _release_he_module_weights(ff)
        del att, ff
        _gc_cuda()

    _gc_cuda()
    encoder_compute_s = float(timer.elapsed)
    print(f"      encoder compute {encoder_compute_s:.1f}s", flush=True)

    def _emit_result(payload: dict, *, rc: int) -> int:
        if result_file is not None and not args.no_save:
            payload = {
                **payload,
                "dataset": args.dataset,
                "sample": int(args.sample),
                "scheme": scheme,
                "plan": plan_result.summary(),
                "bts": int(plan_result.bts_count),
                "layer_compute_s": layer_compute_s,
                "encoder_compute_s": encoder_compute_s,
                "finished_at": datetime.now(timezone.utc).isoformat(),
                "result_file": result_file,
                "log_file": log_file,
            }
            try:
                _write_result_file(result_file, payload)
            except OSError as exc:
                print(f"WARN: failed to write result file: {exc}", flush=True)
        return rc

    if he_vars_last is None:
        print("FAIL (no HE output)", flush=True)
        return _emit_result({"status": "FAIL", "error": "no HE output"}, rc=2)

    print("[4/4] pooler + classifier", flush=True)
    he_ln2 = he_vars_last["ln2_out"]
    if isinstance(he_ln2, np.ndarray) and he_ln2.ndim > 1:
        he_ln2 = he_ln2[0]
    packs8 = [he_ln2[i] for i in range(8)]
    head = HeBertHead(
        evaluator,
        dataset=args.dataset,
        encoded_dir=paths["encoded_dir"],
        device=int(devices[0]),
        tanh_C=float(args.he_head_c),
    )
    t_before = timer.elapsed
    timer.resume()
    logits_ct = head.forward(packs8)
    timer.pause()
    dt_head = timer.elapsed - t_before
    he_logits = decrypt_logits_slot0(engine, sk, logits_ct)
    he_pred = int(np.argmax(he_logits))
    print(
        f"      head compute {dt_head:.1f}s  "
        f"logits={he_logits.tolist()} pred={he_pred}",
        flush=True,
    )
    print(
        f"e2e compute (L0–head ct logits; load/empty_cache/decrypt excluded): "
        f"{timer.elapsed:.1f}s",
        flush=True,
    )
    print("PASS", flush=True)
    return _emit_result(
        {
            "status": "PASS",
            "head_compute_s": float(dt_head),
            "e2e_compute_s": float(timer.elapsed),
            "logits": [float(x) for x in he_logits.tolist()],
            "pred": he_pred,
        },
        rc=0,
    )


if __name__ == "__main__":
    raise SystemExit(main())
