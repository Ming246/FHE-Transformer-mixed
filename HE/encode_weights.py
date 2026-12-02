#!/usr/bin/env python3
"""
Encode DualRail THOR weights, **one pickle per layer**.

Writes (under ``encoded_models/{dataset}/``)::

  ff_L{0..11}_low.pkl    FC1 scale=1 + FC2/LN2（GeLU low/direct）
  ff_L{0..11}_high.pkl   FC1 scale=1/C + FC2/LN2（GeLU high/composite）
  att_L{0..11}_low.pkl   KEY bake with Softmax low δ2（+ Q/V/W_O/LN1）
  att_L{0..11}_high.pkl  KEY bake with Softmax high δ2
  pooler.pkl             small
  cls.pkl                classifier (after last att encode)

Does **not** write the old monolithic ``ff.pkl`` / ``att.pkl`` /
unsuffixed ``att_L{n}.pkl``. Each layer is dumped and dropped before the
next, so RSS stays ~one layer.

Usage::

  python3 HE/encode_weights.py --dataset mrpc
  python3 HE/encode_weights.py --dataset mrpc --layers 3 4 5
"""
from __future__ import annotations

import argparse
import gc
import os
import pickle
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.abspath(os.path.join(_HERE, ".."))
sys.path.insert(0, _HERE)
from path_setup import ensure_thor_path

ensure_thor_path()

import torch


def ff_gelu_tag(gelu_level: int) -> str:
    """GeLU scheme slot → FF pickle tag. 0/2 → low (no /C); else high (/C)."""
    lv = int(gelu_level)
    if lv in (0, 2):
        return "low"
    return "high"


def att_softmax_tag(softmax_level: int) -> str:
    """Softmax scheme slot → ATT pickle tag. 0/2 → low δ2; else high δ2."""
    lv = int(softmax_level)
    if lv in (0, 2):
        return "low"
    return "high"


def encoded_layer_pkl(
    dataset: str,
    kind: str,
    layer_idx: int,
    *,
    encoded_dir: str | None = None,
    thor_root: str = _HERE,
    gelu_level: int | None = None,
    ff_tag: str | None = None,
    softmax_level: int | None = None,
    att_tag: str | None = None,
) -> str:
    """``…/encoded_models/{dataset}/{att_Ln|ff_Ln}_{low|high}.pkl``."""
    if kind not in ("ff", "att"):
        raise ValueError(f"kind must be ff|att, got {kind!r}")
    root = encoded_dir or os.path.join(thor_root, "encoded_models", dataset)
    if kind == "att":
        if att_tag is None:
            if softmax_level is None:
                raise ValueError(
                    "att pickle requires softmax_level or att_tag=low|high"
                )
            att_tag = att_softmax_tag(softmax_level)
        if att_tag not in ("low", "high"):
            raise ValueError(f"att_tag must be low|high, got {att_tag!r}")
        return os.path.join(root, f"att_L{int(layer_idx)}_{att_tag}.pkl")
    if ff_tag is None:
        if gelu_level is None:
            raise ValueError("ff pickle requires gelu_level or ff_tag=low|high")
        ff_tag = ff_gelu_tag(gelu_level)
    if ff_tag not in ("low", "high"):
        raise ValueError(f"ff_tag must be low|high, got {ff_tag!r}")
    return os.path.join(root, f"ff_L{int(layer_idx)}_{ff_tag}.pkl")


def _remap_cuda_device() -> None:
    """Map ``cuda:1`` (THOR encode) → ``cuda:0`` when only one GPU exists."""
    _Old = torch.cuda.device

    class RemapDevice(_Old):  # type: ignore[misc,valid-type]
        def __init__(self, device, *args, **kwargs):
            if isinstance(device, int) and device >= torch.cuda.device_count():
                device = 0
            super().__init__(device, *args, **kwargs)

    torch.cuda.device = RemapDevice  # type: ignore[misc,assignment]


def _normalize_layernorm_keys(weights_m: dict) -> None:
    """Map TF-style ``LayerNorm.{gamma,beta}`` → HF ``.{weight,bias}`` in-place."""
    remap = []
    for k in list(weights_m.keys()):
        if k.endswith(".LayerNorm.gamma"):
            remap.append((k, k[: -len("gamma")] + "weight"))
        elif k.endswith(".LayerNorm.beta"):
            remap.append((k, k[: -len("beta")] + "bias"))
    for old, new in remap:
        if new not in weights_m:
            weights_m[new] = weights_m[old]


def _dump_layer_pkl(
    weights_pt: dict,
    out_path: str,
    layer_idx: int,
    *,
    label: str,
    drop: bool = True,
) -> None:
    needle = f".layer.{layer_idx}."
    layer_w = {
        k: v for k, v in weights_pt.items() if needle in k and v is not None
    }
    if not layer_w:
        raise RuntimeError(f"no non-None {label} keys for layer {layer_idx}")
    parent = os.path.dirname(os.path.abspath(out_path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    tmp = out_path + ".tmp"
    with open(tmp, "wb") as f:
        pickle.dump(layer_w, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, out_path)
    n = len(layer_w)
    if drop:
        for k in list(weights_pt):
            if needle in k:
                weights_pt[k] = None
    del layer_w
    gc.collect()
    print(
        f"  wrote {out_path} ({n} keys, "
        f"{os.path.getsize(out_path) / (1024**3):.2f} GiB)",
        flush=True,
    )


def _dump_named_pkl(weights_pt: dict, out_path: str, pred, *, label: str) -> None:
    subset = {k: v for k, v in weights_pt.items() if v is not None and pred(k)}
    if not subset:
        raise RuntimeError(f"no non-None keys for {label}")
    tmp = out_path + ".tmp"
    with open(tmp, "wb") as f:
        pickle.dump(subset, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, out_path)
    print(
        f"  wrote {out_path} ({len(subset)} keys, "
        f"{os.path.getsize(out_path) / 1e6:.1f} MB)",
        flush=True,
    )


_REPO = os.path.abspath(os.path.join(_HERE, ".."))
sys.path.insert(0, os.path.join(_REPO, "Plain"))
sys.path.insert(0, _REPO)
from gelu_poly import gelu_ff1_encode_scale  # noqa: E402
from softmax_poly import k_key_encode_scale  # noqa: E402


def _attach_key_encode_scale(
    encoder, dataset: str, *, level: int | str = 1
) -> None:
    """Fallback KEY scale when ``encode_att`` is called without ``key_scale``."""
    encoder._k_key_encode_scale_fn = lambda layer, _lv=level: k_key_encode_scale(
        dataset, layer, _lv
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="mrpc", choices=("mrpc", "rte", "sst2"))
    ap.add_argument(
        "--layers",
        type=int,
        nargs="+",
        default=None,
        help="encode only these layer indices (default: all 0..11)",
    )
    ap.add_argument(
        "--kind",
        choices=("ff", "att", "both"),
        default="both",
        help="which DualRail family to encode (default: both)",
    )
    ap.add_argument(
        "--ff-gelu",
        choices=("both", "low", "high"),
        default="both",
        help="FF pickle(s): low=FC1×1, high=FC1×1/C, both=two files (default)",
    )
    ap.add_argument(
        "--att-softmax",
        choices=("both", "low", "high"),
        default="both",
        help=(
            "ATT pickle(s): KEY bake with Softmax low/high δ2, "
            "both=two files (default)"
        ),
    )
    ap.add_argument(
        "--model",
        default=None,
        help="path to model.safetensors (default: finetuned_weight/{dataset}/model.safetensors)",
    )
    ap.add_argument(
        "--out-dir",
        default=None,
        help="output directory (default: HE/encoded_models/{dataset})",
    )
    ap.add_argument(
        "--skip-pooler",
        action="store_true",
        help="do not re-encode pooler.pkl",
    )
    ap.add_argument(
        "--skip-cls",
        action="store_true",
        help="do not re-encode cls.pkl",
    )
    args = ap.parse_args()
    out_dir = args.out_dir or os.path.join(_HERE, "encoded_models", args.dataset)
    os.makedirs(out_dir, exist_ok=True)
    model_dir = args.model or os.path.join(
        _REPO, "finetuned_weight", args.dataset, "model.safetensors"
    )
    if not os.path.isfile(model_dir):
        raise FileNotFoundError(model_dir)

    layers = list(range(12) if args.layers is None else args.layers)
    do_ff = args.kind in ("ff", "both")
    do_att = args.kind in ("att", "both")
    _remap_cuda_device()
    from ckks import CkksEngine
    from model_encoder import ThorModelEncoder

    params = {
        "logN": 16,
        "scale_bits": 41,
        "num_special_primes": 4,
        "devices": [0],
        "quantum": "pre_quantum",
    }
    print("create engine ...", flush=True)
    engine = CkksEngine(params)

    print("-" * 50)
    print(
        f"Encoding start for {args.dataset} layers={layers} kind={args.kind}",
        flush=True,
    )
    print(f"  model={model_dir}", flush=True)
    print(f"  out_dir={os.path.abspath(out_dir)}", flush=True)

    encoder = ThorModelEncoder(engine, model_dir, dataset=args.dataset)
    _attach_key_encode_scale(encoder, args.dataset)
    encoder.weights_m = dict(encoder.weights_m)
    _normalize_layernorm_keys(encoder.weights_m)
    assert (
        f"bert.encoder.layer.{layers[0]}.output.LayerNorm.weight"
        in encoder.weights_m
    ), "LayerNorm.weight missing after remap — check safetensors key names"
    keys = list(encoder.weights_m.keys())
    encoder.weights_pt = {key: None for key in keys}
    print(f"  LN remap ok; n_keys={len(encoder.weights_m)}", flush=True)

    if not args.skip_pooler:
        encoder.encode_pooler()
        _dump_named_pkl(
            encoder.weights_pt,
            os.path.join(out_dir, "pooler.pkl"),
            lambda k: "pooler" in k.lower(),
            label="pooler",
        )
        for k in list(encoder.weights_pt):
            if "pooler" in k.lower():
                encoder.weights_pt[k] = None
        gc.collect()

    if do_ff:
        ff_tags = (
            ("low", "high")
            if args.ff_gelu == "both"
            else (args.ff_gelu,)
        )
        abs_out = os.path.abspath(out_dir)
        for layer in layers:
            print(f"FF layer {layer} tags={ff_tags}", flush=True)
            first = True
            for i, tag in enumerate(ff_tags):
                scale = gelu_ff1_encode_scale(layer, 0 if tag == "low" else 1)
                rest = first
                print(
                    f"  encode FC1 scale={scale:g} rest={rest} → {tag}",
                    flush=True,
                )
                encoder.encode_ff(
                    layer, fc1_scale=scale, encode_rest=rest
                )
                last = i == len(ff_tags) - 1
                _dump_layer_pkl(
                    encoder.weights_pt,
                    encoded_layer_pkl(
                        args.dataset,
                        "ff",
                        layer,
                        encoded_dir=abs_out,
                        ff_tag=tag,
                    ),
                    layer,
                    label=f"ff/{tag}",
                    drop=last,
                )
                first = False

    if do_att:
        print("-" * 50)
        print(f"Encoding start for {args.dataset} Attention", flush=True)
        encoder = ThorModelEncoder(engine, model_dir, dataset=args.dataset)
        encoder.weights_m = dict(encoder.weights_m)
        _normalize_layernorm_keys(encoder.weights_m)
        keys = list(encoder.weights_m.keys())
        encoder.weights_pt = {key: None for key in keys}
        att_tags = (
            ("low", "high")
            if args.att_softmax == "both"
            else (args.att_softmax,)
        )
        abs_out = os.path.abspath(out_dir)
        for layer in layers:
            print(f"Att layer {layer} tags={att_tags}", flush=True)
            first = True
            for i, tag in enumerate(att_tags):
                sm_lv = 0 if tag == "low" else 1
                scale = k_key_encode_scale(args.dataset, layer, sm_lv)
                rest = first
                print(
                    f"  encode KEY scale={scale:g} rest={rest} → {tag}",
                    flush=True,
                )
                encoder.encode_att(
                    layer, key_scale=scale, encode_rest=rest
                )
                last = i == len(att_tags) - 1
                _dump_layer_pkl(
                    encoder.weights_pt,
                    encoded_layer_pkl(
                        args.dataset,
                        "att",
                        layer,
                        encoded_dir=abs_out,
                        att_tag=tag,
                    ),
                    layer,
                    label=f"att/{tag}",
                    drop=last,
                )
                first = False
        if not args.skip_cls:
            encoder.encode_cls()
            _dump_named_pkl(
                encoder.weights_pt,
                os.path.join(out_dir, "cls.pkl"),
                lambda k: True,
                label="cls",
            )

    print(f"Encoding complete for {args.dataset}", flush=True)
    print("-" * 50)
    for layer in layers:
        if do_ff:
            tags = (
                ("low", "high")
                if args.ff_gelu == "both"
                else (args.ff_gelu,)
            )
            for tag in tags:
                p = encoded_layer_pkl(
                    args.dataset,
                    "ff",
                    layer,
                    encoded_dir=os.path.abspath(out_dir),
                    ff_tag=tag,
                )
                if os.path.isfile(p):
                    print(
                        f"  {p}  {os.path.getsize(p) / (1024**3):.2f} GiB",
                        flush=True,
                    )
        if do_att:
            tags = (
                ("low", "high")
                if args.att_softmax == "both"
                else (args.att_softmax,)
            )
            for tag in tags:
                p = encoded_layer_pkl(
                    args.dataset,
                    "att",
                    layer,
                    encoded_dir=os.path.abspath(out_dir),
                    att_tag=tag,
                )
                if os.path.isfile(p):
                    print(
                        f"  {p}  {os.path.getsize(p) / (1024**3):.2f} GiB",
                        flush=True,
                    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
