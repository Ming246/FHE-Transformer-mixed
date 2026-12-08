"""
BERT 微调 + 非线性输入范围正则（推理图不变）。

仅在训练 loss 上对 Softmax / GeLU / LN 输入加 hinge 惩罚，不改推理算子。
用法：
  python3 Plain/2b.FineTuning_bert_range.py mrpc
  python3 Plain/2b.FineTuning_bert_range.py mrpc --epochs 1
"""
from __future__ import annotations

import argparse
import csv
import functools
import json
import os
import sys
from datetime import datetime
from typing import Any

import torch
import torch.nn.functional as F
from datasets import load_from_disk
from sklearn.metrics import accuracy_score, matthews_corrcoef
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainerCallback,
    TrainingArguments,
)

# ===================== 配置 =====================
SUPPORTED_TASKS = ["mrpc", "rte", "sst2", "mnli", "cola", "qnli"]
_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
LOCAL_MODEL_PATH = os.path.join(_REPO_ROOT, "bert_weight")
LOCAL_DATA_ROOT = os.path.join(_REPO_ROOT, "glue_datasets")

SOFTMAX_ABS_BOUND = 20.0
GELU_ABS_BOUND = 80.0
# LN 输入按 token 的 hidden 方差上界（有效 token）；压 L9/L10 尖峰
LN_VAR_MAX = 64.0
LN_VAR_MIN = 0.02  # 过小也罚一点，避免塌缩

LAMBDA_SOFTMAX = 1e-2
LAMBDA_GELU = 1e-2
LAMBDA_LN = 5e-2

NUM_LAYERS = 12
MAX_SEQ_LENGTH = 128
LEARNING_RATE = 2e-5
WEIGHT_DECAY = 0.01
WARMUP_RATIO = 0.06
BATCH_SIZE = 8
GRADIENT_ACCUMULATION_STEPS = 2
LOG_STEP = 20
# =================================================


class RangePenaltyState:
    """Collect differentiable range penalties during one forward."""

    __slots__ = ("softmax", "gelu", "ln", "enabled")

    def __init__(self) -> None:
        self.enabled = True
        self.clear()

    def clear(self) -> None:
        self.softmax: list[torch.Tensor] = []
        self.gelu: list[torch.Tensor] = []
        self.ln: list[torch.Tensor] = []

    def total(self) -> torch.Tensor | float:
        parts: list[torch.Tensor] = []
        if self.softmax:
            parts.append(LAMBDA_SOFTMAX * torch.stack(self.softmax).mean())
        if self.gelu:
            parts.append(LAMBDA_GELU * torch.stack(self.gelu).mean())
        if self.ln:
            parts.append(LAMBDA_LN * torch.stack(self.ln).mean())
        if not parts:
            return 0.0
        return torch.stack(parts).sum()

    def breakdown(self) -> dict[str, float]:
        def _m(xs: list[torch.Tensor]) -> float:
            if not xs:
                return 0.0
            return float(torch.stack(xs).mean().detach().cpu())

        return {
            "pen_softmax": _m(self.softmax),
            "pen_gelu": _m(self.gelu),
            "pen_ln": _m(self.ln),
        }


def _hinge_abs(x: torch.Tensor, bound: float) -> torch.Tensor:
    over = F.relu(x.float().abs() - float(bound))
    return (over * over).mean()


def _hinge_var(var: torch.Tensor, vmin: float, vmax: float) -> torch.Tensor:
    hi = F.relu(var.float() - float(vmax))
    lo = F.relu(float(vmin) - var.float())
    return (hi * hi + lo * lo).mean()


def install_range_hooks(model, state: RangePenaltyState) -> list[Any]:
    """
    Patch attention / GeLU / LayerNorm for training-time penalties.
    Returns restore handles; inference after restore is vanilla BERT.
    """
    restores: list[Any] = []

    # Force eager attention so score path is stable under transformers versions.
    if hasattr(model, "config"):
        try:
            model.config._attn_implementation = "eager"
        except Exception:
            pass

    for i in range(NUM_LAYERS):
        layer = model.bert.encoder.layer[i]

        # ----- Softmax scores (pre-mask) -----
        attn_self = layer.attention.self
        orig_attn = attn_self.forward

        def make_attn(orig_fn, attn_module, st: RangePenaltyState):
            @functools.wraps(orig_fn)
            def patched(
                hidden_states,
                attention_mask=None,
                head_mask=None,
                encoder_hidden_states=None,
                encoder_attention_mask=None,
                past_key_value=None,
                output_attentions=False,
                **kwargs,
            ):
                out = orig_fn(
                    hidden_states,
                    attention_mask=attention_mask,
                    head_mask=head_mask,
                    encoder_hidden_states=encoder_hidden_states,
                    encoder_attention_mask=encoder_attention_mask,
                    past_key_value=past_key_value,
                    output_attentions=output_attentions,
                    **kwargs,
                )
                if st.enabled and hidden_states.requires_grad:
                    key_in = (
                        encoder_hidden_states
                        if encoder_hidden_states is not None
                        else hidden_states
                    )
                    mixed_q = attn_module.query(hidden_states)
                    mixed_k = attn_module.key(key_in)
                    bsz = mixed_q.size(0)
                    head_dim = attn_module.attention_head_size
                    n_heads = attn_module.num_attention_heads

                    def _transpose(x):
                        x = x.view(bsz, -1, n_heads, head_dim)
                        return x.permute(0, 2, 1, 3)

                    scores = torch.matmul(
                        _transpose(mixed_q), _transpose(mixed_k).transpose(-1, -2)
                    )
                    scores = scores / (head_dim**0.5)
                    st.softmax.append(_hinge_abs(scores, SOFTMAX_ABS_BOUND))
                return out

            return patched

        attn_self.forward = make_attn(orig_attn, attn_self, state)
        restores.append(("attr", attn_self, "forward", orig_attn))

        # ----- GeLU input (intermediate dense output) -----
        inter = layer.intermediate
        orig_inter = inter.forward

        def make_inter(orig_fn, inter_mod, st: RangePenaltyState):
            @functools.wraps(orig_fn)
            def patched(hidden_states):
                # BertIntermediate: dense -> act
                h = inter_mod.dense(hidden_states)
                if st.enabled and h.requires_grad:
                    st.gelu.append(_hinge_abs(h, GELU_ABS_BOUND))
                return inter_mod.intermediate_act_fn(h)

            return patched

        inter.forward = make_inter(orig_inter, inter, state)
        restores.append(("attr", inter, "forward", orig_inter))

        # ----- LayerNorm input variance (ln1 + ln2) -----
        for ln in (layer.attention.output.LayerNorm, layer.output.LayerNorm):
            orig_ln = ln.forward

            def make_ln(orig_fn, ln_mod, st: RangePenaltyState):
                @functools.wraps(orig_fn)
                def patched(hidden_states, *args, **kwargs):
                    if st.enabled and hidden_states.requires_grad:
                        # per-token variance over hidden dim
                        var = hidden_states.float().var(dim=-1, unbiased=False)
                        mask = getattr(ln_mod, "_range_attn_mask", None)
                        if mask is not None:
                            m = mask.reshape(var.shape[0], var.shape[1]).to(
                                dtype=var.dtype
                            )
                            # only valid tokens
                            w = (m > 0).to(dtype=var.dtype)
                            if w.sum() > 0:
                                # hinge on valid token variances
                                pen = _hinge_var(
                                    var[w > 0], LN_VAR_MIN, LN_VAR_MAX
                                )
                                st.ln.append(pen)
                        else:
                            st.ln.append(
                                _hinge_var(var.reshape(-1), LN_VAR_MIN, LN_VAR_MAX)
                            )
                    return orig_fn(hidden_states, *args, **kwargs)

                return patched

            ln.forward = make_ln(orig_ln, ln, state)
            restores.append(("attr", ln, "forward", orig_ln))

    return restores


def restore_range_hooks(restores: list[Any]) -> None:
    for kind, obj, name, orig in restores:
        if kind == "attr":
            setattr(obj, name, orig)
            if hasattr(obj, "_range_attn_mask"):
                delattr(obj, "_range_attn_mask")


def attach_attn_mask(model, attention_mask: torch.Tensor | None) -> None:
    if attention_mask is None:
        return
    for i in range(NUM_LAYERS):
        layer = model.bert.encoder.layer[i]
        for ln in (layer.attention.output.LayerNorm, layer.output.LayerNorm):
            ln._range_attn_mask = attention_mask


class RangeRegularizedTrainer(Trainer):
    def __init__(self, *args, range_state: RangePenaltyState, **kwargs):
        super().__init__(*args, **kwargs)
        self.range_state = range_state
        self._last_range_logs: dict[str, float] = {}

    def compute_loss(
        self, model, inputs, return_outputs=False, num_items_in_batch=None, **kwargs
    ):
        self.range_state.clear()
        self.range_state.enabled = model.training
        attach_attn_mask(model, inputs.get("attention_mask"))
        outputs = model(**inputs)
        loss = outputs["loss"] if isinstance(outputs, dict) else outputs.loss
        reg = self.range_state.total()
        if isinstance(reg, torch.Tensor):
            loss = loss + reg
            self._last_range_logs = {
                "range_reg": float(reg.detach().cpu()),
                **self.range_state.breakdown(),
            }
        else:
            self._last_range_logs = {
                "range_reg": 0.0,
                "pen_softmax": 0.0,
                "pen_gelu": 0.0,
                "pen_ln": 0.0,
            }
        return (loss, outputs) if return_outputs else loss


class PrintProgressCallback(TrainerCallback):
    def __init__(self, trainer_ref: dict):
        super().__init__()
        self.trainer_ref = trainer_ref

    def on_log(self, args, state, control, logs=None, **kwargs):
        if not logs or "loss" not in logs:
            return
        tr = self.trainer_ref.get("trainer")
        extra = ""
        if tr is not None and getattr(tr, "_last_range_logs", None):
            r = tr._last_range_logs
            extra = (
                f" | range={r.get('range_reg', 0):.4f}"
                f" sm={r.get('pen_softmax', 0):.4f}"
                f" gelu={r.get('pen_gelu', 0):.4f}"
                f" ln={r.get('pen_ln', 0):.4f}"
            )
        loss = logs.get("loss")
        lr = logs.get("learning_rate")
        loss_str = f"{float(loss):.4f}" if isinstance(loss, (int, float)) else str(loss)
        lr_str = f"{float(lr):.2e}" if isinstance(lr, (int, float)) else str(lr)
        print(f"  Step {state.global_step} | loss: {loss_str} | lr: {lr_str}{extra}")


@torch.no_grad()
def measure_ranges(model, dataloader, device, max_batches: int | None = None) -> dict:
    """Eval-time range probe (no penalty); same stats style as finetuned_infer CSV."""
    model.eval()
    stats = {
        "softmax": [[float("inf"), float("-inf")] for _ in range(NUM_LAYERS)],
        "gelu": [[float("inf"), float("-inf")] for _ in range(NUM_LAYERS)],
        "ln1": [[float("inf"), float("-inf")] for _ in range(NUM_LAYERS)],
        "ln2": [[float("inf"), float("-inf")] for _ in range(NUM_LAYERS)],
    }
    captures: dict[str, Any] = {"i": None, "kind": None}

    # temporary measure hooks (detach-only)
    restores = []

    for i in range(NUM_LAYERS):
        layer = model.bert.encoder.layer[i]
        attn_self = layer.attention.self
        orig_attn = attn_self.forward

        def make_attn(orig_fn, attn_module, li):
            @functools.wraps(orig_fn)
            def patched(hidden_states, attention_mask=None, **kwargs):
                key_in = hidden_states
                mixed_q = attn_module.query(hidden_states)
                mixed_k = attn_module.key(key_in)
                bsz = mixed_q.size(0)
                head_dim = attn_module.attention_head_size
                n_heads = attn_module.num_attention_heads

                def _transpose(x):
                    x = x.view(bsz, -1, n_heads, head_dim)
                    return x.permute(0, 2, 1, 3)

                scores = torch.matmul(
                    _transpose(mixed_q), _transpose(mixed_k).transpose(-1, -2)
                ) / (head_dim**0.5)
                smin = float(scores.min().cpu())
                smax = float(scores.max().cpu())
                stats["softmax"][li][0] = min(stats["softmax"][li][0], smin)
                stats["softmax"][li][1] = max(stats["softmax"][li][1], smax)
                return orig_fn(hidden_states, attention_mask=attention_mask, **kwargs)

            return patched

        attn_self.forward = make_attn(orig_attn, attn_self, i)
        restores.append((attn_self, orig_attn))

        inter = layer.intermediate
        orig_inter = inter.forward

        def make_inter(orig_fn, inter_mod, li):
            @functools.wraps(orig_fn)
            def patched(hidden_states):
                h = inter_mod.dense(hidden_states)
                smin = float(h.min().cpu())
                smax = float(h.max().cpu())
                stats["gelu"][li][0] = min(stats["gelu"][li][0], smin)
                stats["gelu"][li][1] = max(stats["gelu"][li][1], smax)
                return inter_mod.intermediate_act_fn(h)

            return patched

        inter.forward = make_inter(orig_inter, inter, i)
        restores.append((inter, orig_inter))

        for kind, ln in (
            ("ln1", layer.attention.output.LayerNorm),
            ("ln2", layer.output.LayerNorm),
        ):
            orig_ln = ln.forward

            def make_ln(orig_fn, li, knd, ln_mod):
                @functools.wraps(orig_fn)
                def patched(hidden_states, *args, **kwargs):
                    var = hidden_states.float().var(dim=-1, unbiased=False)
                    mask = getattr(ln_mod, "_range_attn_mask", None)
                    if mask is not None:
                        m = mask.reshape(var.shape[0], var.shape[1])
                        vv = var[m > 0]
                    else:
                        vv = var.reshape(-1)
                    if vv.numel():
                        vmin = float(vv.min().cpu())
                        vmax = float(vv.max().cpu())
                        stats[knd][li][0] = min(stats[knd][li][0], vmin)
                        stats[knd][li][1] = max(stats[knd][li][1], vmax)
                    return orig_fn(hidden_states, *args, **kwargs)

                return patched

            ln.forward = make_ln(orig_ln, i, kind, ln)
            restores.append((ln, orig_ln))

    n_batches = 0
    for batch in dataloader:
        batch = {k: v.to(device) for k, v in batch.items() if torch.is_tensor(v)}
        attach_attn_mask(model, batch.get("attention_mask"))
        model(**batch)
        n_batches += 1
        if max_batches is not None and n_batches >= max_batches:
            break

    for obj, orig in restores:
        obj.forward = orig
        if hasattr(obj, "_range_attn_mask"):
            delattr(obj, "_range_attn_mask")

    return stats


def write_range_csv(path: str, stats: dict) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["Layer", "NonLinear", "min", "max", "stat_kind"])
        for i in range(NUM_LAYERS):
            w.writerow(
                [i, "Softmax", stats["softmax"][i][0], stats["softmax"][i][1], "element"]
            )
            w.writerow(
                [i, "LayerNorm1", stats["ln1"][i][0], stats["ln1"][i][1], "variance"]
            )
            w.writerow(
                [i, "GeLU", stats["gelu"][i][0], stats["gelu"][i][1], "element"]
            )
            w.writerow(
                [i, "LayerNorm2", stats["ln2"][i][0], stats["ln2"][i][1], "variance"]
            )


def summarize_violations(stats: dict) -> dict[str, Any]:
    sm_bad = [
        i
        for i in range(NUM_LAYERS)
        if stats["softmax"][i][0] < -SOFTMAX_ABS_BOUND
        or stats["softmax"][i][1] > SOFTMAX_ABS_BOUND
    ]
    gelu_bad = [
        i
        for i in range(NUM_LAYERS)
        if stats["gelu"][i][0] < -GELU_ABS_BOUND
        or stats["gelu"][i][1] > GELU_ABS_BOUND
    ]
    ln2_bad = [
        i for i in range(NUM_LAYERS) if stats["ln2"][i][1] > LN_VAR_MAX
    ]
    return {
        "softmax_layers_out": sm_bad,
        "gelu_layers_out": gelu_bad,
        "ln2_layers_out": ln2_bad,
        "softmax_global": [
            min(r[0] for r in stats["softmax"]),
            max(r[1] for r in stats["softmax"]),
        ],
        "gelu_global": [
            min(r[0] for r in stats["gelu"]),
            max(r[1] for r in stats["gelu"]),
        ],
        "ln2_max_per_layer": [stats["ln2"][i][1] for i in range(NUM_LAYERS)],
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("task", nargs="?", default="mrpc", choices=SUPPORTED_TASKS)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument(
        "--skip-train",
        action="store_true",
        help="only measure ranges of an existing out dir",
    )
    args = ap.parse_args()
    task = args.task
    epochs = args.epochs if args.epochs is not None else (5 if task == "cola" else 3)
    num_labels = 3 if task == "mnli" else 2
    metric_for_best = "matthews_correlation" if task == "cola" else "accuracy"
    # 与普通微调并列：finetuned_weight_range/{task}/（目录名不含 range 后缀）
    save_dir = os.path.join(_REPO_ROOT, "finetuned_weight_range", task)
    os.makedirs(save_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device={device} task={task} epochs={epochs}")
    print(
        f"bounds: softmax±{SOFTMAX_ABS_BOUND} gelu±{GELU_ABS_BOUND} "
        f"ln_var∈[{LN_VAR_MIN},{LN_VAR_MAX}]"
    )
    print(
        f"lambdas: sm={LAMBDA_SOFTMAX} gelu={LAMBDA_GELU} ln={LAMBDA_LN}"
    )
    print(f"save_dir={save_dir}")

    tokenizer = AutoTokenizer.from_pretrained(LOCAL_MODEL_PATH)
    model = AutoModelForSequenceClassification.from_pretrained(
        LOCAL_MODEL_PATH, num_labels=num_labels, attn_implementation="eager"
    )

    data_path = os.path.join(LOCAL_DATA_ROOT, task)
    dataset = load_from_disk(data_path)

    def preprocess(examples):
        if task in ("sst2", "cola"):
            return tokenizer(
                examples["sentence"], truncation=True, max_length=MAX_SEQ_LENGTH
            )
        if task == "mnli":
            return tokenizer(
                examples["premise"],
                examples["hypothesis"],
                truncation=True,
                max_length=MAX_SEQ_LENGTH,
            )
        if task == "qnli":
            return tokenizer(
                examples["question"],
                examples["sentence"],
                truncation=True,
                max_length=MAX_SEQ_LENGTH,
            )
        return tokenizer(
            examples["sentence1"],
            examples["sentence2"],
            truncation=True,
            max_length=MAX_SEQ_LENGTH,
        )

    tokenized = dataset.map(preprocess, batched=True)
    collator = DataCollatorWithPadding(tokenizer=tokenizer)

    def compute_metrics(eval_pred):
        preds, labels = eval_pred
        preds = preds.argmax(axis=1)
        out = {"accuracy": float(accuracy_score(labels, preds))}
        if task == "cola":
            out["matthews_correlation"] = float(matthews_corrcoef(labels, preds))
        return out

    steps_per_epoch = max(
        1,
        len(tokenized["train"]) // (BATCH_SIZE * GRADIENT_ACCUMULATION_STEPS),
    )
    warmup_steps = int(WARMUP_RATIO * steps_per_epoch * epochs)

    training_args = TrainingArguments(
        output_dir=save_dir,
        num_train_epochs=epochs,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        gradient_accumulation_steps=GRADIENT_ACCUMULATION_STEPS,
        learning_rate=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
        warmup_steps=warmup_steps,
        logging_steps=LOG_STEP,
        logging_first_step=True,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model=metric_for_best,
        greater_is_better=True,
        fp16=torch.cuda.is_available(),
        report_to="none",
        disable_tqdm=False,
        seed=42,
        remove_unused_columns=True,
    )

    range_state = RangePenaltyState()
    restores = install_range_hooks(model, range_state)
    trainer_ref: dict = {}
    trainer = RangeRegularizedTrainer(
        model=model,
        args=training_args,
        train_dataset=tokenized["train"],
        eval_dataset=tokenized["validation"],
        processing_class=tokenizer,
        data_collator=collator,
        compute_metrics=compute_metrics,
        callbacks=[PrintProgressCallback(trainer_ref)],
        range_state=range_state,
    )
    trainer_ref["trainer"] = trainer

    if not args.skip_train:
        print("\n评估未微调初始模型...")
        # disable range pens for clean eval loss
        range_state.enabled = False
        init = trainer.evaluate()
        print(f"initial val acc={init['eval_accuracy']:.4f}")
        range_state.enabled = True

        print("\n开始带范围正则的微调...")
        trainer.train()
        trainer.save_model(save_dir)
        tokenizer.save_pretrained(save_dir)

        range_state.enabled = False
        final = trainer.evaluate()
        print(f"final val acc={final['eval_accuracy']:.4f}")
        with open(os.path.join(save_dir, "result_summary.txt"), "w") as f:
            f.write(f"task={task}\n")
            f.write(f"initial_val_acc={init['eval_accuracy']:.6f}\n")
            f.write(f"final_val_acc={final['eval_accuracy']:.6f}\n")
            f.write(f"softmax_bound={SOFTMAX_ABS_BOUND}\n")
            f.write(f"gelu_bound={GELU_ABS_BOUND}\n")
            f.write(f"ln_var_max={LN_VAR_MAX}\n")
            f.write(f"lambda_softmax={LAMBDA_SOFTMAX}\n")
            f.write(f"lambda_gelu={LAMBDA_GELU}\n")
            f.write(f"lambda_ln={LAMBDA_LN}\n")
            f.write(f"epochs={epochs}\n")
            f.write(f"timestamp={datetime.now().isoformat()}\n")

    # Remove training patches before range probe (re-install measure hooks separately)
    restore_range_hooks(restores)

    # Reload best weights for clean measure
    model = AutoModelForSequenceClassification.from_pretrained(
        save_dir, num_labels=num_labels, attn_implementation="eager"
    ).to(device)

    from torch.utils.data import DataLoader

    # strip non-model columns for dataloader
    cols = ["input_ids", "attention_mask", "token_type_ids", "label", "labels"]
    ev = tokenized["validation"].remove_columns(
        [c for c in tokenized["validation"].column_names if c not in cols]
    )
    loader = DataLoader(ev, batch_size=BATCH_SIZE, collate_fn=collator)
    print("\n测量验证集上的非线性输入范围（无截断）...")
    stats = measure_ranges(model, loader, device)
    csv_path = os.path.join(save_dir, "nonlinear_range_val.csv")
    write_range_csv(csv_path, stats)
    viol = summarize_violations(stats)
    with open(os.path.join(save_dir, "range_violations.json"), "w") as f:
        json.dump(viol, f, indent=2)
    print(f"wrote {csv_path}")
    print("violations:", json.dumps(viol, indent=2))
    print(
        f"ln2 max by layer: "
        + ", ".join(f"L{i}:{v:.1f}" for i, v in enumerate(viol["ln2_max_per_layer"]))
    )
    ok = (
        not viol["softmax_layers_out"]
        and not viol["gelu_layers_out"]
        and not viol["ln2_layers_out"]
    )
    print("RANGE_OK" if ok else "RANGE_STILL_OUT")
    # Always 0 after a completed train+measure so batch drivers with set -e continue.
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
