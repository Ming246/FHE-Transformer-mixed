"""
BERT 微调 - MRPC / RTE / SST2 / MNLI / CoLA / QNLI
统一微调脚本，通过 TASK_NAME 切换任务
"""
import os
import sys
import torch
from sklearn.metrics import accuracy_score, matthews_corrcoef
from datetime import datetime
from datasets import load_from_disk
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    DataCollatorWithPadding,
    TrainerCallback,
)

# ===================== 配置区 =====================
# 用法：python3 2.FineTuning_bert.py cola
#       python3 2.FineTuning_bert.py rte 13   # 可选第二参数：随机种子
SUPPORTED_TASKS = ["mrpc", "rte", "sst2", "mnli", "cola", "qnli"]
TASK_NAME = sys.argv[1] if len(sys.argv) > 1 else "mrpc"
assert TASK_NAME in SUPPORTED_TASKS, f"不支持的任务：{TASK_NAME}；可选 {SUPPORTED_TASKS}"
TRAIN_SEED = int(sys.argv[2]) if len(sys.argv) > 2 else 42

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
LOCAL_MODEL_PATH = os.path.join(_REPO_ROOT, "bert_weight")
LOCAL_DATA_ROOT = os.path.join(_REPO_ROOT, "glue_datasets")
SAVE_FINETUNED_PATH = os.path.join(_REPO_ROOT, "finetuned_weight", TASK_NAME)

# 各任务超参（小数据集 RTE/CoLA/MRPC 加长训练 + 更大有效 batch，按 epoch 留最优）
_DEFAULT_HPARAMS = {
    "epochs": 3,
    "lr": 2e-5,
    "weight_decay": 0.01,
    "warmup_ratio": 0.06,
    "batch_size": 8,
    "grad_accum": 2,
}
TASK_HPARAMS: dict[str, dict] = {
    "rte": {
        # train 仅 ~2.5k：多 epoch + 有效 batch 32，靠 load_best_model_at_end 防过拟合
        "epochs": 10,
        "lr": 2e-5,
        "weight_decay": 0.01,
        "warmup_ratio": 0.1,
        "batch_size": 16,
        "grad_accum": 2,
    },
    "cola": {
        "epochs": 8,
        "lr": 2e-5,
        "weight_decay": 0.01,
        "warmup_ratio": 0.1,
        "batch_size": 16,
        "grad_accum": 2,
    },
    "mrpc": {
        "epochs": 5,
        "lr": 2e-5,
        "weight_decay": 0.01,
        "warmup_ratio": 0.1,
        "batch_size": 16,
        "grad_accum": 2,
    },
}
_hp = {**_DEFAULT_HPARAMS, **TASK_HPARAMS.get(TASK_NAME, {})}
TRAIN_EPOCHS = int(_hp["epochs"])
LEARNING_RATE = float(_hp["lr"])
WEIGHT_DECAY = float(_hp["weight_decay"])
WARMUP_RATIO = float(_hp["warmup_ratio"])
MAX_SEQ_LENGTH = 128
BATCH_SIZE = int(_hp["batch_size"])
GRADIENT_ACCUMULATION_STEPS = int(_hp["grad_accum"])
LOG_STEP = 10
NUM_LABELS = 3 if TASK_NAME == "mnli" else 2
METRIC_FOR_BEST = "matthews_correlation" if TASK_NAME == "cola" else "accuracy"

TASK_DESCRIPTIONS = {
    "mrpc": "句子对语义相似度判断",
    "rte": "句子对蕴含判断",
    "sst2": "情感分析（单句）",
    "mnli": "自然语言推断（premise/hypothesis，3 分类）",
    "cola": "语言可接受性判断（单句，MCC）",
    "qnli": "问答蕴含判断（question/sentence）",
}
# ============================================

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"✅ 使用设备：{device}")
print(f"✅ 当前任务：{TASK_NAME.upper()} - {TASK_DESCRIPTIONS[TASK_NAME]}")
print(f"✅ 分类类别数：{NUM_LABELS}")
print(f"✅ 最优模型指标：{METRIC_FOR_BEST}")
print(
    f"✅ 超参：epochs={TRAIN_EPOCHS} lr={LEARNING_RATE} "
    f"batch={BATCH_SIZE}×{GRADIENT_ACCUMULATION_STEPS} "
    f"warmup={WARMUP_RATIO} wd={WEIGHT_DECAY} seed={TRAIN_SEED}"
)


def compute_metrics(eval_pred):
    predictions, labels = eval_pred
    predictions = predictions.argmax(axis=1)
    metrics = {"accuracy": float(accuracy_score(labels, predictions))}
    if TASK_NAME == "cola":
        metrics["matthews_correlation"] = float(matthews_corrcoef(labels, predictions))
    return metrics


print(f"\n✅ 加载本地预训练BERT模型：{LOCAL_MODEL_PATH}")
tokenizer = AutoTokenizer.from_pretrained(LOCAL_MODEL_PATH)
model = AutoModelForSequenceClassification.from_pretrained(
    LOCAL_MODEL_PATH, num_labels=NUM_LABELS
)

data_path = os.path.join(LOCAL_DATA_ROOT, TASK_NAME)
print(f"✅ 加载本地数据集：{data_path}")
dataset = load_from_disk(data_path)


def preprocess_function(examples):
    if TASK_NAME in ("sst2", "cola"):
        return tokenizer(
            examples["sentence"],
            truncation=True,
            max_length=MAX_SEQ_LENGTH,
        )
    if TASK_NAME == "mnli":
        return tokenizer(
            examples["premise"],
            examples["hypothesis"],
            truncation=True,
            max_length=MAX_SEQ_LENGTH,
        )
    if TASK_NAME == "qnli":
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


tokenized_dataset = dataset.map(preprocess_function, batched=True)
data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

steps_per_epoch = max(
    1,
    len(tokenized_dataset["train"]) // (BATCH_SIZE * GRADIENT_ACCUMULATION_STEPS),
)
warmup_steps = int(WARMUP_RATIO * steps_per_epoch * TRAIN_EPOCHS)

training_args = TrainingArguments(
    output_dir=SAVE_FINETUNED_PATH,
    num_train_epochs=TRAIN_EPOCHS,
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
    save_total_limit=3,
    load_best_model_at_end=True,
    metric_for_best_model=METRIC_FOR_BEST,
    greater_is_better=True,
    fp16=torch.cuda.is_available(),
    report_to="none",
    disable_tqdm=False,
    seed=TRAIN_SEED,
    data_seed=TRAIN_SEED,
)


class PrintProgressCallback(TrainerCallback):
    def __init__(self):
        super().__init__()
        self.is_training = False

    def on_train_begin(self, args, state, control, **kwargs):
        self.is_training = True

    def on_train_end(self, args, state, control, **kwargs):
        self.is_training = False

    def on_log(self, args, state, control, logs=None, **kwargs):
        if self.is_training and logs and "loss" in logs:
            loss = logs.get("loss", "N/A")
            lr = logs.get("learning_rate", "N/A")
            loss_str = f"{float(loss):.4f}" if isinstance(loss, (int, float)) else str(loss)
            lr_str = f"{float(lr):.2e}" if isinstance(lr, (int, float)) else str(lr)
            print(f"  Step {state.global_step} | loss: {loss_str} | lr: {lr_str}")

    def on_epoch_end(self, args, state, control, **kwargs):
        if self.is_training:
            print(f"\n✅ Epoch {state.epoch} 完成！")


trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_dataset["train"],
    eval_dataset=tokenized_dataset["validation"],
    processing_class=tokenizer,
    data_collator=data_collator,
    compute_metrics=compute_metrics,
    callbacks=[PrintProgressCallback()],
)

print("\n📊 评估【未微调】的初始模型性能...")
initial_results = trainer.evaluate()
initial_acc = initial_results["eval_accuracy"]
initial_mcc = initial_results.get("eval_matthews_correlation")
print(f"初始验证集准确率：{initial_acc:.4f}")
if initial_mcc is not None:
    print(f"初始验证集 MCC：    {initial_mcc:.4f}")

print(f"\n🚀 开始微调 BERT on {TASK_NAME.upper()} 数据集...")
print(f"   有效批大小：{BATCH_SIZE * GRADIENT_ACCUMULATION_STEPS}")
print(f"   训练样本数：{len(tokenized_dataset['train'])}")
print(f"   验证样本数：{len(tokenized_dataset['validation'])}")
trainer.train()

trainer.save_model(SAVE_FINETUNED_PATH)
tokenizer.save_pretrained(SAVE_FINETUNED_PATH)
print(f"\n🎉 微调完成！最优模型已保存至：{SAVE_FINETUNED_PATH}")

print(f"\n📊 在 {TASK_NAME.upper()} 验证集上评估最终最优模型...")
val_results = trainer.evaluate()
val_acc = val_results["eval_accuracy"]
val_loss = val_results["eval_loss"]
val_mcc = val_results.get("eval_matthews_correlation")
best_val_metric = trainer.state.best_metric
print(f"✅ 最终验证集准确率：{val_acc:.4f}")
print(f"✅ 最终验证集损失：  {val_loss:.4f}")
if val_mcc is not None:
    print(f"✅ 最终验证集 MCC：   {val_mcc:.4f}")

print("\nℹ️  跳过测试集评估（GLUE 测试集标签均为 -1，未公开）")

acc_improvement = val_acc - initial_acc
acc_improvement_pct = (acc_improvement / max(initial_acc, 1e-8)) * 100

print(f"\n{'=' * 60}")
print(f"📈 微调效果对比 - {TASK_NAME.upper()}")
print(f"{'=' * 60}")
print(f"   微调前验证集准确率：{initial_acc:.4f}")
print(f"   微调后验证集准确率：{val_acc:.4f}")
print(f"   绝对提升：          +{acc_improvement:.4f}")
print(f"   相对提升：          +{acc_improvement_pct:.2f}%")
if val_mcc is not None and initial_mcc is not None:
    print(f"   微调前 MCC：        {initial_mcc:.4f}")
    print(f"   微调后 MCC：        {val_mcc:.4f}")
print(f"{'=' * 60}")

mcc_row = ""
if val_mcc is not None and initial_mcc is not None:
    mcc_row = (
        f"| 验证集 MCC | {initial_mcc:.4f} | {val_mcc:.4f} | "
        f"**{val_mcc - initial_mcc:+.4f}** |\n"
    )

readme_content = f"""# BERT 微调结果报告 - {TASK_NAME.upper()} 数据集

> 生成时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

---

## 一、基础信息

| 项目 | 值 |
|------|-----|
| 基础模型 | bert-base-uncased |
| 微调任务 | {TASK_NAME.upper()} - {TASK_DESCRIPTIONS[TASK_NAME]} |
| 分类类别 | {NUM_LABELS} 分类 |
| 硬件 | RTX 4060 8G 笔记本显卡 |
| 混合精度 | FP16 |

---

## 二、训练超参数

| 参数 | 值 |
|------|-----|
| 训练轮数 (Epochs) | {TRAIN_EPOCHS} |
| 学习率 (Learning Rate) | {LEARNING_RATE} |
| 权重衰减 (Weight Decay) | {WEIGHT_DECAY} |
| 预热比例 (Warmup Ratio) | {WARMUP_RATIO} |
| 最大序列长度 | {MAX_SEQ_LENGTH} |
| 单卡批大小 | {BATCH_SIZE} |
| 梯度累积步数 | {GRADIENT_ACCUMULATION_STEPS} |
| 有效批大小 | {BATCH_SIZE * GRADIENT_ACCUMULATION_STEPS} |
| 最优模型指标 | {METRIC_FOR_BEST} |
| 随机种子 | 42 |

---

## 三、数据集统计

| 数据集划分 | 样本数 |
|-----------|--------|
| 训练集 (train) | {len(tokenized_dataset['train'])} |
| 验证集 (validation) | {len(tokenized_dataset['validation'])} |
| 测试集 (test) | {len(tokenized_dataset['test']) if 'test' in tokenized_dataset else 'N/A'} |

---

## 四、⭐ 微调前后性能对比（核心结果）

| 指标 | 微调前 | 微调后 | 提升 |
|------|--------|--------|------|
| 验证集准确率 | {initial_acc:.4f} | {val_acc:.4f} | **+{acc_improvement:.4f}** (+{acc_improvement_pct:.2f}%) |
| 验证集损失 | - | {val_loss:.4f} | - |
{mcc_row}| 训练最优轮次 | - | Best (自动选择) | - |

### 关键结论

- 微调前准确率：**{initial_acc:.4f}**（预训练 BERT 直接推理，分类头随机初始化）
- 微调后准确率：**{val_acc:.4f}**
- **绝对提升：+{acc_improvement:.4f}**
- **相对提升：+{acc_improvement_pct:.2f}%**

---

## 五、测试集说明

⚠️ GLUE Benchmark 的测试集标签**均未公开**（标签值为 -1）。
如需获取测试集分数，请将预测结果提交至：
👉 https://gluebenchmark.com/submit

---

## 六、训练策略说明

- 使用 `load_best_model_at_end=True`，自动保存验证集上最优的模型
- 评估指标：`{METRIC_FOR_BEST}`
- 每个 epoch 结束后进行一次验证集评估
- FP16 混合精度训练，减少显存占用
- 梯度累积 {GRADIENT_ACCUMULATION_STEPS} 步，等效增大批大小
"""

readme_path = os.path.join(SAVE_FINETUNED_PATH, "README.md")
with open(readme_path, "w", encoding="utf-8") as f:
    f.write(readme_content)
print(f"\n📄 详细训练报告已生成：{readme_path}")

summary_path = os.path.join(SAVE_FINETUNED_PATH, "result_summary.txt")
with open(summary_path, "w", encoding="utf-8") as f:
    f.write(f"task={TASK_NAME}\n")
    f.write(f"initial_val_acc={initial_acc:.6f}\n")
    f.write(f"final_val_acc={val_acc:.6f}\n")
    f.write(f"final_val_loss={val_loss:.6f}\n")
    if val_mcc is not None:
        f.write(f"initial_val_mcc={initial_mcc:.6f}\n")
        f.write(f"final_val_mcc={val_mcc:.6f}\n")
    f.write(f"acc_improvement={acc_improvement:.6f}\n")
    f.write(f"acc_improvement_pct={acc_improvement_pct:.2f}\n")
    f.write(f"best_val_metric={best_val_metric:.6f}\n")
    f.write(f"metric_for_best={METRIC_FOR_BEST}\n")
    f.write(f"epochs={TRAIN_EPOCHS}\n")
    f.write(f"learning_rate={LEARNING_RATE}\n")
    f.write(f"weight_decay={WEIGHT_DECAY}\n")
    f.write(f"warmup_ratio={WARMUP_RATIO}\n")
    f.write(f"batch_size={BATCH_SIZE}\n")
    f.write(f"grad_accum={GRADIENT_ACCUMULATION_STEPS}\n")
    f.write(f"seed={TRAIN_SEED}\n")
    f.write(f"timestamp={datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
print(f"📄 结果摘要已保存：{summary_path}")

print(f"\n{'=' * 60}")
print(f"🎉 {TASK_NAME.upper()} 微调全部完成！")
print(f"   模型权重：{SAVE_FINETUNED_PATH}")
print(f"   验证准确率：{initial_acc:.4f} → {val_acc:.4f} (+{acc_improvement:.4f})")
if val_mcc is not None and initial_mcc is not None:
    print(f"   验证 MCC：    {initial_mcc:.4f} → {val_mcc:.4f}")
print(f"{'=' * 60}")
