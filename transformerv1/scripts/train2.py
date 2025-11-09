import os
import sys
import json
import math
import csv  # NEW
import torch
import pathlib
import argparse
import numpy as np
from tqdm import tqdm
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.transformerLM import TransformerLM
from src.optimizer import *
from src.utils import *

# NEW: 纯保存图像用无显示后端
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import wandb

DATA_DIR = pathlib.Path(__file__).resolve().parent.parent / "data"
TRAIN_DATA_PATH = os.path.join(DATA_DIR, "train.dat")
VAL_DATA_PATH = os.path.join(DATA_DIR, "valid.dat")
CONFIG_PATH = "scripts/config.json"

# NEW: 结果输出目录
RESULTS_DIR = pathlib.Path(__file__).resolve().parent.parent / "results"
os.makedirs(RESULTS_DIR, exist_ok=True)

def get_memmap_dataset(path, dtype=np.int32):
    arr = np.memmap(path, dtype=dtype, mode="r")   # 单列token id序列
    return arr

def memmap_val_iterator(memmap_arr, batch_size, max_seq_len):
    N = len(memmap_arr)
    nb = (N-max_seq_len-1)//batch_size
    for bi in range(nb):
        base = bi*batch_size
        x = np.stack([memmap_arr[i:i+max_seq_len] for i in range(base, base+batch_size)])
        y = np.stack([memmap_arr[i+1:i+max_seq_len+1] for i in range(base, base+batch_size)])
        yield torch.tensor(x, dtype=torch.long), torch.tensor(y, dtype=torch.long)

# NEW: 结果保存工具函数
def _write_split_csv(csv_path, steps, losses, accs, ppls):
    with open(csv_path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(["step", "loss", "acc", "ppl"])
        for s, l, a, p in zip(steps, losses, accs, ppls):
            w.writerow([s, l, a, p])

def _plot_metric(save_path, steps_tr, tr_vals, steps_val, val_vals, ylabel):
    plt.figure()
    if len(steps_tr) > 0:
        plt.plot(steps_tr, tr_vals, label='train')
    if len(steps_val) > 0:
        plt.plot(steps_val, val_vals, label='val')
    plt.xlabel('iteration')
    plt.ylabel(ylabel)
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()

def main():
    # 1. 导入模型和配置
    with open(CONFIG_PATH, 'r') as f:
        config = json.load(f)
    model = TransformerLM(**config["model"])

    run=wandb.init(
        config=config,
        project="LM_model",
        entity="transformerLM",
        name="decoder_only_model",
        job_type="training",
        )

    # NEW: 每个实验单独子目录
    exp_name = f"{run.name or 'run'}_{run.id or 'noid'}"
    EXP_DIR = RESULTS_DIR / exp_name
    os.makedirs(EXP_DIR, exist_ok=True)

    params = {}
    for group in config.values():
        params.update(group)

    class DotDict(dict):
        __getattr__ = dict.get
        __setattr__ = dict.__setitem__
        __delattr__ = dict.__delitem__

    args = DotDict(params)

    model, device = to_device_and_compile(model)

    os.makedirs(args.save_path, exist_ok=True)

    # 2. 加载数据集
    train_data = get_memmap_dataset(TRAIN_DATA_PATH)
    val_data = get_memmap_dataset(VAL_DATA_PATH)

    # 3. 构建优化器
    optimizer = MyAdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    # 4. 恢复断点
    start_iter = 0
    if args.resume_checkpoint:
        print(f"Resuming from checkpoint {args.resume_checkpoint}")
        resume_ckpt_path = pathlib.Path(__file__).resolve().parent.parent / f"checkpoints/ckpt_iter{args.resume_checkpoint}.pt"
        start_iter = load_checkpoint(resume_ckpt_path, model, optimizer)
        print(f"Resumed at iteration {start_iter}")

    # NEW: 指标历史（分别存train与val）
    hist = {
        "train": {"step": [], "loss": [], "acc": [], "ppl": []},
        "val":   {"step": [], "loss": [], "acc": [], "ppl": []},
    }

    # NEW: 每次有新val结果时保存csv与曲线
    def save_all_results():
        _write_split_csv(EXP_DIR / "train_metrics.csv",
                         hist["train"]["step"], hist["train"]["loss"], hist["train"]["acc"], hist["train"]["ppl"])
        _write_split_csv(EXP_DIR / "val_metrics.csv",
                         hist["val"]["step"], hist["val"]["loss"], hist["val"]["acc"], hist["val"]["ppl"])
        # 三张曲线图（同一图上有 train 与 val）
        _plot_metric(EXP_DIR / "loss_curve.png",
                     hist["train"]["step"], hist["train"]["loss"],
                     hist["val"]["step"], hist["val"]["loss"],
                     ylabel="Loss")
        _plot_metric(EXP_DIR / "accuracy_curve.png",
                     hist["train"]["step"], hist["train"]["acc"],
                     hist["val"]["step"], hist["val"]["acc"],
                     ylabel="Accuracy")
        _plot_metric(EXP_DIR / "perplexity_curve.png",
                     hist["train"]["step"], hist["train"]["ppl"],
                     hist["val"]["step"], hist["val"]["ppl"],
                     ylabel="Perplexity")

    # 5. 训练loop
    for iteration in tqdm(range(start_iter, args.train_steps), desc="Training"):
        model.train()
        x, y = get_batch(train_data, args.batch_size, args.max_seq_len)
        x, y = x.to(device), y.to(device)

        logits = model(x)
        loss = cross_entropy_loss(
            logits.reshape(-1, logits.shape[-1]),
            y.reshape(-1)
        )

        # 训练指标
        with torch.no_grad():
            pred = logits.argmax(dim=-1)
            train_acc = (pred == y).float().mean().item()
            train_ppl = math.exp(loss.item())

        optimizer.zero_grad()
        loss.backward()
        gradient_clipping(model.parameters(), args.clip_grad_norm)

        # 更新学习率
        lr = lr_cosine_schedule(
            iteration, args.lr, args.min_lr, args.warmup_iters, args.cosine_iters
        )
        for param_group in optimizer.param_groups:
            param_group['lr'] = lr
        optimizer.step()

        # 记录训练日志与历史
        step_idx = iteration + 1
        wandb.log({
            "train/loss": loss.item(),
            "train/acc": train_acc,
            "train/ppl": train_ppl,
            "lr": lr
        }, step=step_idx)

        hist["train"]["step"].append(step_idx)
        hist["train"]["loss"].append(loss.item())
        hist["train"]["acc"].append(train_acc)
        hist["train"]["ppl"].append(train_ppl)

        # 验证
        if step_idx % args.val_interval == 0:
            model.eval()
            with torch.no_grad():
                val_loss_sum = 0.0
                val_tokens = 0
                val_correct = 0

                count = 0
                for x_val, y_val in memmap_val_iterator(val_data, args.batch_size, args.max_seq_len):
                    x_val, y_val = x_val.to(device), y_val.to(device)
                    val_logits = model(x_val)
                    val_loss = cross_entropy_loss(
                        val_logits.reshape(-1, val_logits.shape[-1]),
                        y_val.reshape(-1)
                    )

                    tokens = y_val.numel()
                    val_loss_sum += val_loss.item() * tokens
                    val_tokens += tokens

                    val_pred = val_logits.argmax(dim=-1)
                    val_correct += (val_pred == y_val).sum().item()

                    count += 1
                    if count >= args.val_batches:
                        break

                val_loss_mean = val_loss_sum / max(1, val_tokens)
                val_acc = val_correct / max(1, val_tokens)
                val_ppl = math.exp(val_loss_mean)

                print(f"iter {iteration:05d}: VALID loss = {val_loss_mean:.4f}, acc = {val_acc:.4f}, ppl = {val_ppl:.2f}")

                wandb.log({
                    "val/loss": val_loss_mean,
                    "val/acc": val_acc,
                    "val/ppl": val_ppl
                }, step=step_idx)

                # 记录val历史
                hist["val"]["step"].append(step_idx)
                hist["val"]["loss"].append(val_loss_mean)
                hist["val"]["acc"].append(val_acc)
                hist["val"]["ppl"].append(val_ppl)

                # NEW: 每次验证后保存一次结果与曲线
                save_all_results()

        # 保存模型
        if step_idx % args.save_interval == 0:
            ckpt_name = os.path.join(args.save_path, f"ckpt_iter{step_idx}.pt")
            save_checkpoint(model, optimizer, step_idx, ckpt_name)
            print(f"Checkpoint saved to {ckpt_name}")

    # 训练结束后再完整保存一次
    save_all_results()
    run.finish()

if __name__ == "__main__":
    main()
