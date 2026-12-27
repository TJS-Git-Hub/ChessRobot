"""
train_swinv2.py
中国象棋盘面识别模型微调与训练主引擎：
- CUDA 微调，使用空棋盘和独立特写切片动态合成训练样本
- 40 张标准开局图用于选模，按相同原图比较 Nano 与导出的 Tiny
- 实时记录训练状态至 training_progress.json
- 训练完成后自动生成：
  1. 训练/验证损失与准确率曲线图 (loss_and_accuracy_curves.png)
  2. 16类混淆矩阵热力图 (confusion_matrix.png)
  3. 基线与新模型全量对比柱状图 (baseline_vs_finetuned_comparison.png)
  4. 量化评估指标报告 (evaluation_metrics.json)
  5. 最佳模型权重 (best_layout_swinv2.pth) 及 ONNX 导出
"""

import os
import hashlib
import sys
import time
import json
import numpy as np
import cv2
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# 强制 UTF-8 输出
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')
if hasattr(sys.stderr, 'reconfigure'):
    sys.stderr.reconfigure(encoding='utf-8')

project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from recognition import training_checks as checks
from recognition.dataset_generator import (
    SyntheticChessDataset, RealValDataset, DICT_CATE_NAMES, CLASSES_LIST, CHAR_TO_IDX,
)
from recognition.onnx_pipeline import ChessRecognizer
from recognition.model_swinv2 import ChessBoardRecognizer, export_to_onnx


def paired_validation(raw_dir):
    """Run Nano before refinement and prepare Tiny inputs from the same warps."""
    recognizer = ChessRecognizer(enable_physics_refine=False)
    crops, baseline = [], []
    digest = hashlib.sha256()
    for _, warped in checks.opening_boards(recognizer, raw_dir, range(1, 41)):
        grid, _, _ = recognizer.classify_board(warped)
        baseline.append([CHAR_TO_IDX[c] for row in grid for c in row])
        cropped = warped[25:475, 25:425]
        digest.update(cropped.tobytes())
        crops.append(cv2.resize(cropped, (256, 256)))

    dataset = RealValDataset(crops=crops)
    provenance = {
        "split": "indoor_normal_0001..0040, standard opening, model selection",
        "preprocessing": "center 400x450 BGR, Nano 280x315, Tiny 256x256, no rule refinement",
        "crops_sha256": digest.hexdigest(),
        "pose_sha256": sha256_file(recognizer.pose_model_path),
        "nano_sha256": sha256_file(recognizer.classifier_model_path),
    }
    return dataset, np.asarray(baseline), provenance


def sha256_file(path):
    with open(path, "rb") as stream:
        return hashlib.sha256(stream.read()).hexdigest()


def score_openings(predictions, targets):
    for array in (targets, predictions):
        if (array.ndim != 2 or array.shape[1] != 90 or not array.size
                or not np.issubdtype(array.dtype, np.integer)
                or array.min() < 0 or array.max() >= len(CLASSES_LIST)):
            raise ValueError("Invalid board predictions or labels")
    if predictions.shape != targets.shape:
        raise ValueError("Mismatched board counts")

    cm = np.zeros((len(CLASSES_LIST), len(CLASSES_LIST)), dtype=np.int64)
    np.add.at(cm, (targets.ravel(), predictions.ravel()), 1)
    per_class = {}
    for idx, name in enumerate(CLASSES_LIST):
        total = int(cm[idx].sum())
        correct = int(cm[idx, idx])
        per_class[name] = {
            "total": total, "correct": correct,
            "accuracy_pct": round(100 * correct / total, 2) if total else None,
        }
    matches = predictions == targets
    perfect = matches.all(axis=1)
    return {
        "boards": len(targets),
        "correct_boards": int(perfect.sum()),
        "correct_cells": int(matches.sum()),
        "cell_accuracy_pct": round(100 * int(matches.sum()) / matches.size, 2),
        "full_board_match_pct": round(100 * int(perfect.sum()) / len(perfect), 2),
        "per_class_accuracy": per_class,
    }, cm


def evaluate_export(path, loader, baseline, provenance, best_cell=None, best_board=None):
    dataset = loader.dataset
    checks.require_count(len(dataset), 40)
    labels = np.tile(dataset.gt_labels, (len(dataset), 1))
    predicted = checks.exported_predictions(path, loader, 16, board=True)
    nano, _ = score_openings(baseline, labels)
    tiny, cm = score_openings(predicted, labels)
    cross = tiny["per_class_accuracy"]
    return {
        "validation": {**provenance, "tiny_sha256": sha256_file(path)},
        "selection_cell_accuracy_pct": round(best_cell, 2) if best_cell is not None else None,
        "selection_full_board_match_pct": round(best_board, 2) if best_board is not None else None,
        "final_cell_accuracy_pct": tiny["cell_accuracy_pct"],
        "final_full_board_100pct_match_pct": tiny["full_board_match_pct"],
        "baseline_cell_accuracy_pct": nano["cell_accuracy_pct"],
        "baseline_full_board_match_pct": nano["full_board_match_pct"],
        "corner_black_rook_accuracy_pct": cross["black_rook"]["accuracy_pct"],
        "red_knight_accuracy_pct": cross["red_knight"]["accuracy_pct"],
        "classes": CLASSES_LIST,
        "per_class_accuracy": cross,
        "baseline_nano": nano,
        "exported_tiny": tiny,
    }, cm


def write_evaluation(results_dir, eval_metrics, cm):
    """Regenerate the paired ONNX report without reconstructing a training history."""
    nano, tiny = eval_metrics["baseline_nano"], eval_metrics["exported_tiny"]

    metrics_file = os.path.join(results_dir, "evaluation_metrics.json")
    with open(metrics_file, "w", encoding="utf-8") as f:
        json.dump(eval_metrics, f, indent=2, ensure_ascii=False, allow_nan=False)
    print(f"✅ [评估报告] 量化数据已写入: {metrics_file}")

    # =========================================================================
    # 图表 2: 16x16 混淆矩阵热力图
    # =========================================================================
    plt.figure(figsize=(11, 9))
    short_labels = [DICT_CATE_NAMES[c] for c in CLASSES_LIST]
    plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    plt.title(f'Tiny ONNX Opening Validation ({cm.sum():,} Intersections)', fontsize=13, fontweight='bold')
    plt.colorbar()
    tick_marks = np.arange(len(short_labels))
    plt.xticks(tick_marks, short_labels, fontsize=10)
    plt.yticks(tick_marks, short_labels, fontsize=10)

    # 标注文案
    thresh = cm.max() / 2.
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            val = cm[i, j]
            if val > 0:
                plt.text(j, i, format(val, 'd'),
                         horizontalalignment="center",
                         color="white" if val > thresh else "black",
                         fontsize=8)

    plt.ylabel('Opening Template Label', fontsize=11)
    plt.xlabel('Predicted Label', fontsize=11)
    plt.tight_layout()
    cm_plot_path = os.path.join(results_dir, "confusion_matrix.png")
    plt.savefig(cm_plot_path, dpi=200)
    plt.close()
    print(f"✅ [图表生成] 混淆矩阵图已生成: {cm_plot_path}")

    # =========================================================================
    # 图表 3: 开源基线 vs 本次微调新模型量化对比柱状图
    # =========================================================================
    plt.figure(figsize=(11, 6))
    categories = ['Single Cell\nAccuracy', 'Full-Board 100%\nExact Match', 'Corner Black Rook\n(r) Accuracy', 'Red Knight\n(N) Accuracy']

    def plot_values(scores):
        values = [scores["cell_accuracy_pct"], scores["full_board_match_pct"]]
        for name in ("black_rook", "red_knight"):
            rate = scores["per_class_accuracy"][name]["accuracy_pct"]
            values.append(rate if rate is not None else np.nan)
        return values

    baseline_vals, finetuned_vals = plot_values(nano), plot_values(tiny)

    x = np.arange(len(categories))
    width = 0.35

    rects1 = plt.bar(x - width/2, baseline_vals, width, label='Nano ONNX', color='#e74c3c')
    rects2 = plt.bar(x + width/2, finetuned_vals, width, label='Fine-Tuned Tiny ONNX', color='#2ecc71')

    plt.ylabel('Accuracy (%)', fontsize=11)
    plt.title('Opening Validation Before Rule Refinement', fontsize=13, fontweight='bold')
    plt.xticks(x, categories, fontsize=10)
    plt.ylim(0, 119)
    plt.grid(axis='y', linestyle=':', alpha=0.6)
    plt.legend(loc='upper center', ncol=2)

    # 柱状图上标数值
    def autolabel(rects):
        for rect in rects:
            height = rect.get_height()
            if not np.isfinite(height):
                continue
            plt.annotate(f'{height:.2f}%',
                        xy=(rect.get_x() + rect.get_width() / 2, height),
                        xytext=(0, 3),  # 3 points vertical offset
                        textcoords="offset points",
                        ha='center', va='bottom', fontsize=10, fontweight='bold')

    autolabel(rects1)
    autolabel(rects2)

    plt.tight_layout()
    comp_plot_path = os.path.join(results_dir, "baseline_vs_finetuned_comparison.png")
    plt.savefig(comp_plot_path, dpi=200)
    plt.close()
    print(f"✅ [图表生成] 对比柱状图已生成: {comp_plot_path}")


def main():
    checks.require_exporter()
    with checks.staged_outputs(os.path.join(project_root, "recognition")) as stage:
        train(stage)
    print("已更新检查点、ONNX 和评估结果")


def train(stage):
    print("=" * 70)
    print("🚀 [ChessRobot] 启动中国象棋盘面识别模型 GPU 微调训练系统")
    print("=" * 70)

    # 1. 硬件校验
    if not torch.cuda.is_available():
        raise RuntimeError("❌ 错误: 未检测到可用 CUDA GPU，严禁使用 CPU 训练！")
    
    device = torch.device("cuda:0")
    gpu_name = torch.cuda.get_device_name(0)
    print(f"✅ [硬件就绪] 检测到本地显卡: {gpu_name}")
    print(f"✅ [显存分配] 总显存: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")

    # 2. 目录准备
    empty_boards_dir = os.path.join(project_root, "recognition", "data", "rectified_empty_boards")
    cutouts_dir = os.path.join(project_root, "recognition", "data", "piece_cutouts")
    raw_dir = os.path.join(project_root, "recognition", "data", "raw_dataset", "indoor_normal")
    results_dir = stage / "evaluation_results"
    results_dir.mkdir()
    models_onnx_dir = stage / "models" / "onnx"

    # 3. 超参数配置 (CUDA 微调)
    EPOCHS = 25
    BATCH_SIZE = 16
    SAMPLES_PER_EPOCH = 1280  # 80 batches per epoch
    LR = 8.0e-5  # 平滑微调学习率
    WEIGHT_DECAY = 1e-2

    print(f"📊 [训练配置] 总轮数 (Epochs): {EPOCHS}")
    print(f"📊 [训练配置] 批大小 (Batch Size): {BATCH_SIZE}")
    print(f"📊 [训练配置] 每轮动态合成样本数: {SAMPLES_PER_EPOCH} 张高增强盘面")
    print(f"📊 [训练配置] 初始学习率: {LR}, 优化器: AdamW + CosineAnnealingLR")

    # 4. 构建数据集与加载器
    train_dataset = SyntheticChessDataset(
        empty_boards_dir=empty_boards_dir,
        cutouts_dir=cutouts_dir,
        samples_per_epoch=SAMPLES_PER_EPOCH,
        target_size=(256, 256),
        is_training=True
    )
    val_dataset, baseline, provenance = paired_validation(raw_dir)

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        pin_memory=True
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=True
    )

    # 5. 模型初始化 (如存在历史检查点则继续微调，并记录初始权重来源)
    best_model_path = os.path.join(project_root, "recognition", "best_layout_swinv2.pth")
    if os.path.exists(best_model_path):
        print(f"🔹 [增量微调] 检测到已有检查点，加载已有最佳权重: {best_model_path}")
        model = ChessBoardRecognizer(pretrained=False).to(device)
        provenance["initial_checkpoint_sha256"] = sha256_file(best_model_path)
        model.load_state_dict(torch.load(best_model_path, map_location=device, weights_only=True))
    else:
        print("🔹 [模型就绪] 正在加载 Swin Transformer V2 Tiny 骨干网络预训练权重...")
        model = ChessBoardRecognizer(pretrained=True).to(device)

    # 6. 损失函数 (空点 0.35 权重，棋子 1.0~1.5 权重，标签平滑 0.08)
    class_weights = torch.ones(16, dtype=torch.float32, device=device)
    class_weights[0] = 0.35  # point '.' 空交叉点降权
    class_weights[1] = 1.0   # other 'x'
    class_weights[2] = 1.5   # red_king 'K'
    class_weights[9] = 1.5   # black_king 'k'
    class_weights[6] = 1.2   # red_rook 'R'
    class_weights[13] = 1.4  # black_rook 'r' (重点增强防误判)
    class_weights[5] = 1.3   # red_knight 'N' (重点增强防误判)

    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.08)

    optimizer = AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=1e-6)
    scaler = torch.amp.GradScaler("cuda")

    # 7. 训练监控与进度记录
    progress_file = os.path.join(project_root, "recognition", "training_progress.json")
    history = {
        "train_loss": [],
        "val_loss": [],
        "real_cell_acc": [],
        "real_full_board_acc": [],
        "lr": [],
        "epoch_times": []
    }

    best_val_full_acc = -1.0
    best_val_cell_acc = -1.0
    best_model_path = stage / "best_layout_swinv2.pth"

    start_all_time = time.time()
    print("🟢 [启动训练] 开始执行全流程迭代...")

    for epoch in range(1, EPOCHS + 1):
        epoch_start = time.time()
        model.train()
        total_train_loss = 0.0
        train_batches = 0
        updated = False

        for images, targets in train_loader:
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)  # (B, 90)

            optimizer.zero_grad()
            with torch.amp.autocast("cuda"):
                logits = model(images)  # (B, 90, 16)
                checks.check_batch(logits, targets, 16, board=True)
                loss = criterion(logits.view(-1, 16), targets.view(-1))
                checks.check_loss(loss)

            scaler.scale(loss).backward()
            scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            # AMP skips a step on gradient overflow and lowers its scale.
            updated |= scaler.get_scale() >= scale

            total_train_loss += loss.item()
            train_batches += 1

        checks.require_count(train_batches, len(train_loader))
        if not updated:
            raise ValueError("All optimizer steps were skipped")
        avg_train_loss = total_train_loss / train_batches
        current_lr = scheduler.get_last_lr()[0]
        scheduler.step()

        # 验证评估 (使用固定开局模板选模)
        model.eval()
        total_val_loss = 0.0
        val_batches = 0
        correct_cells = 0
        total_cells = 0
        perfect_boards = 0
        total_boards = 0

        with torch.no_grad():
            for images, targets in val_loader:
                images = images.to(device, non_blocking=True)
                targets = targets.to(device, non_blocking=True)

                with torch.amp.autocast("cuda"):
                    logits = model(images)
                    checks.check_batch(logits, targets, 16, board=True)
                    val_loss = criterion(logits.view(-1, 16), targets.view(-1))
                    checks.check_loss(val_loss)

                total_val_loss += val_loss.item()
                val_batches += 1

                preds = torch.argmax(logits, dim=-1)  # (B, 90)
                is_correct = (preds == targets)  # (B, 90)

                correct_cells += is_correct.sum().item()
                total_cells += targets.numel()

                board_perfect = (is_correct.sum(dim=-1) == 90)  # (B,)
                perfect_boards += board_perfect.sum().item()
                total_boards += targets.shape[0]

        checks.require_count(total_boards, len(val_dataset))
        checks.require_count(total_cells, 90 * total_boards)
        avg_val_loss = total_val_loss / val_batches
        cell_acc = 100 * correct_cells / total_cells
        full_board_acc = 100 * perfect_boards / total_boards
        epoch_time = time.time() - epoch_start

        # 记录历史
        history["train_loss"].append(round(avg_train_loss, 4))
        history["val_loss"].append(round(avg_val_loss, 4))
        history["real_cell_acc"].append(round(cell_acc, 2))
        history["real_full_board_acc"].append(round(full_board_acc, 2))
        history["lr"].append(current_lr)
        history["epoch_times"].append(round(epoch_time, 2))

        # 保存最佳权重
        is_best = False
        if full_board_acc > best_val_full_acc or (full_board_acc == best_val_full_acc and cell_acc > best_val_cell_acc):
            best_val_full_acc = full_board_acc
            best_val_cell_acc = cell_acc
            checks.save_checkpoint(model, best_model_path)
            is_best = True

        elapsed_total = time.time() - start_all_time
        remaining_time = (elapsed_total / epoch) * (EPOCHS - epoch)

        # 写入实时进度文件
        progress_data = {
            "epoch": epoch,
            "total_epochs": EPOCHS,
            "train_loss": round(avg_train_loss, 4),
            "val_loss": round(avg_val_loss, 4),
            "cell_acc": round(cell_acc, 2),
            "full_board_acc": round(full_board_acc, 2),
            "best_full_acc": round(best_val_full_acc, 2),
            "best_cell_acc": round(best_val_cell_acc, 2),
            "lr": f"{current_lr:.6f}",
            "elapsed_sec": round(elapsed_total, 1),
            "remaining_sec": round(remaining_time, 1),
            "is_best": is_best
        }
        with open(progress_file, "w", encoding="utf-8") as pf:
            json.dump(progress_data, pf, indent=2, ensure_ascii=False)

        best_flag = " ⭐ [NEW BEST]" if is_best else ""
        print(f"[{epoch:02d}/{EPOCHS:02d}] 耗时:{epoch_time:.1f}s | TrainLoss:{avg_train_loss:.4f} | ValLoss:{avg_val_loss:.4f} | 真实交叉点准度:{cell_acc:.2f}% | 真实全盘100%命中率:{full_board_acc:.1f}%{best_flag}")

    print("\n" + "=" * 70)
    print("🏁 [训练完成] 正在加载最佳权重并执行全面深度量化评估与图表生成...")
    print("=" * 70)

    # 加载最佳模型
    model.load_state_dict(torch.load(best_model_path, map_location=device, weights_only=True))
    model.eval()

    # 导出 ONNX
    onnx_export_path = os.path.join(models_onnx_dir, "layout_swinv2_tiny_finetuned.onnx")
    export_to_onnx(model, onnx_export_path, device='cuda')

    eval_metrics, cm = evaluate_export(
        onnx_export_path, val_loader, baseline, provenance, best_val_cell_acc, best_val_full_acc,
    )
    write_evaluation(results_dir, eval_metrics, cm)
    nano, tiny = eval_metrics["baseline_nano"], eval_metrics["exported_tiny"]

    # =========================================================================
    # 图表 1: 训练/验证损失与准确率收敛曲线 (4 子图)
    # =========================================================================
    plt.figure(figsize=(14, 10))
    epochs_range = list(range(1, EPOCHS + 1))

    # 子图 1: 损失曲线
    plt.subplot(2, 2, 1)
    plt.plot(epochs_range, history["train_loss"], 'b-', label='Train Loss (Synthetic + Aug)', linewidth=2)
    plt.plot(epochs_range, history["val_loss"], 'r--', label='Val Loss (Opening Boards)', linewidth=2)
    plt.title('Training & Validation Loss Convergence', fontsize=12, fontweight='bold')
    plt.xlabel('Epoch', fontsize=10)
    plt.ylabel('CrossEntropy Loss', fontsize=10)
    plt.grid(True, linestyle=':', alpha=0.6)
    plt.legend()

    # 子图 2: 真实交叉点准确率
    plt.subplot(2, 2, 2)
    plt.plot(epochs_range, history["real_cell_acc"], 'g-', label='Opening Validation by Intersection (%)', linewidth=2)
    plt.axhline(y=nano['cell_accuracy_pct'], color='orange', linestyle='--', label='Nano ONNX')
    plt.title('Opening Validation by Intersection', fontsize=12, fontweight='bold')
    plt.xlabel('Epoch', fontsize=10)
    plt.ylabel('Accuracy (%)', fontsize=10)
    plt.ylim([0, 101])
    plt.grid(True, linestyle=':', alpha=0.6)
    plt.legend()

    # 子图 3: 真实全盘 100% 命中率
    plt.subplot(2, 2, 3)
    plt.plot(epochs_range, history["real_full_board_acc"], 'm-', label='Opening Validation by Board (%)', linewidth=2)
    plt.axhline(y=nano['full_board_match_pct'], color='orange', linestyle='--', label='Nano ONNX')
    plt.title('Full-Board 100% Exact Match Rate (All 90 Intersections Correct)', fontsize=12, fontweight='bold')
    plt.xlabel('Epoch', fontsize=10)
    plt.ylabel('100% Perfect Boards (%)', fontsize=10)
    plt.ylim([0, 105])
    plt.grid(True, linestyle=':', alpha=0.6)
    plt.legend()

    # 子图 4: 学习率调度
    plt.subplot(2, 2, 4)
    plt.plot(epochs_range, history["lr"], 'c-', label='Learning Rate (Cosine)', linewidth=2)
    plt.title('Cosine Annealing Learning Rate Schedule', fontsize=12, fontweight='bold')
    plt.xlabel('Epoch', fontsize=10)
    plt.ylabel('Learning Rate', fontsize=10)
    plt.grid(True, linestyle=':', alpha=0.6)
    plt.legend()

    plt.tight_layout()
    curve_plot_path = os.path.join(results_dir, "loss_and_accuracy_curves.png")
    plt.savefig(curve_plot_path, dpi=200)
    plt.close()
    print(f"✅ [图表生成] 训练曲线图已生成: {curve_plot_path}")

    print("\n" + "=" * 70)
    print("开局模板匹配结果（规则纠偏前）")
    for name, scores in [("Nano", nano), ("Tiny", tiny)]:
        print(f"{name} ONNX 开局验证：交点 {scores['cell_accuracy_pct']:.2f}% | "
              f"整盘 {scores['correct_boards']}/{scores['boards']}")
    print("=" * 70)


if __name__ == "__main__":
    main()

