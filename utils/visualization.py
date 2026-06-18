"""
可视化模块：混淆矩阵、分类报告热力图、特征词词云、类别分布
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")  # 非交互式后端，避免需要GUI
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from sklearn.metrics import confusion_matrix, classification_report


def _setup_chinese_font():
    """配置matplotlib中文字体，优先使用SimHei"""
    font_names = ["SimHei", "Microsoft YaHei", "STXihei", "STSong", "KaiTi"]
    for name in font_names:
        for f in fm.fontManager.ttflist:
            if f.name == name:
                return f.name
    return "sans-serif"


_CHINESE_FONT = _setup_chinese_font()

# 全局样式设置（Nature风格：简洁、可读性强）
plt.rcParams.update({
    "font.family": _CHINESE_FONT,
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.labelsize": 11,
    "axes.unicode_minus": False,  # 解决负号显示问题
    "figure.dpi": 150,
    "savefig.dpi": 150,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.1,
})


def plot_confusion_matrix(
    y_true, y_pred, class_names: list[str], save_path: str = "output/confusion_matrix.png"
):
    """
    绘制混淆矩阵

    Args:
        y_true: 真实标签
        y_pred: 预测标签
        class_names: 类别名称列表
        save_path: 图片保存路径
    """
    cm = confusion_matrix(y_true, y_pred)
    # 按行归一化（显示召回率）
    cm_norm = cm.astype("float") / cm.sum(axis=1, keepdims=True)
    cm_norm = np.nan_to_num(cm_norm)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))

    # 左图：样本数
    im1 = ax1.imshow(cm, cmap="Blues", aspect="auto")
    ax1.set_title("Confusion Matrix (Counts)", fontweight="bold")
    ax1.set_xlabel("Predicted")
    ax1.set_ylabel("True")
    ax1.set_xticks(range(len(class_names)))
    ax1.set_yticks(range(len(class_names)))
    ax1.set_xticklabels(class_names, rotation=45, ha="right")
    ax1.set_yticklabels(class_names)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax1.text(j, i, str(cm[i, j]), ha="center", va="center",
                     fontsize=8, color="white" if cm[i, j] > cm.max() / 2 else "black")
    plt.colorbar(im1, ax=ax1, shrink=0.8)

    # 右图：归一化比例
    im2 = ax2.imshow(cm_norm, cmap="YlOrRd", aspect="auto", vmin=0, vmax=1)
    ax2.set_title("Confusion Matrix (Normalized by Row)", fontweight="bold")
    ax2.set_xlabel("Predicted")
    ax2.set_ylabel("True")
    ax2.set_xticks(range(len(class_names)))
    ax2.set_yticks(range(len(class_names)))
    ax2.set_xticklabels(class_names, rotation=45, ha="right")
    ax2.set_yticklabels(class_names)
    for i in range(cm_norm.shape[0]):
        for j in range(cm_norm.shape[1]):
            ax2.text(j, i, f"{cm_norm[i, j]:.2f}", ha="center", va="center",
                     fontsize=8, color="white" if cm_norm[i, j] > 0.5 else "black")
    plt.colorbar(im2, ax=ax2, shrink=0.8)

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig.savefig(save_path)
    plt.close(fig)


def plot_classification_report_heatmap(
    y_true, y_pred, class_names: list[str], save_path: str = "output/classification_report.png"
):
    """
    将分类报告绘制为热力图

    Args:
        y_true: 真实标签
        y_pred: 预测标签
        class_names: 类别名称列表
        save_path: 图片保存路径
    """
    report = classification_report(y_true, y_pred, target_names=class_names, output_dict=True)

    metrics = ["precision", "recall", "f1-score"]
    data = []
    for name in class_names:
        row = [report[name][m] for m in metrics]
        data.append(row)

    # 添加 macro avg / weighted avg
    data.append([report["macro avg"][m] for m in metrics])
    row_labels = class_names + ["macro avg"]
    data.append([report["weighted avg"][m] for m in metrics])
    row_labels.append("weighted avg")

    data = np.array(data)

    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(data, cmap="RdYlGn", aspect="auto", vmin=0, vmax=1)
    ax.set_title("Classification Report", fontweight="bold")
    ax.set_xticks(range(len(metrics)))
    ax.set_xticklabels(metrics)
    ax.set_yticks(range(len(row_labels)))
    ax.set_yticklabels(row_labels)

    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            ax.text(j, i, f"{data[i, j]:.3f}", ha="center", va="center", fontsize=9)

    plt.colorbar(im, ax=ax, shrink=0.8)
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig.savefig(save_path)
    plt.close(fig)


def plot_top_features(
    feature_dict: dict[str, list[tuple]], save_path: str = "output/top_features.png"
):
    """
    绘制各类别Top特征词条形图（每类显示Top-10词）

    Args:
        feature_dict: {类别名: [(词, TF-IDF权重), ...]}
        save_path: 图片保存路径
    """
    n_classes = len(feature_dict)
    if n_classes == 0:
        return

    n_cols = min(3, n_classes)
    n_rows = (n_classes + n_cols - 1) // n_cols

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(6 * n_cols, 4 * n_rows))
    if n_rows * n_cols == 1:
        axes = np.array([axes])
    axes = np.atleast_1d(axes).flatten()

    for idx, (name, keywords) in enumerate(feature_dict.items()):
        ax = axes[idx]
        if not keywords:
            ax.set_title(f"{name} (no data)")
            continue
        words, weights = zip(*keywords[:10][::-1])  # 取Top-10并反转（条形图自下而上）
        colors = plt.cm.Blues(np.linspace(0.4, 0.9, len(words)))
        ax.barh(range(len(words)), weights, color=colors, edgecolor="gray", linewidth=0.3)
        ax.set_yticks(range(len(words)))
        ax.set_yticklabels(words, fontsize=9)
        ax.set_title(name, fontweight="bold")
        ax.set_xlabel("Mean TF-IDF Weight")
        ax.set_xlim(0, max(weights) * 1.2 if weights else 1)

    # 隐藏多余的子图
    for idx in range(n_classes, len(axes)):
        axes[idx].set_visible(False)

    plt.suptitle("Top-10 TF-IDF Keywords per Category", fontweight="bold", y=1.01)
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig.savefig(save_path)
    plt.close(fig)


def plot_accuracy_bar(
    train_acc: float, test_acc: float, save_path: str = "output/accuracy.png"
):
    """绘制训练集与测试集准确率对比柱状图"""
    fig, ax = plt.subplots(figsize=(5, 4))
    bars = ax.bar(["Train Accuracy", "Test Accuracy"], [train_acc, test_acc],
                  color=["#5B9BD5", "#ED7D31"], edgecolor="gray", linewidth=0.5)
    for bar, val in zip(bars, [train_acc, test_acc]):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() - 0.05,
                f"{val:.2%}", ha="center", va="top", fontsize=12, fontweight="bold",
                color="white")
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("Accuracy")
    ax.set_title("Model Accuracy: Train vs Test", fontweight="bold")
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig.savefig(save_path)
    plt.close(fig)
