
import os
from pathlib import Path
from typing import Optional, Dict, List, Tuple
import numpy as np
import cv2
import matplotlib.pyplot as plt


def visualize_defects(
    original_img: np.ndarray,
    mask_bin: np.ndarray,
    mask_prob: Optional[np.ndarray] = None,
    analysis: Optional[Dict] = None,
    bbox_color: Tuple[int, int, int] = (0, 0, 255),
    contour_color: Tuple[int, int, int] = (0, 255, 0),
    overlay_alpha: float = 0.4
) -> np.ndarray:
    """在原图上绘制缺陷可视化结果

    Args:
        original_img: 原始BGR图像 (H, W, 3)
        mask_bin: 二值分割掩码 (H', W') 或 (H', W')
        mask_prob: 概率掩码 (H', W') 可选
        analysis: analyze_mask的输出结果，含bbox、轮廓等
        bbox_color: 边界框颜色BGR
        contour_color: 轮廓颜色BGR
        overlay_alpha: 掩码叠加透明度

    Returns:
        可视化后的BGR图像
    """
    h, w = original_img.shape[:2]
    output = original_img.copy()

    if mask_bin is not None:
        if mask_bin.shape[:2] != (h, w):
            mask_bin = cv2.resize(
                mask_bin, (w, h), interpolation=cv2.INTER_NEAREST
            )

        overlay = output.copy()
        overlay[mask_bin > 0] = [0, 0, 200]
        output = cv2.addWeighted(overlay, overlay_alpha, output, 1 - overlay_alpha, 0)

    if mask_prob is not None:
        if mask_prob.shape[:2] != (h, w):
            mask_prob = cv2.resize(
                mask_prob, (w, h), interpolation=cv2.INTER_LINEAR
            )
        prob_colored = cv2.applyColorMap(
            (mask_prob * 255).astype(np.uint8), cv2.COLORMAP_JET
        )
        output = cv2.addWeighted(prob_colored, 0.3, output, 0.7, 0)

    if analysis is not None and analysis.get('defects'):
        for i, defect in enumerate(analysis['defects']):
            x, y, bw, bh = defect['bbox']
            cx, cy = defect['center']
            area = defect['area']

            cv2.rectangle(output, (x, y), (x + bw, y + bh), bbox_color, 2)

            if defect.get('contour') is not None:
                cnt = np.array(defect['contour'], dtype=np.int32).reshape(-1, 1, 2)
                cv2.drawContours(output, [cnt], -1, contour_color, 2)

            label = f"#{i+1} A:{area}"
            (tw, th), _ = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1
            )
            lx = max(0, x)
            ly = max(th + 2, y)
            cv2.rectangle(
                output, (lx, ly - th - 2), (lx + tw, ly), bbox_color, -1
            )
            cv2.putText(
                output, label, (lx, ly - 2),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA
            )

        info_lines = [
            f"Defects: {analysis['num_defects']}",
            f"Area: {analysis['defect_area']} px",
            f"Ratio: {analysis['defect_ratio']*100:.2f}%"
        ]
        y_offset = 30
        for line in info_lines:
            (tw, th), _ = cv2.getTextSize(
                line, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2
            )
            cv2.rectangle(
                output, (10, y_offset - th - 4),
                (14 + tw, y_offset + 4), (0, 0, 0), -1
            )
            cv2.putText(
                output, line, (12, y_offset),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA
            )
            y_offset += th + 12

    return output


def create_comparison_grid(
    original_img: np.ndarray,
    mask_bin: np.ndarray,
    mask_prob: Optional[np.ndarray] = None,
    gt_mask: Optional[np.ndarray] = None,
    figsize: Tuple[int, int] = (16, 10),
    save_path: Optional[str] = None
) -> np.ndarray:
    """创建多对比图像网格（原图/概率图/预测/真值）

    Args:
        original_img: BGR图像
        mask_bin: 预测二值掩码
        mask_prob: 预测概率掩码
        gt_mask: 真值二值掩码
        figsize: matplotlib图像大小
        save_path: 可选保存路径

    Returns:
        网格图像（RGB格式的numpy array）
    """
    h, w = original_img.shape[:2]
    rgb_img = cv2.cvtColor(original_img, cv2.COLOR_BGR2RGB)

    if mask_bin.shape[:2] != (h, w):
        mask_bin = cv2.resize(mask_bin, (w, h), interpolation=cv2.INTER_NEAREST)
    if mask_prob is not None and mask_prob.shape[:2] != (h, w):
        mask_prob = cv2.resize(mask_prob, (w, h), interpolation=cv2.INTER_LINEAR)
    if gt_mask is not None and gt_mask.shape[:2] != (h, w):
        gt_mask = cv2.resize(gt_mask, (w, h), interpolation=cv2.INTER_NEAREST)

    has_gt = gt_mask is not None
    has_prob = mask_prob is not None

    n_cols = 2
    n_rows = 1
    if has_prob:
        n_cols += 1
    if has_gt:
        n_cols += 1

    fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize)
    if n_cols == 1:
        axes = [axes]

    idx = 0

    axes[idx].imshow(rgb_img)
    axes[idx].set_title('Original Image', fontsize=12)
    axes[idx].axis('off')
    idx += 1

    if has_prob:
        prob_vis = cv2.applyColorMap(
            (mask_prob * 255).astype(np.uint8), cv2.COLORMAP_JET
        )
        prob_rgb = cv2.cvtColor(prob_vis, cv2.COLOR_BGR2RGB)
        axes[idx].imshow(prob_rgb)
        axes[idx].set_title('Prediction Probability', fontsize=12)
        axes[idx].axis('off')
        idx += 1

    pred_overlay = rgb_img.copy()
    pred_overlay[mask_bin > 0] = [255, 0, 0]
    pred_overlay = cv2.addWeighted(pred_overlay, 0.4, rgb_img, 0.6, 0)
    axes[idx].imshow(pred_overlay)
    axes[idx].set_title('Predicted Mask Overlay', fontsize=12)
    axes[idx].axis('off')
    idx += 1

    if has_gt:
        gt_overlay = rgb_img.copy()
        gt_overlay[gt_mask > 0] = [0, 255, 0]
        gt_overlay = cv2.addWeighted(gt_overlay, 0.4, rgb_img, 0.6, 0)
        axes[idx].imshow(gt_overlay)
        axes[idx].set_title('Ground Truth Overlay', fontsize=12)
        axes[idx].axis('off')
        idx += 1

    plt.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')

    fig.canvas.draw()
    w_fig, h_fig = fig.canvas.get_width_height()
    buf = np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8)
    buf = buf.reshape(h_fig, w_fig, 3)
    plt.close(fig)

    return buf


def draw_batch_grid(
    images: List[np.ndarray],
    titles: Optional[List[str]] = None,
    n_cols: int = 4,
    figsize: Tuple[int, int] = (20, 5),
    save_path: Optional[str] = None
) -> np.ndarray:
    """绘制批量图像网格"""
    n = len(images)
    n_rows = (n + n_cols - 1) // n_cols

    fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize)
    axes = np.array(axes).reshape(-1)

    for i in range(len(axes)):
        if i < n:
            img = images[i]
            if len(img.shape) == 2:
                axes[i].imshow(img, cmap='gray')
            else:
                if img.shape[2] == 3:
                    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB) if img.mean() < 128 else img
                    axes[i].imshow(img_rgb)
                else:
                    axes[i].imshow(img)
            if titles and i < len(titles):
                axes[i].set_title(titles[i], fontsize=10)
        axes[i].axis('off')

    plt.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')

    fig.canvas.draw()
    w_fig, h_fig = fig.canvas.get_width_height()
    buf = np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8)
    buf = buf.reshape(h_fig, w_fig, 3)
    plt.close(fig)

    return buf


def plot_training_curves(
    log_path: str,
    save_path: Optional[str] = None,
    figsize: Tuple[int, int] = (14, 8)
) -> np.ndarray:
    """绘制训练损失/指标曲线"""
    import json

    with open(log_path, 'r', encoding='utf-8') as f:
        logs = json.load(f)

    epochs = [e['epoch'] for e in logs]
    train_loss = [e['train']['total'] for e in logs]
    train_cls = [e['train'].get('cls', 0) for e in logs]
    train_seg = [e['train'].get('seg', 0) for e in logs]
    train_acc = [e['train'].get('cls_accuracy', 0) for e in logs]

    has_val = all('val' in e for e in logs)
    if has_val:
        val_loss = [e['val']['total'] for e in logs]
        val_iou = [e['val'].get('mIoU', 0) for e in logs]
        val_acc = [e['val'].get('cls_accuracy', 0) for e in logs]

    n_cols = 2
    n_rows = 2 if has_val else 1
    fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize)

    if has_val:
        ax1, ax2 = axes[0, 0], axes[0, 1]
        ax3, ax4 = axes[1, 0], axes[1, 1]
    else:
        ax1, ax2 = axes[0], axes[1]
        ax3, ax4 = None, None

    ax1.plot(epochs, train_loss, 'b-', label='Train Loss', linewidth=2)
    if has_val:
        ax1.plot(epochs, val_loss, 'r-', label='Val Loss', linewidth=2)
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Total Loss')
    ax1.set_title('Loss Curve')
    ax1.legend()
    ax1.grid(alpha=0.3)

    ax2.plot(epochs, train_cls, 'b-', label='Train Cls', linewidth=1.5)
    ax2.plot(epochs, train_seg, 'g-', label='Train Seg', linewidth=1.5)
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Loss Components')
    ax2.set_title('Loss Breakdown')
    ax2.legend()
    ax2.grid(alpha=0.3)

    if ax3 is not None:
        ax3.plot(epochs, train_acc, 'b-', label='Train Cls Acc', linewidth=2)
        ax3.plot(epochs, val_acc, 'r-', label='Val Cls Acc', linewidth=2)
        ax3.set_xlabel('Epoch')
        ax3.set_ylabel('Accuracy')
        ax3.set_title('Classification Accuracy')
        ax3.legend()
        ax3.set_ylim(0, 1.05)
        ax3.grid(alpha=0.3)

        ax4.plot(epochs, val_iou, 'r-', linewidth=2)
        ax4.set_xlabel('Epoch')
        ax4.set_ylabel('mIoU')
        ax4.set_title('Validation mIoU')
        ax4.grid(alpha=0.3)

    plt.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')

    fig.canvas.draw()
    w_fig, h_fig = fig.canvas.get_width_height()
    buf = np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8)
    buf = buf.reshape(h_fig, w_fig, 3)
    plt.close(fig)

    return buf
