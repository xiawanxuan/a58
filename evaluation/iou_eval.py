
import os
import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import yaml
import numpy as np
import cv2
import torch
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from models.unet import build_unet
from utils.defect_classifier import (
    augment_defect_list_with_classification,
    summarize_batch_classification,
    format_classification_report,
    DEFECT_TYPES,
    DEFECT_TYPE_KEYS
)
from data.augment import (
    letterbox_resize_image, letterbox_resize_mask, letterbox_normalize_to_tensor
)


def load_config(config_path: str) -> dict:
    with open(config_path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


def get_device(device_str: str = 'auto') -> torch.device:
    if device_str == 'auto':
        if torch.cuda.is_available():
            return torch.device('cuda')
        elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            return torch.device('mps')
        else:
            return torch.device('cpu')
    return torch.device(device_str)


class WaferEvalDataset(Dataset):
    """评估数据集（含真值掩码）"""

    def __init__(
        self,
        split_json_path: str,
        config: dict,
        mask_dir: Optional[str] = None
    ):
        with open(split_json_path, 'r', encoding='utf-8') as f:
            self.samples: List[Dict] = json.load(f)

        self.config = config
        ds_cfg = config.get('dataset', {})
        self.img_size = tuple(ds_cfg.get('image_size', [512, 512]))
        norm_cfg = ds_cfg.get('normalize', {
            'mean': [0.485, 0.456, 0.406],
            'std': [0.229, 0.224, 0.225]
        })
        self.mean = np.array(norm_cfg['mean'], dtype=np.float32)
        self.std = np.array(norm_cfg['std'], dtype=np.float32)

        self.mask_dir = Path(mask_dir) if mask_dir else None

    def __len__(self) -> int:
        return len(self.samples)

    def _load_mask(self, filename: str, original_size: Tuple[int, int]) -> Optional[np.ndarray]:
        if self.mask_dir is None:
            return None
        base = Path(filename).stem
        for ext in ['.png', '.jpg', '.bmp', '.tif']:
            mp = self.mask_dir / f'{base}{ext}'
            if mp.exists():
                mask = cv2.imread(str(mp), cv2.IMREAD_GRAYSCALE)
                if mask is not None:
                    return (mask > 0).astype(np.uint8)
        return None

    def __getitem__(self, idx: int) -> Dict:
        sample = self.samples[idx]
        img_path = sample['path']
        label = sample['label']
        filename = sample['filename']

        img = cv2.imread(img_path, cv2.IMREAD_COLOR)
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        original_h, original_w = img_rgb.shape[:2]

        resized, meta = letterbox_resize_image(
            img_rgb, self.img_size, border_pad=8
        )
        tensor = letterbox_normalize_to_tensor(resized, self.mean, self.std)

        gt_mask = self._load_mask(filename, (original_h, original_w))

        return {
            'image': tensor,
            'filename': filename,
            'filepath': img_path,
            'label': int(label),
            'original_size': (original_h, original_w),
            'gt_mask': gt_mask if gt_mask is not None else np.zeros((original_h, original_w), dtype=np.uint8),
            'letterbox_meta': meta
        }


def analyze_pred_mask_for_eval(
    pred_mask: np.ndarray,
    original_size: Tuple[int, int],
    min_area: int = 10
) -> Dict:
    """评估专用掩码连通域分析（复用分割掩码解析逻辑）

    Args:
        pred_mask: 预测二值掩码 (H, W) uint8
        original_size: 原始图像尺寸 (H, W)
        min_area: 最小缺陷面积

    Returns:
        analyze_mask 结构化输出字典
    """
    h, w = original_size
    total_pixels = h * w

    mask = pred_mask
    if mask.shape[:2] != (h, w):
        mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)

    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
        mask, connectivity=8
    )

    defects = []
    total_area = 0

    for i in range(1, num_labels):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area < min_area:
            continue
        x = int(stats[i, cv2.CC_STAT_LEFT])
        y = int(stats[i, cv2.CC_STAT_TOP])
        bw = int(stats[i, cv2.CC_STAT_WIDTH])
        bh = int(stats[i, cv2.CC_STAT_HEIGHT])
        cx = float(centroids[i][0])
        cy = float(centroids[i][1])

        component_mask = (labels == i).astype(np.uint8)
        contours, _ = cv2.findContours(
            component_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        contour = None
        if contours:
            contour = contours[0].reshape(-1, 2).tolist()

        defects.append({
            'area': area,
            'bbox': [x, y, bw, bh],
            'center': [cx, cy],
            'contour': contour
        })
        total_area += area

    return {
        'has_defect': len(defects) > 0,
        'defect_area': total_area,
        'defect_ratio': total_area / max(total_pixels, 1),
        'num_defects': len(defects),
        'defects': defects
    }


def calculate_iou(pred_mask: np.ndarray, gt_mask: np.ndarray) -> float:
    """计算单个样本的 IoU"""
    intersection = np.logical_and(pred_mask, gt_mask).sum()
    union = np.logical_or(pred_mask, gt_mask).sum()
    if union == 0:
        return 1.0 if intersection == 0 else 0.0
    return intersection / union


def calculate_dice(pred_mask: np.ndarray, gt_mask: np.ndarray) -> float:
    """计算 Dice 系数"""
    intersection = np.logical_and(pred_mask, gt_mask).sum()
    s = pred_mask.sum() + gt_mask.sum()
    if s == 0:
        return 1.0
    return 2 * intersection / s


def calculate_precision_recall(
    pred_mask: np.ndarray,
    gt_mask: np.ndarray
) -> Tuple[float, float]:
    """计算精确率和召回率"""
    tp = np.logical_and(pred_mask, gt_mask).sum()
    fp = np.logical_and(pred_mask, np.logical_not(gt_mask)).sum()
    fn = np.logical_and(np.logical_not(pred_mask), gt_mask).sum()

    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    return precision, recall


def evaluate_dataset(
    split_json_path: str,
    checkpoint_path: str,
    config_path: str,
    mask_dir: Optional[str] = None,
    mask_threshold: Optional[float] = None,
    iou_threshold: Optional[float] = None,
    batch_size: int = 8,
    device_str: str = 'auto',
    output_dir: Optional[str] = None,
    save_per_image: bool = True
) -> Dict:
    """评估数据集分割性能

    Returns:
        完整的评估指标字典
    """
    config = load_config(config_path)
    eval_cfg = config.get('evaluation', {})
    inf_cfg = config.get('inference', {})

    threshold = mask_threshold if mask_threshold is not None else inf_cfg.get('mask_threshold', 0.5)
    iou_thresh = iou_threshold if iou_threshold is not None else eval_cfg.get('iou_threshold', 0.5)

    device = get_device(device_str)
    print(f"[评估] 设备: {device}")

    print("[评估] 加载模型...")
    model = build_unet(config)
    ckpt = torch.load(checkpoint_path, map_location=device)
    if 'model_state_dict' in ckpt:
        model.load_state_dict(ckpt['model_state_dict'])
    else:
        model.load_state_dict(ckpt)
    model = model.to(device)
    model.eval()

    print("[评估] 加载数据集...")
    dataset = WaferEvalDataset(split_json_path, config, mask_dir)
    loader = DataLoader(
        dataset, batch_size=batch_size, shuffle=False,
        num_workers=0, pin_memory=(device.type == 'cuda')
    )
    print(f"[评估] 样本数: {len(dataset)}")

    per_image_results = []
    per_image_for_stat = []
    all_ious = []
    all_dices = []
    all_precisions = []
    all_recalls = []
    all_cls_preds = []
    all_cls_labels = []

    per_type_ious = {k: [] for k in DEFECT_TYPE_KEYS}

    total_tp = 0
    total_fp = 0
    total_fn = 0
    total_tn = 0

    start_time = time.time()
    inf_cfg = config.get('inference', {})
    eval_min_area = inf_cfg.get('min_area', 10)

    with torch.no_grad():
        for batch in tqdm(loader, desc='评估进度', ncols=100):
            images = batch['image'].to(device, non_blocking=True)
            filenames = batch['filename']
            labels = batch['label']
            original_sizes = batch['original_size']
            gt_masks = batch['gt_mask']
            letterbox_metas = batch['letterbox_meta']

            outputs = model(images)
            seg_probs = outputs['seg_pred']
            cls_probs = outputs['cls_pred']

            for i in range(images.size(0)):
                mask_prob_aligned = seg_probs[i, 0].cpu().numpy()
                mask_bin_aligned = (mask_prob_aligned >= threshold).astype(np.uint8)

                meta = letterbox_metas[i]
                if isinstance(meta, list):
                    meta = {
                        'original_size': tuple(int(x) for x in meta[0]),
                        'padded_size': tuple(int(x) for x in meta[1]),
                        'target_size': tuple(int(x) for x in meta[2]),
                        'scale': float(meta[3]),
                        'pre_border': int(meta[4]),
                        'pad_top': int(meta[5]),
                        'pad_bottom': int(meta[6]),
                        'pad_left': int(meta[7]),
                        'pad_right': int(meta[8]),
                    }

                pred_resized = letterbox_resize_mask(
                    mask_bin_aligned, meta, interpolation=cv2.INTER_NEAREST,
                    binarize=True, threshold=0.5
                )

                gt = gt_masks[i].numpy().astype(np.uint8)

                iou = calculate_iou(pred_resized, gt)
                dice = calculate_dice(pred_resized, gt)
                precision, recall = calculate_precision_recall(pred_resized, gt)

                all_ious.append(iou)
                all_dices.append(dice)
                all_precisions.append(precision)
                all_recalls.append(recall)

                cls_pred = 1 if cls_probs[i].item() >= 0.5 else 0
                cls_label = int(labels[i].item())
                all_cls_preds.append(cls_pred)
                all_cls_labels.append(cls_label)

                if cls_pred == 1 and cls_label == 1:
                    total_tp += 1
                elif cls_pred == 1 and cls_label == 0:
                    total_fp += 1
                elif cls_pred == 0 and cls_label == 1:
                    total_fn += 1
                else:
                    total_tn += 1

                orig_h, orig_w = original_sizes[i]
                pred_analysis = analyze_pred_mask_for_eval(
                    pred_resized, (orig_h, orig_w), min_area=eval_min_area
                )
                pred_analysis = augment_defect_list_with_classification(pred_analysis)
                pred_analysis['classification_summary']['wafer_total_pixels'] = orig_h * orig_w
                per_image_for_stat.append({
                    'classification_summary': pred_analysis['classification_summary']
                })

                for d in pred_analysis['defects']:
                    dtype = d.get('defect_type', 'UNKNOWN')
                    if dtype in per_type_ious:
                        x, y, bw, bh = d['bbox']
                        d_pred_crop = pred_resized[y:y + bh, x:x + bw]
                        d_gt_crop = gt[y:y + bh, x:x + bw]
                        if d_pred_crop.size > 0 and (d_pred_crop.sum() > 0 or d_gt_crop.sum() > 0):
                            d_iou = calculate_iou(d_pred_crop, d_gt_crop)
                            per_type_ious[dtype].append(float(d_iou))

                if save_per_image:
                    per_image_results.append({
                        'filename': filenames[i],
                        'label': cls_label,
                        'cls_pred': cls_pred,
                        'cls_score': float(cls_probs[i].item()),
                        'iou': float(iou),
                        'dice': float(dice),
                        'precision': float(precision),
                        'recall': float(recall),
                        'pred_defect_area': int(pred_resized.sum()),
                        'gt_defect_area': int(gt.sum()),
                        'classification_summary': pred_analysis['classification_summary']
                    })

    total_time = time.time() - start_time

    all_ious_arr = np.array(all_ious)
    all_dices_arr = np.array(all_dices)
    all_prec_arr = np.array(all_precisions)
    all_rec_arr = np.array(all_recalls)

    def_samples_idx = [i for i, l in enumerate(all_cls_labels) if l == 1]
    norm_samples_idx = [i for i, l in enumerate(all_cls_labels) if l == 0]

    def_iou = all_ious_arr[def_samples_idx] if def_samples_idx else np.array([0.0])
    norm_iou = all_ious_arr[norm_samples_idx] if norm_samples_idx else np.array([1.0])

    iou_at_thresh = (all_ious_arr >= iou_thresh).astype(float)
    detection_rate_def = (iou_at_thresh[def_samples_idx].mean()
                          if def_samples_idx else 0.0)

    cls_accuracy = (total_tp + total_tn) / max(total_tp + total_fp + total_fn + total_tn, 1)
    cls_precision = total_tp / max(total_tp + total_fp, 1)
    cls_recall = total_tp / max(total_tp + total_fn, 1)
    cls_f1 = 2 * cls_precision * cls_recall / max(cls_precision + cls_recall, 1e-8)

    batch_cls_stat = summarize_batch_classification(per_image_for_stat)

    per_type_iou_summary = {}
    for k in DEFECT_TYPE_KEYS:
        ious = per_type_ious.get(k, [])
        if len(ious) > 0:
            per_type_iou_summary[k] = {
                'type_name': DEFECT_TYPES[k]['name_cn'],
                'defect_count': len(ious),
                'mIoU': float(np.mean(ious)),
                'IoU_std': float(np.std(ious)),
                'min_IoU': float(np.min(ious)),
                'max_IoU': float(np.max(ious)),
                'pass_rate@0.5': float((np.array(ious) >= 0.5).mean()),
                'pass_rate@0.75': float((np.array(ious) >= 0.75).mean()),
            }
        else:
            per_type_iou_summary[k] = {
                'type_name': DEFECT_TYPES[k]['name_cn'],
                'defect_count': 0,
                'mIoU': 0.0,
                'IoU_std': 0.0,
                'min_IoU': 0.0,
                'max_IoU': 0.0,
                'pass_rate@0.5': 0.0,
                'pass_rate@0.75': 0.0,
            }

    metrics = {
        'summary': {
            'total_samples': len(dataset),
            'defective_samples': len(def_samples_idx),
            'normal_samples': len(norm_samples_idx),
            'total_time_sec': round(total_time, 2),
            'threshold': threshold,
            'iou_threshold': iou_thresh,
            'checkpoint': checkpoint_path,
            'split': split_json_path
        },
        'segmentation': {
            'mIoU': float(np.mean(all_ious_arr)),
            'mIoU_defective': float(np.mean(def_iou)),
            'mIoU_normal': float(np.mean(norm_iou)),
            'IoU_std': float(np.std(all_ious_arr)),
            'mDice': float(np.mean(all_dices_arr)),
            'Dice_std': float(np.std(all_dices_arr)),
            'Precision': float(np.mean(all_prec_arr)),
            'Recall': float(np.mean(all_rec_arr)),
            'F1': float(2 * np.mean(all_prec_arr) * np.mean(all_rec_arr) /
                       max(np.mean(all_prec_arr) + np.mean(all_rec_arr), 1e-8)),
            'Detection_Rate@IoU={}'.format(iou_thresh): float(detection_rate_def)
        },
        'classification': {
            'Accuracy': float(cls_accuracy),
            'Precision': float(cls_precision),
            'Recall': float(cls_recall),
            'F1': float(cls_f1),
            'TP': int(total_tp),
            'FP': int(total_fp),
            'FN': int(total_fn),
            'TN': int(total_tn)
        },
        'defect_classification': {
            'batch_statistics': batch_cls_stat,
            'per_type_IoU': per_type_iou_summary
        }
    }

    if save_per_image:
        metrics['per_image'] = per_image_results

    if output_dir:
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)

        report_path = out_path / 'evaluation_report.json'
        with open(report_path, 'w', encoding='utf-8') as f:
            json.dump(metrics, f, indent=2, ensure_ascii=False)
        print(f"\n[评估] 报告已保存: {report_path}")

        cls_report_path = out_path / 'defect_classification_report.txt'
        with open(cls_report_path, 'w', encoding='utf-8') as f:
            f.write(format_classification_report(batch_cls_stat))
            f.write("\n\n--- 按缺陷类型分割IoU统计 ---\n")
            f.write(f"  {'类型(中)':<10} {'缺陷数':>8} {'mIoU':>8} {'IoU@0.5%':>10} {'IoU@0.75%':>10}\n")
            f.write("-" * 60 + "\n")
            for k, info in per_type_iou_summary.items():
                if info['defect_count'] > 0:
                    f.write(
                        f"  {info['type_name']:<10} {info['defect_count']:>8d} "
                        f"{info['mIoU']:>8.4f} {info['pass_rate@0.5']*100:>9.2f}% "
                        f"{info['pass_rate@0.75']*100:>9.2f}%\n"
                    )
        print(f"[评估] 缺陷分类报告: {cls_report_path}")

    print("\n" + "=" * 60)
    print("  评估结果")
    print("=" * 60)
    print(f"  样本总数: {metrics['summary']['total_samples']}")
    print(f"    有缺陷: {metrics['summary']['defective_samples']}")
    print(f"    无缺陷: {metrics['summary']['normal_samples']}")
    print("-" * 60)
    print("  [分割指标]")
    print(f"    mIoU:         {metrics['segmentation']['mIoU']:.4f}")
    print(f"    mIoU(缺陷):   {metrics['segmentation']['mIoU_defective']:.4f}")
    print(f"    mDice:        {metrics['segmentation']['mDice']:.4f}")
    print(f"    Precision:    {metrics['segmentation']['Precision']:.4f}")
    print(f"    Recall:       {metrics['segmentation']['Recall']:.4f}")
    dr_key = f'Detection_Rate@IoU={iou_thresh}'
    print(f"    {dr_key}: {metrics['segmentation'][dr_key]:.4f}")
    print("-" * 60)
    print("  [图像级分类指标]")
    print(f"    Accuracy:  {metrics['classification']['Accuracy']:.4f}")
    print(f"    Precision: {metrics['classification']['Precision']:.4f}")
    print(f"    Recall:    {metrics['classification']['Recall']:.4f}")
    print(f"    F1:        {metrics['classification']['F1']:.4f}")
    print(f"    TP/FP/FN/TN: {total_tp}/{total_fp}/{total_fn}/{total_tn}")
    print("-" * 60)
    print(format_classification_report(batch_cls_stat))
    print()
    print("  [按类型分割IoU统计]")
    print(f"  {'类型(中)':<10} {'缺陷数':>8} {'mIoU':>8} {'IoU≥0.5':>10} {'IoU≥0.75':>10}")
    print("  " + "-" * 56)
    for k, info in per_type_iou_summary.items():
        if info['defect_count'] > 0:
            print(
                f"  {info['type_name']:<10} {info['defect_count']:>8d} "
                f"{info['mIoU']:>8.4f} {info['pass_rate@0.5']*100:>9.2f}% "
                f"{info['pass_rate@0.75']*100:>9.2f}%"
            )
    print("=" * 60)

    return metrics


def main():
    parser = argparse.ArgumentParser(description='晶圆分割IoU评估脚本')
    parser.add_argument('--split', type=str, required=True,
                        help='数据集划分json路径 (如 datasets/splits/test.json)')
    parser.add_argument('--checkpoint', type=str, default=None,
                        help='模型checkpoint路径')
    parser.add_argument('--config', type=str, default='./configs/hyperparams.yaml',
                        help='配置文件路径')
    parser.add_argument('--mask_dir', type=str, default=None,
                        help='真值掩码目录')
    parser.add_argument('--threshold', type=float, default=None,
                        help='分割二值化阈值')
    parser.add_argument('--iou_threshold', type=float, default=None,
                        help='判定检测成功的IoU阈值')
    parser.add_argument('--batch_size', type=int, default=8,
                        help='批次大小')
    parser.add_argument('--device', type=str, default='auto',
                        help='设备: auto/cuda/cpu')
    parser.add_argument('--output_dir', type=str, default=None,
                        help='评估结果输出目录')

    args = parser.parse_args()

    config = load_config(args.config)
    inf_cfg = config.get('inference', {})
    eval_cfg = config.get('evaluation', {})

    checkpoint_path = args.checkpoint or inf_cfg.get(
        'checkpoint_path', './checkpoints/best_model.pth'
    )
    output_dir = args.output_dir or os.path.dirname(eval_cfg.get(
        'report_path', './outputs/evaluation_report.json'
    ))

    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint 不存在: {checkpoint_path}")

    print("=" * 70)
    print("晶圆缺陷弱监督分割 - IoU 评估")
    print("=" * 70)
    print(f"  数据集: {args.split}")
    print(f"  模型: {checkpoint_path}")
    if args.mask_dir:
        print(f"  掩码目录: {args.mask_dir}")
    print("-" * 70)

    evaluate_dataset(
        split_json_path=args.split,
        checkpoint_path=checkpoint_path,
        config_path=args.config,
        mask_dir=args.mask_dir,
        mask_threshold=args.threshold,
        iou_threshold=args.iou_threshold,
        batch_size=args.batch_size,
        device_str=args.device,
        output_dir=output_dir,
        save_per_image=True
    )


if __name__ == '__main__':
    main()
