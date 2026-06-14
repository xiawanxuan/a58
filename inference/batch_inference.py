
import os
import argparse
import json
import time
from pathlib import Path
from typing import List, Dict, Tuple, Optional

import yaml
import numpy as np
import cv2
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from models.unet import build_unet
from utils.visualize import visualize_defects
from utils.defect_classifier import (
    augment_defect_list_with_classification,
    summarize_batch_classification,
    format_classification_report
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


class ImageFolderDataset(Dataset):
    """从文件夹加载图像进行批量推理"""

    def __init__(
        self,
        input_dir: str,
        config: dict,
        extensions: Tuple[str, ...] = ('.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff')
    ):
        self.input_path = Path(input_dir)
        self.config = config
        ds_cfg = config.get('dataset', {})
        self.img_size = tuple(ds_cfg.get('image_size', [512, 512]))
        norm_cfg = ds_cfg.get('normalize', {
            'mean': [0.485, 0.456, 0.406],
            'std': [0.229, 0.224, 0.225]
        })
        self.mean = np.array(norm_cfg['mean'], dtype=np.float32)
        self.std = np.array(norm_cfg['std'], dtype=np.float32)

        self.image_paths: List[Path] = []
        for p in sorted(self.input_path.iterdir()):
            if p.is_file() and p.suffix.lower() in extensions:
                self.image_paths.append(p)

        if not self.image_paths:
            raise FileNotFoundError(f"在 {input_dir} 下未找到图像文件")

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> Dict:
        path = self.image_paths[idx]
        img = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(f"无法读取: {path}")
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        original_h, original_w = img_rgb.shape[:2]

        resized, meta = letterbox_resize_image(
            img_rgb, self.img_size, border_pad=8
        )
        tensor = letterbox_normalize_to_tensor(resized, self.mean, self.std)

        original_img = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)

        return {
            'image': tensor,
            'filename': path.name,
            'filepath': str(path),
            'original_size': (original_h, original_w),
            'original_img': original_img,
            'letterbox_meta': meta
        }


def load_model(
    checkpoint_path: str,
    config: dict,
    device: torch.device
):
    model = build_unet(config)
    ckpt = torch.load(checkpoint_path, map_location=device)
    if 'model_state_dict' in ckpt:
        model.load_state_dict(ckpt['model_state_dict'])
    else:
        model.load_state_dict(ckpt)
    model = model.to(device)
    model.eval()
    return model


def analyze_mask(
    mask: np.ndarray,
    original_size: Tuple[int, int],
    min_area: int = 10
) -> Dict:
    """分析分割掩码，提取缺陷信息

    Args:
        mask: 二值掩码 (H, W) uint8
        original_size: 原始图像尺寸 (H, W)
        min_area: 最小缺陷面积，小于此值的忽略

    Returns:
        {
            'has_defect': bool,
            'defect_area': int (像素数),
            'defect_ratio': float (0~1),
            'num_defects': int,
            'defects': [
                {
                    'area': int,
                    'bbox': [x, y, w, h],
                    'center': [cx, cy],
                    'contour': [[x,y], ...] 或 None
                },
                ...
            ]
        }
    """
    h, w = original_size
    total_pixels = h * w

    mask_resized = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)

    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
        mask_resized, connectivity=8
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


def save_outputs(
    filename: str,
    original_img: np.ndarray,
    mask_prob: np.ndarray,
    mask_bin: np.ndarray,
    analysis: Dict,
    output_dir: str,
    save_visualization: bool = True
):
    out_path = Path(output_dir)

    if save_visualization:
        vis_dir = out_path / 'visualizations'
        vis_dir.mkdir(parents=True, exist_ok=True)
        vis_img = visualize_defects(
            original_img=original_img,
            mask_bin=mask_bin,
            mask_prob=mask_prob,
            analysis=analysis
        )
        vis_path = vis_dir / f'{Path(filename).stem}_vis.png'
        cv2.imwrite(str(vis_path), vis_img)

    masks_dir = out_path / 'masks'
    masks_dir.mkdir(parents=True, exist_ok=True)
    mask_path = masks_dir / f'{Path(filename).stem}_mask.png'
    mask_to_save = (mask_bin * 255).astype(np.uint8)
    cv2.imwrite(str(mask_path), mask_to_save)

    prob_dir = out_path / 'probabilities'
    prob_dir.mkdir(parents=True, exist_ok=True)
    prob_path = prob_dir / f'{Path(filename).stem}_prob.png'
    prob_vis = (mask_prob * 255).astype(np.uint8)
    cv2.imwrite(str(prob_path), prob_vis)


def run_batch_inference(
    input_dir: str,
    output_dir: str,
    checkpoint_path: str,
    config_path: str,
    mask_threshold: Optional[float] = None,
    min_area: Optional[int] = None,
    batch_size: Optional[int] = None,
    device_str: str = 'auto',
    save_vis: bool = True
) -> List[Dict]:
    """执行批量推理

    Returns:
        每张图像的推理结果列表
    """
    config = load_config(config_path)
    inf_cfg = config.get('inference', {})

    threshold = mask_threshold if mask_threshold is not None else inf_cfg.get('mask_threshold', 0.5)
    min_defect_area = min_area if min_area is not None else inf_cfg.get('min_area', 10)
    bs = batch_size if batch_size is not None else inf_cfg.get('batch_size', 16)

    device = get_device(device_str)
    print(f"[推理] 设备: {device}")
    print(f"[推理] 阈值: {threshold}, 最小缺陷面积: {min_defect_area} px")

    print("[推理] 加载模型...")
    model = load_model(checkpoint_path, config, device)

    print("[推理] 加载数据集...")
    dataset = ImageFolderDataset(input_dir, config)
    loader = DataLoader(
        dataset, batch_size=bs, shuffle=False,
        num_workers=0, pin_memory=(device.type == 'cuda')
    )
    print(f"[推理] 共 {len(dataset)} 张图像, {len(loader)} 批次")

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    all_results = []
    start_time = time.time()

    with torch.no_grad():
        for batch in tqdm(loader, desc='推理进度', ncols=100):
            images = batch['image'].to(device, non_blocking=True)
            filenames = batch['filename']
            original_sizes = batch['original_size']
            original_imgs = batch['original_img']
            filepaths = batch['filepath']
            letterbox_metas = batch['letterbox_meta']

            outputs = model(images)
            seg_probs = outputs['seg_pred']
            cls_probs = outputs['cls_pred']

            for i in range(images.size(0)):
                mask_prob_aligned = seg_probs[i, 0].cpu().numpy()
                mask_bin_aligned = (mask_prob_aligned >= threshold).astype(np.uint8)
                cls_score = float(cls_probs[i].item())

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

                mask_bin = letterbox_resize_mask(
                    mask_bin_aligned, meta, interpolation=cv2.INTER_NEAREST,
                    binarize=True, threshold=0.5
                )
                mask_prob = letterbox_resize_mask(
                    mask_prob_aligned, meta, interpolation=cv2.INTER_LINEAR,
                    binarize=False
                )

                orig_h, orig_w = original_sizes[i]
                analysis = analyze_mask(
                    mask_bin, (orig_h, orig_w), min_area=min_defect_area
                )
                analysis = augment_defect_list_with_classification(analysis)
                analysis['classification_summary']['wafer_total_pixels'] = orig_h * orig_w

                result = {
                    'filename': filenames[i],
                    'filepath': filepaths[i],
                    'classification_score': cls_score,
                    'has_defect': analysis['has_defect'],
                    'defect_area': analysis['defect_area'],
                    'defect_ratio': analysis['defect_ratio'],
                    'num_defects': analysis['num_defects'],
                    'defects': analysis['defects'],
                    'classification_summary': analysis['classification_summary']
                }
                all_results.append(result)

                save_outputs(
                    filename=filenames[i],
                    original_img=original_imgs[i],
                    mask_prob=mask_prob,
                    mask_bin=mask_bin,
                    analysis=analysis,
                    output_dir=output_dir,
                    save_visualization=save_vis
                )

    total_time = time.time() - start_time
    avg_time = total_time / max(len(all_results), 1)

    batch_classification = summarize_batch_classification(all_results)

    report = {
        'summary': {
            'total_images': len(all_results),
            'defect_images': sum(1 for r in all_results if r['has_defect']),
            'normal_images': sum(1 for r in all_results if not r['has_defect']),
            'total_time_sec': round(total_time, 2),
            'avg_time_per_image_sec': round(avg_time, 4),
            'config': {
                'checkpoint': checkpoint_path,
                'threshold': threshold,
                'min_area': min_defect_area
            }
        },
        'batch_classification_statistics': batch_classification,
        'results': all_results
    }

    report_path = out_path / 'inference_report.json'
    with open(report_path, 'w', encoding='utf-8') as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    cls_report_path = out_path / 'classification_report.txt'
    with open(cls_report_path, 'w', encoding='utf-8') as f:
        f.write(format_classification_report(batch_classification))

    print(f"\n[完成] 推理结束!")
    print(f"  图像总数: {len(all_results)}")
    print(f"  有缺陷: {report['summary']['defect_images']}")
    print(f"  无缺陷: {report['summary']['normal_images']}")
    print(f"  总耗时: {total_time:.2f}s, 单张: {avg_time:.3f}s")
    print()
    print(format_classification_report(batch_classification))
    print(f"  结果已保存至: {output_dir}")
    print(f"  综合报告: {report_path}")
    print(f"  分类统计报告: {cls_report_path}")

    return all_results


def main():
    parser = argparse.ArgumentParser(description='晶圆图像批量推理脚本')
    parser.add_argument('--input_dir', type=str, required=True,
                        help='输入图像目录')
    parser.add_argument('--output_dir', type=str, default=None,
                        help='输出结果目录')
    parser.add_argument('--checkpoint', type=str, default=None,
                        help='模型checkpoint路径')
    parser.add_argument('--config', type=str, default='./configs/hyperparams.yaml',
                        help='配置文件路径')
    parser.add_argument('--threshold', type=float, default=None,
                        help='分割二值化阈值')
    parser.add_argument('--min_area', type=int, default=None,
                        help='最小缺陷面积(像素)')
    parser.add_argument('--batch_size', type=int, default=None,
                        help='推理批次大小')
    parser.add_argument('--device', type=str, default='auto',
                        help='设备: auto/cuda/cpu')
    parser.add_argument('--no_vis', action='store_true',
                        help='不保存可视化结果')

    args = parser.parse_args()

    config = load_config(args.config)
    inf_cfg = config.get('inference', {})

    checkpoint_path = args.checkpoint or inf_cfg.get(
        'checkpoint_path', './checkpoints/best_model.pth'
    )
    output_dir = args.output_dir or inf_cfg.get('output_dir', './outputs/inference')

    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint 不存在: {checkpoint_path}")

    print("=" * 70)
    print("晶圆缺陷弱监督分割 - 批量推理")
    print("=" * 70)
    print(f"  输入目录: {args.input_dir}")
    print(f"  输出目录: {output_dir}")
    print(f"  模型: {checkpoint_path}")
    print("-" * 70)

    run_batch_inference(
        input_dir=args.input_dir,
        output_dir=output_dir,
        checkpoint_path=checkpoint_path,
        config_path=args.config,
        mask_threshold=args.threshold,
        min_area=args.min_area,
        batch_size=args.batch_size,
        device_str=args.device,
        save_vis=(not args.no_vis)
    )


if __name__ == '__main__':
    main()
