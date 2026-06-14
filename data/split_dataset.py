
import os
import json
import argparse
import random
import shutil
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from collections import Counter

import numpy as np
import yaml
from sklearn.model_selection import train_test_split


def load_config(config_path: str) -> dict:
    """加载yaml配置文件"""
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    return config


def scan_image_files(
    root_dir: str,
    image_extensions: Tuple[str, ...] = ('.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff')
) -> Dict[str, List[Dict]]:
    """扫描数据目录，按子文件夹（类别）组织图像文件

    期望目录结构:
        root_dir/
            defective/
                img1.jpg
                img2.jpg
                ...
            normal/
                img1.jpg
                ...

    或者:
        root_dir/
            images/
                img1.jpg
                ...
            labels.json  # 包含 {filename: 0/1}

    Args:
        root_dir: 数据集根目录
        image_extensions: 支持的图像扩展名

    Returns:
        按类别分组的文件列表: {
            'defective': [{'path': ..., 'label': 1, 'filename': ...}, ...],
            'normal': [{'path': ..., 'label': 0, 'filename': ...}, ...]
        }
    """
    result = {
        'defective': [],
        'normal': []
    }
    root = Path(root_dir)

    labels_file = root / 'labels.json'
    images_dir = root / 'images'

    if labels_file.exists() and images_dir.exists():
        with open(labels_file, 'r', encoding='utf-8') as f:
            labels_dict = json.load(f)

        for img_path in sorted(images_dir.iterdir()):
            if img_path.suffix.lower() not in image_extensions:
                continue
            fname = img_path.name
            label = labels_dict.get(fname, 0)
            entry = {
                'path': str(img_path),
                'label': int(label),
                'filename': fname
            }
            if int(label) == 1:
                result['defective'].append(entry)
            else:
                result['normal'].append(entry)
        return result

    defective_dir = root / 'defective'
    normal_dir = root / 'normal'

    if defective_dir.exists() and normal_dir.exists():
        for img_path in sorted(defective_dir.iterdir()):
            if img_path.suffix.lower() not in image_extensions:
                continue
            result['defective'].append({
                'path': str(img_path),
                'label': 1,
                'filename': img_path.name
            })
        for img_path in sorted(normal_dir.iterdir()):
            if img_path.suffix.lower() not in image_extensions:
                continue
            result['normal'].append({
                'path': str(img_path),
                'label': 0,
                'filename': img_path.name
            })
        return result

    for label_dir in ['0', '1', 'ok', 'ng', 'good', 'bad']:
        dir_path = root / label_dir
        if dir_path.exists():
            label_val = 1 if label_dir in ['1', 'ng', 'bad'] else 0
            for img_path in sorted(dir_path.iterdir()):
                if img_path.suffix.lower() not in image_extensions:
                    continue
                entry = {
                    'path': str(img_path),
                    'label': label_val,
                    'filename': img_path.name
                }
                if label_val == 1:
                    result['defective'].append(entry)
                else:
                    result['normal'].append(entry)

    total = len(result['defective']) + len(result['normal'])
    if total == 0:
        raise FileNotFoundError(
            f"未在 {root_dir} 下找到支持的数据集结构。"
            "请使用 defective/normal 子目录或 images+labels.json 结构。"
        )

    return result


def split_stratified(
    samples_by_class: Dict[str, List[Dict]],
    train_ratio: float = 0.7,
    val_ratio: float = 0.2,
    test_ratio: float = 0.1,
    seed: int = 42
) -> Dict[str, List[Dict]]:
    """分层划分数据集，保持各类别比例

    Args:
        samples_by_class: 按类别分组的样本
        train_ratio: 训练集比例
        val_ratio: 验证集比例
        test_ratio: 测试集比例
        seed: 随机种子

    Returns:
        {
            'train': [...],
            'val': [...],
            'test': [...]
        }
    """
    random.seed(seed)
    np.random.seed(seed)

    total = train_ratio + val_ratio + test_ratio
    assert abs(total - 1.0) < 1e-6, "三个数据集比例之和必须为1"

    splits = {'train': [], 'val': [], 'test': []}

    for cls_name, samples in samples_by_class.items():
        if not samples:
            continue

        indices = np.arange(len(samples))

        train_and_val_idx, test_idx = train_test_split(
            indices,
            test_size=test_ratio,
            random_state=seed,
            shuffle=True
        )

        val_rel = val_ratio / (train_ratio + val_ratio)
        train_idx, val_idx = train_test_split(
            train_and_val_idx,
            test_size=val_rel,
            random_state=seed,
            shuffle=True
        )

        for i in train_idx:
            splits['train'].append(samples[i])
        for i in val_idx:
            splits['val'].append(samples[i])
        for i in test_idx:
            splits['test'].append(samples[i])

    for split_name in ['train', 'val', 'test']:
        random.shuffle(splits[split_name])

    return splits


def save_split_files(
    splits: Dict[str, List[Dict]],
    output_dir: str,
    copy_images: bool = False,
    config: Optional[dict] = None
) -> Dict:
    """保存划分结果

    Args:
        splits: 划分后的数据集字典
        output_dir: 输出目录
        copy_images: 是否将图像复制到对应子目录
        config: 可选的配置，用于保存超参

    Returns:
        划分统计信息字典
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    stats = {}

    for split_name, samples in splits.items():
        split_json_path = output_path / f'{split_name}.json'

        with open(split_json_path, 'w', encoding='utf-8') as f:
            json.dump(samples, f, indent=2, ensure_ascii=False)

        labels = [s['label'] for s in samples]
        counter = Counter(labels)
        stats[split_name] = {
            'total': len(samples),
            'defective (1)': counter.get(1, 0),
            'normal (0)': counter.get(0, 0)
        }

        if copy_images:
            split_img_dir = output_path / split_name
            split_img_dir.mkdir(parents=True, exist_ok=True)
            (split_img_dir / 'defective').mkdir(exist_ok=True)
            (split_img_dir / 'normal').mkdir(exist_ok=True)

            for sample in samples:
                src = Path(sample['path'])
                label_dir = 'defective' if sample['label'] == 1 else 'normal'
                dst = split_img_dir / label_dir / sample['filename']
                if not dst.exists():
                    shutil.copy2(src, dst)

    stats_path = output_path / 'split_statistics.json'
    with open(stats_path, 'w', encoding='utf-8') as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)

    if config:
        with open(output_path / 'split_config.yaml', 'w', encoding='utf-8') as f:
            yaml.dump(config, f, allow_unicode=True)

    return stats


def generate_manifest(
    root_dir: str,
    output_path: str,
    seed: int = 42
) -> Dict:
    """生成完整数据集清单（不分划分）

    Args:
        root_dir: 数据集根目录
        output_path: 输出json路径
        seed: 随机种子

    Returns:
        数据集统计信息
    """
    samples_by_class = scan_image_files(root_dir)
    all_samples = samples_by_class['defective'] + samples_by_class['normal']
    random.seed(seed)
    random.shuffle(all_samples)

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(all_samples, f, indent=2, ensure_ascii=False)

    labels = [s['label'] for s in all_samples]
    counter = Counter(labels)
    return {
        'total': len(all_samples),
        'defective (1)': counter.get(1, 0),
        'normal (0)': counter.get(0, 0)
    }


def main():
    parser = argparse.ArgumentParser(description='晶圆检测数据集划分工具')
    parser.add_argument(
        '--config',
        type=str,
        default='./configs/hyperparams.yaml',
        help='超参数配置文件路径'
    )
    parser.add_argument(
        '--root_dir',
        type=str,
        default=None,
        help='数据集根目录（覆盖配置文件中的设置）'
    )
    parser.add_argument(
        '--output_dir',
        type=str,
        default=None,
        help='划分结果输出目录'
    )
    parser.add_argument(
        '--copy_images',
        action='store_true',
        help='是否将图像复制到对应子目录'
    )
    parser.add_argument(
        '--train_ratio',
        type=float,
        default=None,
        help='训练集比例'
    )
    parser.add_argument(
        '--val_ratio',
        type=float,
        default=None,
        help='验证集比例'
    )
    parser.add_argument(
        '--test_ratio',
        type=float,
        default=None,
        help='测试集比例'
    )
    parser.add_argument(
        '--seed',
        type=int,
        default=42,
        help='随机种子'
    )

    args = parser.parse_args()

    config = load_config(args.config) if os.path.exists(args.config) else {}

    root_dir = args.root_dir or config.get('dataset', {}).get(
        'root_dir', './datasets/wafer'
    )
    output_dir = args.output_dir or os.path.join(root_dir, 'splits')

    train_ratio = args.train_ratio or config.get('dataset', {}).get('train_ratio', 0.7)
    val_ratio = args.val_ratio or config.get('dataset', {}).get('val_ratio', 0.2)
    test_ratio = args.test_ratio or config.get('dataset', {}).get('test_ratio', 0.1)

    print(f"=" * 60)
    print(f"晶圆数据集划分工具")
    print(f"=" * 60)
    print(f"数据集根目录: {root_dir}")
    print(f"输出目录: {output_dir}")
    print(f"划分比例: train={train_ratio:.2f}, val={val_ratio:.2f}, test={test_ratio:.2f}")
    print(f"随机种子: {args.seed}")
    print()

    print("[1/3] 扫描数据集文件...")
    samples_by_class = scan_image_files(root_dir)
    n_def = len(samples_by_class['defective'])
    n_norm = len(samples_by_class['normal'])
    print(f"  - 有缺陷样本: {n_def}")
    print(f"  - 无缺陷样本: {n_norm}")
    print(f"  - 总计: {n_def + n_norm}")
    print()

    print("[2/3] 分层划分数据集...")
    splits = split_stratified(
        samples_by_class,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        seed=args.seed
    )
    print("  划分完成:")
    for split_name, samples in splits.items():
        labels = [s['label'] for s in samples]
        counter = Counter(labels)
        print(f"    {split_name}: {len(samples)} 样本 "
              f"(缺陷={counter.get(1,0)}, 正常={counter.get(0,0)})")
    print()

    print("[3/3] 保存划分结果...")
    split_config = {
        'root_dir': root_dir,
        'train_ratio': train_ratio,
        'val_ratio': val_ratio,
        'test_ratio': test_ratio,
        'seed': args.seed,
        'copy_images': args.copy_images
    }
    stats = save_split_files(
        splits,
        output_dir,
        copy_images=args.copy_images,
        config=split_config
    )
    print(f"  划分JSON文件已保存至: {output_dir}")
    print()

    manifest_path = os.path.join(output_dir, 'all_samples.json')
    manifest_stats = generate_manifest(root_dir, manifest_path, args.seed)
    print(f"  完整数据集清单已保存至: {manifest_path}")
    print()

    print("=" * 60)
    print("划分统计信息:")
    print("=" * 60)
    for split, stat in stats.items():
        print(f"  {split}:")
        for k, v in stat.items():
            print(f"    {k}: {v}")
    print()
    print("完成！")


if __name__ == '__main__':
    main()
