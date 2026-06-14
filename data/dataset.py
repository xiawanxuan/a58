
import os
import json
from pathlib import Path
from typing import Optional, Dict, List, Tuple
import numpy as np
import cv2
import torch
from torch.utils.data import Dataset, DataLoader

from .augment import get_train_transforms, get_val_transforms, get_test_transforms


class WaferDataset(Dataset):
    """晶圆图像数据集

    支持：
    - 仅图像级标签（弱监督）
    - 可选像素级掩码（半监督/全监督）
    """

    def __init__(
        self,
        split_json_path: str,
        config: dict,
        is_train: bool = True,
        use_weak_augment: bool = True,
        mask_dir: Optional[str] = None,
        img_size: Optional[Tuple[int, int]] = None
    ):
        """
        Args:
            split_json_path: 划分json文件路径
            config: 配置字典
            is_train: 是否为训练集
            use_weak_augment: 是否使用弱监督增强
            mask_dir: 可选的掩码目录（如有真值掩码）
            img_size: 覆盖配置文件的图像尺寸
        """
        with open(split_json_path, 'r', encoding='utf-8') as f:
            self.samples: List[Dict] = json.load(f)

        self.config = config
        self.is_train = is_train
        self.use_weak_augment = use_weak_augment
        self.mask_dir = Path(mask_dir) if mask_dir else None

        ds_cfg = config.get('dataset', {})
        if img_size:
            self.img_size = img_size
        else:
            self.img_size = tuple(ds_cfg.get('image_size', [512, 512]))

        if is_train:
            self.transform = get_train_transforms(config, use_weak_augment=use_weak_augment)
        elif use_weak_augment is False and is_train is False:
            self.transform = get_test_transforms(config)
        else:
            self.transform = get_val_transforms(config)

    def __len__(self) -> int:
        return len(self.samples)

    def _load_image(self, path: str) -> np.ndarray:
        img = cv2.imread(path, cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(f"无法读取图像: {path}")
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        return img

    def _load_mask(self, filename: str) -> Optional[np.ndarray]:
        if self.mask_dir is None:
            return None

        base = Path(filename).stem
        for ext in ['.png', '.jpg', '.bmp', '.tif']:
            mask_path = self.mask_dir / f'{base}{ext}'
            if mask_path.exists():
                mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
                if mask is not None:
                    mask = (mask > 0).astype(np.uint8) * 255
                    return mask
        return None

    def __getitem__(self, idx: int) -> Dict:
        sample = self.samples[idx]
        img_path = sample['path']
        label = sample['label']
        filename = sample['filename']

        image = self._load_image(img_path)
        original_size = image.shape[:2]

        mask = self._load_mask(filename)

        transformed = self.transform(
            image=image,
            mask=mask,
            image_label=label
        )

        return {
            'image': transformed['image'],
            'image_label': transformed['image_label'],
            'mask': transformed['mask'],
            'pseudo_mask': transformed['pseudo_mask'],
            'filename': filename,
            'original_size': torch.tensor(original_size, dtype=torch.long)
        }


def create_dataloaders(
    config: dict,
    splits_dir: Optional[str] = None,
    mask_dir: Optional[str] = None,
    num_workers: Optional[int] = None,
    batch_size: Optional[int] = None
) -> Dict[str, DataLoader]:
    """创建训练/验证/测试数据加载器

    Args:
        config: 配置字典
        splits_dir: 划分文件所在目录（默认 root_dir/splits）
        mask_dir: 真值掩码目录（可选）
        num_workers: 覆盖配置的worker数
        batch_size: 覆盖配置的batch_size

    Returns:
        {'train': DataLoader, 'val': DataLoader, 'test': DataLoader}
    """
    ds_cfg = config.get('dataset', {})
    train_cfg = config.get('train', {})

    root_dir = ds_cfg.get('root_dir', './datasets/wafer')
    if splits_dir is None:
        splits_dir = os.path.join(root_dir, 'splits')

    bs = batch_size or train_cfg.get('batch_size', 8)
    nw = num_workers if num_workers is not None else train_cfg.get('num_workers', 4)

    dataloaders = {}

    train_json = os.path.join(splits_dir, 'train.json')
    if os.path.exists(train_json):
        train_ds = WaferDataset(
            split_json_path=train_json,
            config=config,
            is_train=True,
            use_weak_augment=True,
            mask_dir=mask_dir
        )
        dataloaders['train'] = DataLoader(
            train_ds,
            batch_size=bs,
            shuffle=True,
            num_workers=nw,
            pin_memory=True,
            drop_last=False
        )

    val_json = os.path.join(splits_dir, 'val.json')
    if os.path.exists(val_json):
        val_ds = WaferDataset(
            split_json_path=val_json,
            config=config,
            is_train=False,
            use_weak_augment=False,
            mask_dir=mask_dir
        )
        dataloaders['val'] = DataLoader(
            val_ds,
            batch_size=bs,
            shuffle=False,
            num_workers=nw,
            pin_memory=True
        )

    test_json = os.path.join(splits_dir, 'test.json')
    if os.path.exists(test_json):
        test_ds = WaferDataset(
            split_json_path=test_json,
            config=config,
            is_train=False,
            use_weak_augment=False,
            mask_dir=mask_dir
        )
        dataloaders['test'] = DataLoader(
            test_ds,
            batch_size=bs,
            shuffle=False,
            num_workers=nw,
            pin_memory=True
        )

    return dataloaders
