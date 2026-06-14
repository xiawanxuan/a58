
import random
import numpy as np
import cv2
import torch
from torchvision import transforms
from typing import Optional, Tuple, List
import albumentations as A
from albumentations.pytorch import ToTensorV2


class WaferNoiseAugment:
    """晶圆图像弱监督噪声增强模块

    模拟晶圆表面可能出现的各种噪声和缺陷模式，
    用于弱监督学习中的数据增强和伪标签生成。
    """

    def __init__(self, config: dict):
        self.config = config
        aug_cfg = config.get('augmentation', {})

        self.horizontal_flip_prob = aug_cfg.get('horizontal_flip_prob', 0.5)
        self.vertical_flip_prob = aug_cfg.get('vertical_flip_prob', 0.5)
        self.rotation_range = aug_cfg.get('rotation_range', [-30, 30])
        self.random_crop_prob = aug_cfg.get('random_crop_prob', 0.3)
        self.crop_scale_range = aug_cfg.get('crop_scale_range', [0.7, 1.0])

        self.use_weak_aug = aug_cfg.get('use_weak_aug', True)
        self.gaussian_noise_prob = aug_cfg.get('gaussian_noise_prob', 0.4)
        self.gaussian_std = aug_cfg.get('gaussian_std', [0.01, 0.05])
        self.salt_pepper_prob = aug_cfg.get('salt_pepper_prob', 0.3)
        self.salt_pepper_amount = aug_cfg.get('salt_pepper_amount', [0.001, 0.01])
        self.speckle_noise_prob = aug_cfg.get('speckle_noise_prob', 0.3)
        self.speckle_std = aug_cfg.get('speckle_std', [0.05, 0.2])
        self.scratch_prob = aug_cfg.get('scratch_prob', 0.4)
        self.scratch_count = aug_cfg.get('scratch_count', [1, 5])
        self.scratch_thickness = aug_cfg.get('scratch_thickness', [1, 3])
        self.brightness_range = aug_cfg.get('brightness_range', [0.8, 1.2])
        self.contrast_range = aug_cfg.get('contrast_range', [0.8, 1.2])
        self.blur_prob = aug_cfg.get('blur_prob', 0.3)
        self.blur_kernel = aug_cfg.get('blur_kernel', [3, 5])

    def add_gaussian_noise(self, image: np.ndarray) -> np.ndarray:
        std = random.uniform(self.gaussian_std[0], self.gaussian_std[1])
        noise = np.random.normal(0, std, image.shape).astype(np.float32)
        noisy = image.astype(np.float32) / 255.0 + noise
        noisy = np.clip(noisy * 255.0, 0, 255).astype(np.uint8)
        return noisy

    def add_salt_pepper_noise(self, image: np.ndarray) -> np.ndarray:
        amount = random.uniform(self.salt_pepper_amount[0], self.salt_pepper_amount[1])
        noisy = image.copy()
        num_salt = int(amount * image.size * 0.5)
        num_pepper = int(amount * image.size * 0.5)

        coords_salt = [
            np.random.randint(0, i, num_salt)
            for i in image.shape[:2]
        ]
        noisy[coords_salt[0], coords_salt[1], :] = 255

        coords_pepper = [
            np.random.randint(0, i, num_pepper)
            for i in image.shape[:2]
        ]
        noisy[coords_pepper[0], coords_pepper[1], :] = 0

        return noisy

    def add_speckle_noise(self, image: np.ndarray) -> np.ndarray:
        std = random.uniform(self.speckle_std[0], self.speckle_std[1])
        noise = np.random.normal(0, std, image.shape).astype(np.float32)
        img_float = image.astype(np.float32) / 255.0
        noisy = img_float + img_float * noise
        noisy = np.clip(noisy * 255.0, 0, 255).astype(np.uint8)
        return noisy

    def add_scratches(self, image: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        h, w = image.shape[:2]
        scratch_mask = np.zeros((h, w), dtype=np.uint8)
        scratched = image.copy()

        count = random.randint(self.scratch_count[0], self.scratch_count[1])
        thickness = random.randint(self.scratch_thickness[0], self.scratch_thickness[1])

        for _ in range(count):
            x1, y1 = random.randint(0, w - 1), random.randint(0, h - 1)
            x2, y2 = random.randint(0, w - 1), random.randint(0, h - 1)
            color = random.randint(30, 80)
            cv2.line(scratched, (x1, y1), (x2, y2), (color, color, color), thickness)
            cv2.line(scratch_mask, (x1, y1), (x2, y2), 255, thickness)

        return scratched, scratch_mask

    def add_brightness_contrast(self, image: np.ndarray) -> np.ndarray:
        alpha = random.uniform(self.contrast_range[0], self.contrast_range[1])
        beta = int(random.uniform(self.brightness_range[0], self.brightness_range[1]) * 50 - 25)
        adjusted = cv2.convertScaleAbs(image, alpha=alpha, beta=beta)
        return adjusted

    def add_blur(self, image: np.ndarray) -> np.ndarray:
        k = random.choice(self.blur_kernel)
        if k % 2 == 0:
            k += 1
        blurred = cv2.GaussianBlur(image, (k, k), 0)
        return blurred

    def geometric_augment(self, image: np.ndarray, mask: Optional[np.ndarray] = None):
        h, w = image.shape[:2]

        if random.random() < self.horizontal_flip_prob:
            image = cv2.flip(image, 1)
            if mask is not None:
                mask = cv2.flip(mask, 1)

        if random.random() < self.vertical_flip_prob:
            image = cv2.flip(image, 0)
            if mask is not None:
                mask = cv2.flip(mask, 0)

        angle = random.uniform(self.rotation_range[0], self.rotation_range[1])
        center = (w // 2, h // 2)
        M = cv2.getRotationMatrix2D(center, angle, 1.0)
        image = cv2.warpAffine(image, M, (w, h), flags=cv2.INTER_LINEAR)
        if mask is not None:
            mask = cv2.warpAffine(mask, M, (w, h), flags=cv2.INTER_NEAREST)

        if random.random() < self.random_crop_prob:
            scale = random.uniform(self.crop_scale_range[0], self.crop_scale_range[1])
            new_h, new_w = int(h * scale), int(w * scale)
            y1 = random.randint(0, max(0, h - new_h))
            x1 = random.randint(0, max(0, w - new_w))
            image = image[y1:y1 + new_h, x1:x1 + new_w]
            if mask is not None:
                mask = mask[y1:y1 + new_h, x1:x1 + new_w]
            image = cv2.resize(image, (w, h), interpolation=cv2.INTER_LINEAR)
            if mask is not None:
                mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)

        return image, mask

    def weak_augment(self, image: np.ndarray, image_label: int) -> Tuple[np.ndarray, np.ndarray]:
        """执行弱监督增强，对有缺陷图像添加模拟噪声生成伪标签

        Args:
            image: 输入图像 (H, W, C)
            image_label: 图像级标签，1表示有缺陷，0表示无缺陷

        Returns:
            augmented_image: 增强后图像
            pseudo_mask: 伪标签掩码 (H, W)，无缺陷时为全0
        """
        h, w = image.shape[:2]
        pseudo_mask = np.zeros((h, w), dtype=np.uint8)

        augmented = image.copy()

        if image_label == 1 and self.use_weak_aug:
            scratch_masks = []

            if random.random() < self.gaussian_noise_prob:
                augmented = self.add_gaussian_noise(augmented)

            if random.random() < self.salt_pepper_prob:
                augmented = self.add_salt_pepper_noise(augmented)

            if random.random() < self.speckle_noise_prob:
                augmented = self.add_speckle_noise(augmented)

            if random.random() < self.scratch_prob:
                augmented, s_mask = self.add_scratches(augmented)
                scratch_masks.append(s_mask)

            if scratch_masks:
                for sm in scratch_masks:
                    pseudo_mask = np.maximum(pseudo_mask, sm)

        if random.random() < self.blur_prob:
            augmented = self.add_blur(augmented)

        augmented = self.add_brightness_contrast(augmented)

        augmented, pseudo_mask = self.geometric_augment(augmented, pseudo_mask)

        return augmented, pseudo_mask


class WaferTransform:
    """数据集标准变换流水线"""

    def __init__(
        self,
        config: dict,
        is_train: bool = True,
        use_weak_augment: bool = True
    ):
        self.is_train = is_train
        self.use_weak_augment = use_weak_augment
        self.image_size = tuple(config['dataset']['image_size'])
        normalize_cfg = config['dataset']['normalize']
        self.mean = normalize_cfg['mean']
        self.std = normalize_cfg['std']

        if use_weak_augment and is_train:
            self.weak_augment = WaferNoiseAugment(config)

        transform_list = []
        transform_list.append(A.Resize(self.image_size[0], self.image_size[1]))

        if is_train and not use_weak_augment:
            transform_list.extend([
                A.HorizontalFlip(p=0.5),
                A.VerticalFlip(p=0.5),
                A.Rotate(limit=30, p=0.5),
                A.RandomBrightnessContrast(p=0.3),
                A.GaussianBlur(p=0.2),
            ])

        transform_list.append(A.Normalize(mean=self.mean, std=self.std))
        transform_list.append(ToTensorV2())

        self.albu_transform = A.Compose(
            transform_list,
            additional_targets={'mask': 'mask'}
        )

    def __call__(
        self,
        image: np.ndarray,
        mask: Optional[np.ndarray] = None,
        image_label: Optional[int] = None
    ):
        """
        Args:
            image: 输入图像 (H, W, C)
            mask: 可选的真值掩码
            image_label: 图像级标签 (0/1)，用于弱监督增强

        Returns:
            dict: {
                'image': tensor (C, H, W),
                'mask': tensor (1, H, W) 或 None,
                'pseudo_mask': tensor (1, H, W) 或 None,
                'image_label': tensor (1,) 或 None
            }
        """
        pseudo_mask = None

        if self.use_weak_augment and self.is_train and image_label is not None:
            image, pseudo_mask = self.weak_augment.weak_augment(image, image_label)

        targets = {'image': image}
        if mask is not None:
            targets['mask'] = mask

        transformed = self.albu_transform(**targets)
        image_tensor = transformed['image']

        result = {
            'image': image_tensor,
            'image_label': torch.tensor([image_label], dtype=torch.float32) if image_label is not None else None
        }

        if 'mask' in transformed and transformed['mask'] is not None:
            mask_tensor = transformed['mask'].unsqueeze(0).float()
            if mask_tensor.max() > 1:
                mask_tensor = mask_tensor / 255.0
            result['mask'] = mask_tensor
        else:
            result['mask'] = None

        if pseudo_mask is not None:
            pseudo_mask_resized = cv2.resize(pseudo_mask, self.image_size, interpolation=cv2.INTER_NEAREST)
            pseudo_tensor = torch.from_numpy(pseudo_mask_resized).unsqueeze(0).float()
            if pseudo_tensor.max() > 1:
                pseudo_tensor = pseudo_tensor / 255.0
            result['pseudo_mask'] = pseudo_tensor
        else:
            result['pseudo_mask'] = None

        return result


def get_train_transforms(config: dict, use_weak_augment: bool = True) -> WaferTransform:
    """获取训练集变换"""
    return WaferTransform(config, is_train=True, use_weak_augment=use_weak_augment)


def get_val_transforms(config: dict) -> WaferTransform:
    """获取验证集变换"""
    return WaferTransform(config, is_train=False, use_weak_augment=False)


def get_test_transforms(config: dict) -> WaferTransform:
    """获取测试集变换"""
    return WaferTransform(config, is_train=False, use_weak_augment=False)


# ================================================================
# 高分辨率晶圆图像适配：Letterbox 缩放 + Reflect 边缘填充
# 解决高分辨率大图直接缩放导致边缘缺陷掩码截断丢失的问题
# ================================================================

def letterbox_resize_image(
    image: np.ndarray,
    target_size: Tuple[int, int],
    border_pad: int = 8,
    pad_mode: int = cv2.BORDER_REFLECT_101,
    interpolation: int = cv2.INTER_LINEAR
) -> Tuple[np.ndarray, Dict]:
    """保持宽高比缩放 + 边缘镜像填充到目标尺寸

    核心修复：
    1) 先对原图做 border_pad 像素的 Reflect 边缘扩充，避免边缘缺陷正好在边界
    2) 按等比例缩放（不扭曲长宽比），短边用 Reflect 镜像填充补足
    3) 返回含 scale / padding 参数的元信息，用于后处理精确反变换

    Args:
        image: 输入图像 (H, W, C) 或 (H, W)
        target_size: 目标尺寸 (H_target, W_target)
        border_pad: 原图四周先扩多少像素（保护边缘缺陷不被截断）
        pad_mode: OpenCV 填充模式，默认 REFLECT 镜像（避免黑边学习伪影）
        interpolation: 图像插值方式

    Returns:
        (out_image, meta)
        meta = {
            'original_size': (H, W),
            'padded_size': (Hp, Wp),
            'target_size': (Ht, Wt),
            'scale': float,           # 缩放倍数 (输出/原图)
            'pre_border': int,        # 初始扩边像素
            'pad_top': int, 'pad_bottom': int,
            'pad_left': int, 'pad_right': int,  # letterbox 填充量
        }
    """
    if image.ndim == 2:
        H, W = image.shape
    else:
        H, W = image.shape[:2]
    Ht, Wt = target_size

    if border_pad > 0:
        if image.ndim == 2:
            padded = cv2.copyMakeBorder(
                image, border_pad, border_pad,
                border_pad, border_pad, pad_mode
            )
        else:
            padded = cv2.copyMakeBorder(
                image, border_pad, border_pad,
                border_pad, border_pad, pad_mode
            )
        Hp, Wp = padded.shape[:2]
    else:
        padded = image
        Hp, Wp = H, W

    scale = min(Ht / Hp, Wt / Wp)
    new_H = int(round(Hp * scale))
    new_W = int(round(Wp * scale))

    if (new_H, new_W) != (Hp, Wp):
        resized = cv2.resize(padded, (new_W, new_H), interpolation=interpolation)
    else:
        resized = padded

    pad_top = (Ht - new_H) // 2
    pad_bottom = Ht - new_H - pad_top
    pad_left = (Wt - new_W) // 2
    pad_right = Wt - new_W - pad_left

    if pad_top + pad_bottom + pad_left + pad_right > 0:
        if resized.ndim == 2:
            out = cv2.copyMakeBorder(
                resized, pad_top, pad_bottom, pad_left, pad_right, pad_mode
            )
        else:
            out = cv2.copyMakeBorder(
                resized, pad_top, pad_bottom, pad_left, pad_right, pad_mode
            )
    else:
        out = resized

    meta = {
        'original_size': (H, W),
        'padded_size': (Hp, Wp),
        'target_size': (Ht, Wt),
        'scale': float(scale),
        'pre_border': border_pad,
        'pad_top': pad_top,
        'pad_bottom': pad_bottom,
        'pad_left': pad_left,
        'pad_right': pad_right,
    }

    return out, meta


def letterbox_resize_mask(
    mask: np.ndarray,
    meta: Dict,
    interpolation: int = cv2.INTER_NEAREST,
    binarize: bool = True,
    threshold: float = 0.5
) -> np.ndarray:
    """将模型输出掩码反变换回原图像坐标系（裁剪 padding + 反缩放）

    与 letterbox_resize_image 严格配对使用。

    Args:
        mask: 模型输出掩码 (Ht, Wt)，可以是 0/1 uint8 或 0~1 float
        meta: letterbox_resize_image 返回的元信息字典
        interpolation: 掩码插值（默认 INTER_NEAREST，避免边缘模糊）
        binarize: 是否二值化
        threshold: 二值化阈值

    Returns:
        out_mask: 与原图尺寸一致的掩码 (H, W)
    """
    Ht, Wt = meta['target_size']
    pad_top, pad_bottom = meta['pad_top'], meta['pad_bottom']
    pad_left, pad_right = meta['pad_left'], meta['pad_right']
    scale = meta['scale']
    pre_border = meta['pre_border']
    H, W = meta['original_size']

    H_crop = Ht - pad_top - pad_bottom
    W_crop = Wt - pad_left - pad_right

    cropped = mask[pad_top:pad_top + H_crop, pad_left:pad_left + W_crop]

    Hp, Wp = meta['padded_size']
    unscale = 1.0 / scale
    target_Hp = int(round(H_crop * unscale))
    target_Wp = int(round(W_crop * unscale))

    if (target_Hp, target_Wp) != (cropped.shape[0], cropped.shape[1]):
        restored_padded = cv2.resize(
            cropped, (target_Wp, target_Hp), interpolation=interpolation
        )
    else:
        restored_padded = cropped

    if restored_padded.shape[:2] != (Hp, Wp):
        restored_padded = cv2.resize(
            restored_padded, (Wp, Hp), interpolation=interpolation
        )

    if pre_border > 0:
        out_mask = restored_padded[pre_border:Hp - pre_border, pre_border:Wp - pre_border]
    else:
        out_mask = restored_padded

    if out_mask.shape[:2] != (H, W):
        out_mask = cv2.resize(out_mask, (W, H), interpolation=interpolation)

    if binarize:
        if out_mask.dtype != np.uint8 or out_mask.max() <= 1:
            out_mask = (out_mask >= threshold).astype(np.uint8)
        else:
            out_mask = (out_mask >= int(threshold * 255)).astype(np.uint8)

    return out_mask


def letterbox_normalize_to_tensor(
    image_rgb: np.ndarray,
    mean: Tuple[float, float, float],
    std: Tuple[float, float, float]
) -> torch.Tensor:
    """归一化 + 转换为 PyTorch tensor (C, H, W)，与训练保持一致"""
    normalized = image_rgb.astype(np.float32) / 255.0
    normalized = (normalized - np.array(mean, dtype=np.float32)) / np.array(std, dtype=np.float32)
    tensor = torch.from_numpy(normalized).permute(2, 0, 1).float()
    return tensor
