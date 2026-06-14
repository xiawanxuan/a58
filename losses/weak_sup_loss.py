
import torch
import torch.nn as nn
import torch.nn.functional as F
import random
from typing import Optional, Tuple, Dict


class DiceLoss(nn.Module):
    """Dice Loss 用于分割任务"""

    def __init__(self, smooth: float = 1.0):
        super().__init__()
        self.smooth = smooth

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor
    ) -> torch.Tensor:
        pred = pred.contiguous().view(-1)
        target = target.contiguous().view(-1)

        intersection = (pred * target).sum()
        dice = (2. * intersection + self.smooth) / (
            pred.sum() + target.sum() + self.smooth
        )

        return 1 - dice


class SoftIoULoss(nn.Module):
    """软 IoU Loss"""

    def __init__(self, smooth: float = 1.0):
        super().__init__()
        self.smooth = smooth

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor
    ) -> torch.Tensor:
        pred = pred.contiguous().view(-1)
        target = target.contiguous().view(-1)

        intersection = (pred * target).sum()
        union = pred.sum() + target.sum() - intersection

        iou = (intersection + self.smooth) / (union + self.smooth)
        return 1 - iou


class CAMGenerator:
    """基于模型输出生成类激活图(CAM)，用于弱监督分割"""

    def __init__(
        self,
        threshold: float = 0.5,
        min_area_ratio: float = 0.001
    ):
        self.threshold = threshold
        self.min_area_ratio = min_area_ratio

    def generate_pseudo_mask(
        self,
        seg_pred: torch.Tensor,
        cam: torch.Tensor,
        cls_pred: torch.Tensor,
        cls_label: torch.Tensor,
        target_size: Optional[Tuple[int, int]] = None,
        pseudo_threshold: float = 0.7
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """生成分割伪标签

        Args:
            seg_pred: 分割预测概率 (B, 1, H, W)
            cam: 类激活图 (B, 1, h, w)
            cls_pred: 分类预测 (B, 1)
            cls_label: 图像级标签 (B, 1)，0或1
            target_size: 目标尺寸 (H, W)
            pseudo_threshold: 伪标签高置信度阈值

        Returns:
            pseudo_mask: 伪标签掩码 (B, 1, H, W)，值为0/1或-1(忽略)
            confident_mask: 置信度掩码 (B, 1, H, W)，哪些像素用于训练
        """
        if target_size is None:
            target_size = (seg_pred.size(2), seg_pred.size(3))

        B = seg_pred.size(0)
        H, W = target_size

        pseudo_mask = torch.zeros((B, 1, H, W), dtype=torch.float32, device=seg_pred.device)
        confident_mask = torch.zeros((B, 1, H, W), dtype=torch.float32, device=seg_pred.device)

        cam_upsampled = F.interpolate(
            cam,
            size=target_size,
            mode='bilinear',
            align_corners=True
        )
        cam_prob = torch.sigmoid(cam_upsampled)

        for i in range(B):
            label = int(cls_label[i].item())

            if label == 0:
                pseudo_mask[i] = 0.0
                confident_mask[i] = 1.0
            else:
                fused = 0.5 * seg_pred[i] + 0.5 * cam_prob[i]

                high_conf = (fused >= pseudo_threshold).float()
                low_conf_neg = (fused <= 0.2).float()

                area_total = H * W
                high_area = high_conf.sum().item()

                if high_area < area_total * self.min_area_ratio:
                    sorted_vals, _ = fused.view(-1).sort(descending=True)
                    k = max(int(area_total * 0.01), 1)
                    threshold = sorted_vals[k].item()
                    high_conf = (fused >= threshold).float()

                pseudo_mask[i][high_conf == 1] = 1.0
                pseudo_mask[i][low_conf_neg == 1] = 0.0

                confident_mask[i][high_conf == 1] = 1.0
                confident_mask[i][low_conf_neg == 1] = 1.0

                uncertain = ((fused > 0.2) & (fused < pseudo_threshold)).float()
                pseudo_mask[i][uncertain == 1] = -1.0

        return pseudo_mask, confident_mask


class ErasingAugment:
    """擦除数据增强，用于弱监督的擦除训练策略"""

    def __init__(self, prob: float = 0.5):
        self.prob = prob

    def erase_on_mask(
        self,
        image: torch.Tensor,
        mask: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """根据掩码区域进行擦除

        Args:
            image: 输入图像 (B, C, H, W)
            mask: 缺陷掩码 (B, 1, H, W)

        Returns:
            erased_image: 擦除后图像
            mask: 原掩码
        """
        if random.random() > self.prob:
            return image, mask

        B, C, H, W = image.shape
        erased = image.clone()

        for i in range(B):
            if mask[i].sum() < 10:
                continue

            y_idx, x_idx = torch.where(mask[i, 0] > 0.5)
            if len(y_idx) == 0:
                continue

            num_erase = random.randint(1, min(3, len(y_idx) // 100))
            for _ in range(num_erase):
                idx = random.randint(0, len(y_idx) - 1)
                cy, cx = y_idx[idx].item(), x_idx[idx].item()

                eh = random.randint(H // 20, H // 8)
                ew = random.randint(W // 20, W // 8)

                y1 = max(0, cy - eh // 2)
                y2 = min(H, cy + eh // 2)
                x1 = max(0, cx - ew // 2)
                x2 = min(W, cx + ew // 2)

                mean_val = image[i].mean(dim=[1, 2], keepdim=True)
                erased[i, :, y1:y2, x1:x2] = mean_val

        return erased, mask


class WeakSupLoss(nn.Module):
    """弱监督图像分割综合损失

    仅使用图像级标签训练分割模型：
    - L_cls: 图像级分类损失 (BCE)
    - L_seg: 基于伪标签的分割损失 (Dice + BCE)
    - L_reg: 掩码稀疏正则化损失
    - L_cam: CAM一致性损失
    """

    def __init__(self, config: dict):
        super().__init__()
        loss_cfg = config.get('loss', {})

        self.cls_weight = loss_cfg.get('cls_weight', 1.0)
        self.seg_weight = loss_cfg.get('seg_weight', 0.5)
        self.reg_weight = loss_cfg.get('reg_weight', 0.1)
        self.cam_threshold = loss_cfg.get('cam_threshold', 0.5)
        self.pseudo_threshold = loss_cfg.get('pseudo_threshold', 0.7)

        self.use_erasing = loss_cfg.get('use_erasing', True)
        erasing_prob = loss_cfg.get('erasing_prob', 0.5)

        self.cls_criterion = nn.BCEWithLogitsLoss()
        self.seg_bce = nn.BCEWithLogitsLoss(reduction='none')
        self.seg_dice = DiceLoss(smooth=1.0)
        self.soft_iou = SoftIoULoss(smooth=1.0)

        self.cam_generator = CAMGenerator(
            threshold=self.cam_threshold
        )
        self.erasing = ErasingAugment(prob=erasing_prob)

    def classification_loss(
        self,
        cls_logits: torch.Tensor,
        cls_label: torch.Tensor
    ) -> torch.Tensor:
        """图像级分类损失"""
        return self.cls_criterion(cls_logits, cls_label)

    def segmentation_loss(
        self,
        seg_logits: torch.Tensor,
        seg_pred: torch.Tensor,
        pseudo_mask: torch.Tensor,
        confident_mask: torch.Tensor,
        gt_mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, Dict]:
        """基于伪标签的分割损失

        Args:
            seg_logits: 分割logits (B, 1, H, W)
            seg_pred: sigmoid后的分割预测 (B, 1, H, W)
            pseudo_mask: 伪标签掩码 (B, 1, H, W)，-1表示忽略
            confident_mask: 置信度掩码 (B, 1, H, W)
            gt_mask: 可选的真值掩码，用于监督训练

        Returns:
            total_seg_loss: 总分割损失
            seg_loss_dict: 各子损失详情
        """
        loss_dict = {}

        if gt_mask is not None:
            valid_mask = (gt_mask >= 0).float()
            bce_loss = (self.seg_bce(seg_logits, gt_mask) * valid_mask).sum() / (valid_mask.sum() + 1e-8)
            dice_loss = self.seg_dice(seg_pred * valid_mask, gt_mask * valid_mask)
            iou_loss = self.soft_iou(seg_pred * valid_mask, gt_mask * valid_mask)
            total = bce_loss + dice_loss + 0.5 * iou_loss
            loss_dict = {
                'seg_bce': bce_loss.item(),
                'seg_dice': dice_loss.item(),
                'seg_iou': iou_loss.item()
            }
            return total, loss_dict

        valid = (pseudo_mask >= 0).float() * confident_mask

        if valid.sum() < 1:
            loss_dict = {'seg_bce': 0.0, 'seg_dice': 0.0, 'seg_iou': 0.0}
            return torch.tensor(0.0, device=seg_logits.device, requires_grad=True), loss_dict

        target = pseudo_mask.clone()
        target[target < 0] = 0

        bce_per_pixel = self.seg_bce(seg_logits, target)
        bce_loss = (bce_per_pixel * valid).sum() / (valid.sum() + 1e-8)

        seg_pred_valid = seg_pred * valid
        target_valid = target * valid
        dice_loss = self.seg_dice(seg_pred_valid, target_valid)
        iou_loss = self.soft_iou(seg_pred_valid, target_valid)

        total = bce_loss + dice_loss + 0.5 * iou_loss

        loss_dict = {
            'seg_bce': bce_loss.item(),
            'seg_dice': dice_loss.item(),
            'seg_iou': iou_loss.item()
        }

        return total, loss_dict

    def regularization_loss(
        self,
        seg_pred: torch.Tensor,
        cls_label: torch.Tensor
    ) -> torch.Tensor:
        """掩码稀疏正则化损失

        对于无缺陷图像，鼓励掩码全为0；
        对于有缺陷图像，鼓励掩码稀疏而非整片连通。
        """
        B = seg_pred.size(0)
        total_reg = 0.0
        count = 0

        for i in range(B):
            label = int(cls_label[i].item())
            pred = seg_pred[i]

            if label == 0:
                l1_loss = pred.mean()
                total_reg += l1_loss
                count += 1
            else:
                area_loss = pred.mean()
                tv_h = torch.abs(pred[:, 1:, :] - pred[:, :-1, :]).mean()
                tv_w = torch.abs(pred[:, :, 1:] - pred[:, :, :-1]).mean()
                smooth_loss = tv_h + tv_w
                total_reg += 0.3 * area_loss + 0.1 * smooth_loss
                count += 1

        return total_reg / max(count, 1)

    def cam_consistency_loss(
        self,
        seg_pred: torch.Tensor,
        cam: torch.Tensor,
        cls_label: torch.Tensor
    ) -> torch.Tensor:
        """CAM与分割预测一致性损失"""
        B = seg_pred.size(0)
        target_size = (seg_pred.size(2), seg_pred.size(3))

        cam_upsampled = F.interpolate(
            cam, size=target_size, mode='bilinear', align_corners=True
        )
        cam_prob = torch.sigmoid(cam_upsampled)

        loss = 0.0
        count = 0
        for i in range(B):
            label = int(cls_label[i].item())
            if label == 1:
                mse = F.mse_loss(seg_pred[i], cam_prob[i])
                loss += mse
                count += 1

        return loss / max(count, 1) if count > 0 else torch.tensor(
            0.0, device=seg_pred.device, requires_grad=True
        )

    def forward(
        self,
        outputs: dict,
        batch: dict,
        return_details: bool = False
    ):
        """前向计算综合损失

        Args:
            outputs: 模型输出字典
                - seg_logits: (B, 1, H, W)
                - seg_pred: (B, 1, H, W)
                - cls_logits: (B, 1)
                - cls_pred: (B, 1)
                - cam: (B, 1, h, w)
            batch: 数据批次字典
                - image: (B, C, H, W)
                - image_label: (B, 1)，图像级标签
                - mask: (B, 1, H, W) 可选，真值掩码
                - pseudo_mask: (B, 1, H, W) 可选，增强生成的伪标签
            return_details: 是否返回详细损失

        Returns:
            total_loss: 总损失标量
            loss_dict: 详细损失字典（可选）
        """
        seg_logits = outputs['seg_logits']
        seg_pred = outputs['seg_pred']
        cls_logits = outputs['cls_logits']
        cam = outputs['cam']

        cls_label = batch['image_label']
        gt_mask = batch.get('mask', None)
        aug_pseudo_mask = batch.get('pseudo_mask', None)

        loss_cls = self.classification_loss(cls_logits, cls_label)

        if gt_mask is not None and gt_mask is not None:
            target_size = (seg_logits.size(2), seg_logits.size(3))
            if gt_mask.shape[-2:] != target_size:
                gt_mask = F.interpolate(gt_mask, size=target_size, mode='nearest')
            confident = (gt_mask >= 0).float()
            pseudo_for_seg = gt_mask
        elif aug_pseudo_mask is not None and aug_pseudo_mask.sum() > 0:
            target_size = (seg_logits.size(2), seg_logits.size(3))
            if aug_pseudo_mask.shape[-2:] != target_size:
                aug_pseudo_mask = F.interpolate(
                    aug_pseudo_mask, size=target_size, mode='nearest'
                )
            pseudo_for_seg, confident = self.cam_generator.generate_pseudo_mask(
                seg_pred=seg_pred,
                cam=cam,
                cls_pred=outputs['cls_pred'],
                cls_label=cls_label,
                target_size=target_size,
                pseudo_threshold=self.pseudo_threshold
            )
            if aug_pseudo_mask.sum() > 0:
                pseudo_for_seg = torch.where(
                    aug_pseudo_mask > 0.5,
                    torch.ones_like(pseudo_for_seg),
                    pseudo_for_seg
                )
                confident = torch.where(
                    aug_pseudo_mask > 0.5,
                    torch.ones_like(confident),
                    confident
                )
        else:
            pseudo_for_seg, confident = self.cam_generator.generate_pseudo_mask(
                seg_pred=seg_pred,
                cam=cam,
                cls_pred=outputs['cls_pred'],
                cls_label=cls_label,
                target_size=(seg_logits.size(2), seg_logits.size(3)),
                pseudo_threshold=self.pseudo_threshold
            )

        loss_seg, seg_details = self.segmentation_loss(
            seg_logits=seg_logits,
            seg_pred=seg_pred,
            pseudo_mask=pseudo_for_seg,
            confident_mask=confident,
            gt_mask=gt_mask
        )

        loss_reg = self.regularization_loss(seg_pred, cls_label)
        loss_cam = self.cam_consistency_loss(seg_pred, cam, cls_label)

        total_loss = (
            self.cls_weight * loss_cls
            + self.seg_weight * loss_seg
            + self.reg_weight * loss_reg
            + 0.2 * loss_cam
        )

        loss_dict = {
            'total': total_loss.item(),
            'cls': loss_cls.item(),
            'seg': loss_seg.item() if isinstance(loss_seg, torch.Tensor) else loss_seg,
            'reg': loss_reg.item() if isinstance(loss_reg, torch.Tensor) else loss_reg,
            'cam': loss_cam.item() if isinstance(loss_cam, torch.Tensor) else loss_cam,
        }
        loss_dict.update(seg_details)

        if return_details:
            return total_loss, loss_dict
        return total_loss


def build_weak_sup_loss(config: dict) -> WeakSupLoss:
    """构建弱监督损失函数"""
    return WeakSupLoss(config)
