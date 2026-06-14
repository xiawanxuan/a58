
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, List


class DoubleConv(nn.Module):
    """(Conv => BN => ReLU) * 2"""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        mid_channels: Optional[int] = None,
        dropout_rate: float = 0.0
    ):
        super().__init__()
        if not mid_channels:
            mid_channels = out_channels
        layers = [
            nn.Conv2d(in_channels, mid_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        ]
        if dropout_rate > 0:
            layers.append(nn.Dropout2d(dropout_rate))
        self.double_conv = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.double_conv(x)


class Down(nn.Module):
    """下采样: MaxPool => DoubleConv"""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        dropout_rate: float = 0.0
    ):
        super().__init__()
        self.maxpool_conv = nn.Sequential(
            nn.MaxPool2d(2),
            DoubleConv(in_channels, out_channels, dropout_rate=dropout_rate)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.maxpool_conv(x)


class Up(nn.Module):
    """上采样: 反卷积 => 拼接 => DoubleConv"""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        bilinear: bool = True,
        dropout_rate: float = 0.0
    ):
        super().__init__()
        if bilinear:
            self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
            self.conv = DoubleConv(
                in_channels,
                out_channels,
                mid_channels=in_channels // 2,
                dropout_rate=dropout_rate
            )
        else:
            self.up = nn.ConvTranspose2d(
                in_channels,
                in_channels // 2,
                kernel_size=2,
                stride=2
            )
            self.conv = DoubleConv(in_channels, out_channels, dropout_rate=dropout_rate)

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        x1 = self.up(x1)
        diffY = x2.size()[2] - x1.size()[2]
        diffX = x2.size()[3] - x1.size()[3]
        x1 = F.pad(x1, [diffX // 2, diffX - diffX // 2, diffY // 2, diffY - diffY // 2])
        x = torch.cat([x2, x1], dim=1)
        return self.conv(x)


class OutConv(nn.Module):
    """输出卷积层"""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class UNet(nn.Module):
    """U-Net 图像分割骨干网络

    支持弱监督学习，额外输出图像级分类logits
    通过CAM生成类激活图辅助弱监督分割。
    """

    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 1,
        init_features: int = 64,
        dropout_rate: float = 0.1,
        bilinear: bool = True,
        pretrained: bool = False
    ):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.init_features = init_features
        self.dropout_rate = dropout_rate
        self.bilinear = bilinear

        factor = 2 if bilinear else 1
        f1 = init_features
        f2 = f1 * 2
        f3 = f2 * 2
        f4 = f3 * 2
        f5 = f4 * 2 // factor

        self.inc = DoubleConv(in_channels, f1, dropout_rate=dropout_rate)
        self.down1 = Down(f1, f2, dropout_rate=dropout_rate)
        self.down2 = Down(f2, f3, dropout_rate=dropout_rate)
        self.down3 = Down(f3, f4, dropout_rate=dropout_rate)
        self.down4 = Down(f4, f5, dropout_rate=dropout_rate)

        self.up1 = Up(f4 * 2, f4 // factor, bilinear, dropout_rate=dropout_rate)
        self.up2 = Up(f3 * 2, f3 // factor, bilinear, dropout_rate=dropout_rate)
        self.up3 = Up(f2 * 2, f2 // factor, bilinear, dropout_rate=dropout_rate)
        self.up4 = Up(f1 * 2, f1, bilinear, dropout_rate=dropout_rate)

        self.outc = OutConv(f1, out_channels)

        self.gap = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Linear(f5, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(256, 1)
        )

        self.cam_conv = nn.Conv2d(f5, 1, kernel_size=1)
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, x: torch.Tensor) -> dict:
        """前向传播

        Args:
            x: 输入图像 (B, C, H, W)

        Returns:
            dict: {
                'seg_logits': 分割logits (B, out_channels, H, W),
                'seg_pred': sigmoid后的分割预测 (B, out_channels, H, W),
                'cls_logits': 图像级分类logits (B, 1),
                'cls_pred': sigmoid后的分类预测 (B, 1),
                'cam': 类激活图 (B, 1, H/16, W/16),
                'features': 各层特征图列表
            }
        """
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)

        cam = self.cam_conv(x5)

        pooled = self.gap(x5)
        pooled = pooled.view(pooled.size(0), -1)
        cls_logits = self.classifier(pooled)

        x = self.up1(x5, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)

        seg_logits = self.outc(x)

        outputs = {
            'seg_logits': seg_logits,
            'seg_pred': torch.sigmoid(seg_logits),
            'cls_logits': cls_logits,
            'cls_pred': torch.sigmoid(cls_logits),
            'cam': cam,
            'features': [x1, x2, x3, x4, x5]
        }

        return outputs

    def predict(
        self,
        x: torch.Tensor,
        threshold: float = 0.5
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """推理模式预测

        Args:
            x: 输入图像 (B, C, H, W)
            threshold: 二值化阈值

        Returns:
            mask_bin: 二值掩码 (B, 1, H, W)
            mask_prob: 概率掩码 (B, 1, H, W)
            cls_pred: 分类预测 (B, 1)
        """
        self.eval()
        with torch.no_grad():
            outputs = self.forward(x)
            mask_prob = outputs['seg_pred']
            mask_bin = (mask_prob >= threshold).float()
            cls_pred = outputs['cls_pred']
        return mask_bin, mask_prob, cls_pred

    def generate_cam(
        self,
        x: torch.Tensor,
        upsample: bool = True,
        target_size: Optional[Tuple[int, int]] = None
    ) -> torch.Tensor:
        """生成类激活图

        Args:
            x: 输入图像 (B, C, H, W)
            upsample: 是否上采样到原尺寸
            target_size: 目标尺寸 (H, W)

        Returns:
            cam: 类激活图 (B, 1, H, W) 或原始尺寸
        """
        self.eval()
        with torch.no_grad():
            outputs = self.forward(x)
            cam = outputs['cam']
            if upsample:
                if target_size is None:
                    target_size = (x.size(2), x.size(3))
                cam = F.interpolate(
                    cam,
                    size=target_size,
                    mode='bilinear',
                    align_corners=True
                )
            cam = torch.sigmoid(cam)
        return cam


def build_unet(config: dict) -> UNet:
    """根据配置构建U-Net模型

    Args:
        config: 模型配置字典

    Returns:
        UNet模型实例
    """
    model_cfg = config.get('model', {})
    model = UNet(
        in_channels=model_cfg.get('in_channels', 3),
        out_channels=model_cfg.get('out_channels', 1),
        init_features=model_cfg.get('init_features', 64),
        dropout_rate=model_cfg.get('dropout_rate', 0.1),
        pretrained=model_cfg.get('pretrained', False)
    )
    return model


def count_parameters(model: nn.Module) -> int:
    """统计模型参数量"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
