
import os
import argparse
import time
import json
from pathlib import Path
from typing import Optional, Dict

import yaml
import numpy as np
import torch
import torch.nn as nn
from torch.optim import Adam, AdamW, SGD
from torch.optim.lr_scheduler import (
    CosineAnnealingLR,
    StepLR,
    ReduceLROnPlateau,
    LambdaLR
)
from tqdm import tqdm

from models.unet import build_unet, count_parameters
from losses.weak_sup_loss import build_weak_sup_loss
from data.dataset import create_dataloaders


def load_config(config_path: str) -> dict:
    with open(config_path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


def get_device(device_str: str) -> torch.device:
    """自动选择GPU/CPU设备"""
    if device_str == 'auto':
        if torch.cuda.is_available():
            device = torch.device('cuda')
            print(f"[设备] 自动选择 GPU: {torch.cuda.get_device_name(0)}")
        elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            device = torch.device('mps')
            print("[设备] 自动选择 Apple MPS")
        else:
            device = torch.device('cpu')
            print("[设备] 自动选择 CPU")
    elif device_str.startswith('cuda'):
        if torch.cuda.is_available():
            device = torch.device(device_str)
            print(f"[设备] 使用 GPU: {torch.cuda.get_device_name(0)}")
        else:
            device = torch.device('cpu')
            print("[设备] GPU不可用，回退到 CPU")
    else:
        device = torch.device(device_str)
        print(f"[设备] 使用 {device_str.upper()}")
    return device


def build_optimizer(params, config: dict):
    opt_cfg = config.get('optimizer', {})
    opt_type = opt_cfg.get('type', 'AdamW')
    lr = opt_cfg.get('lr', 1e-4)
    weight_decay = opt_cfg.get('weight_decay', 1e-4)
    betas = tuple(opt_cfg.get('betas', [0.9, 0.999]))

    if opt_type.lower() == 'adam':
        return Adam(params, lr=lr, betas=betas, weight_decay=weight_decay)
    elif opt_type.lower() == 'adamw':
        return AdamW(params, lr=lr, betas=betas, weight_decay=weight_decay)
    elif opt_type.lower() == 'sgd':
        momentum = opt_cfg.get('momentum', 0.9)
        return SGD(params, lr=lr, momentum=momentum, weight_decay=weight_decay)
    else:
        return AdamW(params, lr=lr, betas=betas, weight_decay=weight_decay)


def build_scheduler(optimizer, config: dict):
    sched_cfg = config.get('scheduler', {})
    sched_type = sched_cfg.get('type', 'CosineAnnealingLR')

    if sched_type == 'CosineAnnealingLR':
        return CosineAnnealingLR(
            optimizer,
            T_max=sched_cfg.get('T_max', 200),
            eta_min=sched_cfg.get('eta_min', 1e-6)
        )
    elif sched_type == 'StepLR':
        return StepLR(
            optimizer,
            step_size=sched_cfg.get('step_size', 50),
            gamma=sched_cfg.get('gamma', 0.5)
        )
    elif sched_type == 'ReduceLROnPlateau':
        return ReduceLROnPlateau(
            optimizer,
            mode='min',
            factor=sched_cfg.get('factor', 0.5),
            patience=sched_cfg.get('patience', 10)
        )
    else:
        return CosineAnnealingLR(optimizer, T_max=sched_cfg.get('T_max', 200))


def set_seed(seed: int):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


class AverageMeter:
    """指标统计器"""

    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count if self.count > 0 else 0


class LossMeters:
    """多损失统计"""

    def __init__(self):
        self.meters = {}

    def update(self, loss_dict: dict, n: int = 1):
        for k, v in loss_dict.items():
            if k not in self.meters:
                self.meters[k] = AverageMeter()
            self.meters[k].update(float(v), n)

    def get_avgs(self) -> dict:
        return {k: m.avg for k, m in self.meters.items()}


def train_one_epoch(
    model: nn.Module,
    dataloader,
    criterion,
    optimizer,
    device: torch.device,
    epoch: int,
    config: dict,
    scaler: Optional[torch.cuda.amp.GradScaler] = None
) -> dict:
    model.train()
    meters = LossMeters()
    cls_correct = 0
    cls_total = 0

    train_cfg = config.get('train', {})
    log_interval = train_cfg.get('log_interval', 10)
    use_amp = scaler is not None

    pbar = tqdm(
        dataloader,
        desc=f'Epoch {epoch} [Train]',
        leave=False,
        ncols=100
    )

    for step, batch in enumerate(pbar):
        images = batch['image'].to(device, non_blocking=True)
        image_labels = batch['image_label'].to(device, non_blocking=True)

        masks = batch.get('mask', None)
        if masks is not None:
            masks = masks.to(device, non_blocking=True)

        pseudo_masks = batch.get('pseudo_mask', None)
        if pseudo_masks is not None:
            pseudo_masks = pseudo_masks.to(device, non_blocking=True)

        batch_dict = {
            'image': images,
            'image_label': image_labels,
            'mask': masks,
            'pseudo_mask': pseudo_masks
        }

        optimizer.zero_grad(set_to_none=True)

        if use_amp:
            with torch.cuda.amp.autocast():
                outputs = model(images)
                total_loss, loss_details = criterion(
                    outputs, batch_dict, return_details=True
                )
            scaler.scale(total_loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            outputs = model(images)
            total_loss, loss_details = criterion(
                outputs, batch_dict, return_details=True
            )
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

        with torch.no_grad():
            cls_pred = (outputs['cls_pred'] >= 0.5).float()
            cls_correct += (cls_pred == image_labels).sum().item()
            cls_total += image_labels.numel()

        batch_size = images.size(0)
        meters.update(loss_details, batch_size)

        if (step + 1) % log_interval == 0 or step == len(dataloader) - 1:
            avgs = meters.get_avgs()
            cls_acc = cls_correct / max(cls_total, 1)
            postfix = (
                f"loss:{avgs['total']:.4f} "
                f"cls:{avgs['cls']:.4f} "
                f"seg:{avgs['seg']:.4f} "
                f"acc:{cls_acc:.3f}"
            )
            pbar.set_postfix_str(postfix)

    avgs = meters.get_avgs()
    avgs['cls_accuracy'] = cls_correct / max(cls_total, 1)
    return avgs


@torch.no_grad()
def validate(
    model: nn.Module,
    dataloader,
    criterion,
    device: torch.device,
    epoch: int,
    config: dict
) -> dict:
    model.eval()
    meters = LossMeters()
    cls_correct = 0
    cls_total = 0

    pbar = tqdm(
        dataloader,
        desc=f'Epoch {epoch} [Val]',
        leave=False,
        ncols=100
    )

    all_iou = []
    for batch in pbar:
        images = batch['image'].to(device, non_blocking=True)
        image_labels = batch['image_label'].to(device, non_blocking=True)

        masks = batch.get('mask', None)
        if masks is not None:
            masks = masks.to(device, non_blocking=True)

        batch_dict = {
            'image': images,
            'image_label': image_labels,
            'mask': masks,
            'pseudo_mask': None
        }

        outputs = model(images)
        _, loss_details = criterion(outputs, batch_dict, return_details=True)

        cls_pred = (outputs['cls_pred'] >= 0.5).float()
        cls_correct += (cls_pred == image_labels).sum().item()
        cls_total += image_labels.numel()

        if masks is not None:
            seg_pred = (outputs['seg_pred'] >= 0.5).float()
            for i in range(images.size(0)):
                intersection = (seg_pred[i] * masks[i]).sum().item()
                union = (seg_pred[i] + masks[i] - seg_pred[i] * masks[i]).sum().item()
                if union > 0:
                    all_iou.append(intersection / union)

        batch_size = images.size(0)
        meters.update(loss_details, batch_size)

    avgs = meters.get_avgs()
    avgs['cls_accuracy'] = cls_correct / max(cls_total, 1)
    if all_iou:
        avgs['mIoU'] = np.mean(all_iou)
    else:
        avgs['mIoU'] = 0.0

    return avgs


def save_checkpoint(
    state: dict,
    save_dir: str,
    filename: str
):
    save_path = Path(save_dir)
    save_path.mkdir(parents=True, exist_ok=True)
    ckpt_path = save_path / filename
    torch.save(state, str(ckpt_path))
    return str(ckpt_path)


def save_training_log(log_history: list, save_dir: str):
    save_path = Path(save_dir)
    save_path.mkdir(parents=True, exist_ok=True)
    with open(save_path / 'training_log.json', 'w', encoding='utf-8') as f:
        json.dump(log_history, f, indent=2, ensure_ascii=False)


def main():
    parser = argparse.ArgumentParser(description='晶圆弱监督分割训练脚本')
    parser.add_argument(
        '--config',
        type=str,
        default='./configs/hyperparams.yaml',
        help='超参数配置文件路径'
    )
    parser.add_argument(
        '--resume',
        type=str,
        default=None,
        help='从checkpoint恢复训练'
    )
    parser.add_argument(
        '--mask_dir',
        type=str,
        default=None,
        help='真值掩码目录（可选，半监督使用）'
    )
    parser.add_argument(
        '--no_amp',
        action='store_true',
        help='禁用混合精度训练'
    )

    args = parser.parse_args()

    config = load_config(args.config)
    print("=" * 70)
    print("晶圆缺陷弱监督图像分割 - 训练")
    print("=" * 70)

    train_cfg = config.get('train', {})
    seed = train_cfg.get('seed', 42)
    set_seed(seed)
    print(f"[配置] 随机种子: {seed}")

    device = get_device(train_cfg.get('device', 'auto'))
    use_amp = (not args.no_amp) and device.type == 'cuda'
    scaler = torch.cuda.amp.GradScaler() if use_amp else None
    if use_amp:
        print("[配置] 启用混合精度训练 (AMP)")

    save_dir = train_cfg.get('save_dir', './checkpoints')
    Path(save_dir).mkdir(parents=True, exist_ok=True)

    print("\n[数据] 构建数据加载器...")
    dataloaders = create_dataloaders(
        config=config,
        mask_dir=args.mask_dir
    )

    if 'train' not in dataloaders:
        raise RuntimeError("未找到训练集划分文件，请先运行 data/split_dataset.py")

    train_loader = dataloaders['train']
    val_loader = dataloaders.get('val', None)

    print(f"  训练集: {len(train_loader.dataset)} 样本, {len(train_loader)} 批次")
    if val_loader:
        print(f"  验证集: {len(val_loader.dataset)} 样本, {len(val_loader)} 批次")

    print("\n[模型] 构建 U-Net...")
    model = build_unet(config)
    model = model.to(device)
    n_params = count_parameters(model)
    print(f"  参数量: {n_params / 1e6:.2f} M")

    print("\n[损失] 构建弱监督损失...")
    criterion = build_weak_sup_loss(config)
    criterion = criterion.to(device)

    print("\n[优化] 构建优化器与调度器...")
    optimizer = build_optimizer(model.parameters(), config)
    scheduler = build_scheduler(optimizer, config)

    start_epoch = 1
    best_val_loss = float('inf')
    best_val_iou = -1.0
    log_history = []

    if args.resume:
        if os.path.exists(args.resume):
            print(f"\n[恢复] 加载 checkpoint: {args.resume}")
            ckpt = torch.load(args.resume, map_location=device)
            model.load_state_dict(ckpt['model_state_dict'])
            optimizer.load_state_dict(ckpt['optimizer_state_dict'])
            if 'scheduler_state_dict' in ckpt:
                scheduler.load_state_dict(ckpt['scheduler_state_dict'])
            start_epoch = ckpt.get('epoch', 1) + 1
            best_val_loss = ckpt.get('best_val_loss', float('inf'))
            best_val_iou = ckpt.get('best_val_iou', -1.0)
            print(f"  从 epoch {start_epoch} 继续, "
                  f"best_loss={best_val_loss:.4f}, best_mIoU={best_val_iou:.4f}")
        else:
            print(f"[警告] checkpoint {args.resume} 不存在，从头开始训练")

    epochs = train_cfg.get('epochs', 200)
    val_interval = train_cfg.get('val_interval', 5)
    save_interval = train_cfg.get('save_interval', 20)

    print(f"\n[训练] 开始训练, 共 {epochs} epochs")
    print(f"  验证间隔: 每 {val_interval} epoch")
    print(f"  保存间隔: 每 {save_interval} epoch")
    print("-" * 70)

    try:
        for epoch in range(start_epoch, epochs + 1):
            epoch_start = time.time()

            train_metrics = train_one_epoch(
                model, train_loader, criterion, optimizer,
                device, epoch, config, scaler
            )

            current_lr = optimizer.param_groups[0]['lr']
            epoch_time = time.time() - epoch_start

            log_entry = {
                'epoch': epoch,
                'lr': current_lr,
                'time_sec': epoch_time,
                'train': train_metrics
            }

            print(
                f"[Epoch {epoch:3d}/{epochs}] "
                f"LR={current_lr:.6f} | "
                f"Train Loss={train_metrics['total']:.4f} "
                f"(cls:{train_metrics['cls']:.3f} seg:{train_metrics['seg']:.3f}) | "
                f"ClsAcc={train_metrics['cls_accuracy']:.3f} | "
                f"Time={epoch_time:.1f}s"
            )

            do_val = val_loader is not None and (
                epoch % val_interval == 0 or epoch == epochs
            )
            if do_val:
                val_metrics = validate(
                    model, val_loader, criterion, device, epoch, config
                )
                log_entry['val'] = val_metrics

                print(
                    f"            >>> Val "
                    f"Loss={val_metrics['total']:.4f} | "
                    f"ClsAcc={val_metrics['cls_accuracy']:.3f} | "
                    f"mIoU={val_metrics['mIoU']:.4f}"
                )

                if val_metrics['total'] < best_val_loss:
                    best_val_loss = val_metrics['total']
                    save_checkpoint(
                        {
                            'epoch': epoch,
                            'model_state_dict': model.state_dict(),
                            'optimizer_state_dict': optimizer.state_dict(),
                            'scheduler_state_dict': scheduler.state_dict(),
                            'best_val_loss': best_val_loss,
                            'best_val_iou': best_val_iou,
                            'config': config
                        },
                        save_dir,
                        'best_loss_model.pth'
                    )
                    print(f"            >>> 保存最优损失模型 ({best_val_loss:.4f})")

                if val_metrics['mIoU'] > best_val_iou:
                    best_val_iou = val_metrics['mIoU']
                    save_checkpoint(
                        {
                            'epoch': epoch,
                            'model_state_dict': model.state_dict(),
                            'optimizer_state_dict': optimizer.state_dict(),
                            'scheduler_state_dict': scheduler.state_dict(),
                            'best_val_loss': best_val_loss,
                            'best_val_iou': best_val_iou,
                            'config': config
                        },
                        save_dir,
                        'best_model.pth'
                    )
                    print(f"            >>> 保存最优mIoU模型 ({best_val_iou:.4f})")

            if epoch % save_interval == 0 or epoch == epochs:
                save_checkpoint(
                    {
                        'epoch': epoch,
                        'model_state_dict': model.state_dict(),
                        'optimizer_state_dict': optimizer.state_dict(),
                        'scheduler_state_dict': scheduler.state_dict(),
                        'best_val_loss': best_val_loss,
                        'best_val_iou': best_val_iou,
                        'config': config
                    },
                    save_dir,
                    f'checkpoint_epoch_{epoch}.pth'
                )

            if isinstance(scheduler, ReduceLROnPlateau):
                if 'val' in log_entry:
                    scheduler.step(log_entry['val']['total'])
                else:
                    scheduler.step(train_metrics['total'])
            else:
                scheduler.step()

            log_history.append(log_entry)
            save_training_log(log_history, save_dir)

        print("-" * 70)
        print(f"[完成] 训练结束!")
        print(f"  最优 Val Loss: {best_val_loss:.6f}")
        print(f"  最优 mIoU:     {best_val_iou:.6f}")
        print(f"  Checkpoints 保存于: {os.path.abspath(save_dir)}")

    except KeyboardInterrupt:
        print("\n[中断] 收到中断信号，保存当前状态...")
        save_checkpoint(
            {
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'best_val_loss': best_val_loss,
                'best_val_iou': best_val_iou,
                'config': config
            },
            save_dir,
            f'interrupt_epoch_{epoch}.pth'
        )
        save_training_log(log_history, save_dir)
        print(f"  已保存中断状态于 epoch {epoch}")


if __name__ == '__main__':
    main()
