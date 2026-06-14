
import io
import os
import time
import json
from pathlib import Path
from typing import Optional, List, Dict, Any

import yaml
import numpy as np
import cv2
import torch
from fastapi import FastAPI, UploadFile, File, HTTPException, Form, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel
import uvicorn

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from models.unet import build_unet
from utils.visualize import visualize_defects
from utils.defect_classifier import (
    augment_defect_list_with_classification,
    summarize_batch_classification
)
from data.augment import (
    letterbox_resize_image, letterbox_resize_mask, letterbox_normalize_to_tensor
)


# ================ 配置与加载 ================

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


# ================ Pydantic 模型 ================

class InferenceConfig(BaseModel):
    mask_threshold: Optional[float] = None
    min_area: Optional[int] = None


class DefectGeometry(BaseModel):
    area: int
    bbox: List[int]
    bbox_area: int
    perimeter: float
    equivalent_diameter: float
    aspect_ratio: float
    elongatedness: float
    extent: float
    circularity: float
    compactness: float
    solidity: float
    convexity: float
    eccentricity: float


class DefectInfo(BaseModel):
    area: int
    bbox: List[int]
    center: List[float]
    contour: Optional[List[List[float]]] = None
    geometry: Optional[DefectGeometry] = None
    defect_type: Optional[str] = None
    defect_type_cn: Optional[str] = None
    class_confidence: Optional[float] = None


class PerTypeStat(BaseModel):
    type_key: str
    type_name: str
    count: int
    total_area: int
    avg_area: float
    max_area: int
    min_area: int
    area_ratio_on_wafer: float
    area_ratio_in_defects: float
    count_ratio: float


class ClassificationSummary(BaseModel):
    total_defect_count: int
    total_defect_area: int
    wafer_total_pixels: int
    dominant_type: str
    dominant_type_name: str
    per_type: Dict[str, PerTypeStat]


class InferenceResponse(BaseModel):
    success: bool
    filename: str
    has_defect: bool
    classification_score: float
    defect_area: int
    defect_ratio: float
    num_defects: int
    defects: List[DefectInfo]
    classification_summary: Optional[ClassificationSummary] = None
    mask_base64: Optional[str] = None
    visualization_base64: Optional[str] = None
    inference_time_ms: float
    error_message: Optional[str] = None


class BatchInferenceResponse(BaseModel):
    success: bool
    total_images: int
    defect_images: int
    normal_images: int
    inference_time_ms: float
    batch_classification_statistics: Optional[Dict] = None
    results: List[InferenceResponse]
    error_message: Optional[str] = None


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    device: str
    checkpoint: str
    image_size: List[int]


# ================ 模型管理器 ================

class ModelManager:
    """单例模型管理器"""

    _instance = None
    _model = None
    _device = None
    _config = None
    _loaded = False
    _checkpoint_path = ""

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def load(
        self,
        config_path: str = './configs/hyperparams.yaml',
        checkpoint_path: Optional[str] = None,
        device_str: str = 'auto'
    ):
        if self._loaded:
            return

        self._config = load_config(config_path)
        api_cfg = self._config.get('api', {})
        inf_cfg = self._config.get('inference', {})

        self._checkpoint_path = checkpoint_path or api_cfg.get(
            'model_path', './checkpoints/best_model.pth'
        )

        self._device = get_device(device_str)
        print(f"[API] 加载模型于 {self._device} ...")

        self._model = build_unet(self._config)
        ckpt = torch.load(self._checkpoint_path, map_location=self._device)
        if 'model_state_dict' in ckpt:
            self._model.load_state_dict(ckpt['model_state_dict'])
        else:
            self._model.load_state_dict(ckpt)
        self._model = self._model.to(self._device)
        self._model.eval()

        self._loaded = True
        print(f"[API] 模型加载完成: {self._checkpoint_path}")

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    @property
    def device(self) -> str:
        return str(self._device)

    @property
    def checkpoint(self) -> str:
        return self._checkpoint_path

    @property
    def image_size(self) -> list:
        return self._config.get('dataset', {}).get('image_size', [512, 512])

    def preprocess(
        self,
        image_bgr: np.ndarray
    ) -> Tuple[torch.Tensor, Tuple[int, int], Dict]:
        """BGR图像预处理为模型输入张量（Letterbox + Reflect边缘填充）

        Returns:
            (tensor, original_size (H,W), letterbox_meta)
        """
        img_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        h, w = img_rgb.shape[:2]

        ds_cfg = self._config.get('dataset', {})
        img_size = tuple(ds_cfg.get('image_size', [512, 512]))
        norm_cfg = ds_cfg.get('normalize', {
            'mean': [0.485, 0.456, 0.406],
            'std': [0.229, 0.224, 0.225]
        })
        mean = np.array(norm_cfg['mean'], dtype=np.float32)
        std = np.array(norm_cfg['std'], dtype=np.float32)

        resized, meta = letterbox_resize_image(
            img_rgb, img_size, border_pad=8
        )
        tensor = letterbox_normalize_to_tensor(resized, mean, std).unsqueeze(0)

        return tensor, (h, w), meta

    def analyze_mask(
        self,
        mask: np.ndarray,
        original_size: Tuple[int, int],
        min_area: int = 10
    ) -> Dict:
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

    @torch.no_grad()
    def infer_single(
        self,
        image_bgr: np.ndarray,
        mask_threshold: Optional[float] = None,
        min_area: Optional[int] = None
    ) -> Dict:
        """单张图像推理（Letterbox适配版）

        Returns:
            {
                'mask_bin': np.ndarray (原图像素尺寸, 0/1 uint8),
                'mask_prob': np.ndarray (原图像素尺寸, 0~1 float),
                'analysis': Dict,
                'cls_score': float,
                'original_size': (H, W)
            }
        """
        inf_cfg = self._config.get('inference', {})
        threshold = mask_threshold if mask_threshold is not None else inf_cfg.get('mask_threshold', 0.5)
        min_defect_area = min_area if min_area is not None else inf_cfg.get('min_area', 10)

        tensor, original_size, meta = self.preprocess(image_bgr)
        tensor = tensor.to(self._device, non_blocking=True)

        outputs = self._model(tensor)
        seg_prob_aligned = outputs['seg_pred'][0, 0].cpu().numpy()
        seg_bin_aligned = (seg_prob_aligned >= threshold).astype(np.uint8)
        cls_score = float(outputs['cls_pred'][0].item())

        mask_bin = letterbox_resize_mask(
            seg_bin_aligned, meta, interpolation=cv2.INTER_NEAREST,
            binarize=True, threshold=0.5
        )
        mask_prob = letterbox_resize_mask(
            seg_prob_aligned, meta, interpolation=cv2.INTER_LINEAR,
            binarize=False
        )

        analysis = self.analyze_mask(
            mask_bin, original_size, min_area=min_defect_area
        )
        analysis = augment_defect_list_with_classification(analysis)
        analysis['classification_summary']['wafer_total_pixels'] = original_size[0] * original_size[1]

        return {
            'mask_bin': mask_bin,
            'mask_prob': mask_prob,
            'analysis': analysis,
            'cls_score': cls_score,
            'original_size': original_size,
            'classification_summary': analysis['classification_summary']
        }


# ================ FastAPI 应用 ================

app = FastAPI(
    title="晶圆缺陷弱监督分割 API",
    description="仅使用图像级标签训练的晶圆表面微小划痕、脏点检测分割接口",
    version="1.0.0"
)

model_manager = ModelManager()


@app.on_event("startup")
async def startup_event():
    """服务启动时加载模型"""
    config_path = os.environ.get('CONFIG_PATH', './configs/hyperparams.yaml')
    checkpoint_path = os.environ.get('MODEL_PATH', None)
    device_str = os.environ.get('DEVICE', 'auto')

    try:
        model_manager.load(
            config_path=config_path,
            checkpoint_path=checkpoint_path,
            device_str=device_str
        )
    except Exception as e:
        print(f"[API警告] 模型加载失败: {e}")
        print("[API] 请通过 /load_model 接口手动加载模型")


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """健康检查接口"""
    return HealthResponse(
        status="ok" if model_manager.is_loaded else "model_not_loaded",
        model_loaded=model_manager.is_loaded,
        device=model_manager.device if model_manager.is_loaded else "N/A",
        checkpoint=model_manager.checkpoint if model_manager.is_loaded else "N/A",
        image_size=model_manager.image_size if model_manager.is_loaded else [0, 0]
    )


@app.post("/load_model")
async def load_model_endpoint(
    config_path: str = Form('./configs/hyperparams.yaml'),
    checkpoint_path: Optional[str] = Form(None),
    device: str = Form('auto')
):
    """手动加载/重载模型"""
    try:
        model_manager.load(
            config_path=config_path,
            checkpoint_path=checkpoint_path,
            device_str=device
        )
        return {
            "success": True,
            "message": "模型加载成功",
            "device": model_manager.device,
            "checkpoint": model_manager.checkpoint
        }
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"模型加载失败: {str(e)}"
        )


@app.post("/infer", response_model=InferenceResponse)
async def infer_single_image(
    file: UploadFile = File(..., description="晶圆图像文件"),
    mask_threshold: Optional[float] = Form(None, description="二值化阈值，默认从配置读取"),
    min_area: Optional[int] = Form(None, description="最小缺陷面积(像素)"),
    return_visualization: bool = Form(False, description="是否返回base64可视化图"),
    return_mask: bool = Form(False, description="是否返回base64掩码图")
):
    """单张晶圆图像缺陷检测与分割接口

    上传一张晶圆扫描图，返回：
    - 图像级缺陷判定（有无缺陷 + 置信度）
    - 像素级缺陷掩码
    - 每个缺陷的面积、bbox、中心点、轮廓
    - 可选的可视化结果（base64编码）
    """
    import base64

    if not model_manager.is_loaded:
        raise HTTPException(
            status_code=503,
            detail="模型尚未加载，请先调用 /load_model 接口"
        )

    start_time = time.time()
    filename = file.filename

    try:
        contents = await file.read()
        nparr = np.frombuffer(contents, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError("无法解析图像文件")

        result = model_manager.infer_single(
            image_bgr=img,
            mask_threshold=mask_threshold,
            min_area=min_area
        )

        analysis = result['analysis']
        inference_time_ms = (time.time() - start_time) * 1000

        mask_b64 = None
        vis_b64 = None

        if return_mask:
            mask_resized = cv2.resize(
                result['mask_bin'],
                (result['original_size'][1], result['original_size'][0]),
                interpolation=cv2.INTER_NEAREST
            )
            _, mask_bytes = cv2.imencode('.png', (mask_resized * 255).astype(np.uint8))
            mask_b64 = base64.b64encode(mask_bytes).decode('utf-8')

        if return_visualization:
            vis_img = visualize_defects(
                original_img=img,
                mask_bin=result['mask_bin'],
                mask_prob=result['mask_prob'],
                analysis=analysis
            )
            _, vis_bytes = cv2.imencode('.png', vis_img)
            vis_b64 = base64.b64encode(vis_bytes).decode('utf-8')

        return InferenceResponse(
            success=True,
            filename=filename,
            has_defect=analysis['has_defect'],
            classification_score=result['cls_score'],
            defect_area=analysis['defect_area'],
            defect_ratio=analysis['defect_ratio'],
            num_defects=analysis['num_defects'],
            defects=analysis['defects'],
            classification_summary=result.get('classification_summary'),
            mask_base64=mask_b64,
            visualization_base64=vis_b64,
            inference_time_ms=round(inference_time_ms, 2),
            error_message=None
        )

    except Exception as e:
        inference_time_ms = (time.time() - start_time) * 1000
        return InferenceResponse(
            success=False,
            filename=filename or "unknown",
            has_defect=False,
            classification_score=0.0,
            defect_area=0,
            defect_ratio=0.0,
            num_defects=0,
            defects=[],
            classification_summary=None,
            mask_base64=None,
            visualization_base64=None,
            inference_time_ms=round(inference_time_ms, 2),
            error_message=str(e)
        )


@app.post("/infer_visualize")
async def infer_and_visualize(
    file: UploadFile = File(...),
    mask_threshold: Optional[float] = Form(None),
    min_area: Optional[int] = Form(None)
):
    """推理并直接返回可视化PNG图像流"""
    if not model_manager.is_loaded:
        raise HTTPException(
            status_code=503,
            detail="模型尚未加载"
        )

    try:
        contents = await file.read()
        nparr = np.frombuffer(contents, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError("无法解析图像文件")

        result = model_manager.infer_single(
            image_bgr=img,
            mask_threshold=mask_threshold,
            min_area=min_area
        )

        vis_img = visualize_defects(
            original_img=img,
            mask_bin=result['mask_bin'],
            mask_prob=result['mask_prob'],
            analysis=result['analysis']
        )

        _, img_bytes = cv2.imencode('.png', vis_img)
        img_io = io.BytesIO(img_bytes.tobytes())

        cls_sum = result.get('classification_summary', {})
        return StreamingResponse(
            img_io,
            media_type="image/png",
            headers={
                "Content-Disposition": f"inline; filename=result_{Path(file.filename).stem}.png",
                "X-Classification-Score": str(result['cls_score']),
                "X-Has-Defect": str(result['analysis']['has_defect']),
                "X-Num-Defects": str(result['analysis']['num_defects']),
                "X-Defect-Area": str(result['analysis']['defect_area']),
                "X-Dominant-Defect-Type": cls_sum.get('dominant_type_name', '无缺陷'),
                "X-Total-Defect-Count": str(cls_sum.get('total_defect_count', 0))
            }
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/infer_batch", response_model=BatchInferenceResponse)
async def infer_batch(
    files: List[UploadFile] = File(..., description="多张晶圆图像"),
    mask_threshold: Optional[float] = Form(None),
    min_area: Optional[int] = Form(None),
    background_tasks: BackgroundTasks = None
):
    """批量推理接口（异步模式）

    返回每张图的推理结果 + 全批次缺陷分类统计报表
    """
    if not model_manager.is_loaded:
        raise HTTPException(status_code=503, detail="模型尚未加载")

    results = []
    per_image_for_stat = []
    overall_start = time.time()

    for file in files:
        start = time.time()
        try:
            contents = await file.read()
            nparr = np.frombuffer(contents, np.uint8)
            img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            if img is None:
                raise ValueError("无法解析")

            result = model_manager.infer_single(img, mask_threshold, min_area)
            analysis = result['analysis']
            cls_sum = result.get('classification_summary')
            elapsed = (time.time() - start) * 1000

            per_image_for_stat.append({'classification_summary': cls_sum})

            results.append(InferenceResponse(
                success=True,
                filename=file.filename or "unknown",
                has_defect=analysis['has_defect'],
                classification_score=result['cls_score'],
                defect_area=analysis['defect_area'],
                defect_ratio=analysis['defect_ratio'],
                num_defects=analysis['num_defects'],
                defects=analysis['defects'],
                classification_summary=cls_sum,
                inference_time_ms=round(elapsed, 2)
            ))
        except Exception as e:
            elapsed = (time.time() - start) * 1000
            results.append(InferenceResponse(
                success=False,
                filename=file.filename or "unknown",
                has_defect=False,
                classification_score=0.0,
                defect_area=0,
                defect_ratio=0.0,
                num_defects=0,
                defects=[],
                classification_summary=None,
                inference_time_ms=round(elapsed, 2),
                error_message=str(e)
            ))

    total_elapsed = (time.time() - overall_start) * 1000
    batch_cls_stat = summarize_batch_classification(per_image_for_stat)

    return BatchInferenceResponse(
        success=True,
        total_images=len(files),
        defect_images=sum(1 for r in results if r.has_defect and r.success),
        normal_images=sum(1 for r in results if not r.has_defect and r.success),
        inference_time_ms=round(total_elapsed, 2),
        batch_classification_statistics=batch_cls_stat,
        results=results
    )


# ================ 启动入口 ================

def main():
    parser = argparse.ArgumentParser(description='晶圆分割 FastAPI 服务')
    parser.add_argument('--config', type=str, default='./configs/hyperparams.yaml',
                        help='配置文件路径')
    parser.add_argument('--host', type=str, default=None,
                        help='监听地址，默认从配置读取')
    parser.add_argument('--port', type=int, default=None,
                        help='监听端口，默认从配置读取')
    parser.add_argument('--model_path', type=str, default=None,
                        help='模型checkpoint路径，覆盖配置')
    parser.add_argument('--device', type=str, default='auto',
                        help='设备: auto/cuda/cpu')
    parser.add_argument('--reload', action='store_true',
                        help='开发模式自动重载')
    args = parser.parse_args()

    config = load_config(args.config)
    api_cfg = config.get('api', {})

    host = args.host or api_cfg.get('host', '0.0.0.0')
    port = args.port or api_cfg.get('port', 8000)

    if args.model_path:
        os.environ['MODEL_PATH'] = args.model_path
    os.environ['CONFIG_PATH'] = args.config
    os.environ['DEVICE'] = args.device

    if api_cfg.get('enable_cors', True):
        app.add_middleware(
            CORSMiddleware,
            allow_origins=["*"],
            allow_credentials=True,
            allow_methods=["*"],
            allow_headers=["*"],
        )

    print("=" * 70)
    print("  晶圆缺陷弱监督分割 - FastAPI 服务")
    print("=" * 70)
    print(f"  配置文件: {args.config}")
    if args.model_path:
        print(f"  模型路径: {args.model_path}")
    print(f"  监听地址: {host}:{port}")
    print(f"  设备:     {args.device}")
    print("-" * 70)
    print(f"  文档地址: http://{host}:{port}/docs")
    print(f"  健康检查: http://{host}:{port}/health")
    print("=" * 70)
    print()

    uvicorn.run(
        app,
        host=host,
        port=port,
        reload=args.reload,
        log_level="info"
    )


if __name__ == '__main__':
    import argparse
    main()
