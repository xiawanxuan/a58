
"""
晶圆缺陷分类统计模块
====================

基于缺陷连通域的几何形态特征进行规则化分类，适用于二值弱监督分割掩码的后处理。

分类维度（6 类晶圆常见缺陷）：
    - MICRO_DUST : 微尘颗粒     (面积极小, 圆形/近似圆形)
    - PARTICLE   : 脏点/颗粒    (面积较小, 圆形度高)
    - SCRATCH    : 线性划痕     (高长宽比, 细长条形)
    - CRACK      : 裂纹缺陷     (高长宽比, 蜿蜒曲折, 轮廓周长较长)
    - SMUDGE     : 污渍/擦伤斑   (面积较大, 不规则, 低紧凑度)
    - UNKNOWN    : 未知类型      (无法匹配规则)

依赖: numpy, opencv-python
"""

import math
from typing import List, Dict, Tuple, Optional
from collections import OrderedDict
import numpy as np
import cv2


# ================================================================
# 缺陷类型定义
# ================================================================

DEFECT_TYPES = OrderedDict([
    ('MICRO_DUST', {'name_cn': '微尘颗粒', 'color': (255, 200, 0)}),
    ('PARTICLE',   {'name_cn': '脏点颗粒', 'color': (0, 140, 255)}),
    ('SCRATCH',    {'name_cn': '线性划痕', 'color': (0, 0, 255)}),
    ('CRACK',      {'name_cn': '裂纹缺陷', 'color': (255, 0, 128)}),
    ('SMUDGE',     {'name_cn': '污渍斑痕', 'color': (128, 0, 255)}),
    ('UNKNOWN',    {'name_cn': '未知缺陷', 'color': (128, 128, 128)}),
])

DEFECT_TYPE_KEYS = list(DEFECT_TYPES.keys())


# ================================================================
# 几何特征提取
# ================================================================

def extract_defect_geometry(
    area: int,
    bbox: List[int],
    contour: Optional[List[List[float]]]
) -> Dict:
    """从单个缺陷的面积/bbox/轮廓提取完整几何形态特征

    Args:
        area: 缺陷像素面积
        bbox: [x, y, w, h] 外接矩形
        contour: Nx2 轮廓点列表 (可为 None)

    Returns:
        geometry 特征字典
    """
    x, y, w, h = bbox
    bbox_area = w * h

    aspect_ratio = max(w, h) / max(min(w, h), 1)
    extent = area / max(bbox_area, 1)

    perimeter = 0.0
    circularity = 0.0
    compactness = 1e6
    solidity = 0.0
    eccentricity = 0.0
    convexity = 0.0
    elongatedness = 0.0
    equivalent_diameter = math.sqrt(4 * area / max(math.pi, 1e-8))

    contour_arr = None
    if contour is not None and len(contour) >= 3:
        try:
            contour_arr = np.array(contour, dtype=np.int32).reshape(-1, 1, 2)
            perimeter = float(cv2.arcLength(contour_arr, closed=True))

            if perimeter > 0:
                circularity = (4 * math.pi * area) / (perimeter ** 2)
                compactness = (perimeter ** 2) / (4 * math.pi * area)

            hull = cv2.convexHull(contour_arr)
            hull_area = float(cv2.contourArea(hull))
            if hull_area > 0:
                solidity = area / hull_area

            hull_perim = float(cv2.arcLength(hull, closed=True))
            if hull_perim > 0:
                convexity = hull_perim / max(perimeter, 1e-8)

            if len(contour_arr) >= 5:
                ellipse = cv2.fitEllipse(contour_arr)
                major_axis = max(ellipse[1])
                minor_axis = min(ellipse[1])
                if major_axis > 0:
                    eccentricity = math.sqrt(1 - (minor_axis ** 2) / max(major_axis ** 2, 1e-8))
                    elongatedness = major_axis / max(minor_axis, 1e-8)
        except Exception:
            pass

    if contour_arr is None or perimeter <= 0:
        if w > 0 and h > 0:
            perimeter = 2 * (w + h)
            circularity = (4 * math.pi * area) / (perimeter ** 2)
            compactness = (perimeter ** 2) / (4 * math.pi * area)
        solidity = extent
        convexity = 1.0
        eccentricity = 1.0 - (min(w, h) / max(w, h, 1))
        elongatedness = aspect_ratio

    return {
        'area': int(area),
        'bbox': [x, y, w, h],
        'bbox_area': int(bbox_area),
        'perimeter': round(float(perimeter), 2),
        'equivalent_diameter': round(float(equivalent_diameter), 2),
        'aspect_ratio': round(float(aspect_ratio), 3),
        'elongatedness': round(float(elongatedness), 3),
        'extent': round(float(extent), 3),
        'circularity': round(float(circularity), 3),
        'compactness': round(float(compactness), 3),
        'solidity': round(float(solidity), 3),
        'convexity': round(float(convexity), 3),
        'eccentricity': round(float(eccentricity), 3),
    }


# ================================================================
# 基于规则的缺陷分类器
# ================================================================

def classify_defect(geom: Dict) -> Tuple[str, float]:
    """根据几何特征对单个缺陷进行规则化分类

    分类决策树（优先级从高到低）：
        1. 面积极小  → 微尘
        2. 细长 + 高圆度(低凸性/高周長比) → 裂纹
        3. 细长 + 高填充率              → 划痕
        4. 大且紧凑度低 + 不规则        → 污渍
        5. 圆形度高 + 非极细长          → 脏点
        6. 其他                        → 未知

    Args:
        geom: extract_defect_geometry() 输出的几何特征字典

    Returns:
        (defect_type_key, confidence: 0~1)
    """
    area = geom['area']
    ar = geom['aspect_ratio']
    circ = geom['circularity']
    sol = geom['solidity']
    ext = geom['extent']
    comp = geom['compactness']
    elong = geom['elongatedness']
    conv = geom['convexity']
    diam = geom['equivalent_diameter']

    # --- 1) 微尘: 面积极小的点状颗粒 ---
    if area < 30 or diam < 5.0:
        conf = 0.85 if (circ > 0.5) else 0.65
        return 'MICRO_DUST', round(conf, 3)

    # --- 2) 裂纹: 极细长 + 轮廓蜿蜒(凸性差/紧凑度高) ---
    is_elongated = (elong >= 4.0) or (ar >= 3.5)
    is_winding = (conv > 1.3) or (comp > 8.0) or (sol < 0.55)
    if is_elongated and is_winding:
        conf = min(0.95, 0.6 + 0.1 * (elong - 4) + 0.15 * max(conv - 1.3, 0))
        return 'CRACK', round(max(0.6, conf), 3)

    # --- 3) 划痕: 极细长 + 填充率高(条带形) ---
    if is_elongated and ext >= 0.35:
        conf = min(0.95, 0.55 + 0.12 * (ar - 3.5) + 0.15 * ext)
        return 'SCRATCH', round(max(0.6, conf), 3)

    # --- 4) 污渍: 面积较大 + 不规则(圆形度低/紧凑度高) ---
    is_large = area >= 800
    is_irregular = (circ < 0.35) or (comp > 10) or (sol < 0.6)
    if is_large and is_irregular:
        conf = min(0.9, 0.5 + 0.1 * min(area / 2000, 3) + 0.1 * (1 - circ))
        return 'SMUDGE', round(max(0.6, conf), 3)

    # --- 5) 脏点/颗粒: 圆形度高 / 近似等轴 ---
    is_rounded = (circ > 0.55) or (ar < 2.0 and ext > 0.5)
    if is_rounded:
        conf = min(0.92, 0.6 + 0.3 * circ + 0.1 * (1 - (ar - 1)))
        return 'PARTICLE', round(max(0.6, conf), 3)

    # --- 6) 未知兜底 ---
    return 'UNKNOWN', 0.5


# ================================================================
# 对 analyze_mask 输出进行增强（复用现有解析逻辑）
# ================================================================

def augment_defect_list_with_classification(
    analysis: Dict
) -> Dict:
    """在 analyze_mask 的输出基础上，为每个缺陷增加几何特征+类型标注

    完全复用分割掩码解析逻辑（连通域+轮廓），不重复做连通域分析。

    Args:
        analysis: analyze_mask() 返回的字典，需含 'defects' 列表

    Returns:
        增强后的 analysis 字典，新增:
          - defects[i]['geometry']: Dict 几何特征
          - defects[i]['defect_type']: str 类型key
          - defects[i]['defect_type_cn']: str 中文名称
          - defects[i]['class_confidence']: float 分类置信度
          - classification_summary: Dict 单张图分类统计
    """
    defects = analysis.get('defects', [])

    for d in defects:
        geom = extract_defect_geometry(d['area'], d['bbox'], d.get('contour'))
        dtype, conf = classify_defect(geom)

        d['geometry'] = geom
        d['defect_type'] = dtype
        d['defect_type_cn'] = DEFECT_TYPES[dtype]['name_cn']
        d['class_confidence'] = conf

    classification_summary = summarize_defect_classification(defects)
    analysis['classification_summary'] = classification_summary

    return analysis


# ================================================================
# 分类统计报表
# ================================================================

def summarize_defect_classification(
    defects: List[Dict],
    total_pixels: Optional[int] = None
) -> Dict:
    """统计缺陷分类分布（单张晶圆）

    Args:
        defects: 已做分类标注的缺陷列表 (每个元素含 defect_type 字段)
        total_pixels: 晶圆总像素数（用于计算占比）

    Returns:
        结构化分类统计报表 OrderedDict（按缺陷类型总面积排序）
    """
    per_type = OrderedDict()
    for k in DEFECT_TYPE_KEYS:
        per_type[k] = {
            'type_key': k,
            'type_name': DEFECT_TYPES[k]['name_cn'],
            'count': 0,
            'total_area': 0,
            'avg_area': 0.0,
            'max_area': 0,
            'min_area': 0,
            'area_ratio_on_wafer': 0.0,
            'area_ratio_in_defects': 0.0,
            'count_ratio': 0.0,
        }

    total_defect_area = 0
    total_defect_count = 0

    for d in defects:
        dt = d.get('defect_type', 'UNKNOWN')
        if dt not in per_type:
            dt = 'UNKNOWN'
        area = int(d['area'])
        per_type[dt]['count'] += 1
        per_type[dt]['total_area'] += area
        if area > per_type[dt]['max_area']:
            per_type[dt]['max_area'] = area
        if per_type[dt]['min_area'] == 0 or area < per_type[dt]['min_area']:
            per_type[dt]['min_area'] = area
        total_defect_area += area
        total_defect_count += 1

    for k in DEFECT_TYPE_KEYS:
        info = per_type[k]
        if info['count'] > 0:
            info['avg_area'] = round(info['total_area'] / info['count'], 1)
        else:
            info['min_area'] = 0
        if total_pixels and total_pixels > 0:
            info['area_ratio_on_wafer'] = round(info['total_area'] / total_pixels, 6)
        if total_defect_area > 0:
            info['area_ratio_in_defects'] = round(info['total_area'] / total_defect_area, 4)
        if total_defect_count > 0:
            info['count_ratio'] = round(info['count'] / total_defect_count, 4)

    sorted_types = sorted(
        [k for k in DEFECT_TYPE_KEYS],
        key=lambda k: per_type[k]['total_area'],
        reverse=True
    )
    sorted_per_type = OrderedDict((k, per_type[k]) for k in sorted_types)

    return {
        'total_defect_count': total_defect_count,
        'total_defect_area': total_defect_area,
        'wafer_total_pixels': total_pixels if total_pixels else 0,
        'dominant_type': sorted_types[0] if (sorted_types and per_type[sorted_types[0]]['count'] > 0) else 'NONE',
        'dominant_type_name': (
            DEFECT_TYPES[sorted_types[0]]['name_cn']
            if (sorted_types and per_type[sorted_types[0]]['count'] > 0) else '无缺陷'
        ),
        'per_type': sorted_per_type,
    }


def summarize_batch_classification(
    per_image_results: List[Dict]
) -> Dict:
    """汇总批量推理的全晶圆分类统计（产线报表级）

    Args:
        per_image_results: 每张图像的推理结果（需含 classification_summary）

    Returns:
        产线级结构化统计报表
    """
    per_type = OrderedDict()
    for k in DEFECT_TYPE_KEYS:
        per_type[k] = {
            'type_key': k,
            'type_name': DEFECT_TYPES[k]['name_cn'],
            'wafer_count_with_type': 0,
            'total_count': 0,
            'total_area': 0,
            'avg_count_per_wafer': 0.0,
            'avg_area_per_wafer': 0.0,
        }

    total_wafer = len(per_image_results)
    wafer_with_defect = 0

    for r in per_image_results:
        cls_sum = r.get('classification_summary', {})
        if cls_sum.get('total_defect_count', 0) > 0:
            wafer_with_defect += 1
        for k, info in cls_sum.get('per_type', {}).items():
            if info['count'] > 0:
                per_type[k]['wafer_count_with_type'] += 1
            per_type[k]['total_count'] += info['count']
            per_type[k]['total_area'] += info['total_area']

    for k in DEFECT_TYPE_KEYS:
        info = per_type[k]
        if total_wafer > 0:
            info['avg_count_per_wafer'] = round(info['total_count'] / total_wafer, 2)
            info['avg_area_per_wafer'] = round(info['total_area'] / total_wafer, 1)

    sorted_types = sorted(
        DEFECT_TYPE_KEYS, key=lambda k: per_type[k]['total_area'], reverse=True
    )
    sorted_per_type = OrderedDict((k, per_type[k]) for k in sorted_types)

    return {
        'total_wafer_count': total_wafer,
        'wafer_with_defect_count': wafer_with_defect,
        'wafer_yield_rate': round((total_wafer - wafer_with_defect) / max(total_wafer, 1), 4),
        'most_frequent_type': sorted_types[0] if sorted_types and per_type[sorted_types[0]]['total_count'] > 0 else 'NONE',
        'most_frequent_type_name': (
            DEFECT_TYPES[sorted_types[0]]['name_cn']
            if (sorted_types and per_type[sorted_types[0]]['total_count'] > 0) else '无缺陷'
        ),
        'per_type_summary': sorted_per_type,
    }


# ================================================================
# 格式化分类报表（CLI 打印友好）
# ================================================================

def format_classification_report(summary: Dict) -> str:
    """将 summarize_* 产出的 Dict 格式化为可读的表格字符串"""
    lines = []
    lines.append("=" * 78)
    lines.append("  晶圆缺陷分类统计报表")
    lines.append("=" * 78)

    if 'total_wafer_count' in summary:
        lines.append(f"  晶圆总数        : {summary['total_wafer_count']}")
        lines.append(f"  含缺陷晶圆数    : {summary['wafer_with_defect_count']}")
        lines.append(f"  良率            : {summary['wafer_yield_rate'] * 100:.2f} %")
        lines.append(f"  最频繁缺陷类型  : {summary['most_frequent_type_name']}")
        per_type_key = 'per_type_summary'
        count_key = 'total_count'
        wafer_key = 'wafer_count_with_type'
    else:
        lines.append(f"  缺陷总数        : {summary['total_defect_count']}")
        lines.append(f"  缺陷总面积(px)  : {summary['total_defect_area']}")
        lines.append(f"  晶圆像素总数    : {summary['wafer_total_pixels']}")
        lines.append(f"  主导缺陷类型    : {summary['dominant_type_name']}")
        per_type_key = 'per_type'
        count_key = 'count'
        wafer_key = None

    lines.append("-" * 78)
    header = (f"  {'类型(中)':<10} {'类型Key':<12} {'数量':>8} "
              f"{'总面积px':>12} {'平均面积':>10} {'面积占比%':>9}")
    if wafer_key:
        header += f" {'出现晶圆':>8}"
    lines.append(header)
    lines.append("-" * 78)

    for k, info in summary.get(per_type_key, {}).items():
        cnt = info.get(count_key, 0)
        if cnt <= 0:
            continue
        area = info['total_area']
        avg = info.get('avg_area', info.get('avg_area_per_wafer', 0))
        ratio = info.get('area_ratio_in_defects', info.get('avg_count_per_wafer', 0))
        row = (f"  {info['type_name']:<10} {k:<12} {cnt:>8d} "
               f"{area:>12d} {avg:>10.1f} {ratio * 100:>8.2f}%")
        if wafer_key:
            row += f" {info.get(wafer_key, 0):>8d}"
        lines.append(row)

    lines.append("=" * 78)
    return "\n".join(lines)
