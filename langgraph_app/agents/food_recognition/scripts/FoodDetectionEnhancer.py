# -*- coding: utf-8 -*-

import os
import cv2
import math
import numpy as np
from dataclasses import dataclass
from typing import List, Tuple, Dict, Any, Optional

try:
    from ultralytics import YOLO
except Exception as e:
    YOLO = None
    _YOLO_IMPORT_ERR = e

# --------------------------- Enhanced Utils ---------------------------

def _clamp_box(x1, y1, x2, y2, w, h):
    x1 = max(0, min(x1, w - 1))
    y1 = max(0, min(y1, h - 1))
    x2 = max(0, min(x2, w - 1))
    y2 = max(0, min(y2, h - 1))
    if x2 <= x1: x2 = min(w - 1, x1 + 1)
    if y2 <= y1: y2 = min(h - 1, y1 + 1)
    return [int(x1), int(y1), int(x2), int(y2)]

def _area(box):
    x1, y1, x2, y2 = box
    return max(0, x2 - x1) * max(0, y2 - y1)

def _iou(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    union = _area(a) + _area(b) - inter + 1e-6
    return inter / union

def _nms(boxes: List[List[int]], scores: List[float], iou_thr=0.55):
    if not boxes:
        return [], []
    idxs = np.argsort(-np.array(scores))
    keep = []
    while len(idxs) > 0:
        i = idxs[0]
        keep.append(i)
        if len(idxs) == 1: break
        rest = idxs[1:]
        suppress = []
        for j in rest:
            if _iou(boxes[i], boxes[j]) >= iou_thr:
                suppress.append(j)
        idxs = np.array([k for k in rest if k not in suppress])
    return [boxes[i] for i in keep], [scores[i] for i in keep]

def _smart_expand_box(box, img_shape, expansion_factor=1.15):
    """智能扩框：考虑边界和内容"""
    h, w = img_shape[:2]
    x1, y1, x2, y2 = box
    
    # 计算扩展量（最小10像素）
    bw, bh = x2 - x1, y2 - y1
    expand_w = max(10, int(bw * (expansion_factor - 1) / 2))
    expand_h = max(10, int(bh * (expansion_factor - 1) / 2))
    
    # 扩展但不超过图像边界
    nx1 = max(0, x1 - expand_w)
    ny1 = max(0, y1 - expand_h)
    nx2 = min(w, x2 + expand_w)
    ny2 = min(h, y2 + expand_h)
    
    return [nx1, ny1, nx2, ny2]

# --------------------------- 食物特征检测 (无外部依赖) ---------------------------

def _detect_food_regions_enhanced(img: np.ndarray) -> np.ndarray:
    """增强的食物区域检测，融合多种特征"""
    h, w = img.shape[:2]
    
    # 1. 基于你的颜色特征检测（保留你的HSV范围）
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    
    # 食物颜色范围 (使用你定义的范围)
    red1 = cv2.inRange(hsv, (0, 50, 50), (10, 255, 255))
    red2 = cv2.inRange(hsv, (170, 50, 50), (180, 255, 255))
    red_mask = cv2.bitwise_or(red1, red2)
    
    orange_yellow = cv2.inRange(hsv, (10, 50, 50), (60, 255, 255))
    green = cv2.inRange(hsv, (40, 30, 30), (80, 255, 255))
    brown = cv2.inRange(hsv, (8, 50, 20), (25, 200, 150))
    
    food_color_mask = cv2.bitwise_or(red_mask, orange_yellow)
    food_color_mask = cv2.bitwise_or(food_color_mask, green)
    food_color_mask = cv2.bitwise_or(food_color_mask, brown)
    
    # 2. 增强的纹理检测（多方向Gabor）
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # 多方向Gabor滤波器
    texture_responses = []
    for theta in [0, 45, 90, 135]:
        ksize = 31
        sigma = 4
        lambd = 10
        gamma = 0.5
        
        gabor_kernel = cv2.getGaborKernel((ksize, ksize), sigma, 
                                        np.radians(theta), lambd, gamma, 0, ktype=cv2.CV_32F)
        response = cv2.filter2D(gray, cv2.CV_8UC3, gabor_kernel)
        texture_responses.append(response)
    
    # 组合纹理响应
    combined_texture = np.mean(texture_responses, axis=0)
    texture_mask = cv2.threshold(combined_texture, 25, 255, cv2.THRESH_BINARY)[1]
    
    # 3. 边缘增强（避免纯色背景）
    edges = cv2.Canny(gray, 50, 150)
    
    # 4. 饱和度过滤（食物通常有适中饱和度）
    saturation = hsv[:, :, 1]
    sat_mask = cv2.threshold(saturation, 30, 255, cv2.THRESH_BINARY)[1]
    
    # 5. 融合所有特征
    combined_mask = cv2.bitwise_or(food_color_mask, texture_mask)
    combined_mask = cv2.bitwise_and(combined_mask, sat_mask)
    
    # 边缘增强
    edge_enhanced = cv2.bitwise_or(combined_mask, edges)
    
    # 形态学清理（使用你的参数）
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    final_mask = cv2.morphologyEx(edge_enhanced, cv2.MORPH_OPEN, kernel)
    final_mask = cv2.morphologyEx(final_mask, cv2.MORPH_CLOSE, kernel)
    
    return final_mask.astype(np.float32) / 255.0

def _comprehensive_food_score(img: np.ndarray, box: List[int]) -> float:
    """综合食物评分系统，融合多种特征"""
    x1, y1, x2, y2 = box
    if x2 <= x1 or y2 <= y1:
        return 0.0
    
    crop = img[y1:y2, x1:x2]
    if crop.size == 0:
        return 0.0
    
    # 1. 颜色多样性分析
    hsv_crop = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    h_hist = cv2.calcHist([hsv_crop], [0], None, [36], [0, 180])
    color_diversity = np.count_nonzero(h_hist > h_hist.max() * 0.1) / 36.0
    
    # 2. 饱和度分析（食物特征）
    s_mean = np.mean(hsv_crop[:, :, 1]) / 255.0
    
    # 3. 亮度分析（避免过暗区域）
    v_mean = np.mean(hsv_crop[:, :, 2]) / 255.0
    brightness_score = 1.0 if v_mean > 0.2 else v_mean / 0.2
    
    # 4. 边缘密度（食物通常有丰富边缘）
    gray_crop = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray_crop, 50, 150)
    edge_density = np.sum(edges > 0) / edges.size
    
    # 5. 纹理复杂度（Sobel梯度）
    grad_x = cv2.Sobel(gray_crop, cv2.CV_64F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(gray_crop, cv2.CV_64F, 0, 1, ksize=3)
    gradient_magnitude = np.sqrt(grad_x**2 + grad_y**2)
    texture_score = np.mean(gradient_magnitude) / 255.0
    
    # 6. 形状分析（食物通常不是完美几何形状）
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    shape_complexity = 0.5
    if contours:
        largest_contour = max(contours, key=cv2.contourArea)
        if cv2.contourArea(largest_contour) > 100:
            # 计算形状复杂度（周长平方/面积）
            perimeter = cv2.arcLength(largest_contour, True)
            area = cv2.contourArea(largest_contour)
            if area > 0:
                complexity = (perimeter * perimeter) / (4 * np.pi * area)
                shape_complexity = min(1.0, complexity / 2.0)  # 归一化
    
    # 7. 食物颜色响应
    food_mask = _detect_food_regions_enhanced(crop)
    food_response = np.mean(food_mask)
    
    # 综合评分（调整权重）
    final_score = (
        0.15 * color_diversity +
        0.20 * s_mean +
        0.15 * brightness_score +
        0.15 * edge_density +
        0.15 * texture_score +
        0.10 * shape_complexity +
        0.10 * food_response
    )
    
    return min(1.0, final_score)

# --------------------------- Config (融合版) ---------------------------

@dataclass
class Config:
    # YOLO参数（保持你的设置）
    weights: str = "agents/food_recognition/weights/best.pt"
    imgsz: int = 1024
    conf_hi: float = 0.90       # 蓝框阈值
    conf_lo: float = 0.25       # 基础提议阈值
    conf_yellow_min: float = 0.40  # 黄框最低置信度
    conf_yellow_max: float = 0.89  # 黄框最高置信度
    iou_nms: float = 0.50

    # 黄框优化参数
    mid_expand: float = 1.15    # 智能扩框比例
    saliency_k: int = 10        # 增加候选数量
    saliency_min_area_ratio: float = 0.012   # 最小面积比例
    saliency_max_area_ratio: float = 0.35    # 最大面积比例
    saliency_iou_dedup: float = 0.35         # 去重阈值
    ensure_yellow_min: int = 4  # 最少黄框数量
    max_yellow_boxes: int = 12  # 最大黄框数量
    
    # 形状过滤参数
    min_aspect_ratio: float = 0.2
    max_aspect_ratio: float = 4.0
    min_food_score: float = 0.25  # 最低食物评分阈值

    # 可视化
    blue_color: Tuple[int, int, int] = (255, 127, 0)
    yellow_color: Tuple[int, int, int] = (0, 230, 255)
    thickness: int = 3
    font_scale: float = 0.7

    device: Optional[str] = None

# --------------------------- Enhanced Enhancer ---------------------------

class FoodDetectionEnhancer:
    def __init__(self, config: Config = Config()):
        self.cfg = config
        if YOLO is None:
            raise ImportError(f"ultralytics not available: {_YOLO_IMPORT_ERR}")
        if not os.path.exists(self.cfg.weights):
            raise FileNotFoundError(f"weights not found: {self.cfg.weights}")
        self.model = YOLO(self.cfg.weights)

    def _analyze_image_context(self, img: np.ndarray) -> Dict[str, float]:
        """分析图像上下文，用于自适应参数"""
        h, w = img.shape[:2]
        
        # 边缘密度
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 50, 150)
        edge_density = np.sum(edges > 0) / (h * w)
        
        # 平均饱和度
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        avg_saturation = np.mean(hsv[:, :, 1]) / 255.0
        
        # 亮度分布
        avg_brightness = np.mean(hsv[:, :, 2]) / 255.0
        
        return {
            "edge_density": edge_density,
            "saturation": avg_saturation,
            "brightness": avg_brightness,
            "complexity": (edge_density + avg_saturation) / 2
        }

    def _multi_scale_saliency_detection(self, img: np.ndarray, 
                                      existing: List[List[int]]) -> List[Tuple[List[int], float]]:
        """多尺度显著性检测，融合你的方法和我的增强"""
        h, w = img.shape[:2]
        
        # 1. 获取食物区域mask
        food_mask = _detect_food_regions_enhanced(img)
        
        # 2. 传统显著性（使用你的方法）
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        S = hsv[:, :, 1].astype(np.float32) / 255.0
        
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 60, 150).astype(np.float32) / 255.0
        
        # 3. 多尺度处理
        scales = [1.0, 0.8, 1.2]
        all_proposals = []
        
        for scale in scales:
            # 缩放图像
            if scale != 1.0:
                new_h, new_w = int(h * scale), int(w * scale)
                scaled_img = cv2.resize(img, (new_w, new_h))
                scaled_food_mask = cv2.resize(food_mask, (new_w, new_h))
                scaled_S = cv2.resize(S, (new_w, new_h))
                scaled_edges = cv2.resize(edges, (new_w, new_h))
            else:
                scaled_img = img
                scaled_food_mask = food_mask
                scaled_S = S
                scaled_edges = edges
                new_h, new_w = h, w
            
            # 组合显著性（调整权重以突出食物特征）
            sal = 0.25 * scaled_S + 0.25 * scaled_edges + 0.5 * scaled_food_mask
            sal = cv2.GaussianBlur(sal, (7, 7), 0)
            
            # 自适应阈值
            sal_mean = float(np.mean(sal))
            sal_std = float(np.std(sal))
            thr = max(0.3, sal_mean + 0.4 * sal_std)
            
            # 二值化和形态学操作
            mask = (sal > thr).astype(np.uint8) * 255
            kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
            kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel_open)
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel_close)
            
            # 连通域分析
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            for contour in contours:
                area = cv2.contourArea(contour)
                if area < 300:  # 最小面积过滤
                    continue
                
                x, y, bw, bh = cv2.boundingRect(contour)
                
                # 缩放回原始尺寸
                if scale != 1.0:
                    x, y = int(x / scale), int(y / scale)
                    bw, bh = int(bw / scale), int(bh / scale)
                
                box = _clamp_box(x, y, x + bw, y + bh, w, h)
                
                # 基本过滤
                area_ratio = _area(box) / (h * w)
                aspect_ratio = bw / (bh + 1e-6)
                
                if (area_ratio < self.cfg.saliency_min_area_ratio or 
                    area_ratio > self.cfg.saliency_max_area_ratio or
                    aspect_ratio < self.cfg.min_aspect_ratio or 
                    aspect_ratio > self.cfg.max_aspect_ratio):
                    continue
                
                # 检查与现有框的重叠
                overlapped = any(_iou(box, ex) >= self.cfg.saliency_iou_dedup for ex in existing)
                if overlapped:
                    continue
                
                # 综合评分
                score = _comprehensive_food_score(img, box)
                
                if score >= self.cfg.min_food_score:
                    all_proposals.append((box, score))
        
        return all_proposals

    def _adaptive_fallback(self, img: np.ndarray, existing: List[List[int]], 
                          context: Dict[str, float]) -> List[List[int]]:
        """自适应兜底机制"""
        h, w = img.shape[:2]
        
        # 根据图像复杂度调整网格密度
        complexity = context["complexity"]
        
        if complexity > 0.5:
            # 高复杂度：使用更密集的网格
            grid_size = max(4, min(8, int(6 * complexity)))
        else:
            # 低复杂度：使用稀疏网格
            grid_size = max(3, int(4 * complexity + 2))
        
        step_h, step_w = h // grid_size, w // grid_size
        
        candidates = []
        margin = min(15, min(w, h) // 25)
        
        # 生成候选框
        for i in range(1, grid_size - 1):
            for j in range(1, grid_size - 1):
                x1 = j * step_w + margin
                y1 = i * step_h + margin
                x2 = min(w - margin, x1 + step_w - 2 * margin)
                y2 = min(h - margin, y1 + step_h - 2 * margin)
                
                if x2 > x1 + 40 and y2 > y1 + 40:
                    box = [x1, y1, x2, y2]
                    
                    # 检查重叠
                    overlapped = any(_iou(box, ex) >= 0.4 for ex in existing)
                    if not overlapped:
                        # 计算食物评分
                        score = _comprehensive_food_score(img, box)
                        if score >= 0.2:  # 降低兜底阈值
                            candidates.append((box, score))
        
        # 按评分排序，返回top candidates
        candidates.sort(key=lambda x: x[1], reverse=True)
        return [box for box, score in candidates[:self.cfg.ensure_yellow_min]]

    def detect(self, img: np.ndarray) -> Dict[str, Any]:
        """主检测函数 - 融合优化版"""
        h, w = img.shape[:2]
        
        # 分析图像上下文
        context = self._analyze_image_context(img)
        
        # 根据复杂度调整置信度
        adaptive_conf_lo = max(0.20, self.cfg.conf_lo - 0.05 * context["complexity"])

        # 1) YOLO推理
        yolo_out = self.model.predict(
            source=img,
            imgsz=self.cfg.imgsz,
            conf=adaptive_conf_lo,
            iou=self.cfg.iou_nms,
            device=self.cfg.device or None,
            verbose=False
        )[0]

        blue, yellow = [], []
        all_boxes = []

        # 2) 处理YOLO结果（使用你的分层逻辑）
        if yolo_out and len(yolo_out.boxes) > 0:
            for b in yolo_out.boxes:
                xyxy = b.xyxy[0].cpu().numpy().tolist()
                x1, y1, x2, y2 = map(int, xyxy)
                x1, y1, x2, y2 = _clamp_box(x1, y1, x2, y2, w, h)
                conf = float(b.conf[0].cpu().item())
                cls_id = int(b.cls[0].cpu().item()) if b.cls is not None else -1
                name = self.model.names.get(cls_id, "food")

                box = [x1, y1, x2, y2]
                all_boxes.append(box)

                if conf >= self.cfg.conf_hi:
                    blue.append({"box": box, "name": name, "conf": conf, "source": "yolo_high"})
                elif conf >= self.cfg.conf_yellow_min:
                    ebox = _smart_expand_box(box, img.shape, self.cfg.mid_expand)
                    yellow.append({"box": ebox, "name": None, "score": conf, "source": "yolo_mid"})

        # 3) 多尺度显著性检测
        coverage_ratio = sum(_area(box) for box in all_boxes) / float(w * h)
        if coverage_ratio < 0.25 or len(blue) + len(yellow) < 3:
            saliency_props = self._multi_scale_saliency_detection(img, all_boxes)
            
            # 添加显著性提议（限制数量）
            saliency_props.sort(key=lambda x: x[1], reverse=True)
            for box, score in saliency_props[:8]:
                yellow.append({"box": box, "name": None, "score": score, "source": "multi_saliency"})

        # 4) 自适应兜底
        current_yellow_count = len(yellow)
        if current_yellow_count < self.cfg.ensure_yellow_min:
            fallback_boxes = self._adaptive_fallback(img, all_boxes + [y["box"] for y in yellow], context)
            needed = self.cfg.ensure_yellow_min - current_yellow_count
            for box in fallback_boxes[:needed]:
                yellow.append({"box": box, "name": None, "score": 0.3, "source": "adaptive_fallback"})

        # 5) 最终NMS清理
        if len(yellow) > self.cfg.max_yellow_boxes:
            y_boxes = [y["box"] for y in yellow]
            y_scores = [y["score"] for y in yellow]
            y_boxes, y_scores = _nms(y_boxes, y_scores, iou_thr=0.40)
            
            # 重建yellow列表，保持source信息
            new_yellow = []
            for box, score in zip(y_boxes, y_scores):
                for orig_y in yellow:
                    if orig_y["box"] == box:
                        new_yellow.append(orig_y)
                        break
            yellow = new_yellow[:self.cfg.max_yellow_boxes]

        # 6) 可视化
        vis = img.copy()
        
        # 蓝框
        for b in blue:
            x1, y1, x2, y2 = b["box"]
            cv2.rectangle(vis, (x1, y1), (x2, y2), self.cfg.blue_color, self.cfg.thickness)
            label = f'{b.get("name","food")} {b.get("conf",0):.2f}'
            cv2.putText(vis, label, (x1, max(15, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX,
                        self.cfg.font_scale, self.cfg.blue_color, 2, cv2.LINE_AA)

        # 黄框
        for i, y in enumerate(yellow):
            x1, y1, x2, y2 = y["box"]
            cv2.rectangle(vis, (x1, y1), (x2, y2), self.cfg.yellow_color, self.cfg.thickness)
            # 显示序号和评分
            label = f'V{i+1} {y.get("score",0):.2f}'
            cv2.putText(vis, label, (x1, max(15, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX,
                        self.cfg.font_scale, self.cfg.yellow_color, 2, cv2.LINE_AA)

        # 统计信息
        stats = {
            "blue": len(blue),
            "yellow": len(yellow),
            "coverage_ratio": round(coverage_ratio, 3),
            "image_complexity": round(context["complexity"], 3),
            "total_detections": len(blue) + len(yellow)
        }

        return {
            "blue": blue,
            "yellow": yellow,
            "vis": vis,
            "stats": stats
        }

    def run_on_path(self, image_path: str, save_path: Optional[str] = None) -> Dict[str, Any]:
        img = cv2.imread(image_path)
        if img is None:
            raise FileNotFoundError(image_path)
        out = self.detect(img)
        if save_path:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            cv2.imwrite(save_path, out["vis"])
        return out