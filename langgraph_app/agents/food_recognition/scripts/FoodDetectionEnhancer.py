# -*- coding: utf-8 -*-
"""
FoodDetectionEnhancer (方案1：黄框增强)
- YOLO 低阈值提议，蓝框高阈值直出
- 黄框：中段置信度扩框 + 显著性(饱和度S + 边缘密度)候选
- 保证“至少存在黄框”，为 GPT 兜底做输入
"""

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


# --------------------------- Utils ---------------------------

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


def _expand_box(box, scale, w, h):
    x1, y1, x2, y2 = box
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    bw, bh = (x2 - x1), (y2 - y1)
    nw, nh = bw * scale, bh * scale
    nx1, ny1 = cx - nw / 2, cy - nh / 2
    nx2, ny2 = cx + nw / 2, cy + nh / 2
    return _clamp_box(nx1, ny1, nx2, ny2, w, h)


# --------------------------- Config ---------------------------

@dataclass
class Config:
    # YOLO
    weights: str = "agents/food_recognition/weights/best.pt"
    imgsz: int = 1024
    conf_hi: float = 0.88       # 蓝框阈值（精度）
    conf_lo: float = 0.30       # 提议阈值（召回）
    iou_nms: float = 0.50

    # 黄框增强
    mid_expand: float = 1.25    # 中段置信度框扩框比例
    saliency_k: int = 6         # 从显著性中最多提取多少个黄框
    saliency_min_area_ratio: float = 0.01   # 候选框最小面积比例
    saliency_max_area_ratio: float = 0.60   # 候选框最大面积比例
    saliency_iou_dedup: float = 0.45        # 显著性候选与现有框去重
    ensure_yellow_min: int = 2  # 最少保留的黄框数量（兜底）

    # 可视化
    blue_color: Tuple[int, int, int] = (255, 127, 0)  # BGR, 橙蓝系(接近蓝)
    yellow_color: Tuple[int, int, int] = (0, 230, 255)
    thickness: int = 3
    font_scale: float = 0.7

    device: Optional[str] = None  # "cpu" / "cuda" / None(自动)


# --------------------------- Enhancer ---------------------------

class FoodDetectionEnhancer:
    def __init__(self, config: Config = Config()):
        self.cfg = config
        if YOLO is None:
            raise ImportError(f"ultralytics not available: {_YOLO_IMPORT_ERR}")
        if not os.path.exists(self.cfg.weights):
            raise FileNotFoundError(f"weights not found: {self.cfg.weights}")
        self.model = YOLO(self.cfg.weights)

    # ---- 显著性：S(饱和度) + 边缘密度，返回候选框 ----
    def _saliency_proposals(self, img: np.ndarray,
                            existing: List[List[int]]) -> List[Tuple[List[int], float]]:
        h, w = img.shape[:2]
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        S = hsv[:, :, 1].astype(np.float32) / 255.0

        # 边缘密度（弱平滑再 Canny）
        g = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (5, 5), 0)
        edges = cv2.Canny(g, 60, 150).astype(np.float32) / 255.0

        # 组合显著性
        sal = 0.6 * S + 0.4 * edges
        sal = cv2.GaussianBlur(sal, (9, 9), 0)

        # 自适应阈值 -> 连通域 -> 外接矩形
        thr = max(0.25, float(cv2.mean(sal)[0]) * 1.2)
        mask = (sal > thr).astype(np.uint8) * 255
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,
                                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        # 过滤 + 打分（框内平均 saliency）
        props = []
        img_area = float(w * h)
        for c in contours:
            x, y, bw, bh = cv2.boundingRect(c)
            box = _clamp_box(x, y, x + bw, y + bh, w, h)
            a = _area(box) / img_area
            if a < self.cfg.saliency_min_area_ratio or a > self.cfg.saliency_max_area_ratio:
                continue
            # 长宽比过滤（过长条/过扁去掉）
            ar = bw / (bh + 1e-6)
            if ar > 5.5 or ar < 0.15:
                continue

            # 得分：区域平均 saliency
            x1, y1, x2, y2 = box
            crop_sal = sal[y1:y2, x1:x2]
            if crop_sal.size == 0:
                continue
            score = float(crop_sal.mean())

            # 与现有框去重
            overlapped = False
            for ex in existing:
                if _iou(box, ex) >= self.cfg.saliency_iou_dedup:
                    overlapped = True
                    break
            if overlapped:
                continue

            props.append((box, score))

        # 取 top-K，并做一次 NMS 去重
        if not props:
            return []
        props = sorted(props, key=lambda x: x[1], reverse=True)[: self.cfg.saliency_k]
        boxes = [p[0] for p in props]
        scores = [p[1] for p in props]
        boxes, scores = _nms(boxes, scores, iou_thr=0.55)
        return list(zip(boxes, scores))

    # ---- 主入口 ----
    def detect(self, img: np.ndarray) -> Dict[str, Any]:
        """输入 BGR 图像，输出可视化与蓝/黄框"""
        h, w = img.shape[:2]

        # 1) YOLO 低阈值推理（保召回）
        yolo_out = self.model.predict(
            source=img,
            imgsz=self.cfg.imgsz,
            conf=self.cfg.conf_lo,
            iou=self.cfg.iou_nms,
            device=self.cfg.device or None,
            verbose=False
        )[0]

        blue, yellow = [], []

        # 2) 根据高阈值分流 & 中段扩框
        existing_boxes = []
        if yolo_out and len(yolo_out.boxes) > 0:
            for b in yolo_out.boxes:
                xyxy = b.xyxy[0].cpu().numpy().tolist()
                x1, y1, x2, y2 = map(int, xyxy)
                x1, y1, x2, y2 = _clamp_box(x1, y1, x2, y2, w, h)
                conf = float(b.conf[0].cpu().item())
                cls_id = int(b.cls[0].cpu().item()) if b.cls is not None else -1
                name = self.model.names.get(cls_id, "food")

                box = [x1, y1, x2, y2]
                existing_boxes.append(box)

                if conf >= self.cfg.conf_hi:
                    blue.append({"box": box, "name": name, "conf": conf, "source": "yolo_blue"})
                else:
                    # 中段置信度 → 扩框，给 GPT 更多上下文
                    ebox = _expand_box(box, self.cfg.mid_expand, w, h)
                    yellow.append({"box": ebox, "name": None, "score": conf,
                                   "source": "yolo_mid_expand"})

        # 3) 显著性兜底（YOLO 很弱/漏检时）
        # 条件：蓝+黄框面积占比很小 或 框数很少
        box_area_sum = sum(_area(b["box"]) for b in blue + yellow)
        if box_area_sum / float(w * h) < 0.25 or len(blue) + len(yellow) < 2:
            props = self._saliency_proposals(img, existing=[b["box"] for b in blue + yellow])
            for box, score in props:
                yellow.append({"box": box, "name": None, "score": float(score),
                               "source": "saliency"})

        # 4) 兜底：至少留出若干黄框（供 GPT 使用）
        if len(yellow) < self.cfg.ensure_yellow_min and len(blue) < 1:
            # 简单网格补 2 个
            step = 3
            gx, gy = w // step, h // step
            candidates = [
                _clamp_box(gx, gy, 2 * gx, 2 * gy, w, h),
                _clamp_box(gx // 2, gy, gx + gx // 2, 2 * gy, w, h)
            ]
            for c in candidates:
                yellow.append({"box": c, "name": None, "score": 0.25, "source": "grid_fallback"})

        # 5) 可视化
        vis = img.copy()
        for b in blue:
            x1, y1, x2, y2 = b["box"]
            cv2.rectangle(vis, (x1, y1), (x2, y2), self.cfg.blue_color, self.cfg.thickness)
            label = f'{b.get("name","food")} {b.get("conf",0):.2f}'
            cv2.putText(vis, label, (x1, max(15, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX,
                        self.cfg.font_scale, self.cfg.blue_color, 2, cv2.LINE_AA)

        for y in yellow:
            x1, y1, x2, y2 = y["box"]
            cv2.rectangle(vis, (x1, y1), (x2, y2), self.cfg.yellow_color, self.cfg.thickness)
            label = f'{y.get("source","cand")}'
            cv2.putText(vis, label, (x1, max(15, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX,
                        self.cfg.font_scale, self.cfg.yellow_color, 2, cv2.LINE_AA)

        stats = {
            "blue": len(blue),
            "yellow": len(yellow),
            "area_ratio": round(box_area_sum / float(w * h), 3),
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
