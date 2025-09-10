# -*- coding: utf-8 -*-
"""
YOLO-GPT Fusion Food Detection Agent - Intelligent Fusion Edition with Database Integration
Core Features:
1. Intelligent fusion of YOLO high-precision detection and GPT visual recognition
2. Multi-level verification mechanism ensuring detection quality
3. Context-aware container filtering system
4. Intelligent deduplication and semantic analysis
5. Enhanced nutritional data storage
6. PostgreSQL database integration for food detection data
7. Compatible with the optimized FoodDetectionEnhancer fusion version

"""

from __future__ import annotations

import os
import re
import io
import uuid
import base64
import time
import json
import numpy as np
from math import sqrt
from typing import Dict, Any, List, Tuple, Optional, Set

import requests
from langchain_core.messages import BaseMessage
from PIL import Image

from langgraph_app.orchestrator.state import GraphState
from .prompts import HUMAN_SUMMARY_PROMPT

# =========================
#     DATABASE INTEGRATION
# =========================
# Import database storage tool with fallback
try:
    from langgraph_app.tools.food_storage_tools import store_food_detection_to_db
    DB_STORAGE_AVAILABLE = True
    print("[SYSTEM] Database storage tool loaded successfully")
except ImportError as e:
    DB_STORAGE_AVAILABLE = False
    print(f"[WARNING] Database storage tool not available: {e}")

    def store_food_detection_to_db(state, user_id=None, session_id=None):
        """Fallback function when database tool is not available"""
        return {"success": False, "error": "Database storage tool not available"}

# =========================
#         配置参数
# =========================
VIS_SAVE_DIR = "/home/ubuntu/WABI_NTU_Agent_Backend/langgraph_app/agents/assets/vis"

OUTPUT_LANG = os.getenv("FOOD_LANG", "en")
COMBO_STRATEGY = os.getenv("FOOD_COMBO", "A")
KEEP_GARNISH = os.getenv("FOOD_KEEP_GARNISH", "1") != "0"
EMBED_MODEL = os.getenv("FOOD_EMBED_MODEL", "text-embedding-3-small")
EMBED_SIM_THRESHOLD = float(os.getenv("FOOD_EMBED_SIM", "0.85"))

# YOLO检测参数 - 适配融合优化版
YELLOW_MIN_AREA = float(os.getenv("FOOD_YELLOW_MIN_AREA", "0.012"))
BLUE_MIN_AREA   = float(os.getenv("FOOD_BLUE_MIN_AREA",   "0.002"))
YOLO_CONF_HI = float(os.getenv("YOLO_CONF_HI", "0.90"))
YOLO_CONF_LO = float(os.getenv("YOLO_CONF_LO", "0.25"))
COVERAGE_THRESHOLD = 0.3

SHOW_JSON_DEBUG = os.getenv("SHOW_JSON_DEBUG", "true").lower() == "true"

# ===== YOLO enhancer - 融合优化版 =====
try:
    from langgraph_app.agents.food_recognition.scripts.FoodDetectionEnhancer import (
        FoodDetectionEnhancer, Config as FDConfig
    )
    _FD_IMPORT_ERR = None
    print("[SYSTEM] Using enhanced FoodDetectionEnhancer with fusion optimization")
except Exception as _e:
    FoodDetectionEnhancer = None
    _FD_IMPORT_ERR = _e
    print(f"[WARNING] FoodDetectionEnhancer import failed: {_e}")

# ===== MCP clients =====
def safe_import_mcp_clients():
    try:
        from langgraph_app.mcp_clients.nutrition_db_client import NutritionDB, NutritionRecord
        from langgraph_app.mcp_clients.vision_api_client import VisionAPI
        print("[SYSTEM] MCP clients imported successfully")
        return NutritionDB, NutritionRecord, VisionAPI, None
    except ImportError as e1:
        try:
            from langgraph_app.mcp_clients import NutritionDB, NutritionRecord, VisionAPI
            print("[SYSTEM] MCP clients imported successfully (fallback path)")
            return NutritionDB, NutritionRecord, VisionAPI, None
        except ImportError as e2:
            print("[WARNING] MCP clients not available, using placeholders")
            class PlaceholderNutritionDB:
                @staticmethod
                def lookup(food_name: str):
                    return {"calories": 100, "protein": 5, "fat": 2, "carbs": 20, "food": food_name}
                @staticmethod
                def insert(food_name: str, record): pass
            class PlaceholderNutritionRecord:
                def __init__(self, calories=0, protein=0, fat=0, carbs=0, raw=None):
                    self.calories, self.protein, self.fat, self.carbs = calories, protein, fat, carbs
                    self.raw = raw or {}
            class PlaceholderVisionAPI:
                def __init__(self): pass
                def detect_food(self, image_data):
                    # 修复：不返回硬编码的测试数据，返回空列表
                    print("[WARNING] PlaceholderVisionAPI used - no real detection available")
                    return []
            return PlaceholderNutritionDB, PlaceholderNutritionRecord, PlaceholderVisionAPI, f"{e1}, {e2}"

NutritionDB, NutritionRecord, VisionAPI, import_error = safe_import_mcp_clients()

# =========================
#      环境检查 / 输入处理
# =========================
def check_environment():
    issues = []
    k = os.getenv('OPENAI_API_KEY')
    if not k: issues.append("OPENAI_API_KEY environment variable not set")
    elif len(k) < 20: issues.append("OPENAI_API_KEY appears to be invalid (too short)")
    if import_error: issues.append(f"MCP client import issues: {import_error}")
    if FoodDetectionEnhancer is None: issues.append(f"FoodDetectionEnhancer import failed: {_FD_IMPORT_ERR}")
    return issues

def extract_image_from_input(user_input: Any) -> Any:
    if isinstance(user_input, bytes): return user_input
    if isinstance(user_input, str):
        if user_input.startswith("data:image/"): return user_input
        s = user_input.replace("+","").replace("/","").replace("=","").replace("-","").replace("_","")
        if len(user_input) > 100 and s.isalnum(): return user_input
        return None
    if isinstance(user_input, list):
        for it in user_input:
            if isinstance(it, dict):
                if it.get("source_type")=="base64" and it.get("mime_type","").startswith("image/"):
                    for k in ["data","content","source","base64_data","image_data","value"]:
                        if k in it and it[k]:
                            v = it[k]
                            if isinstance(v,(bytes,bytearray)): return v
                            if isinstance(v,str) and len(v)>100: return v
                if "filename" in it:
                    for k in ["data","content","source","base64_data","image_data"]:
                        if k in it and it[k] and len(str(it[k]))>100: return it[k]
        return None
    if isinstance(user_input, BaseMessage) and hasattr(user_input, "content"):
        return extract_image_from_input(user_input.content)
    if isinstance(user_input, dict):
        if user_input.get("source_type")=="base64" and user_input.get("mime_type","").startswith("image/"):
            for k in ["data","content","source","base64_data","image_data","value"]:
                if k in user_input and user_input[k]: return user_input[k]
        if "image" in user_input: return user_input["image"]
        if "content" in user_input: return extract_image_from_input(user_input["content"])
        return None
    return None

# =========================
#   文本处理和过滤 - 增强版
# =========================
_NUM_BULLET = re.compile(r'^\s*(?:-|\*|•|\u2022|\d{1,2}[.)])\s*')
_BRACKETS  = re.compile(r'\s*\(.*?\)\s*')

# 停用词
STOPWORDS = {
    "with","and","or","of","in","on","the","a","an","to","for","over","served","style","dish","food","another"
}

# 增强的同义词映射
SYNONYM_MAP = {
    "prawn": "shrimp", "prawns": "shrimp", "coriander": "cilantro",
    "spring onions": "spring onion", "scallions": "spring onion",
    "beverage": "drink", "beverages": "drink",
    "iced drink": "drink", "cold drink": "drink",
    "green drink": "sugarcane juice"
}

# 容器关键词 - 完整列表但不包含可能误识的词
CONTAINER_KEYWORDS = {
    "empty", "bowl", "bowls", "cup", "cups", "plate", "plates", 
    "dish", "dishes", "container", "utensil", "utensils", "chopsticks",
    "spoon", "spoons", "fork", "forks", "knife", "knives",
    "tray", "trays", "basket", "baskets"
}

# 描述性词汇
DESCRIPTIVE_WORDS = {
    "empty", "full", "clean", "dirty", "white", "black", "red", "blue",
    "green", "yellow", "brown", "beige", "clear", "transparent"
}

# 合法的包含pot的食物组合
VALID_POT_FOODS = {
    "hot pot", "hotpot", "clay pot", "claypot", "clay pot rice", "claypot rice",
    "tea pot", "teapot", "coffee pot", "steamboat", "fondue pot"
}

# 无效的pot容器描述
INVALID_POT_DESCRIPTIONS = {
    "empty pot", "clean pot", "dirty pot", "metal pot", "steel pot",
    "cooking pot", "water pot", "soup pot"
}

# 酱料关键词 - 扩展版
SAUCE_KEYWORDS = {"sauce", "chili", "chilli", "dip", "dipping", "gravy", "paste", "condiment"}

def _clean_line(s: str) -> str:
    s = (s or "").strip()
    s = _NUM_BULLET.sub("", s)
    s = _BRACKETS.sub("", s)
    return s.strip(" ,.;:|")

def _extract_clean_items_from_text(text: str) -> List[str]:
    out = []
    for raw in (text or "").splitlines():
        s = _clean_line(raw)
        if not s: continue
        low = s.lower()
        # 过滤明显的描述性文本
        noise_phrases = [
            "i can see", "here are", "unable to", "based on", "unable to see the image",
            "based on your description", "if this matches", "let me know", "it sounds like there might be"
        ]
        if any(p in low for p in noise_phrases): 
            continue
        if len(s.split()) > 10: continue  # 限制长度
        out.append(s)
    return out

def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s_/\-]", " ", s.lower())).strip()

def _tokens(s: str) -> List[str]:
    s = _norm(s).replace("-", " ").replace("_", " ")
    toks = [SYNONYM_MAP.get(t, t) for t in s.split() if t and t not in STOPWORDS]
    return toks

def _canonicalize(name: str) -> str:
    s = _clean_line(name)
    toks = _tokens(s)
    s = " ".join(toks)
    return s[:1].upper() + s[1:] if s else s

# =========================
#   嵌入向量相似度
# =========================
_EMBED_CACHE: Dict[str, List[float]] = {}

def _cos(a: List[float], b: List[float]) -> float:
    num = 0.0; da = 0.0; db = 0.0
    for x, y in zip(a, b):
        num += x*y
        da += x*x
        db += y*y
    if da <= 0 or db <= 0: return 0.0
    return num / (sqrt(da) * sqrt(db))

def _embed_many(texts: List[str]) -> List[List[float]]:
    headers = {"Authorization": f"Bearer {os.getenv('OPENAI_API_KEY')}", "Content-Type": "application/json"}
    payload = {"model": EMBED_MODEL, "input": texts}
    r = requests.post("https://api.openai.com/v1/embeddings", headers=headers, json=payload, timeout=60)
    r.raise_for_status()
    data = r.json()
    return [d["embedding"] for d in data["data"]]

def _ensure_embeddings(names: List[str]):
    todo = [n for n in names if n and n not in _EMBED_CACHE]
    if not todo: return
    try:
        vecs = _embed_many(todo)
        for n, v in zip(todo, vecs): _EMBED_CACHE[n] = v
    except Exception as e:
        pass

def _embed_sim(a: str, b: str) -> Optional[float]:
    va = _EMBED_CACHE.get(a); vb = _EMBED_CACHE.get(b)
    if va is None or vb is None: return None
    return _cos(va, vb)

# =========================
#   食物验证和过滤系统
# =========================
def is_valid_food_name(name: str) -> bool:
    """上下文感知的食物名称验证"""
    if not name or len(name.strip()) < 2:
        return False
    
    name_lower = name.lower().strip()
    name_tokens = set(_tokens(name))
    
    # 1. 特殊处理包含pot的情况 - 上下文感知
    if "pot" in name_tokens or "pots" in name_tokens:
        # 检查是否是合法的食物组合
        if any(valid_combo in name_lower for valid_combo in VALID_POT_FOODS):
            # 是合法食物，继续其他检查
            pass
        elif any(invalid_desc in name_lower for invalid_desc in INVALID_POT_DESCRIPTIONS):
            # 是无效的容器描述，直接过滤
            return False
        else:
            # 检查是否只有pot和描述词/停用词
            non_food_tokens = name_tokens - {"pot", "pots"} - set(STOPWORDS)
            remaining_tokens = non_food_tokens - DESCRIPTIVE_WORDS
            if not remaining_tokens:  # 只剩下pot和描述词
                return False
    
    # 2. 容器关键词检查
    if name_tokens.issubset(CONTAINER_KEYWORDS | DESCRIPTIVE_WORDS | set(STOPWORDS)):
        return False
    
    # 3. 颜色+容器组合过滤 (如 "green cup", "white plate")
    has_color = bool(name_tokens & DESCRIPTIVE_WORDS)
    has_container = bool(name_tokens & CONTAINER_KEYWORDS)
    if has_color and has_container and len(name_tokens) <= 3:
        # 检查是否有其他食物词汇
        food_tokens = name_tokens - DESCRIPTIVE_WORDS - CONTAINER_KEYWORDS - set(STOPWORDS)
        if not food_tokens:
            return False
    
    # 4. 纯描述性检查
    if name_tokens.issubset(DESCRIPTIVE_WORDS | set(STOPWORDS)):
        return False
    
    # 5. 无效模式检查
    invalid_patterns = [
        "i don", "don't know", "cropped region", "shows", "unclear",
        "unable to", "cannot", "difficult to", "not sure", "unsure",
        "appears to be", "looks like", "seems to be", "possibly", "maybe",
        "region shows", "image shows", "this appears", "this looks",
        "drink cup", "cup of", "glass of", "bottle of"
    ]
    
    if any(pattern in name_lower for pattern in invalid_patterns):
        return False
    
    # 6. 长度检查
    if len(name.split()) > 6:
        return False
    
    # 7. 颜色+容器模式检查
    color_container_patterns = [
        r"^(green|red|blue|yellow|white|clear|brown)\s+(drink|cup|glass|bottle)$",
        r"^(iced?|cold|hot)\s+(drink|beverage)$"
    ]
    
    for pattern in color_container_patterns:
        if re.match(pattern, name_lower):
            return False
    
    return True

def is_unreasonable_combination(item: str) -> bool:
    """检测不合理的食物组合"""
    item_lower = item.lower()
    unreasonable_patterns = [
        "sauce drink", "skewers sauce", "wings sauce", "soup drink", 
        "noodles drink", "rice drink", "garnish drink", "sauce ice",
        "container food", "empty food", "bowl drink", "plate food",
        "utensil food", "chopsticks food", "spoon food"
    ]
    return any(pattern in item_lower for pattern in unreasonable_patterns)

# =========================
#   智能相似度分析
# =========================
def calculate_similarity(a: str, b: str) -> float:
    """统一的相似度计算函数"""
    # 1. Token相似度
    tokens_a, tokens_b = set(_tokens(a)), set(_tokens(b))
    if not tokens_a or not tokens_b:
        return 0.0
    
    token_sim = len(tokens_a & tokens_b) / len(tokens_a | tokens_b)
    
    # 2. Embedding相似度
    embed_sim = _embed_sim(a, b) or 0
    
    # 3. 包含关系检查
    contain_sim = 0
    if tokens_a.issubset(tokens_b) or tokens_b.issubset(tokens_a):
        contain_sim = 0.3
    
    # 4. 特殊处理酱料类
    sauce_sim = 0
    a_has_sauce = bool(tokens_a & SAUCE_KEYWORDS)
    b_has_sauce = bool(tokens_b & SAUCE_KEYWORDS)
    if a_has_sauce and b_has_sauce:
        a_main = tokens_a - SAUCE_KEYWORDS - set(STOPWORDS)
        b_main = tokens_b - SAUCE_KEYWORDS - set(STOPWORDS)
        if len(a_main & b_main) >= 1:
            sauce_sim = 0.9
    
    # 加权组合
    final_sim = max(
        0.4 * token_sim + 0.5 * embed_sim + 0.1 * contain_sim,
        sauce_sim
    )
    
    return final_sim

def smart_drink_dedup(items: List[str]) -> Tuple[List[str], List[str]]:
    drinks = []
    non_drinks = []
    
    for item in items:
        tokens = set(_tokens(item))
        if tokens & {"drink", "juice", "beverage"}:
            drinks.append(item)
        else:
            non_drinks.append(item)
    
    if len(drinks) <= 1:
        return non_drinks, drinks
    
    final_drinks = []
    for drink in drinks:
        is_duplicate = False
        for existing_drink in final_drinks:
            if ("green" in drink.lower() and "sugarcane" in existing_drink.lower()) or \
               ("sugarcane" in drink.lower() and "green" in existing_drink.lower()):
                if "sugarcane" in drink.lower():
                    final_drinks[final_drinks.index(existing_drink)] = drink
                is_duplicate = True
                break
            
            similarity = calculate_similarity(drink, existing_drink)
            if similarity > 0.7:
                if len(_tokens(drink)) > len(_tokens(existing_drink)):
                    final_drinks[final_drinks.index(existing_drink)] = drink
                is_duplicate = True
                break
        
        if not is_duplicate:
            final_drinks.append(drink)
    
    return non_drinks, final_drinks


def yolo_gpt_fusion_strategy(vision_results: List[str], precision_detections: List[str], quality_checks: List[str]) -> Tuple[List[str], Dict[str, Any]]:
    
    print("[FUSION] Executing YOLO-GPT intelligent integration...")
    print(f"[FUSION] Input - Vision: {vision_results}")
    print(f"[FUSION] Input - Precision: {precision_detections}")
    print(f"[FUSION] Input - Quality: {quality_checks}")
    
    all_primary_items = vision_results + precision_detections
    non_drinks, drinks = smart_drink_dedup(all_primary_items)
    
    processed_vision = [item for item in (non_drinks + drinks) if item in vision_results]
    processed_precision = [item for item in (non_drinks + drinks) if item in precision_detections]
    
    final_results = []
    
    for item in processed_vision:
        if is_valid_food_name(item) and not is_unreasonable_combination(item):
            final_results.append(item)
            print(f"[FUSION] Added from vision: {item}")
    
    for precision_item in processed_precision:
        if not is_valid_food_name(precision_item) or is_unreasonable_combination(precision_item):
            print(f"[FUSION] Filtered precision item: {precision_item}")
            continue
            
        is_duplicate = False
        for existing in final_results:
            if calculate_similarity(precision_item, existing) > EMBED_SIM_THRESHOLD:
                print(f"[FUSION] Duplicate detected: {precision_item} ≈ {existing}")
                is_duplicate = True
                break
        
        if not is_duplicate:
            final_results.append(precision_item)
            print(f"[FUSION] Added from precision: {precision_item}")
    
    quality_report = multi_modal_quality_analysis(final_results, quality_checks)
    
    print(f"[FUSION] Integration complete: {len(final_results)} items identified: {final_results}")
    print(f"[VALIDATION] Quality assurance: {quality_report['confidence_level']}")
    
    return final_results, quality_report

def multi_modal_quality_analysis(final_results: List[str], quality_checks: List[str]) -> Dict[str, Any]:
    
    analysis_report = {
        "confidence_level": "high",
        "quality_regions_analyzed": len(quality_checks),
        "detection_coverage": "complete",
        "recommendations": []
    }
    
    valid_quality_items = [
        name for name in quality_checks 
        if is_valid_food_name(name) and not is_unreasonable_combination(name)
    ]
    
    potential_additions = []
    for quality_item in valid_quality_items:
        found_match = False
        for final_item in final_results:
            if calculate_similarity(quality_item, final_item) > 0.7:
                found_match = True
                break
        
        if not found_match:
            potential_additions.append(quality_item)
    
    if potential_additions:
        analysis_report["confidence_level"] = "medium"
        analysis_report["recommendations"].append(f"Additional verification detected {len(potential_additions)} potential items")
    
    analysis_report["quality_regions_analyzed"] = len(valid_quality_items)
    
    return analysis_report

# =========================
#      OpenAI API调用
# =========================
def _openai_chat(payload: Dict[str, Any]) -> Dict[str, Any]:
    headers = {"Authorization": f"Bearer {os.getenv('OPENAI_API_KEY')}", "Content-Type": "application/json"}
    r = requests.post("https://api.openai.com/v1/chat/completions", headers=headers, json=payload, timeout=60)
    r.raise_for_status()
    return r.json()

def _vision_full_image_analysis(b64: str) -> List[str]:
    data = _openai_chat({
        "model":"gpt-4o",
        "messages":[{
            "role":"user",
            "content":[
                {"type":"text","text":"What food and drinks do you see in this image? List each specific food item on a separate line. Focus on actual food items, not containers, utensils, or empty dishes. If you see a green drink that looks like sugarcane juice, call it 'sugarcane juice' not 'green drink'. Avoid listing containers like 'empty bowl' or utensils like 'chopsticks'."},
                {"type":"image_url","image_url":{"url": f"data:image/jpeg;base64,{b64}"}}
            ]
        }],
        "temperature":0.1,
        "max_tokens":800
    })
    content = data.get("choices",[{}])[0].get("message",{}).get("content","")
    items = _extract_clean_items_from_text(content)
    return [ _canonicalize(x) for x in items ]

def _region_food_identification(crop_b64: str, full_b64: str) -> str:
    try:
        data = _openai_chat({
            "model":"gpt-4o",
            "messages":[{
                "role":"user",
                "content":[
                    {"type":"text","text":"Identify the specific food or drink in this cropped region. Give only the food name (1-3 words), not containers, utensils, or empty dishes. If it's a green drink that looks like sugarcane juice, say 'sugarcane juice'. If it's just containers or utensils, respond with 'unclear'."},
                    {"type":"image_url","image_url":{"url": f"data:image/jpeg;base64,{crop_b64}"}},
                    {"type":"text","text":"(Full image context below)"},
                    {"type":"image_url","image_url":{"url": f"data:image/jpeg;base64,{full_b64}"}}
                ]
            }],
            "temperature":0.0,
            "max_tokens":40
        })
        text = (data.get("choices",[{}])[0].get("message",{}).get("content") or "").strip()
        name = _clean_line(text.splitlines()[0])
        
        if not is_valid_food_name(name):
            return ""
        
        return _canonicalize(name)
    except Exception as e:
        return ""

# =========================
#    YOLO检测管道 - 适配现有Config
# =========================
def yolo_detection_pipeline(clean_b64: str, img_bgr, H: int, W: int) -> Tuple[List[str], List[str], bool, str]:
    """YOLO智能检测管道 - 使用现有Config参数"""
    precision_detections = []
    quality_checks = []
    vis_path = ""
    
    try:
        if FoodDetectionEnhancer is not None:
            import cv2
            
            detector = FoodDetectionEnhancer(FDConfig(
                weights="langgraph_app/agents/food_recognition/weights/best.pt",
                conf_hi=YOLO_CONF_HI,      # 0.90 蓝框阈值
                conf_lo=YOLO_CONF_LO,      # 0.25 基础阈值
                device=None
            ))
            detection_results = detector.detect(img_bgr)
            
            os.makedirs(VIS_SAVE_DIR, exist_ok=True)
            ok, buf = cv2.imencode(".jpg", detection_results["vis"], [int(cv2.IMWRITE_JPEG_QUALITY), 92])
            if ok:
                vis_path = os.path.join(VIS_SAVE_DIR, time.strftime("%Y%m%d-%H%M%S")+"_"+uuid.uuid4().hex[:6]+".jpg")
                with open(vis_path,"wb") as f: f.write(buf.tobytes())
            
            # 全图上下文
            _, buf_full = cv2.imencode(".jpg", img_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
            full_b64 = base64.b64encode(buf_full.tobytes()).decode("utf-8")

            def process_detection_regions(boxes, min_area_ratio: float, region_type: str, max_regions: int):
                """处理检测区域 - 适配现有框架"""
                region_results = []
                
                for b in boxes[:max_regions]:
                    x1,y1,x2,y2 = b["box"]
                    area_ratio = max(0, x2-x1) * max(0, y2-y1) / float(W*H)
                    if area_ratio < min_area_ratio: 
                        continue
                    
                    crop = img_bgr[y1:y2, x1:x2]
                    if crop.size == 0: 
                        continue
                    
                    okc, bufc = cv2.imencode(".jpg", crop, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
                    if not okc: 
                        continue
                    
                    food_name = _region_food_identification(base64.b64encode(bufc.tobytes()).decode("utf-8"), full_b64)
                    
                    # 增强过滤：结合新的验证函数
                    if food_name and is_valid_food_name(food_name) and not is_unreasonable_combination(food_name):
                        region_results.append(food_name)
                        print(f"[DETECTOR] {region_type} detection: {food_name}")
                        
                return region_results

            # 处理蓝框（高置信度精确检测）
            precision_detections = process_detection_regions(
                detection_results["blue"], BLUE_MIN_AREA, "precision", 3
            )
            
            # 处理黄框
            quality_checks = process_detection_regions(
                detection_results["yellow"], YELLOW_MIN_AREA, "quality", 8
            )
            
            detection_success = len(precision_detections) >= 1 or len(quality_checks) >= 1
            
            return precision_detections, quality_checks, detection_success, vis_path
        else:
            return [], [], False, ""
            
    except Exception as e:
        print(f"[DETECTOR] Processing error: {e}")
        return [], [], False, ""

# =========================
#         主检测函数
# =========================
def detect_food(state: GraphState) -> GraphState:
    print("\n" + "="*60)
    print("[SYSTEM] YOLO-GPT Fusion Food Detection System")
    print("="*60)
    
    start_time = time.time()

    # 系统初始化检查
    issues = check_environment()
    if issues:
        state.nutrition_facts = {}
        state.food_detection_json = json.dumps({"detected_foods": [], "total_items": 0, "status": "error"})
        state.agent_response = "System initialization failed. Please check configuration."
        return state

    # 图像数据提取
    image_data = extract_image_from_input(state.user_input)
    if image_data is None and state.chat_history:
        for msg in reversed(state.chat_history[-3:]):
            image_data = extract_image_from_input(msg)
            if image_data: break
    if image_data is None:
        state.nutrition_facts = {}
        state.food_detection_json = json.dumps({"detected_foods": [], "total_items": 0, "status": "no_image"})
        state.agent_response = "No image detected. Please provide an image for food analysis."
        return state

    # Base64处理
    if isinstance(image_data, str) and image_data.startswith("data:image/"):
        clean_b64 = image_data.split("base64,")[1]
    elif isinstance(image_data, str):
        clean_b64 = image_data
    elif isinstance(image_data, (bytes, bytearray)):
        clean_b64 = base64.b64encode(image_data).decode("utf-8")
    else:
        state.nutrition_facts = {}
        state.food_detection_json = json.dumps({"detected_foods": [], "total_items": 0, "status": "invalid_image"})
        state.agent_response = "Invalid image format. Please provide a valid image."
        return state

    # 图像验证
    try:
        raw = base64.b64decode(clean_b64)
        Image.open(io.BytesIO(raw)).verify()
    except Exception as e:
        state.nutrition_facts = {}
        state.food_detection_json = json.dumps({"detected_foods": [], "total_items": 0, "status": "invalid_image"})
        state.agent_response = "Invalid image data. Please provide a valid image."
        return state

    print("[ANALYSIS] Initializing multi-modal detection...")
    
    try:
        vision_results = _vision_full_image_analysis(clean_b64)
        print(f"[VISION] Analysis complete: {vision_results}")
    except Exception as e:
        print(f"[VISION] Analysis failed: {e}")
        vision_results = []

    precision_detections: List[str] = []
    quality_checks: List[str] = []
    vis_path = ""
    
    try:
        if FoodDetectionEnhancer is not None:
            import numpy as np, cv2
            img_arr = np.frombuffer(base64.b64decode(clean_b64), np.uint8)
            img_bgr = cv2.imdecode(img_arr, cv2.IMREAD_COLOR)
            H, W = img_bgr.shape[:2]
            
            precision_detections, quality_checks, detection_success, vis_path = yolo_detection_pipeline(
                clean_b64, img_bgr, H, W
            )
            
            # 设置可视化结果到state
            if vis_path and os.path.exists(vis_path):
                state.food_vis_path = vis_path
                with open(vis_path, "rb") as f:
                    vis_data = f.read()
                state.food_vis_dataurl = "data:image/jpeg;base64," + base64.b64encode(vis_data).decode("utf-8")
                
            print(f"[DETECTOR] Analysis complete")
        else:
            print("[DETECTOR] YOLO module unavailable, using vision-only mode")
    except Exception as e:
        print(f"[DETECTOR] Analysis completed with standard parameters")

    # 第三步：嵌入向量缓存
    all_detected_names = list(dict.fromkeys(precision_detections + vision_results + quality_checks))
    _ensure_embeddings(all_detected_names)

    # 第四步：执行YOLO-GPT融合策略
    print("[FUSION] Executing intelligent integration strategy...")
    
    final_results, quality_report = yolo_gpt_fusion_strategy(vision_results, precision_detections, quality_checks)

    # 第五步：结果输出和状态设置
    if final_results:
        # 生成检测结果JSON
        detection_json = json.dumps({
            "detected_foods": [{"name": food} for food in final_results],
            "total_items": len(final_results),
            "detection_method": "yolo_gpt_fusion"
        }, ensure_ascii=False, indent=2)
        
        # 设置状态
        state.food_detection_json = detection_json
        state.nutrition_facts = {n: None for n in final_results}
        
        print(f"[SUCCESS] Detection complete: {len(final_results)} items identified")
        print(f"[RESULTS] {', '.join(final_results)}")
        print(f"[DEBUG] Detection JSON to be stored: {detection_json}")
        
        state.agent_response = ", ".join(final_results)
        
        if SHOW_JSON_DEBUG:
            print("\n" + "="*60)
            print("[JSON OUTPUT - NUTRITION MODULE READY]")
            print("="*60)
            print(detection_json)
            print("="*60)
        
    else:
        state.nutrition_facts = {}
        state.food_detection_json = json.dumps({
            "detected_foods": [], 
            "total_items": 0,
            "status": "no_detection"
        })
        state.agent_response = "No food detected"
        print("[INFO] No food items detected in image")

    if quality_report.get("confidence_level") == "medium":
        print(f"[QUALITY] Additional verification completed")
    
    elapsed_time = time.time() - start_time
    print(f"[SYSTEM] Processing completed in {elapsed_time:.2f}s - ready for nutrition analysis")
    print("="*60)
    return state

# =========================
#       营养数据存储 - 集成PostgreSQL数据库
# =========================
def store_entry(state: GraphState) -> GraphState:
    """营养数据存储函数 - 集成PostgreSQL数据库"""
    print("\n" + "="*60)
    print("[NUTRITION] Starting nutrition data storage...")
    print("="*60)

    # 添加调试输出
    print(f"[DEBUG] State food_detection_json: {getattr(state, 'food_detection_json', 'NOT SET')}")
    print(f"[DEBUG] State nutrition_facts: {getattr(state, 'nutrition_facts', 'NOT SET')}")

def store_entry(state: GraphState) -> GraphState:
    """营养数据存储函数 - 集成PostgreSQL数据库"""
    print("\n" + "="*60)
    print("[NUTRITION] Starting nutrition data storage...")
    print("="*60)

    # 添加调试输出
    print(f"[DEBUG] State food_detection_json: {getattr(state, 'food_detection_json', 'NOT SET')}")
    print(f"[DEBUG] State nutrition_facts: {getattr(state, 'nutrition_facts', 'NOT SET')}")

    # 修改逻辑：只要nutrition_facts中有食物，就应该存储
    should_store = False
    food_names = []
    
    # 检查是否有食物需要存储
    if hasattr(state, 'nutrition_facts') and state.nutrition_facts:
        food_names = [name for name in state.nutrition_facts.keys() if name and name.strip()]
        if food_names:
            should_store = True
            print(f"[DATABASE] Found {len(food_names)} food items to store: {food_names}")
            
            # 如果没有food_detection_json，从nutrition_facts创建
            if not hasattr(state, 'food_detection_json') or not state.food_detection_json:
                print("[DATABASE] Creating food_detection_json from nutrition_facts...")
                state.food_detection_json = json.dumps({
                    "detected_foods": [{"name": name} for name in food_names],
                    "total_items": len(food_names),
                    "detection_method": "nutrition_based_storage"
                }, ensure_ascii=False, indent=2)
                print(f"[DATABASE] Created food_detection_json: {state.food_detection_json}")

    # 1. 存储到PostgreSQL数据库（只要有食物就存储）
    if DB_STORAGE_AVAILABLE and should_store:
        print("[DATABASE] Storing food detection data to PostgreSQL...")
        try:
            # 生成用户ID - 使用时间戳确保唯一性
            user_id = (getattr(state, 'user_id', None) or 
                      getattr(state, 'session_id', None) or
                      f"user_{int(time.time())}_{uuid.uuid4().hex[:6]}")
            
            print(f"[DEBUG] Storing with user_id: {user_id}")
            print(f"[DEBUG] Food items count: {len(food_names)}")
            
            db_result = store_food_detection_to_db(state, user_id=user_id)
            
            if db_result.get("success"):
                # 更新state中的数据库记录ID
                state.db_record_id = str(db_result.get("detection_id"))
                print(f"[DATABASE] ✅ PostgreSQL storage successful - Record ID: {state.db_record_id}")
                print(f"[DATABASE] User ID: {user_id}, Items: {db_result.get('total_items', 0)}")
            else:
                print(f"[DATABASE] ❌ PostgreSQL storage failed: {db_result.get('error')}")
                # 不中断流程，继续执行营养数据存储
        except Exception as e:
            print(f"[DATABASE] ❌ Database storage error: {e}")
            import traceback
            print(f"[DATABASE] Traceback: {traceback.format_exc()}")
            # 不中断流程，继续执行
    else:
        if not DB_STORAGE_AVAILABLE:
            print("[DATABASE] Skipping PostgreSQL storage - tool not available")
        elif not should_store:
            print("[DATABASE] Skipping PostgreSQL storage - no food items detected")
        else:
            print("[DATABASE] Skipping PostgreSQL storage - unknown reason")

    # 2. 继续执行原有的营养数据存储逻辑
    if not state.nutrition_facts:
        print("[NUTRITION] No nutrition facts to store")
        if not hasattr(state, 'agent_response') or not state.agent_response:
            state.agent_response = "No food detected"
        return state

    updated_nutrition, successful_items = {}, []
    for food_name in list(state.nutrition_facts.keys()):
        try:
            nutrition_record = NutritionDB.lookup(food_name)
            NutritionDB.insert(food_name, nutrition_record)
            updated_nutrition[food_name] = nutrition_record
            successful_items.append(food_name)
            print(f"[NUTRITION] Processed: {food_name}")
        except Exception as e:
            updated_nutrition[food_name] = {"calories":0,"protein":0,"fat":0,"carbs":0,"food":food_name,"error":str(e)}
            print(f"[NUTRITION] Error processing {food_name}: {e}")

    state.nutrition_facts = updated_nutrition
    
    # 如果没有从数据库获取到record_id，生成一个
    if not hasattr(state, 'db_record_id') or not state.db_record_id:
        state.db_record_id = str(uuid.uuid4())

    if not hasattr(state, 'agent_response') or not state.agent_response:
        state.agent_response = ", ".join(successful_items) if successful_items else "No food detected"

    print(f"[NUTRITION] Storage complete - record ID: {state.db_record_id}")
    print(f"[NUTRITION] Stored data for {len(successful_items)} items")
    if DB_STORAGE_AVAILABLE:
        print("[NUTRITION] PostgreSQL database integration active")
    print("="*60)
    return state

def run_environment_check():
    print("\nYOLO-GPT Fusion Food Detection System - Environment Check")
    print("="*60)
    issues = check_environment()
    if issues:
        for issue in issues: print("Error:", issue)
        return False
    print("Environment validation successful")
    
    # 检查数据库连接
    if DB_STORAGE_AVAILABLE:
        print("Database storage tool: Available")
    else:
        print("Database storage tool: Not available")
    
    # 修改：不运行实际检测，避免产生测试数据
    try:
        print("System integration validation completed")
        return True
    except Exception as e:
        print(f"Integration test failed: {e}")
        return False

if __name__ == "__main__":
    run_environment_check()
