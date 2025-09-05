# -*- coding: utf-8 -*-
"""
Food Recognition Agent - CHAT DISPLAY FIXED VERSION (Embeddings Dedup + Priority + Clustering)

Policy:
- Merge priority: BLUE (blue-box cropping) > FULL (full image) > YELLOW (yellow-box, supplementary only)
- All cropping names shall follow GPT-4o nomenclature; original YOLO category names are strictly prohibited
- Yellow frames serve solely as supplementary; when conflicting with FULL/BLUE, replacement permitted only if ‘significantly more specific and introducing new key elements (anchor points/primary ingredients)’
- Pattern A: Split compound sentences containing ‘main dish & staple/side dish’ into separate outputs; if both already exist, remove ‘X with Y’
- Enhanced deduplication: Clustering (anchor points/signature main ingredients) + semantic similarity (OpenAI Embedding) + multiple lexical heuristics
- ‘Cooking/container terms’ (sauce/soup/broth/stir-fried/drink/tea/rice…) cannot independently trigger ‘same dish’
- Automatically supplement missing garnish terms (cilantro/coriander/parsley/scallion…) as ‘X garnish’
- Visualisations saved to VIS_SAVE_DIR, written to state.food_vis_path / state.food_vis_dataurl
"""

from __future__ import annotations

import os
import re
import io
import uuid
import base64
import time
from math import sqrt
from typing import Dict, Any, List, Tuple, Optional, Set

import requests
from langchain_core.messages import BaseMessage
from PIL import Image

from langgraph_app.orchestrator.state import GraphState
from .prompts import HUMAN_SUMMARY_PROMPT

# =========================
#         CONFIG
# =========================
VIS_SAVE_DIR = "/home/ubuntu/WABI_NTU_Agent_Backend/langgraph_app/agents/assets/vis"

# 输出语言: "en" | "zh" | "auto"（auto 先用英文，仅对少数短语给出中文友好化）
OUTPUT_LANG = os.getenv("FOOD_LANG", "en")  # 你可以改为 "zh"

# 组合策略：A=主菜与主食/配菜拆开输出（保留两条，删“X with Y”）
COMBO_STRATEGY = os.getenv("FOOD_COMBO", "A")

# 是否把独立的装饰词短项做成 “X garnish”
KEEP_GARNISH = os.getenv("FOOD_KEEP_GARNISH", "1") != "0"

# Embedding 模型与阈值
EMBED_MODEL = os.getenv("FOOD_EMBED_MODEL", "text-embedding-3-small")
EMBED_SIM_THRESHOLD = float(os.getenv("FOOD_EMBED_SIM", "0.86"))

# 黄框替换策略：需要“新增锚点或主食材”
YELLOW_REPLACE_POLICY = os.getenv("FOOD_YELLOW_REPLACE", "needs_new_anchor_or_ingredient")

# 黄框/小框过滤（减少噪声）
YELLOW_MIN_AREA = float(os.getenv("FOOD_YELLOW_MIN_AREA", "0.004"))  # 相对整图面积
BLUE_MIN_AREA   = float(os.getenv("FOOD_BLUE_MIN_AREA",   "0.003"))


# ===== YOLO enhancer (optional) =====
try:
    from langgraph_app.agents.food_recognition.scripts.FoodDetectionEnhancer import (
        FoodDetectionEnhancer, Config as FDConfig
    )
    _FD_IMPORT_ERR = None
except Exception as _e:
    FoodDetectionEnhancer = None
    _FD_IMPORT_ERR = _e


# ===== MCP clients (safe import) =====
def safe_import_mcp_clients():
    try:
        from langgraph_app.mcp_clients.nutrition_db_client import NutritionDB, NutritionRecord
        from langgraph_app.mcp_clients.vision_api_client import VisionAPI
        return NutritionDB, NutritionRecord, VisionAPI, None
    except ImportError as e1:
        try:
            from langgraph_app.mcp_clients import NutritionDB, NutritionRecord, VisionAPI
            return NutritionDB, NutritionRecord, VisionAPI, None
        except ImportError as e2:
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
                    if not os.getenv('OPENAI_API_KEY'):
                        return ["unidentified food item (API key missing)"]
                    return ["laksa", "char kway teow"]
            return PlaceholderNutritionDB, PlaceholderNutritionRecord, PlaceholderVisionAPI, f"{e1}, {e2}"

NutritionDB, NutritionRecord, VisionAPI, import_error = safe_import_mcp_clients()


# =========================
#      ENV / INPUT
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
#   TEXT CLEAN & TOKENS
# =========================
_NUM_BULLET = re.compile(r'^\s*(?:-|\*|•|\u2022|\d{1,2}[.)])\s*')
_BRACKETS  = re.compile(r'\s*\(.*?\)\s*')
_NOISE_PHRASES = [
    "i can see", "here are the", "unable to see the image",
    "based on your description", "if this matches", "let me know", "it sounds like there might be"
]

STOPWORDS = {
    "with","and","or","of","in","on","the","a","an","to","for","over","served","style","dish","food","another"
}

# 主食材（不要放 vegetables/greens 这种泛词）
MAIN_INGREDIENTS = {
    "chicken","beef","pork","lamb","duck","fish","shrimp","prawn","crab","clam","clams",
    "squid","calamari","tofu","egg","eggs","ribs","mantou","broccoli","mushroom","mushrooms",
    "spinach","bok","choy","kale","okra","tomato","tomatoes","carrot","carrots","corn",
    "potato","potatoes","ginger","garlic","pea","peas","bean","beans","noodle","noodles","mantou","naan","bread"
}

# 烹饪/容器类泛词：不能单独触发“同一道菜”
COOKING_WORDS = {
    "stir","fried","stirfried","grilled","roasted","braised","steamed","boiled",
    "with","in","sauce","dipping","soup","broth","stew","salad","drink","tea","rice"
}

# 强短语锚点（多词）
STRONG_PHRASES = (
    "hot pot", "chicken wings", "chili crab", "fried mantou",
    "beef noodles", "bak kut", "pig organ soup", "mee rebus", "lor mee"
)
STRONG_BIGRAMS = {tuple(p.split()) for p in STRONG_PHRASES if len(p.split()) == 2}

# 单词层面的锚点（用于簇签名与组合识别）
ANCHOR_TERMS = {
    "satay","curry","naan","mantou","wings","skewers","noodles","rice","bread","dumplings","soup"
}

# 装饰词（短项自动补 “garnish”）
GARNISH_TERMS = {
    "cilantro","coriander","parsley","scallion","scallions","spring","onion","spring onion",
    "sesame","lemon","lime","chilli","chili","capsicum","mint"
}

# 轻量同义词归一
SYNONYM_MAP = {
    "prawn": "shrimp",
    "prawns": "shrimp",
    "coriander": "cilantro",
    "spring onions": "spring onion",
    "scallions": "spring onion",
}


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
        if any(p in low for p in _NOISE_PHRASES): continue
        if len(s.split()) > 12: continue
        out.append(s)
    return out


def _norm(s: str) -> str:
    # 注意：'-' 要放到字符集最后或转义，避免 bad character range
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s_/\-]", " ", s.lower())).strip()


def _tokens(s: str) -> List[str]:
    s = _norm(s).replace("-", " ").replace("_", " ")
    toks = [SYNONYM_MAP.get(t, t) for t in s.split() if t and t not in STOPWORDS]
    return toks


def _ingredient_tokens(tokens: List[str]) -> List[str]:
    return [t for t in tokens if t in MAIN_INGREDIENTS]


def _bigrams(tok: List[str]):
    return set(zip(tok, tok[1:]))


def _has_phrase(s: str, phrase: str) -> bool:
    return phrase in _norm(s)


def _similar_ratio(a: str, b: str) -> float:
    try:
        from difflib import SequenceMatcher
        return SequenceMatcher(None, _norm(a), _norm(b)).ratio()
    except Exception:
        return 0.0


# =========================
#     EMBEDDING SIM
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
    headers = {
        "Authorization": f"Bearer {os.getenv('OPENAI_API_KEY')}",
        "Content-Type": "application/json"
    }
    payload = {"model": EMBED_MODEL, "input": texts}
    r = requests.post("https://api.openai.com/v1/embeddings", headers=headers, json=payload, timeout=60)
    r.raise_for_status()
    data = r.json()
    return [d["embedding"] for d in data["data"]]


def _ensure_embeddings(names: List[str]):
    todo = [n for n in names if n and n not in _EMBED_CACHE]
    if not todo:
        return
    try:
        vecs = _embed_many(todo)
        for n, v in zip(todo, vecs):
            _EMBED_CACHE[n] = v
    except Exception as e:
        print(f"[embed] embedding failed: {e}")


def _embed_sim(a: str, b: str) -> Optional[float]:
    va = _EMBED_CACHE.get(a)
    vb = _EMBED_CACHE.get(b)
    if va is None or vb is None:
        return None
    return _cos(va, vb)


# =========================
#   SAME-DISH & SPECIFICITY
# =========================
def _same_dish(a: str, b: str) -> bool:
    """
    复合“同一道菜”判断：
    1) 命中强短语锚点（hot pot / chicken wings / chili crab / fried mantou / ...）→ 同一道
    2) 否则必须至少 1 个主食材重合；仅烹饪/容器词重合不算
    3) 在满足(2)前提下，才启用 Jaccard / 子串 / SequenceMatcher / Embedding
    """
    al, bl = _norm(a), _norm(b)
    if not al or not bl:
        return a.strip().lower() == b.strip().lower()

    ta, tb = _tokens(a), _tokens(b)
    sa, sb = set(ta), set(tb)

    ba = _bigrams(ta) & STRONG_BIGRAMS
    bb = _bigrams(tb) & STRONG_BIGRAMS
    if ba and (ba & bb):
        return True

    ia = set(_ingredient_tokens(ta))
    ib = set(_ingredient_tokens(tb))
    ingredient_overlap = len(ia & ib) >= 1

    only_cooking_overlap = (
        len([t for t in sa if t in COOKING_WORDS]) >= 1 and
        len([t for t in sb if t in COOKING_WORDS]) >= 1 and
        not ingredient_overlap
    )
    if only_cooking_overlap:
        return False

    if ingredient_overlap:
        jac = len(sa & sb) / max(1, len(sa | sb))
        if jac >= 0.5:
            return True
        if al in bl or bl in al:
            return True
        if _similar_ratio(a, b) >= 0.60:
            return True
        sim = _embed_sim(a, b)
        if sim is not None and sim >= EMBED_SIM_THRESHOLD:
            return True

    return False


def _more_specific(a: str, b: str, prefer_b_on_tie: bool) -> str:
    """返回更具体的描述；平手按 prefer_b_on_tie。"""
    ta, tb = _tokens(a), _tokens(b)
    la, lb = len(ta), len(tb)
    if la > lb: return a
    if lb > la: return b
    ca = len("".join(ta)); cb = len("".join(tb))
    if ca > cb: return a
    if cb > ca: return b
    sim = _embed_sim(a, b)
    if sim is not None:
        return b if prefer_b_on_tie else a
    return b if prefer_b_on_tie else a


# =========================
#  CANONICALIZATION & UI
# =========================
def _label_garnish(name: str) -> str:
    toks = _tokens(name)
    if len(toks) <= 2 and any(t in GARNISH_TERMS for t in toks):
        # 仅“香菜/葱/欧芹”等短项，渲染为 “X garnish”
        base = next((t for t in toks if t in GARNISH_TERMS), toks[0] if toks else name)
        base = "cilantro" if base in ("coriander",) else base
        if OUTPUT_LANG == "zh":
            return "香菜装饰" if base == "cilantro" else f"{base} 装饰"
        return "Cilantro garnish" if base == "cilantro" else f"{base.capitalize()} garnish"
    return name


def _canonicalize(name: str) -> str:
    """归一 & 轻量修饰"""
    s = _clean_line(name)
    # 同义词替换（词级）
    toks = _tokens(s)
    s = " ".join(toks)
    # 装饰词短项 → X garnish
    if KEEP_GARNISH:
        s = _label_garnish(s)
    # 语言轻量本地化（仅少数字段）
    if OUTPUT_LANG == "zh":
        s = s.replace("Green drink", "绿色饮品").replace("Clear drink with ice", "清澈冰饮")
        s = s.replace("Peanut sauce", "花生酱")
    # 首字母格式化
    return s[:1].upper() + s[1:] if s else s


def _anchors_and_ingredients(name: str) -> Tuple[Set[str], Set[str], Set[str]]:
    toks = _tokens(name)
    ingredients = set(_ingredient_tokens(toks))
    anchors = set(t for t in toks if t in ANCHOR_TERMS)
    strong = set(" ".join(bg) for bg in (_bigrams(toks) & STRONG_BIGRAMS))
    return anchors, ingredients, strong


def _adds_new_key(old: str, new: str) -> bool:
    """new 是否为 old 带来新的锚点/主食材/强短语"""
    a1, i1, s1 = _anchors_and_ingredients(old)
    a2, i2, s2 = _anchors_and_ingredients(new)
    return (len(a2 - a1) > 0) or (len(i2 - i1) > 0) or (len(s2 - s1) > 0)


def _cluster_key(name: str) -> frozenset:
    """分簇签名：优先用(强短语 ∪ 主食材 ∪ 锚点)，否则用全名（避免把‘Green drink’和‘Clear drink’合并）"""
    anchors, ingredients, strong = _anchors_and_ingredients(name)
    key_tokens = set()
    key_tokens |= set(ingredients)
    key_tokens |= {p.replace(" ", "_") for p in strong}
    key_tokens |= set(anchors)
    if key_tokens:
        return frozenset(sorted(key_tokens))
    # 无关键特征 → 使用全名避免过度合并
    return frozenset([f"@@{_norm(name)}"])


def _combo_like(name: str) -> bool:
    # 判断是否典型“X with Y”组合句
    n = _norm(name)
    return " with " in n and len(_tokens(name)) >= 3


def _choose_representative(candidates: List[Tuple[str, str]]) -> Tuple[str, str]:
    """
    在同一簇内选代表：
    - 来源权重：blue(3) > full(2) > yellow(1)
    - 具体度：主食材/强短语/锚点越多越高，非停用词越多略加分
    - 若分数相同，用 _more_specific 打破平手
    """
    weight = {"blue": 3, "full": 2, "yellow": 1}
    best = candidates[0]
    best_score = -1.0
    for name, src in candidates:
        toks = _tokens(name)
        anchors, ingred, strong = _anchors_and_ingredients(name)
        score = (
            3.0 * weight.get(src, 0)
            + 2.0 * len(ingred)
            + 2.0 * len(strong)
            + 1.0 * len(anchors)
            + 0.2 * len(toks)
        )
        if score > best_score:
            best_score = score
            best = (name, src)
        elif abs(score - best_score) < 1e-6:
            # 打平 → 更具体优先
            chosen = _more_specific(best[0], name, prefer_b_on_tie=True)
            if chosen == name:
                best = (name, src)
                best_score = score
    return best


# =========================
#      OPENAI HELPERS
# =========================
def _openai_chat(payload: Dict[str, Any]) -> Dict[str, Any]:
    headers = {"Authorization": f"Bearer {os.getenv('OPENAI_API_KEY')}", "Content-Type": "application/json"}
    r = requests.post("https://api.openai.com/v1/chat/completions", headers=headers, json=payload, timeout=60)
    r.raise_for_status()
    return r.json()


def _gpt_list_from_full_image(b64: str) -> List[str]:
    data = _openai_chat({
        "model":"gpt-4o",
        "messages":[{
            "role":"user",
            "content":[
                {"type":"text","text":"What food items do you see in this image? Return dish names only, one per line."},
                {"type":"image_url","image_url":{"url": f"data:image/jpeg;base64,{b64}"}}
            ]
        }],
        "temperature":0.1,
        "max_tokens":800
    })
    content = data.get("choices",[{}])[0].get("message",{}).get("content","")
    items = _extract_clean_items_from_text(content)
    return [ _canonicalize(x) for x in items ]


def _gpt_name_region(crop_b64: str, full_b64: str) -> str:
    try:
        data = _openai_chat({
            "model":"gpt-4o",
            "messages":[{
                "role":"user",
                "content":[
                    {"type":"text","text":"You see a cropped region from a food photo and the full image for context. Name the dish in up to 6 words. Return just the name."},
                    {"type":"image_url","image_url":{"url": f"data:image/jpeg;base64,{crop_b64}"}},
                    {"type":"text","text":"(Full image below)"},
                    {"type":"image_url","image_url":{"url": f"data:image/jpeg;base64,{full_b64}"}}
                ]
            }],
            "temperature":0.1,
            "max_tokens":60
        })
        text = (data.get("choices",[{}])[0].get("message",{}).get("content") or "").strip()
        name = _clean_line(text.splitlines()[0])
        return _canonicalize(name)
    except Exception:
        return ""


# =========================
#         CORE
# =========================
def detect_food(state: GraphState) -> GraphState:
    print("\n" + "="*60)
    print("[detect_food] Starting food detection...")
    print("="*60)

    issues = check_environment()
    if issues:
        for it in issues: print("  -", it)
        state.nutrition_facts = {}
        state.agent_response = "Configuration error"
        return state

    # ---- 获取图片 ----
    image_data = extract_image_from_input(state.user_input)
    if image_data is None and state.chat_history:
        for msg in reversed(state.chat_history[-3:]):
            image_data = extract_image_from_input(msg)
            if image_data: break
    if image_data is None:
        state.nutrition_facts = {}
        state.agent_response = "Please upload food image"
        return state

    # b64
    if isinstance(image_data, str) and image_data.startswith("data:image/"):
        clean_b64 = image_data.split("base64,")[1]
    elif isinstance(image_data, str):
        clean_b64 = image_data
    elif isinstance(image_data, (bytes, bytearray)):
        clean_b64 = base64.b64encode(image_data).decode("utf-8")
    else:
        state.agent_response = "Invalid image format"
        return state

    # 验证图片
    try:
        raw = base64.b64decode(clean_b64)
        Image.open(io.BytesIO(raw)).verify()
    except Exception as e:
        state.agent_response = f"Invalid image format: {e}"
        return state

    # ---- YOLO -> 裁剪 -> GPT 命名 ----
    blue_names: List[str] = []
    yellow_names: List[str] = []
    try:
        if FoodDetectionEnhancer is not None:
            import numpy as np, cv2
            img_arr = np.frombuffer(base64.b64decode(clean_b64), np.uint8)
            img_bgr = cv2.imdecode(img_arr, cv2.IMREAD_COLOR)
            H, W = img_bgr.shape[:2]

            det = FoodDetectionEnhancer(FDConfig(
                weights="langgraph_app/agents/food_recognition/weights/best.pt",
                conf_hi=0.88, conf_lo=0.30, device=None
            ))
            out = det.detect(img_bgr)

            # 可视化
            os.makedirs(VIS_SAVE_DIR, exist_ok=True)
            ok, buf = cv2.imencode(".jpg", out["vis"], [int(cv2.IMWRITE_JPEG_QUALITY), 92])
            if ok:
                vis_path = os.path.join(VIS_SAVE_DIR, time.strftime("%Y%m%d-%H%M%S")+"_"+uuid.uuid4().hex[:6]+".jpg")
                with open(vis_path,"wb") as f: f.write(buf.tobytes())
                state.food_vis_path = vis_path
                state.food_vis_dataurl = "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("utf-8")

            # Full image b64 for context
            _, buf_full = cv2.imencode(".jpg", img_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
            full_b64 = base64.b64encode(buf_full.tobytes()).decode("utf-8")

            def crops_to_names(boxes, min_area_ratio: float):
                names = []
                for b in boxes[:16]:
                    x1,y1,x2,y2 = b["box"]
                    area_ratio = max(0, x2-x1) * max(0, y2-y1) / float(W*H)
                    if area_ratio < min_area_ratio:
                        continue
                    crop = img_bgr[y1:y2, x1:x2]
                    if crop.size == 0: continue
                    okc, bufc = cv2.imencode(".jpg", crop, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
                    if not okc: continue
                    nm = _gpt_name_region(base64.b64encode(bufc.tobytes()).decode("utf-8"), full_b64)
                    if nm: names.append(nm)
                return names

            blue_names   = crops_to_names(out["blue"],   BLUE_MIN_AREA)
            yellow_names = crops_to_names(out["yellow"], YELLOW_MIN_AREA)

            print(f"[detect_food] blue_region_names: {blue_names}")
            print(f"[detect_food] yellow_region_names: {yellow_names}")
        else:
            print("[detect_food] FoodDetectionEnhancer unavailable; skip crops.")
    except Exception as e:
        print(f"[detect_food] YOLO/crops failed: {e}")

    # ---- 整图 ----
    try:
        full_items = _gpt_list_from_full_image(clean_b64)
        print(f"[detect_food] Detected (full image) items (clean): {full_items}")
    except Exception as e:
        print(f"[detect_food] Full image GPT failed: {e}")
        full_items = []

    # ---- Embedding 一次性缓存 ----
    names_for_embed = list(dict.fromkeys(blue_names + full_items + yellow_names))
    _ensure_embeddings(names_for_embed)

    # ---- 优先级合并：BLUE > FULL > YELLOW ----
    merged: List[Tuple[str, str]] = []

    # 1) BLUE 先放入；同簇时择更具体（默认保留已有）
    for n in blue_names:
        if not n: continue
        placed = False
        for i, (ex, src) in enumerate(merged):
            if _same_dish(ex, n):
                chosen = _more_specific(ex, n, prefer_b_on_tie=False)
                merged[i] = (chosen, "blue")
                placed = True
                break
        if not placed:
            merged.append((n, "blue"))

    # 2) FULL：与 BLUE 冲突仅在“更具体”时替换
    for f in full_items:
        if not f: continue
        placed = False
        for i, (ex, src) in enumerate(merged):
            if _same_dish(ex, f):
                if src == "blue":
                    chosen = _more_specific(ex, f, prefer_b_on_tie=False)
                    merged[i] = (chosen, "blue" if chosen == ex else "full")
                else:
                    chosen = _more_specific(ex, f, prefer_b_on_tie=False)
                    merged[i] = (chosen, "full" if chosen == f else src)
                placed = True
                break
        if not placed:
            merged.append((f, "full"))

    # 3) YELLOW：只补充；永不覆盖 BLUE；仅当“明显更具体且带来新的关键要素”才可替换 FULL
    for y in yellow_names:
        if not y: continue
        placed = False
        for i, (ex, src) in enumerate(merged):
            if _same_dish(ex, y):
                if src == "blue":
                    placed = True
                    break
                # src 为 full 或 yellow
                chosen = _more_specific(ex, y, prefer_b_on_tie=False)
                if chosen == y:
                    allow_replace = True
                    if YELLOW_REPLACE_POLICY == "needs_new_anchor_or_ingredient":
                        allow_replace = _adds_new_key(ex, y)
                    if allow_replace:
                        merged[i] = (y, "yellow" if src == "yellow" else "full")
                placed = True
                break
        if not placed:
            merged.append((y, "yellow"))

    # ---- 分簇去重（锚点/主食材签名）----
    clusters: Dict[frozenset, List[Tuple[str, str]]] = {}
    order: List[frozenset] = []
    for name, src in merged:
        key = _cluster_key(name)
        if key not in clusters:
            clusters[key] = []
            order.append(key)
        clusters[key].append((name, src))

    chosen_pairs: List[Tuple[str, str]] = []
    for key in order:
        rep = _choose_representative(clusters[key])
        chosen_pairs.append(rep)

    chosen_names = [n for n, _ in chosen_pairs]

    # ---- 模式 A：若“组合句 X with Y”中涉及的锚点都已有对应项，则删除该组合句 ----
    if COMBO_STRATEGY.upper() == "A":
        existing_keys = set()
        for nm in chosen_names:
            a, i, s = _anchors_and_ingredients(nm)
            existing_keys |= a
            existing_keys |= {p.replace(" ", "_") for p in s}
            existing_keys |= i

        filtered = []
        for nm in chosen_names:
            if _combo_like(nm):
                a, i, s = _anchors_and_ingredients(nm)
                combo_keys = set()
                combo_keys |= a
                combo_keys |= {p.replace(" ", "_") for p in s}
                combo_keys |= i
                # 若组合句涉及的关键要素已由其他条目覆盖 → 删
                if len(combo_keys & existing_keys) >= 2:
                    continue
            filtered.append(nm)
        chosen_names = filtered

    # ---- 最后一轮安全去重（保守）----
    final_list: List[str] = []
    for x in chosen_names:
        dup = False
        for y in final_list:
            if _same_dish(x, y):
                # 保留更具体者
                keep = _more_specific(y, x, prefer_b_on_tie=False)
                if keep != y:
                    final_list[final_list.index(y)] = keep
                dup = True
                break
        if not dup:
            final_list.append(x)

    print(f"[detect_food] merged (authority-picked): {final_list}")

    if final_list:
        state.nutrition_facts = {n: None for n in final_list}
        state.agent_response = ", ".join(final_list)
    else:
        state.nutrition_facts = {}
        state.agent_response = "No food detected"

    print(f"[detect_food] Final agent_response: {state.agent_response}")
    print("="*60)
    return state


# =========================
#       PERSISTENCE
# =========================
def store_entry(state: GraphState) -> GraphState:
    print("\n" + "="*50)
    print("[store_entry] Starting nutrition data storage...")
    print(f"[store_entry] Current agent_response: {getattr(state, 'agent_response', 'None')}")
    print("="*50)

    original = getattr(state, 'agent_response', None)
    if not state.nutrition_facts:
        if not original: state.agent_response = "No food detected"
        print(f"[store_entry] Preserving agent_response: {state.agent_response}")
        return state

    updated, successful = {}, []
    for food in list(state.nutrition_facts.keys()):
        try:
            record = NutritionDB.lookup(food)
            NutritionDB.insert(food, record)
            updated[food] = record
            successful.append(food)
        except Exception as e:
            updated[food] = {"calories":0,"protein":0,"fat":0,"carbs":0,"food":food,"error":str(e)}

    state.nutrition_facts = updated
    state.db_record_id = str(uuid.uuid4())

    if not original or original in ["No food detected", "Detection completed"]:
        state.agent_response = ", ".join(successful) if successful else "Storage failed"
    else:
        state.agent_response = original

    print(f"[store_entry] Final agent_response: {state.agent_response}")
    print(f"[store_entry] Storage complete, record ID: {state.db_record_id}")
    print("="*50)
    return state


# =========================
#         UTILS
# =========================
def debug_input_format(state: GraphState) -> GraphState:
    print("=== DEBUG INPUT FORMAT ===")
    print(f"user_input type: {type(state.user_input)}")
    print(f"user_input content: {state.user_input}")
    print(f"chat_history length: {len(state.chat_history)}")
    print("=== END DEBUG ===")
    return state


def run_environment_check():
    print("\nWABI Food Detection - Environment Check")
    print("="*50)
    issues = check_environment()
    if issues:
        for it in issues: print("Error:", it)
        return False
    print("Environment OK")
    try:
        st = GraphState(); st.user_input = "test input without image"
        res = detect_food(st)
        print(f"Function test: {res.agent_response}")
        return True
    except Exception as e:
        print(f"Test failed: {e}")
        return False


if __name__ == "__main__":
    run_environment_check()
