# === agent.py ===
"""
Unified Food Recommendation Agent Adapter (with strict validation)

This module wraps the project's end-to-end pipeline (`run_recommendation_pipeline`)
and provides:
1) recommend(...) → pure function entrypoint with strict validation
2) run_with_graph_state(state) → optional LangGraph adapter with the same validation
"""

from __future__ import annotations
from typing import Any, Dict, List, Optional, Union, TypedDict

# 引用你的主流程
from langgraph_app.agents.food_recommendation.LinkTheGoogleMap8_5 import run_recommendation_pipeline


# ----------------------------- Types (optional) ----------------------------- #
class Location(TypedDict, total=False):
    latitude: float
    longitude: float
    address: str

class MealDetail(TypedDict, total=False):
    dish: str
    dish_list: List[str]
    matched_food: str
    similarity: float
    energy_kcal: float
    protein_g: float
    carb_g: float
    fat_g: float
    sugar_g: float
    sodium_mg: float
    fiber_g: float
    is_healthy: bool
    unhealthy_reasons: List[str]

class RestaurantEntry(TypedDict, total=False):
    restaurant: Dict[str, Any]
    completed_meal_list_grouped: List[List[str]]
    matched_dish_details: List[MealDetail]

class RecommendResult(TypedDict, total=False):
    restaurants: List[RestaurantEntry]
    location: Location


# ------------------------------ Validation --------------------------------- #
class InputValidationError(ValueError):
    """User-friendly validation error with actionable hints."""


_ALLOWED_MEDICAL = {"diabetes", "cholesterol", "hypertension"}

def _normalize_medical_condition(
    medical_condition: Optional[Union[str, List[str]]]
) -> Optional[List[str]]:
    if medical_condition is None:
        return None
    if isinstance(medical_condition, str):
        mc = medical_condition.strip().lower()
        return [mc] if mc else None
    if isinstance(medical_condition, list):
        out: List[str] = []
        for x in medical_condition:
            if isinstance(x, str) and x.strip():
                out.append(x.strip().lower())
        return out or None
    raise InputValidationError(
        "medical_condition must be a string, a list of strings, or None. "
        "Example: 'diabetes' or ['diabetes', 'hypertension']."
    )

def _validate_recommend_inputs(
    address: Any = None,
    radius: Any = None,
    preference_text: Any = None,
    calorie_requirement: Any = 1400,
    medical_condition: Optional[Union[str, List[str]]] = None,
) -> Dict[str, Any]:
    errors: List[str] = []

    # ---- 默认值 ----
    if not address:
        address = "Orchard Road, Singapore"  # 默认地址
    if not radius:
        radius = 800  # 默认搜索半径（米）
    if not preference_text:
        preference_text = "Chinese, budget friendly"  # 默认偏好

    # address
    if not isinstance(address, str) or not address.strip():
        errors.append(
            "address is required and must be a non-empty string "
            "(e.g., '1 HarbourFront Walk, Singapore')."
        )
    # radius
    try:
        r = int(radius)
        if r < 50 or r > 5000:
            errors.append(
                f"radius must be between 50 and 5000 meters (got {r}). "
                "Tip: try 500–1500 for typical walking distance."
            )
    except Exception:
        errors.append("radius must be an integer number of meters (e.g., 800).")

    # preference_text
    if not isinstance(preference_text, str) or not preference_text.strip():
        errors.append(
            "preference_text is required and must be a non-empty string "
            "(e.g., 'Chinese, spicy, low sugar, budget')."
        )

    # calorie_requirement
    try:
        cr = int(calorie_requirement)
        if cr < 800 or cr > 4000:
            errors.append(
                f"calorie_requirement should be between 800 and 4000 (got {cr}). "
                "Tip: 1200–2000 fits most daily needs; we use it for meal health checks."
            )
    except Exception:
        errors.append("calorie_requirement must be an integer (e.g., 1400).")

    # medical_condition normalize + validate
    normalized_mc = _normalize_medical_condition(medical_condition)
    if normalized_mc:
        invalid = [x for x in normalized_mc if x not in _ALLOWED_MEDICAL]
        if invalid:
            allowed = ", ".join(sorted(_ALLOWED_MEDICAL))
            errors.append(
                f"medical_condition contains unsupported values: {invalid}. "
                f"Allowed: {allowed}."
            )

    if errors:
        # 合并为一次性友好提示
        raise InputValidationError(
            "Input validation failed:\n- " + "\n- ".join(errors)
        )

    # 返回规范化后的值
    return {
        "address": address.strip(),
        "radius": r,
        "preference_text": preference_text.strip(),
        "calorie_requirement": cr,
        "medical_condition": normalized_mc,  # 规范化为 list[str] 或 None
    }


# ---------------------------- Public Entrypoints --------------------------- #
def recommend(
    address: str,
    radius: int,
    preference_text: str,
    *,
    calorie_requirement: int = 1400,
    medical_condition: Optional[Union[str, List[str]]] = None,
    llm_model: Optional[Any] = None,
) -> RecommendResult:
    """
    One-call recommendation entrypoint (with strict validation).

    Raises
    ------
    InputValidationError
        If input values are invalid (friendly, actionable messages).
    RuntimeError
        If the underlying pipeline raises an error (wrapped with context).
    """
    # 1) 参数校验 + 规范化
    v = _validate_recommend_inputs(
        address=address,
        radius=radius,
        preference_text=preference_text,
        calorie_requirement=calorie_requirement,
        medical_condition=medical_condition,
    )

    # 2) 调用主流程
    try:
        restaurants, loc = run_recommendation_pipeline(
            address=v["address"],
            radius=v["radius"],
            preference_text=v["preference_text"],
            llm_model=llm_model,
            calorie_requirement=v["calorie_requirement"],
            medical_condition=v["medical_condition"],
        )
    except InputValidationError:
        # 透传我们自定义的校验异常
        raise
    except Exception as e:
        # 包装底层异常，给到更可读的上下文
        raise RuntimeError(
            "Failed to complete recommendation pipeline. "
            "Please check your API keys (GOOGLE_API_KEY/TAVILY_API_KEY), network connectivity, "
            "and that 'wabi_usda_hpb_database_full.feather' is present."
        ) from e

    # 3) 统一返回结构
    return {
        "restaurants": restaurants,
        "location": {
            "latitude": float(loc.get("latitude")),
            "longitude": float(loc.get("longitude")),
            "address": str(loc.get("address")),
        },
    }


# ------------------------- Optional: LangGraph Adapter ---------------------- #
def run_with_graph_state(state: Any) -> Any:
    """
    LangGraph-compatible wrapper with the same strict validation.

    Expected input on state.user_input:
      - address: str
      - radius: int
      - preference_text: str
      - calorie_requirement: int (optional)
      - medical_condition: str | list[str] (optional)
    """
    def _get(obj, path: str, default=None):
        parts = path.split(".")
        cur = obj
        for p in parts:
            if cur is None:
                return default
            if isinstance(cur, dict):
                cur = cur.get(p, default)
            else:
                cur = getattr(cur, p, default)
        return cur if cur is not None else default

    inputs = {
        "address": _get(state, "user_input.address"),
        "radius": _get(state, "user_input.radius"),
        "preference_text": _get(state, "user_input.preference_text"),
        "calorie_requirement": _get(state, "user_input.calorie_requirement", 1400),
        "medical_condition": _get(state, "user_input.medical_condition", None),
    }

    # 统一复用相同的校验逻辑
    v = _validate_recommend_inputs(**inputs)

    try:
        result = recommend(
            address=v["address"],
            radius=v["radius"],
            preference_text=v["preference_text"],
            calorie_requirement=v["calorie_requirement"],
            medical_condition=v["medical_condition"],
        )
    except Exception as e:
        # 将错误回写到 state 里，便于在编排器中显示
        try:
            setattr(state, "error", str(e))
        except Exception:
            try:
                state["error"] = str(e)
            except Exception:
                pass
        raise

    # 正常回写结果
    try:
        setattr(state, "agent_response", result)
        setattr(state, "location", result.get("location"))
        setattr(state, "recommended_restaurants", result.get("restaurants"))
    except Exception:
        try:
            state["agent_response"] = result
            state["location"] = result.get("location")
            state["recommended_restaurants"] = result.get("restaurants")
        except Exception:
            pass

    return state


# ------------------------------ Quick Manual Test --------------------------- #
if __name__ == "__main__":
    try:
        demo = recommend(
            address="1 HarbourFront Walk, Singapore",
            radius=800,
            preference_text="Chinese, low sugar, spicy, budget friendly",
            calorie_requirement=1400,
            # medical_condition=["diabetes"],
        )
        loc = demo["location"]
        print(f"[OK] Location: {loc['address']} ({loc['latitude']}, {loc['longitude']})")
        print(f"[OK] Restaurants returned: {len(demo['restaurants'])}")
    except Exception as e:
        print("[ERR]", e)
