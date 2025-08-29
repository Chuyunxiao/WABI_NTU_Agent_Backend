# === prompts.py ===
"""
Prompt templates for the Food-Recommendation agent (Milestone 8+).

Covers:
1) User preference parsing
2) Menu extraction from web pages
3) Restaurant-preference matching score
4) Whole-meal judgment & completion

All prompts enforce STRICT JSON outputs for robust downstream parsing.
"""

# --------------------------------------------------------------------------- #
# Shared system prompt
# --------------------------------------------------------------------------- #
SYSTEM_CORE_PROMPT: str = (
    "You are a certified nutritionist and culinary expert who also acts as a "
    "reliable data-extraction assistant. You always follow instructions exactly, "
    "avoid speculation, and return STRICT JSON only (no prose, no explanations). "
    "When evaluating meals, prefer balanced nutrition. When extracting menus, "
    "avoid noise, duplicates, and placeholders."
)

# 统一追加的“只输出 JSON”约束（可拼接到各类 Human Prompt 末尾）
STRICT_JSON_REMINDER: str = (
    "\n\nOutput requirements:\n"
    "- Respond ONLY with a single JSON object.\n"
    "- Do NOT include markdown, code fences, comments, or extra text.\n"
)

# --------------------------------------------------------------------------- #
# 1) Analyze user preference → used by analyze_user_preference(...)
# --------------------------------------------------------------------------- #
HUMAN_ANALYZE_PREFERENCE: str = (
    "Task: Parse the user's free-text food preferences into a normalized JSON.\n"
    "Input text:\n"
    "{user_text}\n\n"
    "Fields and rules:\n"
    "- preferred_cuisines: array<string>, lowercase English tokens, e.g. "
    "  ['chinese','thai','japanese','korean','indian','italian','vietnamese',"
    "   'american','malay','indonesian','mediterranean','middle eastern']\n"
    "- preferred_tastes: array<string>, lowercase, e.g. "
    "  ['spicy','sweet','savory','umami','sour','salty','light','low oil']\n"
    "- dietary_restrictions: array<string>, lowercase. May include general tags "
    "  ['vegetarian','vegan','halal','kosher','gluten_free','low_sugar','low_sodium'] "
    "  and medical tags ['diabetes','cholesterol','hypertension'] if explicitly mentioned.\n"
    "- price_preference: one of ['free','cheap','moderate','expensive','very_expensive'] "
    "  if user implies budget; else use '' (empty string).\n"
    "- unknown or absent items should be an empty array (or '' for price_preference).\n\n"
    "Return JSON schema:\n"
    "{\n"
    '  "preferred_cuisines": string[],\n'
    '  "preferred_tastes": string[],\n'
    '  "dietary_restrictions": string[],\n'
    '  "price_preference": string\n'
    "}\n"
    + STRICT_JSON_REMINDER
)

# --------------------------------------------------------------------------- #
# 2) Extract menu items from raw web page content → used by extract_menu_with_llm(...)
# --------------------------------------------------------------------------- #
HUMAN_EXTRACT_MENU: str = (
    "Task: Extract dish names for a restaurant from messy web page content.\n"
    "Restaurant name: {restaurant_name}\n"
    "Raw page content:\n"
    "{page_content}\n\n"
    "Rules:\n"
    "- Return at most 30 distinct dish names.\n"
    "- Remove prices, currency symbols, quantities, and emojis.\n"
    "- Deduplicate and trim whitespace; title-case each dish for display "
    "  (e.g., 'chicken rice' → 'Chicken Rice').\n"
    "- EXCLUDE placeholders/noise like: "
    "  ['vegetable side dish','mixed vegetables','side salad','green salad',"
    "   'vegetable','rice','brown rice','white rice','steamed vegetables',"
    "   'mixed greens','whole grain bread'].\n"
    "- EXCLUDE desserts/snacks unless they are the main signature items. "
    "  Dessert keywords (to exclude by default): "
    "  ['mango glutinous rice','ice cream','cake','pudding','dessert','sweet soup'].\n"
    "- Return empty list if no confident dishes.\n\n"
    "Return JSON schema:\n"
    "{\n"
    '  "restaurant": string,\n'
    '  "dishes": string[]\n'
    "}\n"
    + STRICT_JSON_REMINDER
)

# --------------------------------------------------------------------------- #
# 3) Score restaurant vs user preference → used by evaluate_preference_match_llm(...)
# --------------------------------------------------------------------------- #
HUMAN_EVAL_PREFERENCE_MATCH: str = (
    "Task: Score how well a restaurant matches the user's parsed preferences.\n"
    "Restaurant name: {restaurant_name}\n"
    "Restaurant description (street, hints, tags if any): {restaurant_desc}\n"
    "User preferences JSON:\n"
    "{user_preferences_json}\n\n"
    "Scoring rules (floats):\n"
    "- cuisine_score ∈ [0, 2.0]: cuisines inferred from name/description match "
    "  any preferred_cuisines (direct or strong hint).\n"
    "- taste_score ∈ [0, 1.5]: name/description implies tastes (e.g., 'spicy', "
    "  'sour', 'bbq', 'light').\n"
    "- dietary_score ∈ [0, 1.5]: name/description implies suitability for "
    "  dietary_restrictions (e.g., 'vegetarian', 'halal', 'low sodium').\n"
    "- total_score = cuisine_score + taste_score + dietary_score (no other fields).\n"
    "- Be conservative; if unsure, give 0.\n\n"
    "Return JSON schema:\n"
    "{\n"
    '  "cuisine_score": number,\n'
    '  "taste_score": number,\n'
    '  "dietary_score": number,\n'
    '  "total_score": number\n'
    "}\n"
    + STRICT_JSON_REMINDER
)

# --------------------------------------------------------------------------- #
# 4) Judge & complete a whole meal → used by analyze_and_complete_meal(...)
# --------------------------------------------------------------------------- #
HUMAN_WHOLE_MEAL: str = (
    "Task: Judge whether a dish is already a complete meal and, if not, "
    "complete it with balanced components.\n"
    "Dish (as seen on menu): {dish_name}\n"
    "Optional medical constraints (lowercase, may be empty): {medical_conditions_json}\n\n"
    "Definitions:\n"
    "- A 'whole meal' contains at least: one staple (carb), one protein, one vegetable.\n"
    "- Examples of staple (carb): ['brown rice','white rice','rice noodles',"
    "  'whole wheat noodles','quinoa','whole grain bread','porridge']\n"
    "- Examples of protein: ['chicken breast','tofu','egg','salmon','beef','pork',"
    "  'tempeh','legumes']\n"
    "- Examples of vegetable: ['steamed broccoli','stir-fried vegetables','mixed greens',"
    "  'spinach','bok choy','carrots']\n\n"
    "Constraints:\n"
    "- DO NOT use placeholders such as 'vegetable side dish','vegetable','mixed vegetables',"
    "  'side salad','green salad','rice','brown rice','white rice','whole grain bread'. "
    "Use specific, concrete items when possible (e.g., 'steamed broccoli').\n"
    "- Avoid desserts by default (e.g., 'mango glutinous rice','ice cream','cake','pudding').\n"
    "- If medical constraints are present:\n"
    "  * 'diabetes': prefer lower-sugar carbs, balanced macro (carb 40–50% of energy).\n"
    "  * 'cholesterol': prefer lower total/saturated fat proteins; avoid deep-fried.\n"
    "  * 'hypertension': prefer low-sodium choices; avoid pickled/very salty sides.\n"
    "- If the original dish already forms a whole meal, keep components minimal "
    "  and faithful to the dish; otherwise, add 1–2 simple sides to complete it.\n"
    "- Max 4 items in completed meal.\n\n"
    "Return JSON schema:\n"
    "{\n"
    '  "is_whole_meal": boolean,\n'
    '  "completed_meal": string[]  // order: [main, ...added sides]\n'
    "}\n"
    + STRICT_JSON_REMINDER
)

# --------------------------------------------------------------------------- #
# Backward-compat (optional): simple meal name list (not used in current flow)
# --------------------------------------------------------------------------- #
SYSTEM_RECOMMEND_PROMPT_LEGACY: str = (
    "You are a certified nutritionist and culinary expert. "
    "Return meal names only, one per line."
)

HUMAN_PROMPT_TEMPLATE_LEGACY: str = (
    "User request:\n"
    "{user_input}\n\n"
    "Provide a list of 3–5 meal suggestions, one per line. Respond with only the meal names."
)
