# === llm_utils4.py ===
import re
import json
import os
from dotenv import load_dotenv
import boto3

load_dotenv()

def initialize_llm_model():
    print("Initializing Claude 3.5 Sonnet and Claude Instant from Amazon Bedrock...")
    client_sonnet = boto3.client(
        "bedrock-runtime",
        region_name=os.getenv("AWS_REGION"),
        aws_access_key_id=os.getenv("AWS_ACCESS_KEY_ID"),
        aws_secret_access_key=os.getenv("AWS_SECRET_ACCESS_KEY")
    )
    client_instant = client_sonnet  # 用同一个 client 调不同 modelId 即可
    return {
        "sonnet": client_sonnet,
        "instant": client_instant
    }


def analyze_user_preference(bedrock_clients, user_input_text):
    client = bedrock_clients["sonnet"]  # 显式使用 sonnet 模型
    prompt = f"""Please extract the user's food preference from the following input and return **only** a valid JSON object in this format:
{{
  "preferred_cuisines": [...],
  "preferred_tastes": [...],
  "dietary_restrictions": [...],
  "price_preference": "..."
}}

Do NOT include any explanation or surrounding text. Just output the JSON object.

User input: {user_input_text}
"""

    body = {
        "anthropic_version": "bedrock-2023-05-31",
        "max_tokens": 512,
        "top_k": 250,
        "temperature": 0.7,
        "top_p": 0.95,
        "stop_sequences": [],
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": prompt
                    }
                ]
            }
        ]
    }

    response = client.invoke_model(
        modelId="anthropic.claude-3-5-sonnet-20240620-v1:0",
        contentType="application/json",
        accept="application/json",
        body=json.dumps(body)
    )

    response_body = json.loads(response["body"].read())
    result_text = response_body["content"][0]["text"]
    print("Claude raw output >>>")
    print(result_text)

    try:
        json_matches = re.findall(r"\{[\s\S]*?\}", result_text)
        if json_matches:
            parsed = json.loads(json_matches[-1])
            print("✅ JSON parsing successful: ", parsed)
            return parsed
        else:
            raise ValueError("No JSON found")
    except Exception as e:
        print("⚠️ Unable to parse JSON. Returning fallback.")
        return {
            "preferred_cuisines": [],
            "preferred_tastes": [],
            "dietary_restrictions": [],
            "price_preference": None
        }

def extract_menu_with_llm(bedrock_clients, web_text, restaurant_name="Unknown"):
    client = bedrock_clients["instant"]
    prompt = f"""You are a helpful assistant. Please extract a clean list of dish names from the following website text related to a restaurant menu.

Restaurant: {restaurant_name}

Extract only the names of the dishes, without prices or descriptions.
Only return dish names in **English**. Translate non-English names into English if necessary.
Output a valid JSON array of strings like:

["Dish 1", "Dish 2", "Dish 3", ...]

Do NOT include explanations or surrounding text.

Website Content:
---
{web_text[:2000]}
---
"""
    body = {
        "anthropic_version": "bedrock-2023-05-31",
        "max_tokens": 512,
        "temperature": 0.3,
        "top_k": 100,
        "top_p": 0.9,
        "stop_sequences": [],
        "messages": [
            {
                "role": "user",
                "content": [{"type": "text", "text": prompt}]
            }
        ]
    }

    response = client.invoke_model(
        modelId="anthropic.claude-instant-v1",
        contentType="application/json",
        accept="application/json",
        body=json.dumps(body)
    )

    result = json.loads(response["body"].read())
    output_text = result["content"][0]["text"]
    try:
        menu_items = json.loads(output_text)
        if isinstance(menu_items, list):
            return [item.strip() for item in menu_items if isinstance(item, str)]
    except Exception as e:
        print(f"⚠️ Failed to parse LLM menu output: {e}")
        return []

    return []

def evaluate_preference_match_llm(llm_clients, restaurant_name, description, user_preferences):
    client = llm_clients["instant"]  # ✅ 使用 Claude Instant

    prompt = f"""You are a helpful assistant.

A user has the following food preferences:

Cuisines: {json.dumps(user_preferences.get("preferred_cuisines", []))}
Tastes: {json.dumps(user_preferences.get("preferred_tastes", []))}
Dietary Restrictions: {json.dumps(user_preferences.get("dietary_restrictions", []))}

Evaluate this restaurant based on how well it matches each preference:

Restaurant Name: {restaurant_name}
Description: {description}

Output ONLY the following JSON format:
{{
  "cuisine_score": float (0 to 2),
  "taste_score": float (0 to 1.5),
  "dietary_score": float (0 to 1.5)
}}
"""

    body = {
        "anthropic_version": "bedrock-2023-05-31",
        "max_tokens": 256,
        "temperature": 0.3,
        "messages": [
            {"role": "user", "content": [{"type": "text", "text": prompt}]}
        ]
    }

    response = client.invoke_model(
        modelId="anthropic.claude-instant-v1",
        contentType="application/json",
        accept="application/json",
        body=json.dumps(body)
    )

    result_text = json.loads(response["body"].read())["content"][0]["text"]
    print(f"🎯 LLM Preference Match Output:\n{result_text}")

    try:
        match = re.search(r"\{[\s\S]*?\}", result_text)
        return json.loads(match.group(0)) if match else {"cuisine_score": 0, "taste_score": 0, "dietary_score": 0}
    except Exception as e:
        print(f"⚠️ Failed to parse preference score JSON: {e}")
        return {"cuisine_score": 0, "taste_score": 0, "dietary_score": 0}


def analyze_and_complete_meal(llm_clients, dish_name):
    client = llm_clients["instant"]

    prompt = f"""You are a nutrition expert.

Determine if the following dish represents a complete meal. 
If not, suggest additional items to make it a nutritionally complete meal (e.g., include a main dish, carbs, vegetables).

Respond ONLY in the following JSON format:
{{
  "is_whole_meal": true/false,
  "completed_meal": ["dish1", "dish2", ...]
}}

Dish: {dish_name}
"""

    body = {
        "anthropic_version": "bedrock-2023-05-31",
        "max_tokens": 512,
        "temperature": 0.5,
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": prompt
                    }
                ]
            }
        ]
    }

    try:
        response = client.invoke_model(
            modelId="anthropic.claude-instant-v1",
            contentType="application/json",
            accept="application/json",
            body=json.dumps(body)
        )

        result_text = json.loads(response["body"].read())["content"][0]["text"].strip()
        print("Claude raw output >>>")
        print(result_text)

        meal_info = json.loads(result_text)
        print("✅ JSON parsing successful:", meal_info)

        meal_info.setdefault("is_whole_meal", False)
        meal_info.setdefault("completed_meal", [])
        if not isinstance(meal_info["completed_meal"], list):
            print("⚠️ LLM returned invalid completed_meal structure! Resetting to empty list.")
            meal_info["completed_meal"] = []

        return meal_info

    except Exception as e:
        print(f"❌ Failed to parse or invoke Claude: {e}")
        return {
            "is_whole_meal": False,
            "completed_meal": []
        }




