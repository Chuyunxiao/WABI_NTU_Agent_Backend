# === LinkTheGoogleMap8_5.py ===
# Google Map，AWS LLM，健康评判，菜品搜索：Tavily，换营养数据及来源，加速搜索，
# 餐厅和菜品信息缓存（db版），加入the whole meal判定，按照比例调整nutrition of whole meal
# 多种医疗情况判断
import requests
import json
from math import radians, sin, cos, sqrt, atan2
import os
import pandas as pd
import re
import time
import googlemaps
from dotenv import load_dotenv
from bs4 import BeautifulSoup
from difflib import SequenceMatcher
from rapidfuzz import fuzz, process
from hashlib import md5
import hashlib
from langgraph_app.agents.food_recommendation.llm_utils4 import (
    initialize_llm_model, analyze_user_preference,
    extract_menu_with_llm, evaluate_preference_match_llm,
    analyze_and_complete_meal
)
from langgraph_app.agents.food_recommendation.db_cache4 import (
    init_db,
    load_menu_from_db, save_menu_to_db,
    load_nutrition_from_db, save_nutrition_to_db,
    load_preference_score_from_db, save_preference_score_to_db
)


load_dotenv()


gmaps = googlemaps.Client(key=os.getenv("GOOGLE_API_KEY"))


def calculate_distance(lat1, lon1, lat2, lon2):
    R = 6371000

    phi1 = radians(lat1)
    phi2 = radians(lat2)
    delta_phi = radians(lat2 - lat1)
    delta_lambda = radians(lon2 - lon1)

    a = sin(delta_phi / 2) ** 2 + cos(phi1) * cos(phi2) * sin(delta_lambda / 2) ** 2
    c = 2 * atan2(sqrt(a), sqrt(1 - a))

    return R * c




def parse_restaurant_coordinates(restaurant):
    try:
        if 'LatLng' in restaurant:
            lat, lng = restaurant['LatLng'].split(',')
            return float(lat), float(lng)
        elif 'LATITUDE' in restaurant and 'LONGITUDE' in restaurant:
            return float(restaurant['LATITUDE']), float(restaurant['LONGITUDE'])
    except Exception as e:
        print(f"解析餐厅坐标时出错: {str(e)}")
    return None, None


def match_restaurants_with_preferences(restaurants, user_preferences):
    matched_restaurants = []

    preferred_cuisines = user_preferences.get("preferred_cuisines", [])
    dietary_restrictions = user_preferences.get("dietary_restrictions", [])

    cuisine_keywords = {
        "中餐": ["chinese", "china", "中餐", "中国", "中式"],
        "西餐": ["western", "欧式", "西式"],
        "日料": ["japanese", "japan", "日本", "寿司", "刺身"],
        "韩餐": ["korean", "korea", "韩国", "韩式"],
        "印度餐": ["indian", "india", "印度", "咖喱"],
        "泰餐": ["thai", "thailand", "泰国", "泰式"],
        "越南餐": ["vietnamese", "vietnam", "越南"],
        "意大利餐": ["italian", "italy", "意大利", "披萨", "意面"],
        "美式餐厅": ["american", "usa", "美国", "汉堡"],
        "辣味": ["spicy", "hot", "辣"],
        "清淡": ["light", "mild", "healthy", "清淡"],
        "素食": ["vegetarian", "vegan", "veggie", "素食"],
    }

    for restaurant in restaurants:
        match_score = 0
        name = restaurant.get('NAME', restaurant.get('ADDRESSNAME', ''))
        description = restaurant.get('DESCRIPTION', restaurant.get('ADDRESSSTREETNAME', ''))
        hyperlink = restaurant.get('HYPERLINK', '')

        restaurant_info = (name + ' ' + description + ' ' + hyperlink).lower()

        for cuisine in preferred_cuisines:
            keywords = cuisine_keywords.get(cuisine, [cuisine.lower()])
            for keyword in keywords:
                if keyword.lower() in restaurant_info:
                    match_score += 3
                    break

        for restriction in dietary_restrictions:
            keywords = cuisine_keywords.get(restriction, [restriction.lower()])
            for keyword in keywords:
                if keyword.lower() in restaurant_info:
                    match_score += 2
                    break

        if match_score > 0:
            restaurant['preference_score'] = match_score
            matched_restaurants.append(restaurant)

    return matched_restaurants


def rank_restaurants(nearby_restaurants, preference_matched_restaurants, user_preferences=None):
    restaurant_scores = {}

    user_price_pref = ""
    if user_preferences:
        user_price_pref = user_preferences.get("price_preference", "").strip().lower()

    for restaurant in nearby_restaurants:
        restaurant_id = restaurant.get('NAME', restaurant.get('ADDRESSNAME', f"id_{hash(json.dumps(restaurant))}"))
        distance = restaurant.get('distance', 5000)
        distance_score = max(0, 10 - (distance / 500))

        if restaurant.get('data_source') == 'healthier_dining':
            source_score = 2
        elif restaurant.get('data_source') == 'hawker_centres':
            source_score = 1
        elif 'rating' in restaurant:
            google_rating = safe_float(restaurant.get('rating', 0))
            source_score = (google_rating / 5) * 2
        else:
            source_score = 0

        price_level = restaurant.get("price_level")
        price_score = 0
        if price_level is not None and isinstance(price_level, int):
            price_map = {
                "cheap": [0, 1],
                "moderate": [2],
                "expensive": [3],
                "very_expensive": [4]
            }
            for label, levels in price_map.items():
                if user_price_pref == label and price_level in levels:
                    price_score = 2
                    break
                elif user_price_pref and price_level in levels:
                    price_score = 1

        total = distance_score + source_score + price_score

        restaurant_scores[restaurant_id] = {
            'total_score': total,
            'distance_score': distance_score,
            'source_score': source_score,
            'price_score': price_score,
            'preference_score': 0,
            'cuisine_score': 0,
            'taste_score': 0,
            'dietary_score': 0,
            'restaurant': restaurant
        }

    for restaurant in preference_matched_restaurants:
        restaurant_id = restaurant.get('NAME', restaurant.get('ADDRESSNAME', f"id_{hash(json.dumps(restaurant))}"))
        if restaurant_id in restaurant_scores:
            scores = restaurant_scores[restaurant_id]

            preference_score = restaurant.get('preference_score', 0)
            cuisine_score = restaurant.get('cuisine_score', 0)
            taste_score = restaurant.get('taste_score', 0)
            dietary_score = restaurant.get('dietary_score', 0)

            scores['preference_score'] = preference_score
            scores['cuisine_score'] = cuisine_score
            scores['taste_score'] = taste_score
            scores['dietary_score'] = dietary_score

            scores['total_score'] += preference_score

    ranked_restaurants = list(restaurant_scores.values())
    ranked_restaurants.sort(key=lambda x: x['total_score'], reverse=True)

    return ranked_restaurants



def enhanced_output_to_console_and_file(recommended_restaurants, location, radius, user_preference_text, user_preferences):
    output_lines = []

    output_lines.append(f"Search Address: {location['address']}")
    output_lines.append(f"Coordinates: Latitude {location['latitude']}, Longitude {location['longitude']}")
    output_lines.append(f"Search Radius: {radius} meters")
    output_lines.append(f"User Preference: {user_preference_text}\n")

    if recommended_restaurants:
        output_lines.append(
            f"Based on your preferences, here are {len(recommended_restaurants)} recommended restaurants:\n")
        for i, rest_data in enumerate(recommended_restaurants, 1):
            rest = rest_data['restaurant']

            name = rest.get('NAME', rest.get('ADDRESSNAME', 'Unknown name'))
            description = rest.get('DESCRIPTION', rest.get('ADDRESSSTREETNAME', 'Unknown address'))
            data_source = rest.get('data_source', 'Unknown Source')
            hygiene_grade = rest.get('hygiene_grade', 'Unknown level')
            postal_code = extract_postal_code(rest)

            preference_score = rest_data.get("preference_score", 0)
            price_score = rest_data.get("price_score", 0)

            rest_data['total_score'] += preference_score

            price_map_text = ["Free", "Cheap", "Moderate", "Expensive", "Very Expensive"]
            price_level = rest.get("price_level")
            price_text = price_map_text[price_level] if isinstance(price_level, int) and 0 <= price_level <= 4 else "Unknown"

            entry = [
                f"{i}. {name}",
                f"   Address: {description}",
                f"   Postal Code: {postal_code}",
                f"   Distance: {rest['distance']:.1f} meters",
                f"   Source: {data_source}",
                f"   Google Rating: {rest.get('google_rating', 'N/A')}",
                f"   Price Level: {price_text}",
                f"   Menu Source: Tavily 🌐",
                f"   Total Score: {rest_data['total_score']:.1f} "
                f"(Distance: {rest_data['distance_score']:.1f}, Source: {rest_data['source_score']}, "
                f"Preference Match: {preference_score:.1f} = Cuisine {rest.get('cuisine_score', 0):.1f} + "
                f"Taste {rest.get('taste_score', 0):.1f} + Dietary {rest.get('dietary_score', 0):.1f}, "
                f"Price Match: {price_score:.1f})"
            ]

            output_lines.extend(entry)

            output_lines.append("   Tavily Menu Items:")
            for dish in rest_data.get("menu_tavily", [])[:5]:
                output_lines.append(f"     - {dish}")

            if "matched_dish_details" in rest_data and rest_data["matched_dish_details"]:
                output_lines.append("   Nutritional Information for Dishes:")

                sorted_nutrition = rest_data["matched_dish_details"]

                for d in sorted_nutrition:
                    output_lines.append(
                        f"      - {d['dish']} ≈ {d['matched_food']} ({d['similarity'] * 100:.0f}% match)")
                    output_lines.append(
                        f"        Calories: {d['energy_kcal']} kcal, Protein: {d['protein_g']} g, "
                        f"Carbs: {d['carb_g']} g, Fat: {d['fat_g']} g")
                    health_flag = "✅ Healthy" if d.get("is_healthy") else "⚠️ Not Healthy"
                    output_lines.append(f"        → Health Assessment: {health_flag}")

                    if not d.get("is_healthy") and d.get("unhealthy_reasons"):
                        output_lines.append("        ✖ Reasons:")
                        for reason in d["unhealthy_reasons"]:
                            output_lines.append(f"           - {reason}")

            if i < len(recommended_restaurants):
                output_lines.append("")
    else:
        output_lines.append("No restaurants matched your preferences.")

    with open("recommended_restaurants.txt", "w", encoding="utf-8") as f:
        for line in output_lines:
            f.write(line + "\n")

    for line in output_lines:
        print(line)



def extract_postal_code(restaurant):
    for key in ["POSTAL", "postal", "ADDRESSPOSTALCODE", "AddressPostalCode"]:
        if key in restaurant and restaurant[key]:
            code = str(restaurant[key]).strip()
            if code.isdigit() and len(code) == 6:
                return code

    possible_text_fields = ["DESCRIPTION", "ADDRESS", "ADDRESSSTREETNAME"]
    for field in possible_text_fields:
        if field in restaurant and restaurant[field]:
            match = re.search(r"\b(\d{6})\b", str(restaurant[field]))
            if match:
                return match.group(1)

    return "Unknown"

def geocode_address_google(address):
    geocode_result = gmaps.geocode(address)
    if geocode_result:
        loc = geocode_result[0]
        return {
            'latitude': loc['geometry']['location']['lat'],
            'longitude': loc['geometry']['location']['lng'],
            'address': loc['formatted_address']
        }
    else:
        raise ValueError("Address not found via Google Maps.")

def geocode_with_places_api(query):
    api_key = os.getenv("GOOGLE_API_KEY")
    url = "https://maps.googleapis.com/maps/api/place/textsearch/json"
    params = {
        "query": query,
        "key": api_key
    }

    response = requests.get(url, params=params)
    if response.status_code == 200:
        data = response.json()
        if data['status'] == "OK":
            result = data['results'][0]
            location = result['geometry']['location']
            return {
                'latitude': location['lat'],
                'longitude': location['lng'],
                'address': result['formatted_address']
            }
        else:
            raise ValueError(f"Places API error: {data['status']}")
    else:
        raise ConnectionError(f"Request failed with status: {response.status_code}")

def get_place_details(name_or_address, location, radius=500):
    api_key = os.getenv("GOOGLE_API_KEY")

    search_url = "https://maps.googleapis.com/maps/api/place/textsearch/json"
    search_params = {
        "query": name_or_address,
        "location": f"{location['latitude']},{location['longitude']}",
        "radius": radius,
        "key": api_key
    }
    resp = requests.get(search_url, params=search_params).json()
    if resp["status"] != "OK":
        return None

    place = resp["results"][0]
    place_id = place["place_id"]

    details_url = "https://maps.googleapis.com/maps/api/place/details/json"
    details_params = {
        "place_id": place_id,
        "fields": "name,formatted_address,website,url,types,photos",
        "key": api_key
    }
    detail_resp = requests.get(details_url, params=details_params).json()
    if detail_resp["status"] != "OK":
        return None

    return detail_resp["result"]


def extract_menu_from_website(url):
    try:
        resp = requests.get(url, timeout=5)
        if resp.status_code != 200:
            return []

        soup = BeautifulSoup(resp.text, "html.parser")

        keywords = ["menu", "dish", "item"]
        text_items = soup.find_all(text=True)

        possible_dishes = []
        for text in text_items:
            if any(kw in text.lower() for kw in keywords):
                possible_dishes.append(text.strip())

        clean = list(set([t for t in possible_dishes if len(t) <= 40]))
        return clean

    except Exception as e:
        print(f"Error extracting menu: {e}")
        return []

def safe_float(val):
    try:
        original_val = val
        if isinstance(val, str):
            val = val.strip().replace(",", "")
            if val.lower() in ["", "n/a", "na", "--"]:
                print(f"⚠️ safe_float skipped invalid: {original_val}")
                return 0.0
        result = float(val)
        return result
    except (ValueError, TypeError):
        print(f"❌ safe_float failed on: {val}")
        return 0.0


def is_healthy_dish(dish_info, calorie_requirement, medical_condition=None):
    try:
        reasons = []

        if medical_condition is None:
            conditions = []
        elif isinstance(medical_condition, str):
            conditions = [medical_condition.lower()]
        elif isinstance(medical_condition, list):
            conditions = [c.lower() for c in medical_condition]
        else:
            return False, ["Invalid medical_condition type"]

        cal = safe_float(dish_info.get("energy_kcal"))
        fat = safe_float(dish_info.get("fat_g"))
        sugar = safe_float(dish_info.get("sugar_g"))
        sodium = safe_float(dish_info.get("sodium_mg"))
        protein = safe_float(dish_info.get("protein_g"))
        carb = safe_float(dish_info.get("carb_g"))

        fat_100g = safe_float(dish_info.get("fat_100g"))
        sat_fat_100g = safe_float(dish_info.get("sat_fat_100g"))
        sugar_100g = safe_float(dish_info.get("sugar_100g"))

        total_kcal = 4 * carb + 4 * protein + 9 * fat
        if total_kcal == 0:
            return False, ["Macronutrient energy total is zero"]

        if calorie_requirement <= 1200:
            if cal >= 400:
                reasons.append("Calories exceed 400 kcal limit (for low requirement)")
        else:
            if cal >= 500:
                reasons.append("Calories exceed 500 kcal limit")

        if conditions:
            p_carb = 4 * carb / total_kcal
            p_prot = 4 * protein / total_kcal
            p_fat = 9 * fat / total_kcal

            for cond in conditions:
                if cond == "diabetes":
                    if not (0.40 <= p_carb <= 0.50):
                        reasons.append(f"Carbohydrate ratio {p_carb:.1%} not in 40%-50% range")
                    if sugar_100g > 22.5:
                        reasons.append("Sugar exceeds 22.5g per 100g")

                elif cond == "cholesterol":
                    if fat_100g > 17.5:
                        reasons.append("Fat exceeds 17.5g per 100g")
                    if sat_fat_100g > 5:
                        reasons.append("Saturated fat exceeds 5g per 100g")
                    if not (0.20 <= p_fat <= 0.30):
                        reasons.append(f"Fat ratio {p_fat:.1%} not in 20%-30% range")

                elif cond == "hypertension":
                    if sodium > 600:
                        reasons.append("Sodium exceeds 600mg")

        return len(reasons) == 0, reasons

    except Exception:
        return False, ["Error evaluating health status"]


def enhance_restaurants_with_google_rating(restaurants, location, radius=500):
    api_key = os.getenv("GOOGLE_API_KEY")

    for restaurant in restaurants:
        name = restaurant.get("NAME", restaurant.get("ADDRESSNAME", ""))
        lat, lng = parse_restaurant_coordinates(restaurant)
        if lat is None or lng is None:
            restaurant["google_rating"] = "N/A"
            restaurant["price_level"] = None
            continue

        try:
            url = "https://maps.googleapis.com/maps/api/place/nearbysearch/json"
            params = {
                "location": f"{lat},{lng}",
                "radius": radius,
                "keyword": name,
                "key": api_key
            }
            resp = requests.get(url, params=params).json()
            if resp.get("status") == "OK" and resp["results"]:
                result = resp["results"][0]
                restaurant["google_rating"] = result.get("rating", "N/A")

                restaurant["price_level"] = result.get("price_level", None)
            else:
                restaurant["google_rating"] = "N/A"
                restaurant["price_level"] = None
        except Exception as e:
            print(f"Error fetching rating for {name}: {e}")
            restaurant["google_rating"] = "N/A"
            restaurant["price_level"] = None

    return restaurants

def get_nearby_google_restaurants(location, radius=1000, keyword="restaurant"):
    api_key = os.getenv("GOOGLE_API_KEY")
    url = "https://maps.googleapis.com/maps/api/place/nearbysearch/json"
    params = {
        "location": f"{location['latitude']},{location['longitude']}",
        "radius": radius,
        "type": "restaurant",
        "keyword": keyword,
        "key": api_key
    }

    try:
        response = requests.get(url, params=params).json()
        if response.get("status") == "OK":
            results = response.get("results", [])
            for r in results:
                r["NAME"] = r.get("name", "")
                r["DESCRIPTION"] = r.get("vicinity", "")
                r["LatLng"] = f"{r['geometry']['location']['lat']},{r['geometry']['location']['lng']}"
                r["data_source"] = "google_map"
            return results
        else:
            print(f"❌ Google Places API Error: {response.get('status')}")
            return []
    except Exception as e:
        print(f"❌ Exception while calling Google Places API: {e}")
        return []

def search_menu_pages_with_tavily(restaurant_name, location_text=None, api_key=None, max_results=5):
    if api_key is None:
        raise ValueError("Please provide Tavily API Key")

    from tavily import TavilyClient

    client = TavilyClient(api_key=api_key)

    query = f"{restaurant_name} Singapore menu with prices"
    if location_text:
        query += f" near {location_text}"

    print(f"\n🔍 [Tavily] Searching: {query}")
    try:
        response = client.search(query=query, search_depth="advanced", include_raw_content=True, max_results=max_results)
        results = response.get("results", [])
        pages = []

        for idx, result in enumerate(results):
            title = result.get("title", "")
            url = result.get("url", "")
            content = result.get("content", "")
            if content:
                print(f"\n📄 Result {idx + 1}: {title}")
                print(f"🔗 URL: {url}")
                print(f"📝 Content Preview: {content[:300]}...\n")
                pages.append({"title": title, "url": url, "content": content})

        return pages

    except Exception as e:
        print(f"❌ Tavily API error: {e}")
        return []

def extract_menus_from_pages(pages, llm_model, restaurant_name):
    all_dishes = []

    for idx, page in enumerate(pages):
        content = page["content"]
        try:
            dishes = extract_menu_with_llm(llm_model, content, restaurant_name)
            if dishes:
                print(f"✅ Page {idx + 1}: Extracted {len(dishes)} dishes")
                all_dishes.extend(dishes)
            else:
                print(f"⚠️ Page {idx + 1}: No valid dishes found")

        except Exception as e:
            print(f"❌ LLM extraction failed: {e}")

    cleaned = list(set([re.sub(r"\s+", " ", d).strip().capitalize() for d in all_dishes]))
    cleaned = sorted(cleaned)[:10]
    print(f"\n🍽️ Final extracted menu: {cleaned}")
    return cleaned

def compute_preference_score(restaurant, user_preferences):
    name = restaurant.get("name", "").lower()
    score = 0

    def match_score(keyword):
        return SequenceMatcher(None, keyword.lower(), name).ratio()

    for cuisine in user_preferences.get("preferred_cuisines", []):
        ratio = match_score(cuisine)
        if ratio >= 0.8:
            score += 2
        elif ratio >= 0.6:
            score += 1

    for taste in user_preferences.get("preferred_tastes", []):
        ratio = match_score(taste)
        if ratio >= 0.8:
            score += 1.5
        elif ratio >= 0.6:
            score += 0.5

    for dietary in user_preferences.get("dietary_restrictions", []):
        ratio = match_score(dietary)
        if ratio >= 0.8:
            score += 1
        elif ratio >= 0.6:
            score += 0.5

    return round(score, 2)


def get_or_extract_menu(restaurant_name, location_text, api_key, llm_model, max_pages=5, max_retries=3, cooldown=5):
    cache_key = f"{restaurant_name.strip().lower()}_{location_text.strip().lower()}"

    cached_dishes = load_menu_from_db(cache_key, ttl_minutes=1440)
    if cached_dishes:
        print(f"📦 Loaded cached menu for {restaurant_name}")
        return cached_dishes

    try:
        pages = search_menu_pages_with_tavily(restaurant_name, location_text, api_key, max_results=max_pages)
        for attempt in range(max_retries):
            try:
                dishes = extract_menus_from_pages(pages, llm_model, restaurant_name)
                cleaned = [d.strip() for d in dishes if isinstance(d, str) and len(d.strip()) > 0]
                if cleaned:
                    save_menu_to_db(cache_key, cleaned)
                    print(f"📝 Cached menu for {restaurant_name}")
                else:
                    print(f"⚠️ No menu extracted, not caching {restaurant_name}")
                return cleaned
            except Exception as e:
                if "ThrottlingException" in str(e) and attempt < max_retries - 1:
                    print(f"⚠️ LLM throttled. Retrying in {cooldown} sec... (Attempt {attempt + 1})")
                    time.sleep(cooldown)
                else:
                    raise
    except Exception as e:
        print(f"❌ Menu extraction failed for {restaurant_name}: {e}")
        return []


def get_preference_score_llm_cached(restaurant, user_preferences, llm_clients):
    name = restaurant.get("NAME", restaurant.get("name", "")).strip()
    desc = restaurant.get("DESCRIPTION", restaurant.get("vicinity", "")).strip()

    pref_str = json.dumps(user_preferences, sort_keys=True)
    cache_key = f"{name}|{md5(pref_str.encode()).hexdigest()}"

    cached = load_preference_score_from_db(cache_key)
    if cached:
        print(f"📦 Loaded preference score from db for: {name}")
        return cached

    result = evaluate_preference_match_llm(llm_clients, name, desc, user_preferences)

    result["cuisine_score"] = round(result.get("cuisine_score", 0.0), 2)
    result["taste_score"] = round(result.get("taste_score", 0.0), 2)
    result["dietary_score"] = round(result.get("dietary_score", 0.0), 2)
    result["total_score"] = round(
        result["cuisine_score"] + result["taste_score"] + result["dietary_score"], 2
    )

    save_preference_score_to_db(cache_key, result)

    return result


def match_whole_meal_nutrition_for_recommendations(top_restaurants, nutrition_df, llm_clients, threshold=0.75, calorie_requirement=1400, medical_condition=None):
    print("\n=== 🧪 Pre-check: Keys in each top_restaurant['restaurant'] ===")
    for item in top_restaurants:
        name = item["restaurant"].get("NAME", "Unknown")
        keys = list(item["restaurant"].keys())
        print(f"🍽️ Restaurant '{name}' has keys: {keys}")

    matched_results = []

    candidate_texts = []
    row_lookup = {}
    for _, row in nutrition_df.iterrows():
        food_name = str(row.get("Food Name", "")).strip()
        alias = str(row.get("Alias", "")).strip()
        candidates = [food_name] + [a.strip() for a in alias.split(",") if a.strip()]
        for name in candidates:
            key = name.lower()
            candidate_texts.append(key)
            row_lookup[key] = row

    for item in top_restaurants:
        restaurant = item["restaurant"]
        raw_dishes = restaurant.get("menu_tavily", [])

        print(f"\n📜 Raw dishes from {restaurant.get('NAME', 'Unknown')}: {raw_dishes}")

        item["matched_dish_details"] = []
        item["completed_meal_list_grouped"] = []

        if not raw_dishes:
            matched_results.append(item)
            continue

        matched_dishes_all = []
        for dish in raw_dishes:
            print(f"\n🍽️ Processing: {dish}")
            meal_result = analyze_and_complete_meal(llm_clients, dish)

            if not isinstance(meal_result, dict) or "completed_meal" not in meal_result:
                print(f"⚠️ Invalid result from LLM for {dish}, skipping.")
                continue

            print(f"🔬 Raw analyze result for {dish}: {meal_result}")

            completed_meal = meal_result["completed_meal"]
            is_whole_meal = meal_result["is_whole_meal"]

            print(f"🧠 LLM Analysis: {dish} → is_whole_meal={is_whole_meal}, completed_meal={completed_meal}")
            if is_whole_meal:
                print(f"✅ '{dish}' is already a whole meal.")
            else:
                print(f"🔧 '{dish}' is NOT a whole meal. Supplemented with: {completed_meal}")


            cache_key = (
                dish.strip().lower() if is_whole_meal
                else hashlib.md5(json.dumps(completed_meal, sort_keys=True).encode()).hexdigest()
            )
            print(f"💾 Cache key: {cache_key}")

            cached = load_nutrition_from_db(cache_key)
            if cached:
                print(f"📦 Loaded nutrition from cache for dish: {dish}")

                is_healthy, reasons = is_healthy_dish(
                    {
                        "energy_kcal": cached["energy_kcal"],
                        "protein_g": cached["protein_g"],
                        "fat_g": cached["fat_g"],
                        "carb_g": cached["carb_g"],
                        "sugar_g": cached["sugar_g"],
                        "sodium_mg": cached["sodium_mg"],
                        "fat_100g": cached["fat_per_100g"],
                        "sat_fat_100g": cached["sat_fat_per_100g"],
                        "sugar_100g": cached["sugar_per_100g"]
                    },
                    calorie_requirement,
                    medical_condition=medical_condition
                )

                cached["is_healthy"] = is_healthy
                cached["unhealthy_reasons"] = reasons

                matched_dishes_all.append(cached)
                item["completed_meal_list_grouped"].append(cached.get("dish_list", completed_meal))
                continue

            matched_dishes = []
            total_energy = total_protein = total_fat = total_carb = total_sugar = total_sodium = total_fiber = 0


            fat_weighted_sum = 0
            sat_fat_weighted_sum = 0
            sugar_weighted_sum = 0
            total_serving_weight = 0

            for subdish in completed_meal:
                query = subdish.lower()

                best_match_text, best_score, _ = process.extractOne(query, candidate_texts, scorer=fuzz.ratio)
                similarity = best_score / 100

                print(f"🔍 Matching '{subdish}' → '{best_match_text}' with score {similarity:.2f}")
                if similarity < threshold:
                    print(f"⚠️ Below threshold ({threshold}) → skipping")
                    continue

                row = row_lookup[best_match_text]

                energy = safe_float(row.get("Energy (kcal)/ portion"))
                protein = safe_float(row.get("Protein (g)/ portion"))
                fat = safe_float(row.get("Fat (g)/ portion"))
                carb = safe_float(row.get("Carbohydrate (g)/ portion"))
                sugar = safe_float(row.get("Sugar (g)/ portion"))
                sodium = safe_float(row.get("Sodium (mg)/ portion"))
                fiber = safe_float(row.get("Dietary Fibre (g)/ portion"))
                fat_100g = safe_float(row.get("Fat (g)/ 100g or ml"))
                sat_fat_100g = safe_float(row.get("Saturated Fat (g)/ 100g or ml"))
                sugar_100g = safe_float(row.get("Sugar (g)/ 100g or ml"))
                serving_weight = safe_float(row.get("Weight of 1 portion (g)", 0))

                matched_dishes.append({
                    "dish": subdish,
                    "dish_list": completed_meal,
                    "matched_food": row.get("Food Name", ""),
                    "similarity": similarity,
                    "energy_kcal": energy,
                    "protein_g": protein,
                    "carb_g": carb,
                    "fat_g": fat,
                    "sugar_g": sugar,
                    "sodium_mg": sodium,
                    "fiber_g": fiber,
                    "serving_info": row.get("Weight of 1 portion (g)", "N/A"),
                    "description": row.get("Description of food", ""),
                    "fat_per_100g": fat_100g,
                    "sat_fat_per_100g": sat_fat_100g,
                    "sugar_per_100g": sugar_100g,
                })

                total_energy += energy
                total_protein += protein
                total_fat += fat
                total_carb += carb
                total_sugar += sugar
                total_sodium += sodium
                total_fiber += fiber

                if fat_100g > 0 or sat_fat_100g > 0 or sugar_100g > 0:
                    fat_weighted_sum += fat_100g * serving_weight
                    sat_fat_weighted_sum += sat_fat_100g * serving_weight
                    sugar_weighted_sum += sugar_100g * serving_weight
                    total_serving_weight += serving_weight

            print(f"🍲 Matched dishes for meal '{dish}': {len(matched_dishes)}")

            main_dish_matched = any(
                sub["dish"].strip().lower() == dish.strip().lower()
                for sub in matched_dishes
            )

            if not main_dish_matched:
                print(f"❌ Skipping meal because main dish '{dish}' not matched in nutrition.")
                continue

            if not matched_dishes:
                print(f"⚠️ No nutrition matched for completed meal: {completed_meal}")

                db_meal_info = {
                    "dish": dish,
                    "dish_list": completed_meal,
                    "matched_food": "",
                    "similarity": 0.0,
                    "energy_kcal": 0,
                    "protein_g": 0,
                    "carb_g": 0,
                    "fat_g": 0,
                    "sugar_g": 0,
                    "sodium_mg": 0,
                    "fiber_g": 0,
                    "serving_info": "N/A",
                    "description": "No matched nutrition info.",
                    "source": "meal",
                    "fat_per_100g": 0,
                    "sat_fat_per_100g": 0,
                    "sugar_per_100g": 0
                }
                save_nutrition_to_db(cache_key, db_meal_info)

                db_meal_info["is_healthy"] = False
                db_meal_info["unhealthy_reasons"] = ["No nutrition matched"]

                matched_dishes_all.append(db_meal_info)
                continue

            avg_fat_100g = fat_weighted_sum / total_serving_weight if total_serving_weight > 0 else 0
            avg_sat_fat_100g = sat_fat_weighted_sum / total_serving_weight if total_serving_weight > 0 else 0
            avg_sugar_100g = sugar_weighted_sum / total_serving_weight if total_serving_weight > 0 else 0

            is_healthy, reasons = is_healthy_dish({
                "energy_kcal": total_energy,
                "protein_g": total_protein,
                "fat_g": total_fat,
                "carb_g": total_carb,
                "sugar_g": total_sugar,
                "sodium_mg": total_sodium,
                "fat_100g": avg_fat_100g,
                "sat_fat_100g": avg_sat_fat_100g,
                "sugar_100g": avg_sugar_100g
            }, calorie_requirement, medical_condition=medical_condition)

            db_meal_info = {
                "dish": dish,
                "dish_list": completed_meal,
                "matched_food": "meal_total" if not is_whole_meal else matched_dishes[0]["matched_food"],
                "similarity": 1.0,
                "energy_kcal": total_energy,
                "protein_g": total_protein,
                "carb_g": total_carb,
                "fat_g": total_fat,
                "sugar_g": total_sugar,
                "sodium_mg": total_sodium,
                "fiber_g": total_fiber,
                "serving_info": "aggregated" if not is_whole_meal else matched_dishes[0]["serving_info"],
                "description": "Aggregated nutrition from full meal" if not is_whole_meal else matched_dishes[0][
                    "description"],
                "source": "meal",
                "fat_per_100g": avg_fat_100g,
                "sat_fat_per_100g": avg_sat_fat_100g,
                "sugar_per_100g": avg_sugar_100g
            }
            save_nutrition_to_db(cache_key, db_meal_info)
            print(f"✅ Saved nutrition to DB for dish: {dish}")

            db_meal_info["is_healthy"] = is_healthy
            db_meal_info["unhealthy_reasons"] = reasons

            matched_dishes_all.append(db_meal_info)

            if completed_meal:
                item["completed_meal_list_grouped"].append(completed_meal)

            print(f"📘 Appended to completed_meal_list_grouped for restaurant: {restaurant.get('NAME', 'Unknown')}")

        matched_dishes_all_sorted = sorted(
            matched_dishes_all,
            key=lambda x: (not x.get("is_healthy", False), x.get("energy_kcal", 0))
        )
        item["matched_dish_details"] = matched_dishes_all_sorted

        print(
            f"\n📦 Final matched meals for restaurant {restaurant.get('NAME', 'Unknown')}:\n{item['completed_meal_list_grouped']}")
        print(f"📊 Matched nutrition entries: {len(matched_dishes_all)}")

        matched_results.append(item)

    return matched_results


def run_recommendation_pipeline(address, radius, preference_text, llm_model=None, calorie_requirement=1400, medical_condition=None):
    nutrition_file_path = "/home/ubuntu/xinyi/WABI_NTU_Agent_Backend/langgraph_app/agents/food_recommendation/wabi_usda_hpb_database_full.feather"
    nutrition_df = pd.read_feather(nutrition_file_path)

    init_db()

    start_time = time.time()

    if llm_model is None:
        llm_clients = initialize_llm_model()
    else:
        llm_clients = llm_model

    llm_start = time.time()
    user_preferences = analyze_user_preference(llm_clients, preference_text)
    llm_end = time.time()
    print(f"\n🧐 LLM analysis completed in {llm_end - llm_start:.2f} seconds.")

    try:
        location = geocode_with_places_api(address)
        print(f"\n📍 Resolved address: {location['address']}")
        print(f"Coordinates: Latitude {location['latitude']}, Longitude {location['longitude']}")
    except Exception as e:
        raise RuntimeError(f"❌ Address resolution failed: {e}")

    restaurants = get_nearby_google_restaurants(location, radius)
    if not restaurants:
        raise ValueError("No restaurant data retrieved.")
    restaurants = enhance_restaurants_with_google_rating(restaurants, location)

    nearby_restaurants = []
    for restaurant in restaurants:
        lat, lng = parse_restaurant_coordinates(restaurant)
        if lat is None or lng is None:
            continue
        dist = calculate_distance(location['latitude'], location['longitude'], lat, lng)
        if dist <= radius:
            restaurant['distance'] = dist
            nearby_restaurants.append(restaurant)

    preference_matched = []
    for rest in nearby_restaurants:
        scores = get_preference_score_llm_cached(rest, user_preferences, llm_clients)
        rest["preference_score"] = scores["total_score"]
        rest["cuisine_score"] = scores["cuisine_score"]
        rest["taste_score"] = scores["taste_score"]
        rest["dietary_score"] = scores["dietary_score"]
        if scores["total_score"] > 0:
            preference_matched.append(rest)

    ranked = rank_restaurants(nearby_restaurants, preference_matched, user_preferences=user_preferences)

    top_restaurants = ranked[:3]

    for item in top_restaurants:
        restaurant = item["restaurant"]
        restaurant["score_total"] = item.get("total_score", 0.0)
        restaurant["score_distance"] = item.get("distance_score", 0.0)
        restaurant["score_source"] = item.get("source_score", 0.0)
        restaurant["score_preference"] = item.get("preference_score", 0.0)

    api_key = os.getenv("TAVILY_API_KEY")
    if not api_key:
        raise ValueError("❌ Tavily API Key not found in environment variable TAVILY_API_KEY")

    for item in top_restaurants:
        restaurant = item["restaurant"]
        name = restaurant.get("NAME", restaurant.get("name", "Unknown"))
        dishes = get_or_extract_menu(name, "Singapore", api_key, llm_clients, max_pages=5)
        restaurant["menu_tavily"] = dishes

        print(f"\n📄 Menu extracted for {name} ({len(dishes)} items): {dishes}")

    recommended_restaurants = match_whole_meal_nutrition_for_recommendations(
        top_restaurants,
        nutrition_df,
        llm_clients,
        threshold=0.75,
        calorie_requirement=calorie_requirement,
        medical_condition=medical_condition
    )

    enhanced_output_to_console_and_file(
        recommended_restaurants,
        location,
        radius,
        preference_text,
        user_preferences
    )

    print("\n🍱 Completed Whole Meal Recommendations:")

    for item in recommended_restaurants:
        name = item["restaurant"].get("NAME", "Unknown")
        meal_lists = item.get("completed_meal_list_grouped", [])
        meal_details = item.get("matched_dish_details", [])

        print(f"\n📍 Restaurant: {name}")

        if not meal_lists or not meal_details:
            print("❌ No whole meal recommendations available.")
            continue

        for i, (meal, nut) in enumerate(zip(meal_lists, meal_details), 1):
            is_healthy = nut.get("is_healthy", True)
            health_status = "✅ Healthy" if is_healthy else "⚠️ Not Healthy"
            source_dish = nut.get("dish", "Unknown Dish")

            print(f"  Meal {i} (from dish: {source_dish}) — {health_status}")
            for dish in meal:
                print(f"    - 🍽️ {dish}")

    print("\n🔍 Debugging: Raw completed_meal_list_grouped values")
    for item in recommended_restaurants:
        name = item["restaurant"].get("NAME", "Unknown")
        grouped_meals = item.get("completed_meal_list_grouped", [])
        print(f"\n📍 Restaurant: {name}")
        if not grouped_meals:
            print("❌ No whole meal recommendations available.")
        else:
            print(f"🍱 Found {len(grouped_meals)} completed whole meals.")
            for i, meal in enumerate(grouped_meals, 1):
                print(f"  {i}. {' + '.join(meal)}")

    for item in recommended_restaurants:
        restaurant = item["restaurant"]
        completed_meal = item.get("completed_meal_list", [])
        restaurant["menu_tavily"] = completed_meal

    for item in recommended_restaurants:
        print(
            f"\n🔍 Final check: {item['restaurant'].get('NAME', 'Unknown')} has meals: {item.get('completed_meal_list_grouped', [])}")

    # 在 return 之前
    for item in recommended_restaurants:
        rest = item.get("restaurant", {})
        # 兼容不同字段大小写
        name = rest.get("NAME") or rest.get("name") or "Unknown"
        item["restaurant_name"] = name
        # 你也可以顺手把地址带出来
        if "vicinity" in rest:
            item["address"] = rest["vicinity"]

    end_time = time.time()
    print(f"\n✅ Total runtime: {end_time - start_time:.2f} seconds.")

    return recommended_restaurants, location
