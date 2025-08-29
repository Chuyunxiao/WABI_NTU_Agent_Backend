# db_cache4.py
# nutrition改成单独的列
import sqlite3
import json
import os
import datetime

DB_PATH = "restaurant_cache.db"


def init_db():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()

    c.execute('''
        CREATE TABLE IF NOT EXISTS menu_cache (
            key TEXT PRIMARY KEY,
            dishes TEXT,
            created_at DATETIME DEFAULT CURRENT_TIMESTAMP
        )
    ''')

    c.execute('''
        CREATE TABLE IF NOT EXISTS nutrition_cache (
            key TEXT PRIMARY KEY,
            dish TEXT,
            matched_food TEXT,
            similarity REAL,
            energy_kcal REAL,
            protein_g REAL,
            carb_g REAL,
            fat_g REAL,
            sugar_g REAL,
            sodium_mg REAL,
            fiber_g REAL,
            serving_info TEXT,
            description TEXT,
            is_healthy BOOLEAN,
            source TEXT,
            unhealthy_reasons TEXT,  -- 可以保留为JSON数组
            fat_per_100g REAL,
            sat_fat_per_100g REAL,
            sugar_per_100g REAL,
            dish_list TEXT,
            created_at DATETIME DEFAULT CURRENT_TIMESTAMP
        )
    ''')

    c.execute('''
        CREATE TABLE IF NOT EXISTS preference_score_cache (
            key TEXT PRIMARY KEY,
            total_score REAL,
            cuisine_score REAL,
            taste_score REAL,
            dietary_score REAL,
            created_at DATETIME DEFAULT CURRENT_TIMESTAMP
        )
    ''')

    conn.commit()
    conn.close()



def _save_to_cache(table, key, data):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()

    value_column = {
        "menu_cache": "dishes",
        "nutrition_cache": "nutrition"
    }.get(table)

    if not value_column:
        raise ValueError(f"Unsupported table name: {table}")

    c.execute(f'''
        REPLACE INTO {table} (key, {value_column}, created_at)
        VALUES (?, ?, ?)
    ''', (key, json.dumps(data, ensure_ascii=False), datetime.datetime.now()))
    conn.commit()
    conn.close()



def _load_from_cache(table, key, ttl_minutes):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()

    value_column = {
        "menu_cache": "dishes",
        "nutrition_cache": "nutrition"
    }.get(table)

    if not value_column:
        raise ValueError(f"Unsupported table name: {table}")

    c.execute(f'''
        SELECT {value_column}, created_at FROM {table} WHERE key = ?
    ''', (key,))
    row = c.fetchone()
    conn.close()
    if row:
        data_json, created_at = row
        try:
            created_dt = datetime.datetime.fromisoformat(created_at)
        except Exception:
            return None
        if datetime.datetime.now() - created_dt < datetime.timedelta(minutes=ttl_minutes):
            return json.loads(data_json)
    return None



def save_menu_to_db(key, dishes):
    _save_to_cache("menu_cache", key, dishes)

def load_menu_from_db(key, ttl_minutes=10080):
    return _load_from_cache("menu_cache", key, ttl_minutes)


def save_nutrition_to_db(key, meal_info):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute('''
        REPLACE INTO nutrition_cache
        (key, dish, matched_food, similarity,
         energy_kcal, protein_g, carb_g, fat_g,
         sugar_g, sodium_mg, fiber_g, serving_info,
         description, source,
         fat_per_100g, sat_fat_per_100g, sugar_per_100g,
         dish_list, created_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    ''', (
        key,
        meal_info.get("dish", ""),
        meal_info.get("matched_food", ""),
        meal_info.get("similarity", 1.0),
        meal_info.get("energy_kcal", 0),
        meal_info.get("protein_g", 0),
        meal_info.get("carb_g", 0),
        meal_info.get("fat_g", 0),
        meal_info.get("sugar_g", 0),
        meal_info.get("sodium_mg", 0),
        meal_info.get("fiber_g", 0),
        meal_info.get("serving_info", "N/A"),
        meal_info.get("description", ""),
        meal_info.get("source", "meal"),
        meal_info.get("fat_per_100g", 0),
        meal_info.get("sat_fat_per_100g", 0),
        meal_info.get("sugar_per_100g", 0),
        json.dumps(meal_info.get("dish_list", [])),
        datetime.datetime.now()
    ))
    conn.commit()
    conn.close()



def load_nutrition_from_db(key, ttl_minutes=40320):  # 默认28天
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute('''
        SELECT
            dish, matched_food, similarity,
            energy_kcal, protein_g, carb_g, fat_g,
            sugar_g, sodium_mg, fiber_g, serving_info,
            description, source,
            fat_per_100g, sat_fat_per_100g, sugar_per_100g,
            dish_list, created_at
        FROM nutrition_cache WHERE key = ?
    ''', (key,))
    row = c.fetchone()
    conn.close()

    if row:
        (
            dish, matched_food, similarity,
            energy_kcal, protein_g, carb_g, fat_g,
            sugar_g, sodium_mg, fiber_g, serving_info,
            description, source,
            fat_100g, sat_fat_100g, sugar_100g,
            dish_list_json, created_at
        ) = row

        try:
            created_dt = datetime.datetime.fromisoformat(created_at)
        except Exception:
            return None

        if datetime.datetime.now() - created_dt < datetime.timedelta(minutes=ttl_minutes):
            return {
                "dish": dish,
                "matched_food": matched_food,
                "similarity": similarity,
                "energy_kcal": energy_kcal,
                "protein_g": protein_g,
                "carb_g": carb_g,
                "fat_g": fat_g,
                "sugar_g": sugar_g,
                "sodium_mg": sodium_mg,
                "fiber_g": fiber_g,
                "serving_info": serving_info,
                "description": description,
                "source": source,
                "fat_per_100g": fat_100g,
                "sat_fat_per_100g": sat_fat_100g,
                "sugar_per_100g": sugar_100g,
                "dish_list": json.loads(dish_list_json or "[]")
            }
    return None


def save_preference_score_to_db(key, score_dict):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute('''
        REPLACE INTO preference_score_cache
        (key, total_score, cuisine_score, taste_score, dietary_score, created_at)
        VALUES (?, ?, ?, ?, ?, ?)
    ''', (
        key,
        score_dict.get("total_score", 0.0),
        score_dict.get("cuisine_score", 0.0),
        score_dict.get("taste_score", 0.0),
        score_dict.get("dietary_score", 0.0),
        datetime.datetime.now()
    ))
    conn.commit()
    conn.close()


def load_preference_score_from_db(key, ttl_minutes=10080):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute('''
        SELECT total_score, cuisine_score, taste_score, dietary_score, created_at
        FROM preference_score_cache WHERE key = ?
    ''', (key,))
    row = c.fetchone()
    conn.close()
    if row:
        total, cuisine, taste, dietary, created_at = row
        try:
            created_dt = datetime.datetime.fromisoformat(created_at)
        except Exception:
            return None
        if datetime.datetime.now() - created_dt < datetime.timedelta(minutes=ttl_minutes):
            return {
                "total_score": total,
                "cuisine_score": cuisine,
                "taste_score": taste,
                "dietary_score": dietary
            }
    return None

