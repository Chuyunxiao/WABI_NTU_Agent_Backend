# === restaurant_ui_app8_5.py (Updated for Tavily only) ===
import streamlit as st
import pandas as pd
import time
from LinkTheGoogleMap8_5 import run_recommendation_pipeline
from llm_utils4 import initialize_llm_model

st.set_page_config(page_title="Healthy Restaurant Recommender", layout="wide")
st.title("🍽️ Singapore Healthy Restaurant Recommender")

address = st.text_input("Enter your location:", "Geylang Serai Market")
radius = st.slider("Search radius (in meters):", 500, 3000, 1000, step=100)

restaurant_type = st.selectbox(
    "Type of restaurant to search:",
    ["All", "Healthier Eateries", "Healthier Caterers", "Hawker Centres"]
)

sort_strategy = st.radio(
    "Sorting method:",
    ["Overall Score", "Preference Match Only"]
)

preference_text = st.text_area("Describe your food preferences:",
                                "I want to eat Chinese food, and I also want spicy food. It would be best if it could be cheaper.")

medical_conditions = st.multiselect(
    "Select your medical conditions (optional):",
    ["Diabetes", "Cholesterol", "Hypertension"],
    default=[]
)

calorie_requirement = st.number_input(
    "Enter your daily caloric need (kcal):",
    value=1400,
    min_value=800,
    max_value=3000,
    step=100
)

if st.button("Find Restaurants"):
    with st.spinner("Analyzing and fetching recommendations..."):
        start_time = time.time()
        try:
            with st.spinner("🔁 Loading LLM model... (only the first time)"):
                llm_model = initialize_llm_model()

            results, location_info = run_recommendation_pipeline(
                address=address,
                radius=radius,
                preference_text=preference_text,
                llm_model=llm_model,
                calorie_requirement=calorie_requirement,
                medical_condition=medical_conditions
            )


        except Exception as e:
            st.error(f"🚨 Error occurred: {str(e)}")
            st.stop()

        duration = time.time() - start_time

        st.markdown(f"**Search Location:** {location_info['address']}")
        st.markdown(f"**Coordinates:** {location_info['latitude']}, {location_info['longitude']}")
        st.markdown(f"**Search Radius:** {radius} meters")

        for idx, item in enumerate(results[:3]):
            rest = item['restaurant']

            st.markdown(f"### {idx+1}. {rest.get('NAME', 'Unknown')} 🏷️")
            st.markdown(f"**Address:** {rest.get('DESCRIPTION', 'N/A')}")
            st.markdown(f"**Distance:** {rest['distance']:.1f} meters")

            rating = rest.get("rating", "N/A")
            total_score = item.get("total_score", 0)
            score_distance = item.get("distance_score", 0)
            score_source = item.get("source_score", 0)
            score_preference = item.get("preference_score", 0)
            score_price = item.get("price_score", 0)

            st.markdown(f"**⭐ Google Rating:** {rating}")

            price_map_text = ["Free", "Cheap", "Moderate", "Expensive", "Very Expensive"]
            price_level = rest.get("price_level")
            price_text = price_map_text[price_level] if isinstance(price_level,
                                                                   int) and 0 <= price_level <= 4 else "Unknown"
            st.markdown(f"**💰 Price Level:** {price_text}")

            score_cuisine = item.get("cuisine_score", 0)
            score_taste = item.get("taste_score", 0)
            score_dietary = item.get("dietary_score", 0)

            st.markdown(
                f"**📊 Total Score:** {total_score:.1f} "
                f"(Distance: {score_distance:.1f}, Source: {score_source:.1f}, "
                f"Preference Match: {score_preference:.1f} = Cuisine {score_cuisine:.1f} + "
                f"Taste {score_taste:.1f} + Dietary {score_dietary:.1f}, "
                f"Price Match: {score_price:.1f})"
            )

            whole_meal_dishes = item.get("completed_meal_list", [])
            matched_meal = item.get("matched_dish_details", [])

            if matched_meal:
                st.markdown(f"### 🍱 Recommended Whole Meals for **{rest.get('NAME', 'this restaurant')}**")
                for i, (meal_list, meal_nut) in enumerate(zip(whole_meal_dishes, matched_meal), 1):
                    is_healthy = meal_nut.get("is_healthy", True)
                    meal_status = "✅ Healthy" if is_healthy else "⚠️ Not Healthy"
                    dish_source = meal_nut.get("dish", "Dish")

                    st.markdown(f"**Meal {i} ({dish_source}) — {meal_status}:**")
                    for d in meal_list:
                        st.markdown(f"- 🍽️ {d}")

            else:
                st.info("No dish recommendations found.")

            if matched_meal:
                with st.expander("🔍 View Aggregated Meal Nutrition Info"):
                    all_meals_data = []
                    for i, meal_nut in enumerate(matched_meal[:3]):  # 展示前三道整餐
                        meal_data = {
                            "Original Dish": meal_nut.get("dish", "Unknown"),  # 原始菜单菜名
                            "Whole Meal": ", ".join(meal_nut.get("dish_list", [])),  # 补全后的整餐
                            "Calories (kcal)": meal_nut["energy_kcal"],
                            "Protein (g)": meal_nut["protein_g"],
                            "Carbs (g)": meal_nut["carb_g"],
                            "Fat (g)": meal_nut["fat_g"],
                            "Sugar (g)": meal_nut["sugar_g"],
                            "Sodium (mg)": meal_nut["sodium_mg"],
                            "Fibre (g)": meal_nut["fiber_g"],
                            "Fat / 100g": meal_nut["fat_per_100g"],
                            "Sat. Fat / 100g": meal_nut["sat_fat_per_100g"],
                            "Sugar / 100g": meal_nut["sugar_per_100g"],
                            "Healthy": "✅ Yes" if meal_nut["is_healthy"] else "⚠️ No"
                        }
                        all_meals_data.append(meal_data)

                    df_meal = pd.DataFrame(all_meals_data)
                    df_meal.index = df_meal.index + 1
                    df_meal.index.name = "Meal No."
                    st.dataframe(df_meal, use_container_width=True)

                    for i, meal_nut in enumerate(matched_meal[:3]):
                        if not meal_nut["is_healthy"] and meal_nut.get("unhealthy_reasons"):
                            st.markdown(f"#### ❌ Why Meal {i + 1} is not healthy:")
                            for reason in meal_nut["unhealthy_reasons"]:
                                st.markdown(f"- {reason}")

            else:
                st.info("No nutrition information available.")


