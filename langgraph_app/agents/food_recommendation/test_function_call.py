# test_function_call.py
from FunctionCall_MealRecommendation import meal_recommendation_tool
import json

if __name__ == "__main__":
    result = meal_recommendation_tool(
        location="Bugis, Singapore",
        preference_text="I want healthy Malay food",
        calorie_requirement=1500,
        search_radius=1200,
        medical_condition=["Diabetes", "Hypertension"]
    )

    print("\n=== Summary ===")
    print(result.get("summary", ""))

    print("\n=== Resolved Location ===")
    print(result.get("resolved_location", ""))

    print("\n=== First Recommendation (Full Detail) ===")
    if "results" in result and result["results"]:
        print(json.dumps(result["results"][0], indent=2, ensure_ascii=False))
    else:
        print("No results returned.")

