# === FunctionCall_MealRecommendation.py ===
from LinkTheGoogleMap8_3 import run_recommendation_pipeline

def meal_recommendation_tool(
    location: str = "Singapore",
    preference_text: str = "I want healthy Chinese food.",
    calorie_requirement: int = 1400,
    search_radius: int = 1000,
    medical_condition: list = None
) -> dict:

    """
    Recommends top restaurants and healthy whole meals based on user dietary preferences.

    Args:
        location (str): User location, e.g. 'Singapore'
        preference_text (str): Natural language preference input
        calorie_requirement (int): Daily calorie requirement
        search_radius (int): Search radius in meters

    Returns:
        dict: {
            "resolved_location": str,
            "summary": str,
            "results": List[dict]
        }
    """

    try:
        results, resolved_location = run_recommendation_pipeline(
            address=location,
            radius=search_radius,
            preference_text=preference_text,
            calorie_requirement=calorie_requirement,
            medical_condition=medical_condition
        )

        summary_lines = []
        for idx, item in enumerate(results):
            name = item["restaurant"].get("NAME", "Unknown")
            healthy_count = sum(1 for m in item.get("matched_dish_details", []) if m.get("is_healthy", False))
            summary_lines.append(f"{idx + 1}. {name} — {healthy_count} healthy meals")

        medical_text = (
            f"\n\nMedical conditions considered: {', '.join(medical_condition)}"
            if medical_condition else ""
        )

        return {
            "resolved_location": resolved_location,
            "summary": (
                    "Here are your top recommended restaurants:\n"
                    + "\n".join(summary_lines)
                    + medical_text
            ),
            "results": results
        }



    except Exception as e:
        return {
            "resolved_location": location,
            "summary": f"An error occurred during meal recommendation: {str(e)}"
        }
