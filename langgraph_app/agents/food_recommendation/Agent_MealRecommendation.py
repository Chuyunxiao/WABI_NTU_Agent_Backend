# === Agent_MealRecommendation.py ===
# This program builds a RESTful API with Flask for integration with the MCP platform.
from flask import Flask, request, jsonify
from datetime import datetime
from LinkTheGoogleMap8_3 import run_recommendation_pipeline

app = Flask(__name__)


@app.route("/api/v1/agent/discover", methods=["GET"])
def discover_agent():
    return jsonify({
        "name": "Healthy Meal Recommendation Agent",
        "description": "Recommends restaurants and complete meals based on user dietary preferences and caloric needs.",
        "version": "1.0.0",
        "skills": [
            {
                "id": "meal-recommendation",
                "name": "Meal Recommendation",
                "description": "Suggests restaurants and evaluates whole meals for healthiness"
            }
        ]
    })


@app.route("/api/v1/agent/message", methods=["POST"])
def process_message():
    try:
        data = request.get_json()

        user = data.get("user", {})
        conversation_id = data.get("conversationId", "conv-unknown")
        message_id = data.get("messageId", "msg-unknown")
        timestamp = datetime.utcnow().isoformat()

        address = user.get("location", "Singapore")
        preference_text = user.get("preference_text", "I want healthy Chinese food.")
        calorie_requirement = user.get("calorie_requirement", 1400)
        radius = user.get("search_radius", 1000)

        results, location = run_recommendation_pipeline(
            address=address,
            radius=radius,
            preference_text=preference_text,
            calorie_requirement=calorie_requirement
        )

        summary_lines = []
        for idx, item in enumerate(results):
            name = item["restaurant"].get("NAME", "Unknown")
            healthy_count = sum(1 for m in item.get("matched_dish_details", []) if m.get("is_healthy", False))
            summary_lines.append(f"{idx + 1}. {name} — {healthy_count} healthy meals")
        text_reply = "Here are your top recommended restaurants:\n" + "\n".join(summary_lines)

        return jsonify({
            "messageId": f"msg-{datetime.utcnow().timestamp()}",
            "conversationId": conversation_id,
            "timestamp": timestamp,
            "response": {
                "role": "assistant",
                "content": {
                    "parts": [{
                        "mimeType": "application/json",
                        "content": {
                            "summary": text_reply,
                            "location": location,
                            "results": results
                        }
                    }]
                }
            }
        })

    except Exception as e:
        return jsonify({
            "error": str(e),
            "messageId": "msg-error",
            "conversationId": data.get("conversationId", "conv-error"),
            "timestamp": datetime.utcnow().isoformat()
        }), 500


@app.route("/api/v1/agent/health", methods=["GET"])
def health_check():
    return jsonify({
        "status": "healthy",
        "timestamp": datetime.utcnow().isoformat(),
        "version": "1.0.0",
        "dependencies": {
            "database": "healthy",
            "llm_service": "healthy"
        }
    })

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8080)
