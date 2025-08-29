"""
LangGraph demo package: Orchestrator with guardrail, intent router, recognition and recommendation branches.

All logic is placeholder; replace with real implementation.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import List, Dict, Literal, Optional, Any
import uuid

# LangChain / LangGraph imports (ensure these are installed)
try:
    from langgraph.graph import StateGraph, END
    from langchain_core.messages import BaseMessage
    from langchain_core.runnables import Runnable
except ImportError:
    # Allows docs to build without runtime deps
    StateGraph = END = BaseMessage = Runnable = object  # type: ignore

# ---------------------------------------------------------------------------
# State definition
# ---------------------------------------------------------------------------
@dataclass
class GraphState:
    chat_history: List["BaseMessage"] = field(default_factory=list)
    user_input: Any = None       # str for text, bytes/str for image, etc.
    safety_passed: Optional[bool] = None
    intent: Optional[Literal["recognition", "recommendation", "exit"]] = None
    nutrition_facts: Optional[Dict] = None
    db_record_id: Optional[str] = None
    agent_response: Optional[str] = None


# ---------------------------------------------------------------------------
# Tool stubs
# ---------------------------------------------------------------------------
class NutritionDB:
    """
    Placeholder for DB integration.
    Replace methods with actual DB code (SQLAlchemy, Supabase, etc.).
    """
    def search(self, name: str) -> Dict:
        return {"name": name, "calories": 42}

    def store_entry(self, data: Dict) -> str:
        return "fake_db_id"


class VisionAPI:
    """
    Placeholder for YOLOv8 / MLLM invocation.
    """
    def detect(self, image: bytes) -> List[str]:
        return ["apple", "banana"]
    
    def detect_food(self, image_data: Any) -> List[str]:
        """Enhanced food detection method"""
        return ["apple", "banana", "broccoli"]


nutrition_db = NutritionDB()
vision_api = VisionAPI()

# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------
def is_image_data(data: Any) -> bool:
    """Enhanced image detection helper"""
    if isinstance(data, bytes):
        return True
    
    if isinstance(data, str):
        # Check for base64 image data
        return (len(data) > 100 and 
                (data.startswith('data:image/') or 
                 data.startswith('/9j/') or  # JPEG base64
                 data.startswith('iVBORw0KG') or  # PNG base64
                 data.startswith('R0lGOD') or  # GIF base64
                 (len(data) > 500 and data.replace('+', '').replace('/', '').replace('=', '').isalnum())))
    
    if isinstance(data, dict):
        # Check for image-related keys
        image_indicators = ['image', 'image_url', 'src', 'source', 'data', 'url']
        type_indicators = ['image', 'image_url']
        
        return (data.get('type') in type_indicators or 
                any(key in data for key in image_indicators))
    
    return False


# ---------------------------------------------------------------------------
# Node implementations (placeholders)
# ---------------------------------------------------------------------------
def depressive_guard(state: GraphState) -> GraphState:  # type: ignore[valid-type]
    """
    Guardrail node – detects depressive symptoms in last 10 chat turns.
    Replace with proper LLM / classifier logic.
    """
    # TODO: implement real check
    state.safety_passed = True
    return state


def route_intent(state: GraphState) -> GraphState:  # type: ignore[valid-type]
    """
    Enhanced route intent detection - decide which branch to use
    Combines both simple text extraction and intelligent image detection
    """
    user_input = state.user_input
    
    print(f"DEBUG route input: type={type(user_input)}")
    print(f"DEBUG route input content: {user_input}")
    
    # Handle None input
    if user_input is None:
        state.intent = "exit"
        print("Route: None input -> exit")
        return state
    
    # Handle bytes/binary input (direct image data)
    if isinstance(user_input, (bytes, bytearray)):
        state.intent = "recognition"
        print("Route: bytes/binary input -> recognition")
        return state
    
    # Handle string input
    if isinstance(user_input, str):
        if user_input.strip():
            # Check if string contains image data (base64, data URI, etc.)
            if is_image_data(user_input):
                state.intent = "recognition"
                print("Route: base64/data URI string -> recognition")
            else:
                state.intent = "recommendation"
                print("Route: text string -> recommendation")
        else:
            state.intent = "exit"
            print("Route: empty string -> exit")
        return state
    
    # Handle list input (LangGraph Studio format and other list formats)
    if isinstance(user_input, list) and user_input:
        has_image = False
        extracted_text = ""
        
        print(f"Processing list input, length: {len(user_input)}")
        
        for i, item in enumerate(user_input):
            print(f"  Item {i}: type={type(item)}, content={item}")
            
            # Check if this item represents an image (direct data check)
            if is_image_data(item):
                has_image = True
                print(f"  -> Found image data in item {i}")
                break
            
            # Handle dict items (Studio payload format)
            if isinstance(item, dict):
                item_type = item.get('type', '').lower()
                
                # Enhanced type checking for image indicators
                if item_type in ['image', 'image_url', 'img']:
                    has_image = True
                    print(f"  -> Found image type '{item_type}' in item {i}")
                    break
                
                # Check for image-related keys
                image_keys = ['image', 'image_url', 'src', 'source', 'data', 'url', 'base64']
                found_keys = [key for key in image_keys if key in item]
                if found_keys:
                    for key in found_keys:
                        value = item.get(key, '')
                        if isinstance(value, str) and (
                            value.startswith('data:image/') or 
                            value.startswith('http') or
                            is_image_data(value)
                        ):
                            has_image = True
                            print(f"  -> Found image data in key '{key}' of item {i}")
                            break
                    if has_image:
                        break
                
                # Extract text content from dict (Studio payload text extraction)
                if not extracted_text:
                    text_content = item.get("text") or item.get("content") or ""
                    if text_content:
                        extracted_text = str(text_content)
                        print(f"  -> Extracted text: {extracted_text[:50]}...")
            
            # Handle non-dict items in list
            else:
                if not extracted_text and item:
                    extracted_text = str(item)
                    print(f"  -> Converted item to text: {extracted_text[:50]}...")
        
        # Make routing decision for list input
        if has_image:
            state.intent = "recognition"
            print("Final decision: IMAGE RECOGNITION branch")
        elif extracted_text.strip():
            state.intent = "recommendation"
            print("Final decision: TEXT RECOMMENDATION branch")
        else:
            state.intent = "exit"
            print("Final decision: EXIT (no valid content)")
        
        return state
    
    # Handle dict input (direct dict format)
    if isinstance(user_input, dict):
        print("Processing dict input")
        
        # Check for image indicators in dict
        item_type = user_input.get('type', '').lower()
        if item_type in ['image', 'image_url', 'img']:
            state.intent = "recognition"
            print("Route: dict with image type -> recognition")
            return state
        
        # Check for image-related keys in dict
        image_keys = ['image', 'image_url', 'src', 'source', 'data', 'url', 'base64']
        for key in image_keys:
            if key in user_input:
                value = user_input.get(key, '')
                if isinstance(value, str) and (
                    value.startswith('data:image/') or 
                    value.startswith('http') or
                    is_image_data(value)
                ):
                    state.intent = "recognition"
                    print(f"Route: dict with image data in '{key}' -> recognition")
                    return state
        
        # Extract text from dict
        extracted_text = user_input.get("text") or user_input.get("content") or ""
        if extracted_text and str(extracted_text).strip():
            state.intent = "recommendation"
            print("Route: dict with text content -> recommendation")
        else:
            state.intent = "exit"
            print("Route: dict without valid text -> exit")
        
        return state
    
    # Handle any other input type
    print(f"Route: unhandled input type {type(user_input)} -> exit")
    state.intent = "exit"
    return state


def is_image_data(data) -> bool:
    """
    Helper function to detect if data represents image content
    """
    if not data:
        return False
    
    # Handle bytes/binary data
    if isinstance(data, (bytes, bytearray)):
        # Check for common image file headers
        if data.startswith(b'\xff\xd8\xff'):  # JPEG
            return True
        if data.startswith(b'\x89PNG'):  # PNG
            return True
        if data.startswith(b'GIF8'):  # GIF
            return True
        if data.startswith(b'RIFF') and b'WEBP' in data[:12]:  # WebP
            return True
        return False
    
    # Handle string data
    if isinstance(data, str):
        data = data.strip()
        # Check for data URI
        if data.startswith('data:image/'):
            return True
        # Check for HTTP(S) URLs that might be images
        if data.startswith(('http://', 'https://')):
            image_extensions = ['.jpg', '.jpeg', '.png', '.gif', '.bmp', '.webp', '.svg']
            return any(ext in data.lower() for ext in image_extensions)
        # Check for base64 image data (heuristic: long string with base64 chars)
        if len(data) > 100 and all(c in 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/=' for c in data):
            return True
        return False
    
    # Handle dict with potential image data
    if isinstance(data, dict):
        # Check type field
        if data.get('type', '').lower() in ['image', 'image_url', 'img']:
            return True
        # Check for image-related keys
        image_keys = ['image', 'image_url', 'src', 'source', 'data', 'url', 'base64']
        for key in image_keys:
            if key in data:
                value = data[key]
                if isinstance(value, str) and (
                    value.startswith('data:image/') or 
                    value.startswith(('http://', 'https://')) or
                    len(value) > 100
                ):
                    return True
        return False
    
    return False
    
    # Handle dict input (single message format)
    if isinstance(user_input, dict):
        if is_image_data(user_input):
            state.intent = "recognition"
            print("Route: dict with image data -> recognition")
        else:
            state.intent = "recommendation"
            print("Route: dict without image -> recommendation")
        return state
    
    # Default fallback
    state.intent = "recommendation"
    print(f"Route: unknown input type {type(user_input)} -> recommendation (default)")
    
    print(f"Final routing decision: intent={state.intent}")
    return state


def vision_node(state: GraphState) -> GraphState:  # type: ignore[valid-type]
    """Enhanced vision processing node"""
    print("Processing image in vision_node...")
    
    try:
        # Use enhanced detection method
        food_items = vision_api.detect_food(state.user_input)
        print(f"Detected food items: {food_items}")
        
        # Get nutrition info for each detected item
        state.nutrition_facts = {
            item: nutrition_db.search(item) for item in food_items
        }
        print(f"Nutrition facts: {state.nutrition_facts}")
        
    except Exception as e:
        print(f"Error in vision processing: {e}")
        # Fallback
        state.nutrition_facts = {"unknown_food": {"name": "unknown", "calories": 0}}
    
    return state


def db_write_food(state: GraphState) -> GraphState:  # type: ignore[valid-type]
    """Write food recognition results to database"""
    try:
        state.db_record_id = nutrition_db.store_entry({
            "type": "food_intake",
            "details": state.nutrition_facts,
            "timestamp": "2025-01-01T00:00:00Z"  # Add timestamp
        })
        
        # Create user-friendly response
        if state.nutrition_facts:
            food_list = list(state.nutrition_facts.keys())
            total_calories = sum(item.get('calories', 0) for item in state.nutrition_facts.values())
            
            state.agent_response = (
                f"✅ Successfully identified and logged: {', '.join(food_list)}\n"
                f"📊 Total estimated calories: {total_calories}\n"
                f"🆔 Record ID: {state.db_record_id}"
            )
        else:
            state.agent_response = "❌ No food items were detected in the image."
            
    except Exception as e:
        print(f"Error writing food data: {e}")
        state.agent_response = "❌ Error processing food recognition data."
    
    return state


def recommendation_node(state: GraphState) -> GraphState:  # type: ignore[valid-type]
    """Enhanced recommendation node"""
    print("Generating recommendations...")
    
    # Enhanced placeholder recommendations based on input
    user_input_str = str(state.user_input).lower() if state.user_input else ""
    
    if "breakfast" in user_input_str:
        reco = ["🥣 Overnight oats with berries", "🍳 Veggie scrambled eggs", "🥑 Avocado toast"]
    elif "lunch" in user_input_str:
        reco = ["🥗 Grilled chicken salad", "🍲 Quinoa Buddha bowl", "🥪 Turkey and hummus wrap"]
    elif "dinner" in user_input_str:
        reco = ["🐟 Grilled salmon with vegetables", "🍝 Whole grain pasta primavera", "🍛 Stir-fried tofu with brown rice"]
    elif "snack" in user_input_str:
        reco = ["🥜 Mixed nuts and dried fruit", "🍎 Apple with almond butter", "🥕 Carrots with hummus"]
    else:
        reco = ["🐟 Grilled salmon with salad", "🍲 Quinoa bowl with roasted vegetables", "🥘 Stir-fried tofu with brown rice"]
    
    state.agent_response = "Here are some healthy meal recommendations:\n\n" + "\n".join(f"• {item}" for item in reco)
    return state


def db_write_reco(state: GraphState) -> GraphState:
    """Write recommendation record to database"""
    try:
        if state.agent_response:
            state.db_record_id = str(uuid.uuid4())
            print(f"Recommendation record saved, ID: {state.db_record_id}")
        else:
            print("No recommendation content to save")
    except Exception as e:
        print(f"Error saving recommendation: {e}")
    
    return state


def safe_response(state: GraphState) -> GraphState:  # type: ignore[valid-type]
    """Safety response for detected concerning content"""
    state.agent_response = (
        "🤗 I'm here to help with your nutrition goals. "
        "If you're feeling overwhelmed or need support, please reach out to a "
        "mental health professional or call your local support hotline.\n\n"
        "Let's focus on healthy, sustainable nutrition choices together."
    )
    return state


# ---------------------------------------------------------------------------
# Graph factory
# ---------------------------------------------------------------------------
def create_graph() -> "StateGraph":
    """
    Build and return a LangGraph graph with all nodes & edges wired.
    """
    sg = StateGraph(GraphState)

    # Add all nodes
    sg.add_node("guard", depressive_guard)
    sg.add_node("router", route_intent)

    # Recognition branch
    sg.add_node("vision", vision_node)
    sg.add_node("db_write_food", db_write_food)

    # Recommendation branch
    sg.add_node("recommend", recommendation_node)
    sg.add_node("db_write_reco", db_write_reco)

    sg.add_node("safe_exit", safe_response)

    # Set entry point
    sg.set_entry_point("guard")

    # Edges from guard
    sg.add_conditional_edges(
        "guard",
        lambda s: "router" if s.safety_passed else "safe_exit"
    )

    # Routing from router
    sg.add_conditional_edges(
        "router",
        lambda s: s.intent or "exit"
    )

    # Recognition chain
    sg.add_edge("vision", "db_write_food")
    sg.add_edge("db_write_food", END)

    # Recommendation chain
    sg.add_edge("recommend", "db_write_reco")
    sg.add_edge("db_write_reco", END)

    # Safe exit
    sg.add_edge("safe_exit", END)

    return sg.compile()


# ---------------------------------------------------------------------------
# Usage example and testing
# ---------------------------------------------------------------------------
def test_routing():
    """Test the routing logic with different input types"""
    test_cases = [
        # Text inputs
        ("What should I eat for breakfast?", "recommendation"),
        ("I need dinner ideas", "recommendation"),
        
        # Image inputs (simulated)
        (b"fake_image_bytes", "recognition"),
        ("data:image/jpeg;base64,/9j/4AAQSkZJRgABAQ...", "recognition"),
        
        # LangGraph Studio format
        ([{"type": "text", "text": "What to eat?"}], "recommendation"),
        ([{"type": "image", "data": "base64data"}], "recognition"),
        ([{"type": "image_url", "url": "http://example.com/img.jpg"}], "recognition"),
        
        # Mixed format
        ([
            {"type": "text", "text": "Can you analyze this food?"},
            {"type": "image", "data": "image_data_here"}
        ], "recognition"),
    ]
    
    for i, (input_data, expected) in enumerate(test_cases):
        state = GraphState(user_input=input_data)
        result_state = route_intent(state)
        
        status = "✅" if result_state.intent == expected else "❌"
        print(f"Test {i+1} {status}: {type(input_data).__name__} -> {result_state.intent} (expected: {expected})")


__all__ = [
    "GraphState",
    "create_graph",
    "depressive_guard",
    "route_intent",
    "vision_node",
    "recommendation_node",
    "test_routing",
]