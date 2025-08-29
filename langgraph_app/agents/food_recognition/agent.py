"""
Food Recognition Agent - CHAT DISPLAY FIXED VERSION

Fixed chat box display issue in LangGraph Studio
Ensures agent_response is properly preserved and displayed
Simple response: shows only food names when successful
All content in English
"""

from __future__ import annotations

import uuid
import os
from typing import Dict, Any, List
from langchain_core.messages import BaseMessage, HumanMessage

from langgraph_app.orchestrator.state import GraphState
from .prompts import HUMAN_SUMMARY_PROMPT

# Improved import strategy with multiple fallback options
def safe_import_mcp_clients():
    """Safe import of MCP clients with multiple fallback options and detailed error info"""
    try:
        # Option 1: Direct import
        from langgraph_app.mcp_clients.nutrition_db_client import NutritionDB, NutritionRecord
        from langgraph_app.mcp_clients.vision_api_client import VisionAPI
        print("[import] Successfully imported MCP clients directly")
        return NutritionDB, NutritionRecord, VisionAPI, None
        
    except ImportError as e1:
        print(f"[import] Direct import failed: {e1}")
        try:
            # Option 2: Import from __init__.py
            from langgraph_app.mcp_clients import NutritionDB, NutritionRecord, VisionAPI
            print("[import] Successfully imported MCP clients from __init__.py")
            return NutritionDB, NutritionRecord, VisionAPI, None
            
        except ImportError as e2:
            print(f"[import] __init__.py import failed: {e2}")
            print("[import] Creating placeholder classes for testing")
            
            # Create placeholder classes
            class PlaceholderNutritionDB:
                @staticmethod
                def lookup(food_name: str):
                    print(f"[PlaceholderNutritionDB] Looking up: {food_name}")
                    return {"calories": 100, "protein": 5, "fat": 2, "carbs": 20, "food": food_name}
                
                @staticmethod
                def insert(food_name: str, record):
                    print(f"[PlaceholderNutritionDB] Inserting: {food_name} -> {record}")
                    pass
            
            class PlaceholderNutritionRecord:
                def __init__(self, calories=0, protein=0, fat=0, carbs=0, raw=None):
                    self.calories = calories
                    self.protein = protein
                    self.fat = fat
                    self.carbs = carbs
                    self.raw = raw or {}
            
            class PlaceholderVisionAPI:
                def __init__(self):
                    print("[PlaceholderVisionAPI] Initialized placeholder vision API")
                
                def detect_food(self, image_data):
                    print(f"[PlaceholderVisionAPI] Detecting food in: {type(image_data)}")
                    # Check environment variables
                    if not os.getenv('OPENAI_API_KEY'):
                        print("[PlaceholderVisionAPI] OPENAI_API_KEY not found!")
                        return ["unidentified food item (API key missing)"]
                    return ["laksa", "char kway teow"]  # Test Singapore food
            
            return PlaceholderNutritionDB, PlaceholderNutritionRecord, PlaceholderVisionAPI, f"Import failed: {e1}, {e2}"

# Execute import
NutritionDB, NutritionRecord, VisionAPI, import_error = safe_import_mcp_clients()


def check_environment():
    """Check required environment variables and configuration"""
    issues = []
    
    # Check OpenAI API Key
    openai_key = os.getenv('OPENAI_API_KEY')
    if not openai_key:
        issues.append("OPENAI_API_KEY environment variable not set")
    elif len(openai_key) < 20:
        issues.append("OPENAI_API_KEY appears to be invalid (too short)")
    
    # Check import issues
    if import_error:
        issues.append(f"MCP client import issues: {import_error}")
    
    return issues


def extract_image_from_input(user_input: Any) -> Any:
    """Extract image data from various LangGraph Studio input formats."""
    print(f"[extract_image_from_input] Processing user_input type: {type(user_input)}")
    
    if isinstance(user_input, bytes):
        print(f"[extract_image_from_input] Detected raw image bytes ({len(user_input)} bytes)")
        return user_input
        
    elif isinstance(user_input, str):
        if user_input.startswith('data:image/'):
            print("[extract_image_from_input] Detected data URI image")
            return user_input
        elif len(user_input) > 100 and user_input.replace('+', '').replace('/', '').replace('=', '').replace('-', '').replace('_', '').isalnum():
            print(f"[extract_image_from_input] Detected base64 image string ({len(user_input)} chars)")
            return user_input
        else:
            print(f"[extract_image_from_input] Text input detected: {user_input[:50]}...")
            return None
            
    elif isinstance(user_input, list):
        print(f"[extract_image_from_input] Processing LangGraph Studio content blocks ({len(user_input)} items)")
        
        for i, item in enumerate(user_input):
            if isinstance(item, dict):
                print(f"[extract_image_from_input] Block {i} keys: {list(item.keys())}")
                
                # Handle LangGraph Studio's source_type: base64 format
                if item.get('source_type') == 'base64' and item.get('mime_type', '').startswith('image/'):
                    print(f"[extract_image_from_input] Found Studio base64 image in block {i}")
                    
                    # Look for actual base64 data
                    for data_key in ['data', 'content', 'source', 'base64_data', 'image_data', 'value']:
                        if data_key in item and item[data_key]:
                            data = item[data_key]
                            if isinstance(data, str) and len(data) > 100:
                                print(f"[extract_image_from_input] Found image data in '{data_key}' field")
                                return data
                            elif isinstance(data, bytes):
                                return data
                    
                    return item  # Return whole item for further processing
                
                # Check filename
                if 'filename' in item:
                    filename = str(item['filename']).lower()
                    if any(ext in filename for ext in ['.jpg', '.jpeg', '.png', '.gif', '.bmp', '.webp']):
                        print(f"[extract_image_from_input] Found image filename: {item['filename']}")
                        
                        for data_key in ['data', 'content', 'source', 'base64_data', 'image_data']:
                            if data_key in item and item[data_key]:
                                data = item[data_key]
                                if isinstance(data, (str, bytes)) and len(str(data)) > 100:
                                    return data
        
        return None
        
    elif isinstance(user_input, BaseMessage):
        if hasattr(user_input, 'content'):
            return extract_image_from_input(user_input.content)
        return None
        
    elif isinstance(user_input, dict):
        print(f"[extract_image_from_input] Processing dictionary, keys: {list(user_input.keys())}")
        
        # Check for LangGraph Studio format
        if user_input.get('source_type') == 'base64' and user_input.get('mime_type', '').startswith('image/'):
            for data_key in ['data', 'content', 'source', 'base64_data', 'image_data', 'value']:
                if data_key in user_input and user_input[data_key]:
                    return user_input[data_key]
            return user_input
        
        # Standard checks
        if 'image' in user_input:
            return user_input['image']
        if 'content' in user_input:
            return extract_image_from_input(user_input['content'])
        
        return None
    
    else:
        print(f"[extract_image_from_input] Unhandled input type: {type(user_input)}")
        return None


def detect_food(state: GraphState) -> GraphState:
    """
    Vision-stage runnable - CHAT DISPLAY FIXED VERSION
    Ensures agent_response is set and preserved for chat display
    """
    print("\n" + "="*60)
    print("[detect_food] Starting food detection...")
    print("="*60)
    
    # Environment check
    env_issues = check_environment()
    if env_issues:
        print(f"[detect_food] Environment issues:")
        for issue in env_issues:
            print(f"  - {issue}")
        
        state.nutrition_facts = {}
        state.agent_response = "Configuration error"
        print(f"[detect_food] Setting agent_response: {state.agent_response}")
        return state
    
    # Extract image data
    image_data = extract_image_from_input(state.user_input)
    
    # Check chat history if no image in current input
    if image_data is None and state.chat_history:
        print("[detect_food] Checking chat history for images...")
        for i, message in enumerate(reversed(state.chat_history[-3:])):
            image_data = extract_image_from_input(message)
            if image_data:
                print(f"[detect_food] Found image in chat history message {i}")
                break
    
    if image_data is None:
        print("[detect_food] No image data found")
        state.nutrition_facts = {}
        state.agent_response = "Please upload food image"
        print(f"[detect_food] Setting agent_response: {state.agent_response}")
        return state
    
    # Process image
    try:
        print(f"[detect_food] Processing image data type: {type(image_data)}")
        
        # Check if it's valid base64
        if isinstance(image_data, str):
            try:
                import base64
                decoded = base64.b64decode(image_data)
                print(f"[detect_food] Valid base64, decoded: {len(decoded)} bytes")
                
                # Check if valid image
                from PIL import Image
                import io
                img = Image.open(io.BytesIO(decoded))
                print(f"[detect_food] Valid image: {img.format}, {img.size}")
                
            except Exception as e:
                print(f"[detect_food] Image validation failed: {e}")
                state.agent_response = "Invalid image format"
                print(f"[detect_food] Setting agent_response: {state.agent_response}")
                return state
        
        # Call OpenAI API
        print("[detect_food] Calling OpenAI API...")
        openai_key = os.getenv('OPENAI_API_KEY')
        
        import requests
        import json
        
        # Clean base64
        clean_base64 = image_data.split('base64,')[1] if 'base64,' in image_data else image_data
        
        headers = {
            "Authorization": f"Bearer {openai_key}",
            "Content-Type": "application/json"
        }
        
        payload = {
            "model": "gpt-4o",
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": "What food items do you see in this image? List them one per line."
                        },
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/jpeg;base64,{clean_base64}"
                            }
                        }
                    ]
                }
            ],
            "temperature": 0.1,
            "max_tokens": 1200
        }
        
        response = requests.post(
            "https://api.openai.com/v1/chat/completions",
            headers=headers,
            data=json.dumps(payload),
            timeout=60
        )
        
        print(f"[detect_food] API response status: {response.status_code}")
        
        if response.status_code == 200:
            result = response.json()
            
            if 'choices' in result and len(result['choices']) > 0:
                content = result['choices'][0]['message']['content']
                food_items = [item.strip() for item in content.split('\n') if item.strip()]
                print(f"[detect_food] Detected food items: {food_items}")
                
                if food_items:
                    state.nutrition_facts = {food: None for food in food_items}
                    # CRITICAL: Set agent_response for chat display
                    state.agent_response = ", ".join(food_items)
                    print(f"[detect_food] Setting agent_response: {state.agent_response}")
                else:
                    state.agent_response = "No food detected"
                    print(f"[detect_food] Setting agent_response: {state.agent_response}")
            else:
                state.agent_response = "Invalid API response"
                print(f"[detect_food] Setting agent_response: {state.agent_response}")
        else:
            error_text = response.text[:100]
            state.agent_response = f"API error: {error_text}"
            print(f"[detect_food] Setting agent_response: {state.agent_response}")
            
    except Exception as e:
        print(f"[detect_food] Exception: {e}")
        state.agent_response = f"Detection failed: {str(e)}"
        print(f"[detect_food] Setting agent_response: {state.agent_response}")
    
    # CRITICAL: Always ensure agent_response is set
    if not hasattr(state, 'agent_response') or not state.agent_response:
        state.agent_response = "Detection completed"
        print(f"[detect_food] Fallback agent_response: {state.agent_response}")
    
    print(f"[detect_food] Final agent_response: {state.agent_response}")
    print("="*60)
    return state


def store_entry(state: GraphState) -> GraphState:
    """
    Persistence-stage runnable - PRESERVES AGENT RESPONSE
    Only processes nutrition data, preserves existing agent_response
    """
    print("\n" + "="*50)
    print("[store_entry] Starting nutrition data storage...")
    print(f"[store_entry] Current agent_response: {getattr(state, 'agent_response', 'None')}")
    print("="*50)
    
    # CRITICAL: Preserve existing agent_response
    original_agent_response = getattr(state, 'agent_response', None)
    
    if not state.nutrition_facts:
        print("[store_entry] No nutrition facts to store")
        # Don't change agent_response if it already exists
        if not original_agent_response:
            state.agent_response = "No food detected"
        print(f"[store_entry] Preserving agent_response: {state.agent_response}")
        return state

    print(f"[store_entry] Processing {len(state.nutrition_facts)} food items...")
    updated: Dict[str, Any] = {}
    successful_items = []
    
    for food in list(state.nutrition_facts.keys()):
        try:
            record = NutritionDB.lookup(food)
            NutritionDB.insert(food, record)
            updated[food] = record
            successful_items.append(food)
            print(f"[store_entry] Stored: {food}")
            
        except Exception as e:
            print(f"[store_entry] Failed: {food} - {e}")
            fallback_record = {
                "calories": 0, "protein": 0, "fat": 0, "carbs": 0,
                "food": food, "error": str(e)
            }
            updated[food] = fallback_record

    state.nutrition_facts = updated
    state.db_record_id = str(uuid.uuid4())
    
    # CRITICAL: Only update agent_response if original was empty or invalid
    if not original_agent_response or original_agent_response in ["No food detected", "Detection completed"]:
        if successful_items:
            valid_items = [item for item in successful_items if item.lower() not in ["unidentified food item", "unknown"]]
            if valid_items:
                state.agent_response = ", ".join(valid_items)
            else:
                state.agent_response = "Invalid data"
        else:
            state.agent_response = "Storage failed"
    else:
        # Keep the original response from detect_food
        state.agent_response = original_agent_response
    
    print(f"[store_entry] Final agent_response: {state.agent_response}")
    print(f"[store_entry] Storage complete, record ID: {state.db_record_id}")
    print("="*50)
    return state


def debug_input_format(state: GraphState) -> GraphState:
    """Debug helper function"""
    print("=== DEBUG INPUT FORMAT ===")
    print(f"user_input type: {type(state.user_input)}")
    print(f"user_input content: {state.user_input}")
    print(f"chat_history length: {len(state.chat_history)}")
    print("=== END DEBUG ===")
    return state


def run_environment_check():
    """Run environment check and basic functionality test"""
    print("\nWABI Food Detection - Environment Check")
    print("="*50)
    
    # Check environment variables
    env_issues = check_environment()
    if env_issues:
        for issue in env_issues:
            print(f"Error: {issue}")
        return False
    else:
        print("Environment OK")
    
    # Test basic functionality
    try:
        test_state = GraphState()
        test_state.user_input = "test input without image"
        result_state = detect_food(test_state)
        print(f"Function test: {result_state.agent_response}")
        return True
        
    except Exception as e:
        print(f"Test failed: {e}")
        return False


if __name__ == "__main__":
    run_environment_check()