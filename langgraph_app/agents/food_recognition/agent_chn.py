"""
Food Recognition Agent - FINAL DEBUG VERSION (ENGLISH)

✅ Optimized for LangGraph Studio image input handling
✅ Fixed LangGraph Studio image format recognition issues
✅ Added detailed debugging information
✅ Handles Studio's special input formats
✅ Simple response: shows only food names when successful
✅ All content in English
"""

from __future__ import annotations

import uuid
import os
from typing import Dict, Any, List
from langchain_core.messages import BaseMessage, HumanMessage

from langgraph_app.orchestrator.state import GraphState
from .prompts import HUMAN_SUMMARY_PROMPT

# ✅ Improved import strategy with multiple fallback options
def safe_import_mcp_clients():
    """Safe import of MCP clients with multiple fallback options and detailed error info"""
    try:
        # Option 1: Direct import
        from langgraph_app.mcp_clients.nutrition_db_client import NutritionDB, NutritionRecord
        from langgraph_app.mcp_clients.vision_api_client import VisionAPI
        print("[import] ✅ Successfully imported MCP clients directly")
        return NutritionDB, NutritionRecord, VisionAPI, None
        
    except ImportError as e1:
        print(f"[import] Direct import failed: {e1}")
        try:
            # Option 2: Import from __init__.py
            from langgraph_app.mcp_clients import NutritionDB, NutritionRecord, VisionAPI
            print("[import] ✅ Successfully imported MCP clients from __init__.py")
            return NutritionDB, NutritionRecord, VisionAPI, None
            
        except ImportError as e2:
            print(f"[import] __init__.py import failed: {e2}")
            print("[import] ⚠️  Creating placeholder classes for testing")
            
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
                        print("[PlaceholderVisionAPI] ⚠️  OPENAI_API_KEY not found!")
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
    """
    Extract image data from various LangGraph Studio input formats.
    ✅ Optimized for LangGraph Studio image input handling
    
    Args:
        user_input: Can be various formats from LangGraph Studio:
            - String (text or base64)  
            - Bytes (raw image data)
            - List of content blocks with source_type: 'base64'
            - BaseMessage with multimodal content
            - Dict with LangGraph Studio format
            
    Returns:
        Image data in a format that VisionAPI can process
    """
    print(f"[extract_image_from_input] 🔍 Processing user_input type: {type(user_input)}")
    print(f"[extract_image_from_input] 📋 Raw input preview: {str(user_input)[:200]}...")
    
    # Handle different input types
    if isinstance(user_input, bytes):
        print(f"[extract_image_from_input] ✅ Detected raw image bytes ({len(user_input)} bytes)")
        return user_input
        
    elif isinstance(user_input, str):
        # Could be text, base64, or data URI
        if user_input.startswith('data:image/'):
            print("[extract_image_from_input] ✅ Detected data URI image")
            return user_input
        elif len(user_input) > 100 and user_input.replace('+', '').replace('/', '').replace('=', '').replace('-', '').replace('_', '').isalnum():
            # Likely base64 encoded image
            print(f"[extract_image_from_input] ✅ Detected base64 image string ({len(user_input)} chars)")
            return user_input
        else:
            print(f"[extract_image_from_input] ❌ Text input detected (not image): {user_input[:50]}...")
            return None
            
    elif isinstance(user_input, list):
        # LangGraph Studio content blocks format
        print(f"[extract_image_from_input] 🎯 Processing LangGraph Studio content blocks ({len(user_input)} items)")
        
        # ✅ Special handling for LangGraph Studio format
        for i, item in enumerate(user_input):
            print(f"[extract_image_from_input] 🔍 Block {i}: type={type(item)}")
            
            if isinstance(item, dict):
                print(f"[extract_image_from_input] 📋 Block {i} keys: {list(item.keys())}")
                print(f"[extract_image_from_input] 📋 Block {i} content: {item}")
                
                # ✅ Handle LangGraph Studio's source_type: base64 format
                if item.get('source_type') == 'base64' and item.get('mime_type', '').startswith('image/'):
                    print(f"[extract_image_from_input] ✅ Found LangGraph Studio base64 image in block {i}")
                    
                    # Look for actual base64 data - try multiple possible field names
                    for data_key in ['data', 'content', 'source', 'base64_data', 'image_data', 'value']:
                        if data_key in item and item[data_key]:
                            data = item[data_key]
                            print(f"[extract_image_from_input] 🎯 Found image data in '{data_key}' field ({len(str(data))} chars)")
                            
                            if isinstance(data, str) and len(data) > 100:
                                return data
                            elif isinstance(data, bytes):
                                return data
                    
                    # If no explicit data field found, return the whole item for further processing
                    print(f"[extract_image_from_input] 🔄 No explicit data field, returning item for further processing")
                    return item
                
                # Check if filename suggests this is an image
                if 'filename' in item:
                    filename = str(item['filename']).lower()
                    if any(ext in filename for ext in ['.jpg', '.jpeg', '.png', '.gif', '.bmp', '.webp']):
                        print(f"[extract_image_from_input] 📁 Found image filename: {item['filename']}")
                        # This item might contain image data, continue processing
                        
                        # Look for data in this item or subsequent items
                        for data_key in ['data', 'content', 'source', 'base64_data', 'image_data']:
                            if data_key in item and item[data_key]:
                                data = item[data_key]
                                if isinstance(data, (str, bytes)) and len(str(data)) > 100:
                                    print(f"[extract_image_from_input] 🎯 Found data with filename: {data_key}")
                                    return data
                
                # Standard format checks
                if item.get('type') == 'image_url':
                    image_url = item.get('image_url', {}).get('url')
                    if image_url:
                        print(f"[extract_image_from_input] ✅ Found standard image_url in block {i}")
                        return image_url
                
                elif item.get('type') == 'image':
                    source = item.get('source', {})
                    if source.get('type') == 'base64':
                        data = source.get('data')
                        media_type = source.get('media_type', 'image/jpeg')
                        if data:
                            print(f"[extract_image_from_input] ✅ Found standard base64 image in block {i}")
                            return f"data:{media_type};base64,{data}"
                
                # Recursively check nested content
                if 'content' in item:
                    nested_result = extract_image_from_input(item['content'])
                    if nested_result:
                        return nested_result
            
            # ✅ Handle strings directly in list (might be base64)
            elif isinstance(item, str):
                if len(item) > 100:
                    if item.startswith('data:image/'):
                        print(f"[extract_image_from_input] ✅ Found data URI string in list item {i}")
                        return item
                    elif item.replace('+', '').replace('/', '').replace('=', '').replace('-', '').replace('_', '').isalnum():
                        print(f"[extract_image_from_input] ✅ Found base64 string in list item {i}")
                        return item
        
        print("[extract_image_from_input] ❌ No image found in content blocks after thorough search")
        return None
        
    elif isinstance(user_input, BaseMessage):
        # LangChain message format
        print("[extract_image_from_input] 📝 Processing BaseMessage")
        if hasattr(user_input, 'content'):
            return extract_image_from_input(user_input.content)
        return None
        
    elif isinstance(user_input, dict):
        # Dictionary format - might be a single LangGraph Studio item
        print(f"[extract_image_from_input] 📋 Processing dictionary input, keys: {list(user_input.keys())}")
        print(f"[extract_image_from_input] 📋 Dictionary content: {user_input}")
        
        # ✅ Priority check for LangGraph Studio format
        if user_input.get('source_type') == 'base64' and user_input.get('mime_type', '').startswith('image/'):
            print("[extract_image_from_input] ✅ Found LangGraph Studio base64 image format in dict")
            
            # Look for actual data
            for data_key in ['data', 'content', 'source', 'base64_data', 'image_data', 'value']:
                if data_key in user_input and user_input[data_key]:
                    data = user_input[data_key]
                    print(f"[extract_image_from_input] 🎯 Found image data in '{data_key}' field")
                    return data
            
            # If no explicit data field found, return the whole dictionary
            print("[extract_image_from_input] 🔄 No explicit data field in dict, returning for further processing")
            return user_input
        
        # Standard field checks
        if 'image' in user_input:
            print("[extract_image_from_input] ✅ Found 'image' key")
            return user_input['image']
        
        if 'content' in user_input:
            return extract_image_from_input(user_input['content'])
        
        # Standard message format
        if user_input.get('type') == 'image_url':
            return user_input.get('image_url', {}).get('url')
        elif user_input.get('type') == 'image':
            source = user_input.get('source', {})
            if source.get('type') == 'base64':
                data = source.get('data')
                media_type = source.get('media_type', 'image/jpeg')
                if data:
                    return f"data:{media_type};base64,{data}"
        
        return None
    
    else:
        print(f"[extract_image_from_input] ❌ Unhandled input type: {type(user_input)}")
        return None


def detect_food(state: GraphState) -> GraphState:
    """Debug version - detailed OpenAI API call inspection with simple response"""
    
    print("\n" + "="*60)
    print("[detect_food] 🔍 DEBUGGING OpenAI API Call...")
    print("="*60)
    
    # 1. Environment check
    openai_key = os.getenv('OPENAI_API_KEY')
    print(f"[DEBUG] OPENAI_API_KEY exists: {bool(openai_key)}")
    if openai_key:
        print(f"[DEBUG] OPENAI_API_KEY length: {len(openai_key)}")
        print(f"[DEBUG] OPENAI_API_KEY preview: {openai_key[:10]}...{openai_key[-10:]}")
    
    # 2. Extract image data
    print(f"[DEBUG] user_input type: {type(state.user_input)}")
    image_data = extract_image_from_input(state.user_input)
    
    if image_data is None:
        print("[DEBUG] ❌ No image data found")
        state.agent_response = "Please upload food image"
        return state
    
    print(f"[DEBUG] ✅ Image data found, type: {type(image_data)}")
    
    # 3. If it's a string, check length and content
    if isinstance(image_data, str):
        print(f"[DEBUG] Base64 string length: {len(image_data)}")
        print(f"[DEBUG] Base64 preview: {image_data[:50]}...{image_data[-20:]}")
        
        # Check if it's valid base64
        try:
            import base64
            decoded = base64.b64decode(image_data)
            print(f"[DEBUG] ✅ Valid base64, decoded length: {len(decoded)} bytes")
            
            # Check if it's a valid image
            from PIL import Image
            import io
            img = Image.open(io.BytesIO(decoded))
            print(f"[DEBUG] ✅ Valid image: {img.format}, {img.size}, {img.mode}")
            
        except Exception as e:
            print(f"[DEBUG] ❌ Base64 decode error: {e}")
            state.agent_response = f"Invalid image data format: {e}"
            return state
    
    # 4. Manually test OpenAI API call
    print("[DEBUG] 🚀 Testing OpenAI API call manually...")
    
    try:
        import requests
        import json
        
        # Ensure it's clean base64 string (remove possible data URI prefix)
        if isinstance(image_data, str):
            if 'base64,' in image_data:
                clean_base64 = image_data.split('base64,')[1]
            else:
                clean_base64 = image_data
        else:
            clean_base64 = str(image_data)
        
        print(f"[DEBUG] Clean base64 length: {len(clean_base64)}")
        
        # Prepare OpenAI request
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
        
        print("[DEBUG] 📡 Sending request to OpenAI...")
        response = requests.post(
            "https://api.openai.com/v1/chat/completions",
            headers=headers,
            data=json.dumps(payload),
            timeout=60
        )
        
        print(f"[DEBUG] Response status: {response.status_code}")
        print(f"[DEBUG] Response headers: {dict(response.headers)}")
        
        if response.status_code == 200:
            result = response.json()
            print(f"[DEBUG] ✅ OpenAI API success!")
            print(f"[DEBUG] Response: {json.dumps(result, indent=2)}")
            
            if 'choices' in result and len(result['choices']) > 0:
                content = result['choices'][0]['message']['content']
                print(f"[DEBUG] AI Response: {content}")
                
                # Parse food items
                food_items = [item.strip() for item in content.split('\n') if item.strip()]
                print(f"[DEBUG] Parsed food items: {food_items}")
                
                if food_items:
                    state.nutrition_facts = {food: None for food in food_items}
                    # ✅ Simple response: just show food names
                    state.agent_response = f"{', '.join(food_items)}"
                else:
                    state.agent_response = "No food detected in response"
            else:
                state.agent_response = "Invalid OpenAI response format"
        else:
            error_text = response.text
            print(f"[DEBUG] ❌ OpenAI API error: {error_text}")
            state.agent_response = f"OpenAI API call failed ({response.status_code}): {error_text[:100]}"
    
    except Exception as e:
        print(f"[DEBUG] ❌ Exception during OpenAI call: {e}")
        import traceback
        print(f"[DEBUG] Traceback: {traceback.format_exc()}")
        state.agent_response = f"API call exception: {str(e)}"
    
    print("="*60)
    return state

def store_entry(state: GraphState) -> GraphState:  # noqa: D401
    """
    Persistence-stage runnable - SIMPLE RESPONSE VERSION

    For each detected food, fetch nutrition data from NutritionDB and insert it
    (idempotent with current stub). Updates ``state.nutrition_facts`` with the
    full records and sets ``state.db_record_id`` to a UUID4 string.
    
    ✅ Simple response: shows only food names when successful
    """
    print("\n" + "="*50)
    print("[store_entry] 💾 Starting nutrition data storage...")
    print("="*50)
    
    if not state.nutrition_facts:  # Nothing to do
        print("[store_entry] ❌ No nutrition facts to store")
        # ✅ If no nutrition data to store, set appropriate response
        if not state.agent_response:
            state.agent_response = "No food detected"
        return state

    print(f"[store_entry] Processing {len(state.nutrition_facts)} food items...")
    updated: Dict[str, Any] = {}
    successful_items = []
    failed_items = []
    
    for food in list(state.nutrition_facts.keys()):
        print(f"[store_entry] 🔍 Looking up nutrition data for: {food}")
        try:
            record = NutritionDB.lookup(food)
            print(f"[store_entry] Retrieved record: {record}")
            
            NutritionDB.insert(food, record)  # Safe no-op with current stub
            updated[food] = record
            successful_items.append(food)
            print(f"[store_entry] ✅ Successfully stored nutrition data for: {food}")
            
        except Exception as e:
            print(f"[store_entry] ❌ Failed to store nutrition data for {food}: {e}")
            failed_items.append(food)
            
            # Create a fallback record
            if hasattr(NutritionRecord, '__init__'):
                # If it's a real NutritionRecord class
                fallback_record = NutritionRecord(
                    calories=0, protein=0, fat=0, carbs=0, 
                    raw={"food": food, "error": str(e)}
                )
            else:
                # If it's a placeholder, use dictionary
                fallback_record = {
                    "calories": 0, "protein": 0, "fat": 0, "carbs": 0,
                    "food": food, "error": str(e)
                }
            updated[food] = fallback_record

    state.nutrition_facts = updated
    state.db_record_id = str(uuid.uuid4())
    
    # ✅ Simple response: show only food names when successful (key fix)
    if successful_items:
        # Filter out error items
        valid_items = [item for item in successful_items if item.lower() not in ["unidentified food item", "unknown"]]
        
        if valid_items:
            # ✅ Simple: just show food names, separated by comma
            state.agent_response = ", ".join(valid_items)
        else:
            state.agent_response = "Invalid data retrieved"
    else:
        state.agent_response = "Data retrieval failed"
    
    print(f"[store_entry] 📊 Final summary:")
    print(f"  - Record ID: {state.db_record_id}")
    print(f"  - Successful items: {successful_items}")
    print(f"  - Failed items: {failed_items}")
    print(f"  - Agent response: {state.agent_response}")
    print("="*50 + "\n")
    
    return state


def debug_input_format(state: GraphState) -> GraphState:
    """
    Debug helper function to inspect input formats.
    Can be added as a temporary node to understand what LangGraph Studio sends.
    """
    print("=== DEBUG INPUT FORMAT ===")
    print(f"user_input type: {type(state.user_input)}")
    print(f"user_input content: {state.user_input}")
    print(f"chat_history length: {len(state.chat_history)}")
    
    if state.chat_history:
        for i, msg in enumerate(state.chat_history[-3:]):  # Last 3 messages
            print(f"Message {i}: type={type(msg)}, content_type={type(getattr(msg, 'content', None))}")
            if hasattr(msg, 'content') and isinstance(msg.content, list):
                for j, block in enumerate(msg.content):
                    print(f"  Block {j}: {type(block)} - {block}")
    
    print("=== END DEBUG ===")
    return state


def run_environment_check():
    """Run environment check and basic functionality test"""
    print("\n🔧 WABI Food Detection - Environment Check (Final Debug Version)")
    print("="*60)
    
    # 1. Check environment variables
    print("1. Checking environment variables...")
    env_issues = check_environment()
    if env_issues:
        for issue in env_issues:
            print(f"   ❌ {issue}")
        return False
    else:
        print("   ✅ Environment variables OK")
    
    # 2. Check imports
    print("\n2. Checking imports...")
    if import_error:
        print(f"   ❌ Import issues: {import_error}")
    else:
        print("   ✅ All imports successful")
    
    # 3. Test basic functionality
    print("\n3. Testing basic functionality...")
    try:
        # Create test state
        test_state = GraphState()
        test_state.user_input = "test input without image"
        
        # Test detect_food function
        result_state = detect_food(test_state)
        print(f"   ✅ detect_food function works")
        print(f"   Result: {result_state.agent_response}")
        
    except Exception as e:
        print(f"   ❌ Basic functionality test failed: {e}")
        return False
    
    print("\n" + "="*60)
    return True


if __name__ == "__main__":
    # Run environment check when executing this file directly
    run_environment_check()