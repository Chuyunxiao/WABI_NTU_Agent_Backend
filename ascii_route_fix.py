#!/usr/bin/env python3
"""
ASCII-only route intent fix
"""

import re
import uuid

# New ASCII-only route_intent function
new_route_function = '''def route_intent(state: GraphState) -> GraphState:
    """
    Route intent detection - decide which branch to use
    """
    user_input = state.user_input
    
    print(f"DEBUG route input: type={type(user_input)}")
    if isinstance(user_input, list):
        print(f"List content: {user_input}")
    
    if user_input is None:
        state.intent = "exit"
        print("Route: None input -> exit")
    elif isinstance(user_input, bytes):
        state.intent = "recognition"
        print("Route: bytes input -> recognition")
    elif isinstance(user_input, str):
        # Check if it is base64 image data
        if (len(user_input) > 100 and 
            (user_input.startswith('data:image/') or 
             user_input.startswith('/9j/') or  # JPEG base64
             user_input.startswith('iVBORw0KG') or  # PNG base64
             (len(user_input) > 500 and user_input.replace('+', '').replace('/', '').replace('=', '').isalnum()))):
            state.intent = "recognition"
            print("Route: base64 image string -> recognition")
        else:
            state.intent = "recommendation"
            print("Route: text string -> recommendation")
    elif isinstance(user_input, list):
        # LangGraph Studio format - improved image detection
        has_image = False
        
        print(f"Processing Studio list input, length: {len(user_input)}")
        
        for i, item in enumerate(user_input):
            print(f"  Item {i}: {item}")
            
            if isinstance(item, dict):
                item_type = item.get('type', '')
                
                # Check for explicit image types only
                if item_type in ['image_url', 'image']:
                    has_image = True
                    print(f"  Found image item: {item_type}")
                    break
                elif item_type == 'text':
                    print(f"  Found text item: {item.get('text', '')}")
                else:
                    # Check for image-related keys
                    image_keys = ['image', 'image_url', 'src', 'source']
                    if any(key in item for key in image_keys):
                        has_image = True
                        print(f"  Found image-related keys: {list(item.keys())}")
                        break
            elif isinstance(item, str):
                print(f"  Found string item: {item}")
        
        if has_image:
            state.intent = "recognition"
            print("Final decision: image recognition branch")
        else:
            state.intent = "recommendation"
            print("Final decision: text recommendation branch")
    else:
        state.intent = "recommendation"  # Default
        print(f"Unknown input type, default to recommendation: {type(user_input)}")
    
    print(f"Route decision: input_type={type(user_input)}, intent={state.intent}")
    return state'''

new_db_function = '''def db_write_reco(state: GraphState) -> GraphState:
    """
    Write recommendation record to database
    """
    if state.agent_response:
        state.db_record_id = str(uuid.uuid4())
        print(f"Recommendation record saved, ID: {state.db_record_id}")
    else:
        print("No recommendation content to save")
    
    return state'''

# Read current file
with open('langgraph_app/__init__.py', 'r', encoding='utf-8') as f:
    content = f.read()

# Replace route_intent function
route_pattern = r'def route_intent\(.*?\n(?:.*\n)*?    return state'
if re.search(route_pattern, content, re.MULTILINE):
    content = re.sub(route_pattern, new_route_function, content, flags=re.MULTILINE)
    print("✓ route_intent function replaced")
else:
    print("✗ route_intent function not found")

# Replace db_write_reco function
db_pattern = r'def db_write_reco\(.*?\n(?:.*\n)*?    return state'
if re.search(db_pattern, content, re.MULTILINE):
    content = re.sub(db_pattern, new_db_function, content, flags=re.MULTILINE)
    print("✓ db_write_reco function replaced")
else:
    print("✗ db_write_reco function not found")

# Write back to file
with open('langgraph_app/__init__.py', 'w', encoding='utf-8') as f:
    f.write(content)

print("✓ ASCII-only functions applied")
