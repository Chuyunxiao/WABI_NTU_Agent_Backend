"""
LangGraph orchestration - FIXED MESSAGE TRACKING AND DATA PRESERVATION

✅ Fixed: Properly tracks processed messages to avoid reprocessing
✅ Fixed: Preserves original image data while creating display messages
✅ Fixed: Handles new inputs correctly without losing previous data
"""

from __future__ import annotations

import sys
import os
from pathlib import Path

# Add project root directory to Python path
project_root = Path(__file__).parent.parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from typing import TYPE_CHECKING
from langchain_core.messages import HumanMessage, AIMessage
from .state import GraphState

from langgraph_app.agents.food_recognition.agent import detect_food, store_entry

if TYPE_CHECKING:
    from langgraph.graph import StateGraph, END, START

import logging

if os.getenv("LANGGRAPH_DEBUG") == "1":
    logging.basicConfig(level=logging.DEBUG, format="%(message)s")

try:
    from langgraph.graph import StateGraph, END, START
except ImportError:
    class _StubGraph:
        def __init__(self, _state_schema):
            pass
        def add_node(self, *_args, **_kwargs):
            return self
        def add_edge(self, *_args, **_kwargs):
            return self
        def compile(self):
            return self
        def invoke(self, state):
            return state
        def enable_tracing(self):
            return self
    StateGraph = _StubGraph
    END = START = "<END_OR_START>"


def _trace(node_name: str):
    """Debug tracing helper"""
    def decorator(fn):
        def wrapper(*args, **kwargs):
            logging.debug(">> %s.enter", node_name)
            if args and hasattr(args[0], "__dict__"):
                state = args[0]
                logging.debug("   [STATE in] intent=%s, agent_response=%s",
                              getattr(state, "intent", None),
                              getattr(state, "agent_response", None))
            result = fn(*args, **kwargs)
            if hasattr(result, "__dict__"):
                state_out = result
                logging.debug("   [STATE out] intent=%s, agent_response=%s",
                              getattr(state_out, "intent", None),
                              getattr(state_out, "agent_response", None))
            logging.debug("<< %s.exit", node_name)
            return result
        return wrapper
    return decorator


def extract_user_input_from_dict_message(message_dict):
    """Extract user input from LangGraph Studio's dict message format"""
    print(f"[extract_user_input_from_dict_message] Processing dict message")
    
    if not isinstance(message_dict, dict) or 'content' not in message_dict:
        return "", False, None
    
    content = message_dict['content']
    print(f"[extract_user_input_from_dict_message] Found content: {type(content)}")
    
    if isinstance(content, list):
        print(f"[extract_user_input_from_dict_message] Processing {len(content)} content blocks")
        
        text_parts = []
        has_image = False
        
        for i, block in enumerate(content):
            if isinstance(block, dict):
                print(f"[extract_user_input_from_dict_message] Block {i}: {list(block.keys())}")
                
                # Extract text
                if block.get('type') == 'text' and 'text' in block:
                    text_content = block['text'].strip()
                    if text_content:
                        text_parts.append(text_content)
                        print(f"[extract_user_input_from_dict_message] Found text: '{text_content}'")
                
                # Check for image
                if (block.get('type') in ['image', 'image_url'] or 
                    block.get('source_type') == 'base64'):
                    has_image = True
                    print(f"[extract_user_input_from_dict_message] Found image in block {i}")
        
        combined_text = ' '.join(text_parts) if text_parts else ""
        print(f"[extract_user_input_from_dict_message] Result: text='{combined_text}', has_image={has_image}")
        
        return combined_text, has_image, content
    
    elif isinstance(content, str):
        print(f"[extract_user_input_from_dict_message] Simple string content: '{content[:50]}...'")
        return content, False, content
    
    return "", False, None


def extract_input_from_messages(state: GraphState):
    """
    Extract new user input from messages - FIXED VERSION
    
    ✅ Properly tracks processed messages using persistent state field
    ✅ Preserves original data while creating display messages
    """
    print(f"[extract_input_from_messages] Starting extraction from {len(state.chat_history)} messages")
    
    # Use a persistent state field instead of temporary attribute
    if not hasattr(state, 'processed_message_count'):
        state.processed_message_count = 0
    
    processed_messages = state.processed_message_count
    print(f"[extract_input_from_messages] Previously processed: {processed_messages} messages")
    
    # Look at new messages only
    if processed_messages >= len(state.chat_history):
        print(f"[extract_input_from_messages] No new messages to process")
        return state
    
    new_messages = state.chat_history[processed_messages:]
    print(f"[extract_input_from_messages] Checking {len(new_messages)} new messages")
    
    for i, message in enumerate(new_messages):
        abs_index = processed_messages + i
        print(f"[extract_input_from_messages] Examining message {abs_index}")
        print(f"  Type: {type(message)}")
        print(f"  Class: {message.__class__.__name__}")
        
        # Handle dict messages (new user input from LangGraph Studio)
        if isinstance(message, dict):
            print(f"[extract_input_from_messages] Processing dict message - this is a new user input!")
            
            text_content, has_image, raw_content = extract_user_input_from_dict_message(message)
            
            if text_content or has_image:
                print(f"[extract_input_from_messages] SUCCESS: Found new user input")
                print(f"  Text: '{text_content}'")
                print(f"  Has image: {has_image}")
                
                # Set user_input for processing (preserve original data)
                state.user_input = raw_content
                
                # Create display text
                display_text = text_content if text_content else ""
                if has_image:
                    if display_text:
                        display_text = f"{display_text} [with image]"
                    else:
                        display_text = "[Image uploaded]"
                
                # Replace the dict with proper HumanMessage for display
                if display_text:
                    human_message = HumanMessage(content=display_text)
                    state.chat_history[abs_index] = human_message
                    print(f"[extract_input_from_messages] Created display message: '{display_text}'")
                
                # ✅ CRITICAL: Update processed count ONLY after finding new input
                state.processed_message_count = abs_index + 1
                print(f"[extract_input_from_messages] Updated processed count to: {state.processed_message_count}")
                
                return state
        
        # Skip HumanMessage and AIMessage (already processed or our own responses)
        elif isinstance(message, (HumanMessage, AIMessage)):
            print(f"[extract_input_from_messages] Skipping {message.__class__.__name__} (already processed)")
            continue
    
    print(f"[extract_input_from_messages] No new user input found in new messages")
    return state


def reset_state(state: GraphState) -> GraphState:
    """Reset processing state and extract new input"""
    print(f"[reset_state] Starting state reset")
    
    # Extract new input from messages
    state = extract_input_from_messages(state)
    
    print(f"[reset_state] After extraction:")
    print(f"  user_input type: {type(state.user_input)}")
    print(f"  processed_message_count: {getattr(state, 'processed_message_count', 'None')}")
    if state.user_input:
        if isinstance(state.user_input, str):
            print(f"  user_input: '{state.user_input[:50]}...'")
        elif isinstance(state.user_input, list):
            print(f"  user_input: list with {len(state.user_input)} items")
        else:
            print(f"  user_input exists: {bool(state.user_input)}")
    
    # Clear processing state but preserve user_input and message tracking
    state.intent = None
    state.agent_response = None
    state.nutrition_facts = None
    state.db_record_id = None
    
    return state


def append_history(state: GraphState) -> GraphState:
    """Validate input processing"""
    print(f"[append_history] Validation complete")
    print(f"  user_input: {type(state.user_input)}")
    print(f"  chat_history length: {len(state.chat_history)}")
    return state


def route_recognition_intent(state: GraphState) -> GraphState:
    """Route based on input type"""
    print(f"[route_recognition_intent] Routing input")
    
    def has_image_data(data):
        if isinstance(data, list):
            for item in data:
                if isinstance(item, dict):
                    if (item.get('source_type') == 'base64' and 
                        item.get('mime_type', '').startswith('image/')):
                        return True
                    if item.get('type') in ['image', 'image_url']:
                        return True
        return False
    
    # Check for image
    if has_image_data(state.user_input):
        state.intent = "recognition"
        print("[route_recognition_intent] Image detected -> recognition")
    else:
        # Extract text for analysis
        text = ""
        if isinstance(state.user_input, str):
            text = state.user_input.lower()
        elif isinstance(state.user_input, list):
            for item in state.user_input:
                if isinstance(item, dict) and item.get('type') == 'text':
                    text += item.get('text', '').lower() + ' '
        
        text = text.strip()
        print(f"[route_recognition_intent] Text: '{text[:30]}...'")
        
        # Check for exit
        exit_keywords = ["bye", "goodbye", "exit", "quit", "stop", "end"]
        if any(keyword in text for keyword in exit_keywords):
            state.intent = "exit"
            print("[route_recognition_intent] Exit keyword -> exit")
        else:
            state.intent = "recognition"
            print("[route_recognition_intent] Default -> recognition")
    
    print(f"[route_recognition_intent] Final intent: {state.intent}")
    return state


def simple_output_for_testing(state: GraphState) -> GraphState:
    """Generate output based on results"""
    print(f"[simple_output_for_testing] Generating output")
    
    existing_response = getattr(state, 'agent_response', None)
    if existing_response and existing_response not in [
        "Detection completed", "No food detected", "Please upload food image", "Configuration error"
    ]:
        print(f"[simple_output_for_testing] Using existing response")
        return state
    
    if hasattr(state, "intent") and state.intent == "exit":
        state.agent_response = "Goodbye! Feel free to upload more food images anytime."
    elif hasattr(state, "nutrition_facts") and state.nutrition_facts:
        food_names = list(state.nutrition_facts.keys())
        valid_foods = [f for f in food_names if f.lower() not in ["unidentified food item", "unknown"]]
        if valid_foods:
            state.agent_response = f"I can see: {', '.join(valid_foods)}"
        else:
            state.agent_response = "I couldn't identify the food items clearly."
    else:
        state.agent_response = "Please upload a food image for recognition."
    
    return state


def final_output(state: GraphState) -> GraphState:
    """Add response to chat history for display"""
    print(f"[final_output] Adding response to chat history")
    
    if not state.agent_response:
        state.agent_response = "Ready to help with food recognition!"
    
    ai_message = AIMessage(content=state.agent_response)
    state.chat_history.append(ai_message)
    
    print(f"[final_output] Total messages: {len(state.chat_history)}")
    return state


def create_graph() -> StateGraph:
    """Create the LangGraph"""
    sg = StateGraph(GraphState)

    # Add nodes
    sg.add_node("reset_state", _trace("reset_state")(reset_state))
    sg.add_node("append_history", _trace("append_history")(append_history))
    sg.add_node("router", _trace("router")(route_recognition_intent))
    sg.add_node("detect_food", _trace("detect_food")(detect_food))
    sg.add_node("store_entry", _trace("store_entry")(store_entry))
    sg.add_node("simple_output", _trace("simple_output")(simple_output_for_testing))
    sg.add_node("final_output", _trace("final_output")(final_output))

    # Add edges
    sg.add_edge(START, "reset_state")
    sg.add_edge("reset_state", "append_history")
    sg.add_edge("append_history", "router")

    # Conditional routing
    sg.add_conditional_edges(
        "router",
        lambda s: s.intent,
        {
            "recognition": "detect_food",
            "exit": "simple_output",
        },
    )

    # Recognition flow
    sg.add_edge("detect_food", "store_entry")
    sg.add_edge("store_entry", "simple_output")

    # Final output
    sg.add_edge("simple_output", "final_output")
    sg.add_edge("final_output", END)

    return sg.compile()


if __name__ == "__main__":
    print("LangGraph - Message Tracking and Data Preservation Fixed")
    print("Now properly handles new inputs without losing data")