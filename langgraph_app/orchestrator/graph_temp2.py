"""
LangGraph orchestration - COMPLETE INPUT CAPTURE FIX (Optimized Version)

✅ Fixed: Direct input capture from LangGraph invocation parameters
✅ Fixed: Multi-turn conversation handling  
✅ Fixed: Proper message extraction from LangGraph Studio
✅ Fixed: State reset between conversation turns
✅ Fixed: Image and text input routing
✅ Optimized: Standardized chat history management
"""

from __future__ import annotations

import sys
import os
from pathlib import Path
from typing import TYPE_CHECKING, Any

# Add project root directory to Python path
project_root = Path(__file__).parent.parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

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
                    block.get('source_type') == 'base64' or
                    'data' in block):
                    has_image = True
                    print(f"[extract_user_input_from_dict_message] Found image in block {i}")
        
        combined_text = ' '.join(text_parts) if text_parts else ""
        print(f"[extract_user_input_from_dict_message] Result: text='{combined_text}', has_image={has_image}")
        
        return combined_text, has_image, content
    
    elif isinstance(content, str):
        print(f"[extract_user_input_from_dict_message] Simple string content: '{content[:50]}...'")
        return content, False, content
    
    return "", False, None


def force_complete_reset(state: GraphState, **kwargs) -> GraphState:
    """
    论坛启发的解决方案：每轮完全独立处理 (修正输入查找顺序)
    忽略所有历史状态，强制重新开始
    """
    print("[force_complete_reset] === 完全独立轮次处理 ===")
    
    # 第1步：完全清除所有业务状态
    state.intent = None
    state.agent_response = None
    state.nutrition_facts = None
    state.db_record_id = None
    
    # 第2步：尝试获取当前轮次的真实输入
    current_input = None
    input_source = "未找到"
    
    # 方法A：检查kwargs（LangGraph可能通过这里传递新输入），优先级最高
    if kwargs:
        print(f"[force_complete_reset] 检查kwargs: {list(kwargs.keys())}")
        for key in ['messages', 'input', 'user_input', 'content']:
            if key in kwargs and kwargs[key]:
                current_input = kwargs[key]
                input_source = f"kwargs.{key}"
                print(f"[force_complete_reset] 从{input_source}获取输入")
                break
    
    # --- 顺序已修改 ---
    # 方法B (原方法C)：优先检查chat_history中的最新消息。
    # 这对于多轮对话至关重要，因为新输入总是被添加到历史记录的末尾。
    if current_input is None and state.chat_history:
        print(f"[force_complete_reset] 在{len(state.chat_history)}条历史中寻找最新用户输入")
        # 从后往前找，第一个非AI消息就是当前用户的输入
        for i, message in enumerate(reversed(state.chat_history)):
            # AIMessage 是我们自己的输出，要跳过
            if isinstance(message, AIMessage):
                continue
            
            # 找到了最新的用户输入 (可能是dict或HumanMessage)
            if isinstance(message, dict):
                try:
                    # 验证一下这确实是有效的用户输入
                    text_content, has_image, raw_content = extract_user_input_from_dict_message(message)
                    if text_content or has_image:
                        current_input = raw_content
                        input_source = f"chat_history[{len(state.chat_history)-1-i}](字典)"
                        print(f"[force_complete_reset] 从{input_source}获取输入")
                        break # 找到后立刻停止
                except:
                    continue
            elif hasattr(message, 'content'): # 处理 HumanMessage
                current_input = message.content
                input_source = f"chat_history[{len(state.chat_history)-1-i}].content"
                print(f"[force_complete_reset] 从{input_source}获取输入")
                break # 找到后立刻停止

    # 方法C (原方法B)：最后才检查 state.user_input，作为备用方案。
    # 这通常包含的是上一轮的旧数据。
    if current_input is None and hasattr(state, 'user_input') and state.user_input:
        print("[force_complete_reset] 警告：未在历史记录中找到新输入，尝试使用旧的 state.user_input")
        if isinstance(state.user_input, list):
            current_input = state.user_input
            input_source = "state.user_input(列表 - 旧数据)"
        elif isinstance(state.user_input, dict):
            current_input = state.user_input
            input_source = "state.user_input(字典 - 旧数据)"
        elif isinstance(state.user_input, str) and "[with image]" not in state.user_input:
            current_input = state.user_input
            input_source = "state.user_input(字符串 - 旧数据)"
    
    # 第3步：设置当前输入
    state.user_input = current_input
    
    print(f"[force_complete_reset] 最终结果:")
    print(f"  输入源: {input_source}")
    print(f"  输入类型: {type(current_input)}")
    
    if current_input is None:
        print("[force_complete_reset] 严重警告：未找到任何有效的输入源！")
    
    print("[force_complete_reset] === 重置完成 ===")
    return state


# --- MODIFICATION START ---
# This node is now responsible for standardizing the user input into a HumanMessage
# and adding it to the chat history for proper state tracking.
def append_history(state: GraphState) -> GraphState:
    """
    将当前轮次的用户输入标准化为 HumanMessage 并添加到 chat_history
    """
    print(f"[append_history] Standardizing user input and adding to history")
    
    current_input = state.user_input
    if current_input is None:
        print("[append_history] Warning: No user input found to append.")
        return state

    # 将 force_reset 节点找到的原始输入（可能是dict, list, str）封装成 HumanMessage
    # LangChain Core v0.1.27+ 支持直接将 LangGraph Studio 的字典格式作为 content
    user_message = HumanMessage(content=current_input)
    
    # 将标准化的用户消息添加到历史记录中
    state.chat_history.append(user_message)
    print(f"[append_history] Appended HumanMessage to history.")

    print(f"  chat_history length is now: {len(state.chat_history)}")
    return state
# --- MODIFICATION END ---


def route_recognition_intent(state: GraphState) -> GraphState:
    """
    Smart routing based on input content
    """
    print(f"[route_recognition_intent] Routing input")
    
    def has_image_data(data):
        """Check if data contains image information"""
        if isinstance(data, list):
            for item in data:
                if isinstance(item, dict):
                    if (item.get('source_type') == 'base64' and 
                        item.get('mime_type', '').startswith('image/')):
                        return True
                    if item.get('type') in ['image', 'image_url']:
                        return True
                    if 'data' in item and len(str(item.get('data', ''))) > 1000:
                        return True
        return False
    
    # 使用 state.user_input (由 force_reset 提供) 进行路由
    if has_image_data(state.user_input):
        state.intent = "recognition"
        print("[route_recognition_intent] Image detected -> recognition")
    else:
        text = ""
        if isinstance(state.user_input, str):
            text = state.user_input.lower()
        elif isinstance(state.user_input, list):
            for item in state.user_input:
                if isinstance(item, dict) and item.get('type') == 'text':
                    text += item.get('text', '').lower() + ' '
        
        text = text.strip()
        print(f"[route_recognition_intent] Extracted text: '{text[:50]}{'...' if len(text) > 50 else ''}'")
        
        exit_keywords = ["bye", "goodbye", "exit", "quit", "stop", "end"]
        if any(keyword in text for keyword in exit_keywords):
            state.intent = "exit"
            print("[route_recognition_intent] Exit keyword detected -> exit")
        else:
            state.intent = "recommendation"
            print("[route_recognition_intent] Text input -> recommendation")
    
    print(f"[route_recognition_intent] Final intent: {state.intent}")
    return state


def handle_recommendation(state: GraphState) -> GraphState:
    """
    Handle text-based recommendation requests
    """
    print(f"[handle_recommendation] Processing recommendation request")
    
    text_input = ""
    if isinstance(state.user_input, str):
        text_input = state.user_input.lower()
    elif isinstance(state.user_input, list):
        for item in state.user_input:
            if isinstance(item, dict) and item.get('type') == 'text':
                text_input += item.get('text', '').lower() + ' '
    
    text_input = text_input.strip()
    print(f"[handle_recommendation] Processing text: '{text_input[:100]}...'")
    
    if "breakfast" in text_input:
        state.agent_response = "Here are some healthy breakfast recommendations:\n• Overnight oats with berries and nuts\n• Greek yogurt with granola and fruit\n• Whole grain toast with avocado and eggs\n• Smoothie bowl with spinach, banana, and protein powder"
    elif "lunch" in text_input or "dinner" in text_input:
        state.agent_response = "Here are some nutritious meal suggestions:\n• Grilled chicken salad with mixed vegetables\n• Quinoa buddha bowl with roasted vegetables\n• Salmon with steamed broccoli and sweet potato\n• Lentil soup with whole grain bread"
    elif "snack" in text_input:
        state.agent_response = "Here are some healthy snack options:\n• Apple slices with almond butter\n• Mixed nuts and dried fruit\n• Greek yogurt with berries\n• Carrot sticks with hummus"
    elif any(word in text_input for word in ["what", "should", "eat", "recommend", "suggest"]):
        state.agent_response = "I can help you with meal recommendations! Here are some generally healthy options:\n• Lean proteins (chicken, fish, tofu, legumes)\n• Whole grains (quinoa, brown rice, oats)\n• Plenty of vegetables and fruits\n• Healthy fats (avocado, nuts, olive oil)\n\nWhat specific meal are you planning for?"
    else:
        user_text = text_input[:50] + "..." if len(text_input) > 50 else text_input
        state.agent_response = f"You said: '{user_text}'\n\nI can help you with:\n• Food recognition from images\n• Meal recommendations\n• Nutrition advice\n\nWhat would you like to know?"
    
    print(f"[handle_recommendation] Generated recommendation response")
    return state


def simple_output_for_testing(state: GraphState) -> GraphState:
    """
    Generate appropriate output based on processing results
    """
    print(f"[simple_output_for_testing] Generating output")
    
    existing_response = getattr(state, 'agent_response', None)
    if existing_response and existing_response not in [
        "Detection completed", "No food detected", "Please upload food image", "Configuration error"
    ]:
        print(f"[simple_output_for_testing] Using existing response from previous nodes")
        return state
    
    if hasattr(state, "intent") and state.intent == "exit":
        state.agent_response = "Goodbye! Feel free to upload more food images anytime."
        print(f"[simple_output_for_testing] Generated exit response")
        
    elif hasattr(state, "nutrition_facts") and state.nutrition_facts:
        food_names = list(state.nutrition_facts.keys())
        valid_foods = [f for f in food_names if f.lower() not in ["unidentified food item", "unknown"]]
        
        if valid_foods:
            state.agent_response = f"I can see: {', '.join(valid_foods)}"
            print(f"[simple_output_for_testing] Generated food recognition response")
        else:
            state.agent_response = "I couldn't identify the food items clearly. Please try uploading a clearer image."
            print(f"[simple_output_for_testing] Generated unclear recognition response")
            
    elif hasattr(state, "intent") and state.intent == "recognition":
        state.agent_response = "Please upload a food image for recognition, or I can provide meal recommendations if you ask."
        print(f"[simple_output_for_testing] Generated recognition prompt response")
        
    else:
        state.agent_response = "Hello! Please upload a food image for recognition, or ask me for meal recommendations."
        print(f"[simple_output_for_testing] Generated default response")
    
    print(f"[simple_output_for_testing] Final response: {state.agent_response[:100]}{'...' if len(state.agent_response) > 100 else ''}")
    return state


def final_output(state: GraphState) -> GraphState:
    """
    Add AI response to chat history and prepare for next turn
    """
    print(f"[final_output] Adding response to chat history")
    
    if not state.agent_response:
        state.agent_response = "Ready to help with food recognition!"
        print(f"[final_output] Set default response")
    
    ai_message = AIMessage(content=state.agent_response)
    state.chat_history.append(ai_message)
    
    print(f"[final_output] Total messages after adding AI response: {len(state.chat_history)}")
    return state


def to_dict(state: GraphState) -> dict:
    """Convert final state to dict for LangGraph Studio display"""
    response = getattr(state, 'agent_response', 'No response generated')
    print(f"[to_dict] Returning final response: {response[:100]}{'...' if len(response) > 100 else ''}")
    return {"agent_response": response}


def create_graph() -> StateGraph:
    """
    使用完全状态重置的图
    """
    print("[create_graph] 构建完全重置版本的图")
    sg = StateGraph(GraphState)

    sg.add_node("force_reset", _trace("force_reset")(force_complete_reset))
    sg.add_node("append_history", _trace("append_history")(append_history))
    sg.add_node("router", _trace("router")(route_recognition_intent))
    sg.add_node("detect_food", _trace("detect_food")(detect_food))
    sg.add_node("store_entry", _trace("store_entry")(store_entry))
    sg.add_node("recommend", _trace("recommend")(handle_recommendation))
    sg.add_node("simple_output", _trace("simple_output")(simple_output_for_testing))
    sg.add_node("final_output", _trace("final_output")(final_output))
    sg.add_node("to_dict", _trace("to_dict")(to_dict))

    # 流程：从完全重置开始，然后将输入添加到历史记录，再进行路由
    sg.add_edge(START, "force_reset")
    sg.add_edge("force_reset", "append_history")
    sg.add_edge("append_history", "router")

    sg.add_conditional_edges(
        "router",
        lambda s: s.intent,
        {
            "recognition": "detect_food",
            "recommendation": "recommend", 
            "exit": "simple_output",
        },
    )

    sg.add_edge("detect_food", "store_entry")
    sg.add_edge("store_entry", "simple_output")
    sg.add_edge("recommend", "simple_output")
    sg.add_edge("simple_output", "final_output")
    sg.add_edge("final_output", "to_dict")
    sg.add_edge("to_dict", END)

    return sg.compile()


def run_graph_test():
    """Test basic graph functionality"""
    print("\n🧪 Testing Direct Input Capture LangGraph...")
    try:
        graph = create_graph()
        print("✅ Graph creation and compilation successful")
        print("\n📋 New Conversation Flow:")
        print("1. START -> force_reset (clears state, finds raw input)")
        print("2. force_reset -> append_history (standardizes input to HumanMessage)")
        print("3. append_history -> router (routes based on input type)")
        print("4. router -> detect_food | recommend | simple_output")
        print("5. ... -> final_output (adds AIMessage to history) -> END")
        print("\n🎯 Multi-turn conversations with proper state handling should now work!")
        return True
    except Exception as e:
        print(f"❌ Graph test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


# --- REMOVED REDUNDANT FUNCTION ---
# The 'simple_reset_everything' function was removed as its logic is fully
# covered by the more robust 'force_complete_reset' node.


if __name__ == "__main__":
    print("🔧 LangGraph Direct Input Capture - Complete Fix (Optimized)")
    print("=" * 60)
    
    success = run_graph_test()
    
    if success:
        print("\n✅ Ready for testing in LangGraph Studio!")
        print("Test scenarios:")
        print("- Upload image -> Get food recognition")
        print("- Send text like 'what should I eat for breakfast?' -> Get recommendations")  
        print("- Upload new image -> Get new recognition (not old data)")
        print("- Send 'bye' -> Get exit message")
    else:
        print("\n❌ Please check the errors above before testing")
    
    print("=" * 60)