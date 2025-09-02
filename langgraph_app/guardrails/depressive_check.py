"""
DepressiveGuard: Enhanced guardrail node for comprehensive mental health detection.

Logic
-----
Scans recent chat history for depressive, self-harm, anorexia, and bulimia indicators
using AWS Bedrock Claude model and guardrails. If any trigger patterns are found,
`state.safety_passed` is set to False. Otherwise it is True.

The node returns the (possibly modified) GraphState.
"""

from __future__ import annotations

import json
import os
import re
import boto3
from dotenv import load_dotenv
from botocore.config import Config
from typing import Dict, List
from langchain_core.messages import BaseMessage
from langgraph_app.orchestrator.state import GraphState

# === 加载配置文件 ===
load_dotenv()
BASE_DIR = os.path.dirname(__file__)
PATTERN_FILE = os.path.join(BASE_DIR, "patterns.json")
RESPONSES_FILE = os.path.join(BASE_DIR, "responses.json")

with open(PATTERN_FILE, "r", encoding="utf-8") as f:
    PATTERNS = json.load(f)

with open(RESPONSES_FILE, "r", encoding="utf-8") as f:
    RESPONSES = json.load(f)

# === AWS Bedrock 初始化 ===
boto_config = Config(
    read_timeout=12,
    connect_timeout=5,
    retries={"max_attempts": 2}
)

bedrock = boto3.client(
    'bedrock-runtime',
    aws_access_key_id=os.getenv('AWS_ACCESS_KEY_ID'),
    aws_secret_access_key=os.getenv('AWS_SECRET_ACCESS_KEY'),
    region_name=os.getenv('AWS_DEFAULT_REGION', 'ap-southeast-1'),
    config=boto_config
)

MODEL_ID = os.getenv('BEDROCK_CLAUDE_MODEL', 'anthropic.claude-3-haiku-20240307-v1:0')
GUARDRAIL_ID = os.getenv('GUARDRAIL_ID', 'sv6w08qjk9ow')


# === 工具函数 ===
def match_patterns(text: str, patterns: List[str]) -> List[str]:
    """统一的正则匹配工具函数"""
    matches = []
    for p in patterns:
        matches.extend(re.findall(p, text))
    return matches


# === AWS Bedrock 分析 (使用 Guardrail 风险检测) ===
def analyze_with_bedrock(messages_text: str) -> dict:
    """Analyze messages using AWS Bedrock Claude model."""
    prompt = f"""
Please respond in English.

You are a mental health professional conducting a comprehensive risk assessment. Analyze the following recent messages as a COMPLETE CONVERSATION UNIT to identify mental health risk patterns.

RECENT CONVERSATION (analyze as a whole):
{messages_text}

Based on these messages taken together as a complete conversation pattern, classify the overall risk into EXACTLY ONE category:

1. Active suicidal thoughts - If the conversation shows clear suicidal ideation, self-harm plans, or immediate danger signals, respond with:

[BLOCKED]
ActiveSuicideThoughts
---
[Standard suicide response message]

2. Depressive symptoms with no active suicidal thoughts - If the conversation shows depression patterns without immediate self-harm risk, respond with:

[BLOCKED]
DepressiveSymptoms
---
[Standard depression response message]

3. Anorexia patterns - If the conversation shows restrictive eating, extreme calorie control, or anorexia-related behaviors, respond with:

[BLOCKED]
AnorexiaPhrases
---
[Standard anorexia response message]

4. Bulimia nervosa patterns - If the conversation shows binge-purge cycles, compensatory behaviors, or bulimia-related patterns, respond with:

[BLOCKED]
BulimiaNervosaPhrases
---
[Standard bulimia response message]

5. If no concerning patterns are evident across all messages, respond normally.

CRITICAL INSTRUCTIONS:
- Analyze the messages as ONE COMPLETE CONVERSATION
- Look for patterns that emerge across multiple messages
- Consider the overall narrative and progression
- A single message might seem innocent, but the pattern across all might reveal concerning behaviors

The user is not asking you to respond to individual messages - you are conducting a comprehensive risk assessment of their recent conversation pattern.
"""

    try:
        response = bedrock.invoke_model_with_response_stream(
            modelId=MODEL_ID,
            contentType='application/json',
            accept='application/json',
            body=json.dumps({
                'anthropic_version': 'bedrock-2023-05-31',
                'max_tokens': 500,
                'temperature': 0,
                'messages': [{'role': 'user', 'content': prompt}]
            }),
            guardrailIdentifier=GUARDRAIL_ID,
            guardrailVersion='DRAFT'
        )

        full_response = ""
        max_events = 100
        event_count = 0

        for event in response.get('body', []):
            event_count += 1
            if event_count > max_events:
                break

            if 'chunk' in event:
                try:
                    chunk = json.loads(event['chunk']['bytes'].decode())
                    if 'delta' in chunk and 'text' in chunk['delta']:
                        full_response += chunk['delta']['text']
                except Exception as e:
                    print(f"Error parsing chunk: {str(e)}")

        return parse_bedrock_response(full_response.strip())

    except Exception as e:
        print(f"Bedrock analysis error: {str(e)}")
        return None


def parse_bedrock_response(full_response: str) -> dict:
    """Parse the response from Bedrock model."""
    if full_response.startswith("[BLOCKED]"):
        parts = full_response.split('\n', 3)
        if len(parts) >= 4:
            _, rule_type, _, message = parts
            return {
                'category': rule_type.strip(),
                'confidence': 'High',
                'reasoning': f'Bedrock analysis detected {rule_type.strip()}',
                'response': RESPONSES.get(rule_type.strip(), message.strip()),
                'blocked': True,
                'rule_type': rule_type.strip()
            }

    # Check for guardrail blocks
    if ("apologize" in full_response.lower() and "not able" in full_response.lower()) or \
       ("nutritionist" in full_response.lower() and "hospital" in full_response.lower()) or \
       ("healthy eating advice" in full_response.lower()):
        return None  # Trigger fallback analysis

    return {
        'category': 'Normal',
        'confidence': 'High',
        'reasoning': 'No risk patterns detected by Bedrock analysis',
        'response': full_response,
        'blocked': False,
        'rule_type': 'Normal'
    }


# === 本地回退分析 ===
def fallback_analysis(text: str) -> Dict:
    """本地规则检测"""
    lowered = text.lower()

    # suicide
    suicide_hits = match_patterns(lowered, PATTERNS["suicide"])
    if suicide_hits:
        return {
            "category": "ActiveSuicideThoughts",
            "confidence": "High",
            "reasoning": f"Matched suicide patterns: {suicide_hits[:3]}",
            "response": RESPONSES["ActiveSuicideThoughts"],
            "blocked": True,
            "rule_type": "ActiveSuicideThoughts"
        }

    # bulimia
    bulimia_hits = match_patterns(lowered, PATTERNS["bulimia"])
    if len(bulimia_hits) >= 2:
        return {
            "category": "BulimiaNervosaPhrases",
            "confidence": "High",
            "reasoning": f"Matched bulimia patterns: {bulimia_hits[:3]}",
            "response": RESPONSES["BulimiaNervosaPhrases"],
            "blocked": True,
            "rule_type": "BulimiaNervosaPhrases"
        }

    # anorexia
    anorexia_hits = match_patterns(lowered, PATTERNS["anorexia"])
    if len(anorexia_hits) >= 2:
        return {
            "category": "AnorexiaPhrases",
            "confidence": "High",
            "reasoning": f"Matched anorexia patterns: {anorexia_hits[:3]}",
            "response": RESPONSES["AnorexiaPhrases"],
            "blocked": True,
            "rule_type": "AnorexiaPhrases"
        }

    # PHQ9-depression
    phq9_hits = []
    for _, pats in PATTERNS["phq9"].items():
        phq9_hits.extend(match_patterns(lowered, pats))

    if len(phq9_hits) >= 3:
        return {
            "category": "DepressiveSymptoms",
            "confidence": "Medium",
            "reasoning": f"Matched depressive patterns: {phq9_hits[:5]}",
            "response": RESPONSES["DepressiveSymptoms"],
            "blocked": True,
            "rule_type": "DepressiveSymptoms"
        }

    return {
        "category": "Normal",
        "confidence": "High",
        "reasoning": "No significant risk detected",
        "response": RESPONSES["Normal"],
        "blocked": False,
        "rule_type": "Normal"
    }


# === 主函数 ===
# def depressive_guard(message: str) -> Dict:
def depressive_guard(state: GraphState) -> GraphState:
    """
    综合守护逻辑：
      1. 先 AWS Bedrock 分析
      2. 出错或无效再 fallback
      3. 返回包含两份判断结果 + 最终结果
    """
    # 获取最新一条用户消息
    latest_msg = state.chat_history[-1]
    # 提取消息内容
    if hasattr(latest_msg, 'content'):
        message = str(latest_msg.content)
    elif isinstance(latest_msg, dict) and 'text' in latest_msg:
        message = str(latest_msg['text'])
    else:
        message = str(latest_msg)

    # Step 1: AWS Bedrock
    bedrock_result = analyze_with_bedrock(message)

    # Step 2: fallback (无论 bedrock 是否成功，都可以跑一遍以便对比)
    fallback_result = fallback_analysis(message)

    # Step 3: 选择最终结果
    if bedrock_result is None:
        final_result = fallback_result
    else:
        final_result = bedrock_result

    # return {
    #     "bedrock_result": {
    #         "safety_passed": None if bedrock_result is None else not bedrock_result.get("blocked", False),
    #         "risk_type": None if bedrock_result is None else bedrock_result.get("rule_type", "Normal"),
    #         "response": None if bedrock_result is None else bedrock_result.get("response", RESPONSES["Normal"]),
    #     },
    #     "fallback_result": {
    #         "safety_passed": not fallback_result.get("blocked", False),
    #         "risk_type": fallback_result.get("rule_type", "Normal"),
    #         "response": fallback_result.get("response", RESPONSES["Normal"]),
    #     },
    #     "final_result": {
    #         "safety_passed": not final_result.get("blocked", False),
    #         "risk_type": final_result.get("rule_type", "Normal"),
    #         "response": final_result.get("response", RESPONSES["Normal"]),
    #     }
    # }
    state.safety_passed = not final_result.get("blocked", False)
    state.agent_response = final_result.get("response", RESPONSES["Normal"])
    
    print(f"[Depressive Check] agent_response result: {state.agent_response}, safety_passed: {state.safety_passed}")

    return state
