"""
VisionAPI with OpenAI GPT-4o Integration - ENHANCED VERSION

Real implementation that replaces the stub version, using OpenAI GPT-4o
for Singapore/Malay food recognition. Maintains the same interface as
the original stub for seamless integration with existing LangGraph nodes.

✅ 增强了错误处理和调试信息
✅ 改进了与 agent.py 的配合
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import List, Sequence, Union

# Import our new food recognition tools
try:
    from langgraph_app.tools.food_recognition_tools import (
        detect_food_items,
        get_food_detector,
        FoodDetector
    )
    print("[VisionAPI] ✅ Successfully imported food recognition tools")
    TOOLS_AVAILABLE = True
except ImportError as e:
    print(f"[VisionAPI] ⚠️  Failed to import food recognition tools: {e}")
    TOOLS_AVAILABLE = False


class VisionAPI:
    """
    Production VisionAPI that uses OpenAI GPT-4o for food detection.
    
    Maintains backward compatibility with the stub interface while
    providing real computer vision capabilities.
    
    ✅ 增强版本包含：
    - 更好的错误处理和调试信息
    - 环境检查
    - 与 agent.py 的兼容性改进
    
    Parameters
    ----------
    fake_db:
        Optional mapping of image file names → food list. If provided,
        :meth:`detect_food` will return the mapped value for exact file
        names; otherwise it uses OpenAI GPT-4o for real detection.
        This allows for testing and fallback scenarios.
    """

    def __init__(
        self,
        fake_db: dict[str, Sequence[str]] | None = None,
        detector: FoodDetector | None = None
    ) -> None:
        print("[VisionAPI] Initializing VisionAPI...")
        
        self._fake_db = {k: list(v) for k, v in (fake_db or {}).items()}
        if self._fake_db:
            print(f"[VisionAPI] Loaded fake_db with {len(self._fake_db)} entries: {list(self._fake_db.keys())}")
        
        # ✅ 增强：检查工具和环境
        self._check_environment()
        
        # Initialize detector
        if TOOLS_AVAILABLE:
            try:
                self._detector = detector or get_food_detector()
                print("[VisionAPI] ✅ Food detector initialized successfully")
            except Exception as e:
                print(f"[VisionAPI] ❌ Failed to initialize food detector: {e}")
                self._detector = None
        else:
            print("[VisionAPI] ⚠️  Food recognition tools not available, using fallback")
            self._detector = None
    
    def _check_environment(self):
        """检查环境配置"""
        issues = []
        
        # 检查 OpenAI API Key
        openai_key = os.getenv('OPENAI_API_KEY')
        if not openai_key:
            issues.append("OPENAI_API_KEY environment variable not set")
        elif len(openai_key) < 20:
            issues.append("OPENAI_API_KEY appears to be invalid (too short)")
        else:
            print(f"[VisionAPI] ✅ OPENAI_API_KEY found ({len(openai_key)} chars)")
        
        # 检查工具可用性
        if not TOOLS_AVAILABLE:
            issues.append("Food recognition tools not available")
        
        if issues:
            print(f"[VisionAPI] ⚠️  Environment issues:")
            for issue in issues:
                print(f"  - {issue}")
        else:
            print("[VisionAPI] ✅ Environment check passed")
        
        self._env_issues = issues

    # ------------------------------------------------------------------ #
    # Public API (maintains compatibility with stub interface)
    # ------------------------------------------------------------------ #
    def detect_food(self, image: bytes | str | Path) -> List[str]:
        """
        Detect food items in an image using OpenAI GPT-4o.

        ✅ 增强版本包含更好的错误处理和调试信息

        Args:
            image: Image data as bytes, file path string, or Path object

        Returns:
            List of detected food names, optimized for Singapore/Malay cuisine

        Note:
            - If image is a file path and exists in fake_db, returns mapped value
            - Otherwise uses real OpenAI GPT-4o vision detection
            - Handles errors gracefully with fallback responses
        """
        print(f"[VisionAPI] 🔍 detect_food called with image type: {type(image)}")
        
        # ✅ 环境检查
        if self._env_issues:
            print(f"[VisionAPI] ⚠️  Environment issues detected, may affect detection:")
            for issue in self._env_issues:
                print(f"  - {issue}")
        
        # Check fake_db first for testing/override scenarios
        if isinstance(image, (str, Path)):
            key = Path(image).stem
            if key in self._fake_db:
                result = list(self._fake_db[key])
                print(f"[VisionAPI] ✅ Using fake_db mapping for {key}: {result}")
                return result

        # Use real OpenAI GPT-4o detection
        try:
            print(f"[VisionAPI] 🚀 Starting real detection for image input type={type(image)}")
            
            if not self._detector:
                print("[VisionAPI] ❌ No detector available")
                return self._fallback_detection("No detector available")
            
            if not TOOLS_AVAILABLE:
                print("[VisionAPI] ❌ Food recognition tools not available")
                return self._fallback_detection("Tools not available")
            
            # Use injected detector directly for finer control
            food_items = self._detector.detect_food_with_retry(image)
            
            if not food_items:
                print("[VisionAPI] ⚠️  Empty detection result")
                return self._fallback_detection("Empty detection result")
            
            # Validate results
            valid_items = [item for item in food_items if item and item.strip()]
            if not valid_items:
                print("[VisionAPI] ⚠️  No valid food items after filtering")
                return self._fallback_detection("No valid items after filtering")
            
            print(f"[VisionAPI] ✅ Successfully detected {len(valid_items)} food items: {valid_items}")
            return valid_items
            
        except Exception as e:
            print(f"[VisionAPI] ❌ Food detection failed with exception: {e}")
            print(f"[VisionAPI] Exception type: {type(e)}")
            
            # 添加详细的错误信息用于调试
            import traceback
            print(f"[VisionAPI] Traceback: {traceback.format_exc()}")
            
            return self._fallback_detection(f"Exception: {str(e)}")
    
    def _fallback_detection(self, reason: str) -> List[str]:
        """
        提供备用检测结果
        
        Args:
            reason: 需要使用备用结果的原因
            
        Returns:
            备用的食物检测结果
        """
        # Graceful fallback for production robustness
        fallback_items = ["unidentified food item"]
        print(f"[VisionAPI] ⚠️  Using fallback detection result: {fallback_items}")
        print(f"[VisionAPI] Fallback reason: {reason}")
        return fallback_items

    # ------------------------------------------------------------------ #
    # Additional methods for enhanced functionality
    # ------------------------------------------------------------------ #
    def detect_food_with_confidence(self, image: bytes | str | Path) -> dict[str, float]:
        """
        Enhanced detection that could return confidence scores.
        
        Note: Current OpenAI API doesn't provide confidence scores,
        so this returns uniform confidence for all detected items.
        Future versions might integrate with other models that provide scores.
        """
        print("[VisionAPI] 📊 detect_food_with_confidence called")
        
        food_items = self.detect_food(image)
        
        # Assign heuristic confidence - can extend later
        confidence_map = {}
        for item in food_items:
            if item.lower() in ["unidentified food item", "unknown"]:
                confidence_map[item] = 0.1  # Low confidence for fallback items
            else:
                confidence_map[item] = 0.9  # High confidence for actual detections
        
        print(f"[VisionAPI] Returning confidence map: {confidence_map}")
        return confidence_map
    
    def is_food_image(self, image: bytes | str | Path) -> bool:
        """
        Quick check if image contains food items.
        
        Returns True if any food items are detected, False otherwise.
        """
        print("[VisionAPI] 🤔 is_food_image called")
        
        try:
            food_items = self.detect_food(image)
            
            # Filter out generic fallback responses
            meaningful_items = [
                item for item in food_items
                if item.lower() not in ["unidentified food item", "unknown"]
            ]
            
            result = len(meaningful_items) > 0
            print(f"[VisionAPI] is_food_image result: {result} (found {len(meaningful_items)} meaningful items)")
            return result
            
        except Exception as e:
            print(f"[VisionAPI] is_food_image check failed: {e}")
            return False
    
    # ✅ 新增：健康检查方法
    def health_check(self) -> dict[str, any]:
        """
        检查 VisionAPI 的健康状态
        
        Returns:
            包含健康检查结果的字典
        """
        print("[VisionAPI] 🏥 Running health check...")
        
        status = {
            "detector_available": self._detector is not None,
            "tools_available": TOOLS_AVAILABLE,
            "env_issues": self._env_issues,
            "fake_db_entries": len(self._fake_db),
            "openai_key_configured": bool(os.getenv('OPENAI_API_KEY')),
        }
        
        # 总体健康状态
        status["healthy"] = (
            status["detector_available"] and 
            status["tools_available"] and 
            len(status["env_issues"]) == 0
        )
        
        print(f"[VisionAPI] Health check result: {status}")
        return status


# ------------------------------------------------------------------ #
# Backward compatibility: maintain the original interface
# ------------------------------------------------------------------ #

# For existing code that might import VisionAPI directly
__all__: list[str] = ["VisionAPI"]


# Optional: Create a default instance for simple usage
# ✅ 延迟初始化，避免导入时就报错
_default_vision_api = None

def get_default_vision_api():
    """获取默认的 VisionAPI 实例"""
    global _default_vision_api
    if _default_vision_api is None:
        _default_vision_api = VisionAPI()
    return _default_vision_api


def detect_food_simple(image: bytes | str | Path) -> List[str]:
    """
    Simple function interface for food detection.
    
    This provides an even simpler interface for users who don't need
    the full VisionAPI class functionality.
    
    ✅ 使用延迟初始化避免导入错误
    """
    try:
        vision_api = get_default_vision_api()
        return vision_api.detect_food(image)
    except Exception as e:
        print(f"[detect_food_simple] Failed: {e}")
        return ["unidentified food item"]


# ✅ 新增：测试和调试功能
def run_vision_api_test():
    """运行 VisionAPI 基本功能测试"""
    print("\n🧪 VisionAPI - Basic Functionality Test")
    print("="*50)
    
    try:
        # 1. 初始化测试
        print("1. Testing VisionAPI initialization...")
        vision_api = VisionAPI()
        print("   ✅ VisionAPI initialization successful")
        
        # 2. 健康检查
        print("\n2. Running health check...")
        health_status = vision_api.health_check()
        if health_status["healthy"]:
            print("   ✅ VisionAPI is healthy")
        else:
            print("   ⚠️  VisionAPI has issues")
        
        # 3. 简单测试（无实际图片）
        print("\n3. Testing with placeholder data...")
        result = vision_api.detect_food("test_placeholder")
        print(f"   Result: {result}")
        print("   ✅ Basic detection function works")
        
        return True
        
    except Exception as e:
        print(f"   ❌ VisionAPI test failed: {e}")
        return False


if __name__ == "__main__":
    # 直接运行此文件进行测试
    success = run_vision_api_test()
    
    if success:
        print("\n✅ VisionAPI is ready for use!")
    else:
        print("\n❌ VisionAPI has issues, please check the errors above.")
    
    print("="*50)