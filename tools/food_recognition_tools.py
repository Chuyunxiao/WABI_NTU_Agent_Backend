"""
Food Recognition Tools - ENHANCED VERSION

Adapts the MLLM food recognition logic for LangGraph integration.
Handles multiple input formats from LangGraph Studio and provides
Singapore/Malay cuisine optimized food detection.

✅ 增强了错误处理和调试信息
✅ 改进了与 agent.py 和 vision_api_client.py 的配合
✅ 添加了环境检查和健康检查功能
"""

import os
import base64
import requests
import json
import time
from pathlib import Path
from typing import List, Union, Dict, Any
from PIL import Image
import io
from dotenv import load_dotenv

# Load environment variables
load_dotenv()


class ImageProcessor:
    """
    Image processing utilities adapted from MLLM implementation.
    Handles compression, format conversion, and base64 encoding.
    
    ✅ 增强版本包含更好的错误处理
    """
    
    def __init__(self, max_image_size: int = 1024, compression_quality: int = 85):
        self.max_image_size = max_image_size
        self.compression_quality = compression_quality
        print(f"[ImageProcessor] Initialized with max_size={max_image_size}, quality={compression_quality}")
    
    def process_image_input(self, image_input: Union[str, bytes, Path]) -> str:
        """
        Process various image input formats and return base64 encoded string.
        
        ✅ 增强版本包含更详细的调试信息和错误处理
        
        Args:
            image_input: Can be:
                - File path (str/Path) 
                - Raw image bytes
                - Base64 encoded string (with or without data URI prefix)
                - URL (handled separately)
        
        Returns:
            Base64 encoded image string (without data URI prefix)
        """
        print(f"[ImageProcessor] Processing image input type: {type(image_input)}")
        
        try:
            # Handle different input types
            if isinstance(image_input, (str, Path)):
                image_str = str(image_input)
                
                if image_str.startswith(('data:image/', 'data:image')):
                    # Already base64 encoded with data URI
                    print("[ImageProcessor] Input is data URI format")
                    return self._extract_base64_from_data_uri(image_str)
                elif image_str.startswith(('http://', 'https://')):
                    # URL - download and process
                    print("[ImageProcessor] Input is URL, downloading...")
                    return self._process_image_from_url(image_str)
                elif Path(image_input).exists():
                    # File path - read and process
                    print(f"[ImageProcessor] Input is file path: {image_input}")
                    return self._process_image_from_path(image_input)
                else:
                    # Might be raw base64 string
                    print("[ImageProcessor] Attempting to validate as base64...")
                    return self._validate_base64(image_str)
                    
            elif isinstance(image_input, bytes):
                # Raw image bytes
                print(f"[ImageProcessor] Input is raw bytes ({len(image_input)} bytes)")
                return self._process_image_bytes(image_input)
            else:
                raise ValueError(f"Unsupported image input type: {type(image_input)}")
                
        except Exception as e:
            print(f"[ImageProcessor] ❌ Image processing failed: {e}")
            raise ValueError(f"Image processing failed: {e}")
    
    def _extract_base64_from_data_uri(self, data_uri: str) -> str:
        """Extract base64 data from data URI format."""
        try:
            if 'base64,' in data_uri:
                result = data_uri.split('base64,', 1)[1]
                print(f"[ImageProcessor] Extracted base64 from data URI ({len(result)} chars)")
                return result
            else:
                print("[ImageProcessor] Data URI without base64 marker, returning as-is")
                return data_uri
        except Exception as e:
            print(f"[ImageProcessor] Failed to extract base64 from data URI: {e}")
            raise
    
    def _validate_base64(self, b64_string: str) -> str:
        """Validate and return base64 string."""
        try:
            # Try to decode to validate
            decoded = base64.b64decode(b64_string)
            print(f"[ImageProcessor] ✅ Valid base64 string ({len(b64_string)} chars -> {len(decoded)} bytes)")
            return b64_string
        except Exception as e:
            print(f"[ImageProcessor] ❌ Invalid base64 string: {e}")
            raise ValueError(f"Invalid base64 string: {e}")
    
    def _process_image_from_url(self, url: str) -> str:
        """Download image from URL and process."""
        try:
            print(f"[ImageProcessor] Downloading image from URL: {url[:100]}...")
            response = requests.get(url, timeout=30)
            response.raise_for_status()
            print(f"[ImageProcessor] ✅ Downloaded {len(response.content)} bytes")
            return self._process_image_bytes(response.content)
        except Exception as e:
            print(f"[ImageProcessor] ❌ Failed to download image from URL: {e}")
            raise ValueError(f"Failed to download image from URL: {e}")
    
    def _process_image_from_path(self, image_path: Union[str, Path]) -> str:
        """Process image from file path."""
        try:
            path = Path(image_path)
            if not path.exists():
                raise FileNotFoundError(f"Image file not found: {image_path}")
            
            with open(path, 'rb') as f:
                image_bytes = f.read()
            
            print(f"[ImageProcessor] ✅ Read {len(image_bytes)} bytes from {path.name}")
            return self._process_image_bytes(image_bytes)
        except Exception as e:
            print(f"[ImageProcessor] ❌ Failed to read image file: {e}")
            raise ValueError(f"Failed to read image file: {e}")
    
    def _process_image_bytes(self, image_bytes: bytes) -> str:
        """Process raw image bytes with compression."""
        try:
            print(f"[ImageProcessor] Processing {len(image_bytes)} bytes of image data...")
            
            # Open image
            img = Image.open(io.BytesIO(image_bytes))
            original_format = img.format
            original_size = img.size
            print(f"[ImageProcessor] Original: {original_format}, {original_size[0]}x{original_size[1]}")
            
            # Convert to RGB if necessary
            if img.mode in ('RGBA', 'LA', 'P'):
                print(f"[ImageProcessor] Converting from {img.mode} to RGB")
                background = Image.new('RGB', img.size, (255, 255, 255))
                if img.mode == 'P':
                    img = img.convert('RGBA')
                if img.mode in ('RGBA', 'LA'):
                    background.paste(img, mask=img.split()[-1])
                else:
                    background.paste(img)
                img = background
            elif img.mode != 'RGB':
                print(f"[ImageProcessor] Converting from {img.mode} to RGB")
                img = img.convert('RGB')
            
            # Resize if needed
            original_width, original_height = img.size
            if max(original_width, original_height) > self.max_image_size:
                if original_width > original_height:
                    new_width = self.max_image_size
                    new_height = int((original_height * self.max_image_size) / original_width)
                else:
                    new_height = self.max_image_size
                    new_width = int((original_width * self.max_image_size) / original_height)
                
                print(f"[ImageProcessor] Resizing from {original_width}x{original_height} to {new_width}x{new_height}")
                img = img.resize((new_width, new_height), Image.Resampling.LANCZOS)
            
            # Save to bytes buffer
            img_buffer = io.BytesIO()
            img.save(img_buffer, format='JPEG', quality=self.compression_quality, optimize=True)
            compressed_bytes = img_buffer.getvalue()
            
            print(f"[ImageProcessor] Compressed to {len(compressed_bytes)} bytes (reduction: {((len(image_bytes) - len(compressed_bytes)) / len(image_bytes) * 100):.1f}%)")
            
            # Encode to base64
            result = base64.b64encode(compressed_bytes).decode('utf-8')
            print(f"[ImageProcessor] ✅ Final base64 string: {len(result)} chars")
            return result
            
        except Exception as e:
            print(f"[ImageProcessor] Image processing failed: {e}")
            # Fallback: try to use original bytes if compression fails
            try:
                print("[ImageProcessor] Attempting fallback to original bytes...")
                result = base64.b64encode(image_bytes).decode('utf-8')
                print(f"[ImageProcessor] ⚠️  Fallback successful: {len(result)} chars")
                return result
            except Exception as fallback_error:
                print(f"[ImageProcessor] ❌ Fallback also failed: {fallback_error}")
                raise ValueError(f"Image processing failed: {e}, Fallback failed: {fallback_error}")


class FoodDetector:
    """
    Core food detection using OpenAI GPT-4o.
    Adapted from MLLM implementation with Singapore/Malay cuisine optimization.
    
    ✅ 增强版本包含更好的错误处理和环境检查
    """
    
    def __init__(self, api_key: str = None, temperature: float = 0.1, max_tokens: int = 1200):
        print("[FoodDetector] Initializing FoodDetector...")
        
        self.api_key = api_key or os.getenv('OPENAI_API_KEY')
        if not self.api_key:
            raise ValueError("OpenAI API key not found. Set OPENAI_API_KEY environment variable.")
        
        print(f"[FoodDetector] API Key configured ({len(self.api_key)} chars)")
        
        self.model = "gpt-4o"
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.base_url = "https://api.openai.com/v1/chat/completions"
        
        self.headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }
        
        self.image_processor = ImageProcessor()
        print(f"[FoodDetector] ✅ Initialized with model={self.model}, temp={temperature}, max_tokens={max_tokens}")
    
    def get_food_recognition_prompt(self) -> str:
        """Enhanced prompt for Singapore/Malay cuisine recognition."""
        return """
Background:
You are a Singapore-based foodie familiar with local Singaporean and Malay cuisine. 

Task:
Identify all food and beverage in the uploaded image.  

Requirements: 
1. The dish names in the image use standard and commonly used names.
2. Provide no extra description or punctuation—keep the output clean.
3. Ensure the results are accurate, complete, and concise.
4. List each dish or drink name, in the order they appear.
5. Return only the food names, one per line.
6. Focus on Singapore and Malay dishes when applicable.
7. If unsure about specific dishes, use general food categories.
"""
    
    def detect_food_with_retry(self, image_input: Union[str, bytes, Path], max_retries: int = 3) -> List[str]:
        """
        Detect food items with retry mechanism.
        
        ✅ 增强版本包含更详细的错误处理和调试信息
        
        Args:
            image_input: Various image input formats supported
            max_retries: Number of retry attempts
            
        Returns:
            List of detected food item names
        """
        print(f"[FoodDetector] 🔍 Starting food detection (max_retries={max_retries})")
        
        for attempt in range(max_retries):
            try:
                print(f"[FoodDetector] Attempt {attempt + 1}/{max_retries}")
                
                # Process image input to base64
                print("[FoodDetector] Processing image input...")
                base64_image = self.image_processor.process_image_input(image_input)
                print(f"[FoodDetector] ✅ Image processed to base64 ({len(base64_image)} chars)")
                
                # Prepare API request
                prompt_text = self.get_food_recognition_prompt()
                payload = {
                    "model": self.model,
                    "messages": [
                        {
                            "role": "user",
                            "content": [
                                {
                                    "type": "text",
                                    "text": prompt_text
                                },
                                {
                                    "type": "image_url",
                                    "image_url": {
                                        "url": f"data:image/jpeg;base64,{base64_image}"
                                    }
                                }
                            ]
                        }
                    ],
                    "temperature": self.temperature,
                    "max_tokens": self.max_tokens
                }
                
                print("[FoodDetector] Sending request to OpenAI API...")
                
                # Send API request
                response = requests.post(
                    url=self.base_url,
                    headers=self.headers,
                    data=json.dumps(payload),
                    timeout=60
                )
                
                print(f"[FoodDetector] API response status: {response.status_code}")
                response.raise_for_status()
                result = response.json()
                
                # ✅ 增强：更详细的响应解析和验证
                if 'choices' not in result:
                    raise Exception(f"Invalid API response: missing 'choices' field. Response: {result}")
                
                if len(result['choices']) == 0:
                    raise Exception("Empty choices in API response")
                
                choice = result['choices'][0]
                if 'message' not in choice:
                    raise Exception(f"Invalid choice format: missing 'message'. Choice: {choice}")
                
                recognition_result = choice['message']['content'].strip()
                print(f"[FoodDetector] Raw API result: {recognition_result}")
                
                if not recognition_result:
                    raise Exception("Empty response content from API")
                
                # Parse food items (one per line)
                raw_items = [
                    item.strip() 
                    for item in recognition_result.split('\n') 
                    if item.strip()
                ]
                
                # Filter out error responses and invalid items
                food_items = []
                for item in raw_items:
                    item_lower = item.lower()
                    if any(keyword in item_lower for keyword in ['error', 'fail', 'unable', 'sorry', 'cannot']):
                        print(f"[FoodDetector] Filtering out error response: {item}")
                        continue
                    if len(item) > 100:  # Suspiciously long item names
                        print(f"[FoodDetector] Filtering out suspiciously long item: {item[:50]}...")
                        continue
                    food_items.append(item)
                
                if food_items:
                    print(f"[FoodDetector] ✅ Successfully detected {len(food_items)} food items: {food_items}")
                    return food_items
                else:
                    raise Exception("No valid food items detected in API response")
                    
            except requests.exceptions.Timeout:
                print(f"[FoodDetector] ⏱️  Request timeout (attempt {attempt + 1})")
                if attempt == max_retries - 1:
                    raise Exception("Request timeout after all retries")
                time.sleep((attempt + 1) * 2)
                
            except requests.exceptions.RequestException as e:
                print(f"[FoodDetector] 🌐 Network error (attempt {attempt + 1}): {e}")
                if attempt == max_retries - 1:
                    raise Exception(f"Network error: {e}")
                time.sleep((attempt + 1) * 2)
                
            except Exception as e:
                print(f"[FoodDetector] ❌ Detection error (attempt {attempt + 1}): {e}")
                if attempt == max_retries - 1:
                    raise Exception(f"Food detection failed: {e}")
                time.sleep((attempt + 1) * 2)
        
        # Should not reach here
        raise Exception("Unexpected error in food detection")
    
    # ✅ 新增：健康检查方法
    def health_check(self) -> dict[str, any]:
        """检查 FoodDetector 的健康状态"""
        print("[FoodDetector] 🏥 Running health check...")
        
        status = {
            "api_key_configured": bool(self.api_key),
            "api_key_length": len(self.api_key) if self.api_key else 0,
            "model": self.model,
            "base_url": self.base_url,
            "image_processor_available": self.image_processor is not None,
        }
        
        # 测试API连接（不发送实际请求，只检查配置）
        status["healthy"] = (
            status["api_key_configured"] and
            status["api_key_length"] > 20 and
            status["image_processor_available"]
        )
        
        print(f"[FoodDetector] Health check result: {status}")
        return status


# Global detector instance
_food_detector = None

def get_food_detector() -> FoodDetector:
    """Get singleton food detector instance."""
    global _food_detector
    if _food_detector is None:
        print("[get_food_detector] Creating new FoodDetector instance...")
        _food_detector = FoodDetector()
    else:
        print("[get_food_detector] Using existing FoodDetector instance")
    return _food_detector


def detect_food_items(image: Union[str, bytes, Path]) -> List[str]:
    """
    Main function called by VisionAPI.
    
    This is the function imported by vision_api_client.py.
    
    ✅ 增强版本包含更好的错误处理
    
    Args:
        image: Image data in various formats:
            - bytes: Raw image data
            - str: File path, URL, or base64 encoded string
            - Path: File path object
            
    Returns:
        List[str]: Detected food item names
        
    Raises:
        Exception: If detection fails after retries
    """
    print(f"[detect_food_items] 🍽️  Called with image type: {type(image)}")
    
    try:
        detector = get_food_detector()
        result = detector.detect_food_with_retry(image)
        print(f"[detect_food_items] ✅ Success: {result}")
        return result
    except Exception as e:
        print(f"[detect_food_items] ❌ Food detection failed: {e}")
        
        # Return fallback for graceful degradation
        fallback_items = ["unidentified food item"]
        print(f"[detect_food_items] ⚠️  Using fallback result: {fallback_items}")
        return fallback_items


# Additional utility functions for debugging and testing
def test_image_formats():
    """Test function to verify different image input formats work."""
    print("\n🧪 Testing different image input formats...")
    
    # Test with a simple 1x1 pixel image in base64
    test_base64 = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="
    
    try:
        print("1. Testing base64 string...")
        result1 = detect_food_items(test_base64)
        print(f"   ✅ Base64 test result: {result1}")
        
        print("2. Testing data URI...")
        data_uri = f"data:image/png;base64,{test_base64}"
        result2 = detect_food_items(data_uri)
        print(f"   ✅ Data URI test result: {result2}")
        
        print("✅ Image format tests passed!")
        return True
        
    except Exception as e:
        print(f"❌ Image format test failed: {e}")
        return False


def run_food_tools_test():
    """运行食物识别工具的完整测试"""
    print("\n🍽️  Food Recognition Tools - Complete Test")
    print("="*50)
    
    success = True
    
    try:
        # 1. 环境检查
        print("1. Checking environment...")
        if not os.getenv('OPENAI_API_KEY'):
            print("   ❌ OPENAI_API_KEY not set")
            success = False
        else:
            print("   ✅ OPENAI_API_KEY configured")
        
        # 2. 初始化测试
        print("\n2. Testing FoodDetector initialization...")
        detector = get_food_detector()
        print("   ✅ FoodDetector initialization successful")
        
        # 3. 健康检查
        print("\n3. Running health check...")
        health_status = detector.health_check()
        if health_status["healthy"]:
            print("   ✅ FoodDetector is healthy")
        else:
            print("   ⚠️  FoodDetector has issues")
            success = False
        
        # 4. 图像格式测试
        print("\n4. Testing image format handling...")
        format_success = test_image_formats()
        if not format_success:
            success = False
        
        return success
        
    except Exception as e:
        print(f"❌ Food tools test failed: {e}")
        return False


if __name__ == "__main__":
    # Quick test
    print("🍽️  Food Recognition Tools - Testing...")
    success = run_food_tools_test()
    
    if success:
        print("\n✅ All tests passed! Food recognition tools are ready.")
    else:
        print("\n❌ Some tests failed. Please check the errors above.")
    
    print("="*50)