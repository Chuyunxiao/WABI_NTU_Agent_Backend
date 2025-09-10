# -*- coding: utf-8 -*-
"""
PostgreSQL 食物检测数据存储工具 - 修复版

将 state.food_detection_json 的输出存储到 PostgreSQL 数据库中的 food_detect 表中
以用户ID为主键，存储菜名、时间等信息
"""

import os
import json
import uuid
from datetime import datetime
from typing import Dict, Any, List, Optional, Tuple
import logging

try:
    import psycopg2
    from psycopg2.extras import RealDictCursor, Json
    PSYCOPG2_AVAILABLE = True
except ImportError:
    psycopg2 = None
    RealDictCursor = None
    Json = None
    PSYCOPG2_AVAILABLE = False

from langgraph_app.orchestrator.state import GraphState


class FoodDetectionDBTool:
    """
    PostgreSQL 食物检测数据存储工具
    
    功能：
    1. 自动创建数据库表结构
    2. 存储食物检测结果
    3. 支持批量插入和更新
    4. 提供查询功能
    """
    
    def __init__(self, 
                 host: str = None, 
                 port: int = None,
                 database: str = None, 
                 user: str = None, 
                 password: str = None):
        """
        初始化数据库连接
        
        Args:
            host: 数据库主机地址
            port: 数据库端口
            database: 数据库名称  
            user: 用户名
            password: 密码
            
        如果参数为None，会从环境变量中读取：
        - POSTGRES_HOST
        - POSTGRES_PORT  
        - POSTGRES_DB
        - POSTGRES_USER
        - POSTGRES_PASSWORD
        """
        if not PSYCOPG2_AVAILABLE:
            raise ImportError("psycopg2 is not installed. Run: pip install psycopg2-binary")
        
        # 从.env文件或参数获取数据库配置
        self.config = {
            'host': host or os.getenv('DB_HOST'),
            'port': port or int(os.getenv('DB_PORT', '5432')),  
            'database': database or os.getenv('DB_NAME'),
            'user': user or os.getenv('DB_USER'),
            'password': password or os.getenv('DB_PASSWORD')
        }
        
        # 检查必需的配置项
        required_configs = ['host', 'database', 'user', 'password']
        missing_configs = [key for key in required_configs if not self.config[key]]
        
        if missing_configs:
            error_msg = (
                f"缺少必需的数据库配置: {missing_configs}\n"
                f"请在.env文件中设置以下环境变量: {[f'DB_{key.upper()}' for key in missing_configs]}\n"
                f"或者检查.env文件是否在项目根目录且格式正确"
            )
            if not ENV_LOADED:
                error_msg += "\n注意：python-dotenv未安装，无法自动加载.env文件"
            raise ValueError(error_msg)
        
        self.logger = logging.getLogger(__name__)
        
        # 添加调试输出
        print(f"[FoodDetectionDBTool] 数据库配置:")
        print(f"  Host: {self.config['host']}")
        print(f"  Port: {self.config['port']}")
        print(f"  Database: {self.config['database']}")
        print(f"  User: {self.config['user']}")
        print(f"  Password: {'*' * len(self.config['password']) if self.config['password'] else 'None'}")
        
        # 测试数据库连接
        self._test_connection()
        
        # 创建表结构
        self._create_tables()
        
        print(f"[FoodDetectionDBTool] 初始化成功，连接到 {self.config['host']}:{self.config['port']}/{self.config['database']}")
    
    def _test_connection(self):
        """测试数据库连接"""
        try:
            with psycopg2.connect(**self.config) as conn:
                with conn.cursor() as cur:
                    cur.execute("SELECT version();")
                    version = cur.fetchone()[0]
                    print(f"[FoodDetectionDBTool] 数据库连接成功: {version}")
        except Exception as e:
            raise ConnectionError(f"无法连接到数据库: {e}")
    
    def _create_tables(self):
        """创建必要的数据库表"""
        
        # 主表：food_detect（按记录存储）- 修复版：添加detected_foods字段
        create_food_detect_table = """
        CREATE TABLE IF NOT EXISTS food_detect (
            id SERIAL PRIMARY KEY,
            user_id VARCHAR(255) NOT NULL,
            session_id VARCHAR(255),
            detection_timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            total_items INTEGER NOT NULL DEFAULT 0,
            detection_method VARCHAR(100) DEFAULT 'yolo_gpt_fusion',
            detected_foods JSONB,
            raw_json JSONB,
            confidence_score FLOAT,
            image_metadata JSONB,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );
        """
        
        # 详细表：food_detect_items（按食物项存储）
        create_food_items_table = """
        CREATE TABLE IF NOT EXISTS food_detect_items (
            id SERIAL PRIMARY KEY,
            detection_id INTEGER REFERENCES food_detect(id) ON DELETE CASCADE,
            food_name VARCHAR(255) NOT NULL,
            confidence FLOAT,
            detection_source VARCHAR(100),
            nutrition_data JSONB,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );
        """
        
        # 索引
        create_indexes = [
            "CREATE INDEX IF NOT EXISTS idx_food_detect_user_id ON food_detect(user_id);",
            "CREATE INDEX IF NOT EXISTS idx_food_detect_timestamp ON food_detect(detection_timestamp);",
            "CREATE INDEX IF NOT EXISTS idx_food_items_detection_id ON food_detect_items(detection_id);",
            "CREATE INDEX IF NOT EXISTS idx_food_items_food_name ON food_detect_items(food_name);",
        ]
        
        try:
            with psycopg2.connect(**self.config) as conn:
                with conn.cursor() as cur:
                    # 创建表
                    cur.execute(create_food_detect_table)
                    cur.execute(create_food_items_table)
                    
                    # 创建索引
                    for index_sql in create_indexes:
                        cur.execute(index_sql)
                    
                    conn.commit()
                    print("[FoodDetectionDBTool] 数据库表结构创建/更新完成")
                    
        except Exception as e:
            raise Exception(f"创建数据库表失败: {e}")
    
    def store_food_detection(self, 
                           state: GraphState, 
                           user_id: str = None,
                           session_id: str = None) -> Dict[str, Any]:
        """
        存储食物检测结果到数据库
        
        Args:
            state: GraphState对象，包含food_detection_json
            user_id: 用户ID，如果为None会尝试从state中获取
            session_id: 会话ID，可选
            
        Returns:
            Dict包含存储结果信息
        """
        
        # 1. 数据预处理
        if not hasattr(state, 'food_detection_json') or not state.food_detection_json:
            return {"success": False, "error": "没有找到食物检测数据"}
        
        try:
            # 解析JSON数据
            if isinstance(state.food_detection_json, str):
                detection_data = json.loads(state.food_detection_json)
            else:
                detection_data = state.food_detection_json
        except json.JSONDecodeError as e:
            return {"success": False, "error": f"JSON解析失败: {e}"}
        
        # 2. 获取用户ID
        if not user_id:
            # 尝试从state中获取用户ID
            user_id = (getattr(state, 'user_id', None) or 
                      getattr(state, 'session_id', None) or
                      str(uuid.uuid4())[:8])  # 生成临时ID
        
        # 3. 准备数据
        session_id = session_id or getattr(state, 'session_id', str(uuid.uuid4()))
        detected_foods = detection_data.get('detected_foods', [])
        total_items = detection_data.get('total_items', len(detected_foods))
        detection_method = detection_data.get('detection_method', 'yolo_gpt_fusion')
        
        # 构建图像元数据
        image_metadata = {}
        if hasattr(state, 'food_vis_path'):
            image_metadata['vis_path'] = state.food_vis_path
        if hasattr(state, 'input_source_debug'):
            image_metadata['input_source'] = state.input_source_debug
        
        # 确保 detected_foods 不为空
        if not detected_foods:
            detected_foods = []
        
        try:
            with psycopg2.connect(**self.config) as conn:
                with conn.cursor(cursor_factory=RealDictCursor) as cur:
                    
                    # 4. 插入主记录（修复版：字段匹配）
                    insert_main_sql = """
                    INSERT INTO food_detect 
                    (user_id, session_id, total_items, detection_method, 
                     detected_foods, raw_json, image_metadata, updated_at)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                    RETURNING id, detection_timestamp;
                    """
                    
                    cur.execute(insert_main_sql, (
                        user_id,
                        session_id, 
                        total_items,
                        detection_method,
                        Json(detected_foods),  # 食物详细信息
                        Json(detection_data),  # 原始JSON数据
                        Json(image_metadata) if image_metadata else None,
                        datetime.now()
                    ))
                    
                    result = cur.fetchone()
                    detection_id = result['id']
                    detection_timestamp = result['detection_timestamp']
                    
                    # 5. 插入详细项目到food_detect_items表
                    if detected_foods:
                        for food_item in detected_foods:
                            food_name = food_item.get('name', '') if isinstance(food_item, dict) else str(food_item)
                            confidence = food_item.get('confidence') if isinstance(food_item, dict) else None
                            
                            if food_name:  # 只插入有效的食物名称
                                insert_item_sql = """
                                INSERT INTO food_detect_items 
                                (detection_id, food_name, confidence, detection_source)
                                VALUES (%s, %s, %s, %s)
                                """
                                cur.execute(insert_item_sql, (
                                    detection_id,
                                    food_name,
                                    confidence,
                                    detection_method
                                ))
                    
                    conn.commit()
                    
                    # 6. 返回成功结果
                    result_info = {
                        "success": True,
                        "detection_id": detection_id,
                        "user_id": user_id,
                        "session_id": session_id,
                        "timestamp": detection_timestamp.isoformat(),
                        "total_items": total_items,
                        "detection_method": detection_method
                    }
                    
                    self.logger.info(f"成功存储食物检测数据: {result_info}")
                    return result_info
                    
        except Exception as e:
            error_msg = f"数据库存储失败: {e}"
            self.logger.error(error_msg)
            return {"success": False, "error": error_msg}
    
    def get_user_food_history(self, 
                             user_id: str, 
                             limit: int = 10, 
                             days: int = 7) -> List[Dict[str, Any]]:
        """
        获取用户的食物检测历史
        
        Args:
            user_id: 用户ID
            limit: 返回记录数量限制
            days: 查询最近几天的数据
            
        Returns:
            食物检测历史记录列表
        """
        
        query_sql = """
        SELECT 
            id,
            detection_timestamp,
            total_items,
            detection_method,
            session_id,
            detected_foods
        FROM food_detect
        WHERE user_id = %s 
        AND detection_timestamp >= CURRENT_DATE - INTERVAL '%s days'
        ORDER BY detection_timestamp DESC
        LIMIT %s;
        """
        
        try:
            with psycopg2.connect(**self.config) as conn:
                with conn.cursor(cursor_factory=RealDictCursor) as cur:
                    cur.execute(query_sql, (user_id, days, limit))
                    results = cur.fetchall()
                    
                    # 转换为标准字典格式
                    history = []
                    for row in results:
                        history.append(dict(row))
                    
                    return history
                    
        except Exception as e:
            self.logger.error(f"查询用户食物历史失败: {e}")
            return []
    
    def get_popular_foods(self, days: int = 30, limit: int = 20) -> List[Dict[str, Any]]:
        """
        获取热门食物统计
        
        Args:
            days: 统计最近几天的数据
            limit: 返回数量限制
            
        Returns:
            热门食物列表
        """
        
        query_sql = """
        SELECT 
            food_name,
            COUNT(*) as detection_count,
            COUNT(DISTINCT user_id) as unique_users,
            MAX(detection_timestamp) as last_detected
        FROM (
            SELECT 
                user_id,
                detection_timestamp,
                jsonb_array_elements(detected_foods)->>'name' as food_name
            FROM food_detect
            WHERE detection_timestamp >= CURRENT_DATE - INTERVAL '%s days'
        ) as food_items
        WHERE food_name IS NOT NULL
        GROUP BY food_name
        ORDER BY detection_count DESC
        LIMIT %s;
        """
        
        try:
            with psycopg2.connect(**self.config) as conn:
                with conn.cursor(cursor_factory=RealDictCursor) as cur:
                    cur.execute(query_sql, (days, limit))
                    results = cur.fetchall()
                    
                    popular_foods = []
                    for row in results:
                        popular_foods.append(dict(row))
                    
                    return popular_foods
                    
        except Exception as e:
            self.logger.error(f"查询热门食物失败: {e}")
            return []


# 全局实例
_food_db_tool = None

def get_food_db_tool() -> FoodDetectionDBTool:
    """获取全局食物数据库工具实例"""
    global _food_db_tool
    if _food_db_tool is None:
        _food_db_tool = FoodDetectionDBTool()
    return _food_db_tool


def store_food_detection_to_db(state: GraphState, 
                              user_id: str = None,
                              session_id: str = None) -> Dict[str, Any]:
    """
    便捷函数：存储食物检测结果到数据库
    
    可以直接集成到 LangGraph 节点中使用
    
    Args:
        state: GraphState对象
        user_id: 用户ID  
        session_id: 会话ID
        
    Returns:
        存储结果信息
    """
    try:
        db_tool = get_food_db_tool()
        return db_tool.store_food_detection(state, user_id, session_id)
    except Exception as e:
        return {"success": False, "error": f"数据库工具初始化失败: {e}"}


# LangGraph 集成节点
def food_detection_db_node(state: GraphState) -> GraphState:
    """
    LangGraph 节点：存储食物检测数据到数据库
    
    使用方法：
    sg.add_node("store_to_db", food_detection_db_node)
    sg.add_edge("detect_food", "store_to_db")
    """
    print("[food_detection_db_node] 开始存储食物检测数据到数据库...")
    
    # 尝试从state获取用户标识
    user_id = (getattr(state, 'user_id', None) or 
              getattr(state, 'session_id', None) or
              getattr(state, 'db_record_id', None))
    
    # 存储到数据库
    result = store_food_detection_to_db(state, user_id=user_id)
    
    if result.get("success"):
        # 更新state中的数据库记录ID
        state.db_record_id = str(result.get("detection_id"))
        print(f"[food_detection_db_node] ✅ 数据存储成功，记录ID: {state.db_record_id}")
    else:
        print(f"[food_detection_db_node] ❌ 数据存储失败: {result.get('error')}")
        # 可以选择设置错误标志，但不中断流程
        state.error = result.get('error')
    
    return state


# 使用示例和测试函数
def test_food_detection_db():
    """测试函数"""
    print("🧪 测试食物检测数据库工具...")
    
    try:
        # 1. 初始化工具
        db_tool = FoodDetectionDBTool()
        print("✅ 数据库工具初始化成功")
        
        # 2. 模拟GraphState
        from langgraph_app.orchestrator.state import GraphState
        
        test_state = GraphState()
        test_state.food_detection_json = json.dumps({
            "detected_foods": [
                {"name": "laksa"},
                {"name": "char kway teow"}
            ],
            "total_items": 2,
            "detection_method": "yolo_gpt_fusion"
        })
        test_state.nutrition_facts = {
            "laksa": {"calories": 350, "protein": 15},
            "char kway teow": {"calories": 280, "protein": 12}
        }
        
        # 3. 存储测试数据
        result = db_tool.store_food_detection(test_state, user_id="test_user_001")
        
        if result.get("success"):
            print(f"✅ 测试数据存储成功: {result}")
            
            # 4. 查询测试
            history = db_tool.get_user_food_history("test_user_001", limit=5)
            print(f"✅ 查询用户历史成功: {len(history)} 条记录")
            
            popular = db_tool.get_popular_foods(days=1, limit=5)
            print(f"✅ 查询热门食物成功: {len(popular)} 条记录")
            
        else:
            print(f"❌ 测试失败: {result}")
            return False
            
        return True
        
    except Exception as e:
        print(f"❌ 测试过程中出现错误: {e}")
        return False


if __name__ == "__main__":
    # 运行测试
    success = test_food_detection_db()
    
    if success:
        print("\n✅ 食物检测数据库工具已准备就绪！")
        print("\n📋 集成指南:")
        print("1. 设置环境变量:")
        print("   export POSTGRES_HOST=localhost")
        print("   export POSTGRES_PORT=5432") 
        print("   export POSTGRES_DB=wabi_nutrition")
        print("   export POSTGRES_USER=postgres")
        print("   export POSTGRES_PASSWORD=your_password")
        print("\n2. 在LangGraph中使用:")
        print("   sg.add_node('store_to_db', food_detection_db_node)")
        print("   sg.add_edge('detect_food', 'store_to_db')")
        print("\n3. 直接调用:")
        print("   result = store_food_detection_to_db(state, user_id='user123')")
    else:
        print("\n❌ 请检查以上错误并重新测试")