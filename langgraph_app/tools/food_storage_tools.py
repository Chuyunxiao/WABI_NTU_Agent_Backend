# -*- coding: utf-8 -*-
"""
PostgreSQL 食物检测数据存储工具 - 重构版

按照聊天讨论的架构思路进行重构：
1. 强制要求patient_id参数传递，不再自动生成或猜测
2. 调整数据库字段命名风格与现有架构保持一致（使用patient_id）
3. 简化存储逻辑，专注于存储从编排代理接收到的信息
"""

import os
import json
import uuid
from datetime import datetime
from typing import Dict, Any, List, Optional, Tuple
import logging

# 尝试加载 .env 文件
try:
    from dotenv import load_dotenv
    # 查找并加载 .env 文件
    env_loaded = load_dotenv()
    if env_loaded:
        print("[FoodDetectionDBTool] ✅ .env 文件加载成功")
    else:
        print("[FoodDetectionDBTool] ⚠️ 未找到 .env 文件或加载失败")
    ENV_LOADED = True
except ImportError:
    print("[FoodDetectionDBTool] ⚠️ python-dotenv 未安装，无法自动加载 .env 文件")
    print("建议运行: pip install python-dotenv")
    ENV_LOADED = False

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
    PostgreSQL 食物检测数据存储工具 - 重构版
    
    核心理念：
    - 患者ID通过参数传递，不再自动生成
    - 专注于存储编排代理传递的信息
    - 数据库架构与现有系统保持一致（使用patient_id字段）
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
            
        从环境变量读取配置：DB_HOST, DB_PORT, DB_NAME, DB_USER, DB_PASSWORD
        """
        if not PSYCOPG2_AVAILABLE:
            raise ImportError("psycopg2 is not installed. Run: pip install psycopg2-binary")
        
        # 数据库配置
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
            # 正确的环境变量名映射
            env_var_mapping = {
                'host': 'DB_HOST',
                'database': 'DB_NAME',  # 注意：这里是 DB_NAME，不是 DB_DATABASE
                'user': 'DB_USER', 
                'password': 'DB_PASSWORD'
            }
            missing_env_vars = [env_var_mapping[key] for key in missing_configs]
            error_msg = (
                f"缺少必需的数据库配置: {missing_configs}\n"
                f"请在.env文件中设置以下环境变量: {missing_env_vars}\n"
                f"或者检查.env文件是否在项目根目录且格式正确"
            )
            if not ENV_LOADED:
                error_msg += "\n注意：python-dotenv未安装，无法自动加载.env文件"
            raise ValueError(error_msg)
        
        self.logger = logging.getLogger(__name__)
        
        print(f"[FoodDetectionDBTool] 连接数据库: {self.config['host']}:{self.config['port']}/{self.config['database']}")
        
        # 测试连接并创建表结构
        self._test_connection()
        self._create_tables()
        
        print(f"[FoodDetectionDBTool] 初始化成功")
    
    def _test_connection(self):
        """测试数据库连接"""
        try:
            with psycopg2.connect(**self.config) as conn:
                with conn.cursor() as cur:
                    cur.execute("SELECT version();")
                    version = cur.fetchone()[0]
                    print(f"[FoodDetectionDBTool] 数据库连接成功: PostgreSQL")
        except Exception as e:
            raise ConnectionError(f"无法连接到数据库: {e}")
    
    def _create_tables(self):
        """创建数据库表 - 与现有架构保持一致的命名风格"""
        
        # 主表：food_detections（食物检测记录）
        create_food_detections_table = """
        CREATE TABLE IF NOT EXISTS food_detections (
            id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
            patient_id UUID NOT NULL,
            session_id VARCHAR(255),
            created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
            updated_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
            detection_timestamp TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP,
            total_items INTEGER NOT NULL DEFAULT 0,
            detection_method VARCHAR(100) DEFAULT 'yolo_gpt_fusion',
            detected_foods JSONB NOT NULL DEFAULT '[]'::jsonb,
            raw_detection_data JSONB,
            confidence_score FLOAT,
            image_metadata JSONB
        );
        """
        
        # 详细表：food_detection_items（食物项目详情）
        create_food_items_table = """
        CREATE TABLE IF NOT EXISTS food_detection_items (
            id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
            detection_id UUID REFERENCES food_detections(id) ON DELETE CASCADE,
            food_name VARCHAR(255) NOT NULL,
            confidence FLOAT,
            detection_source VARCHAR(100),
            nutrition_data JSONB,
            created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
        );
        """
        
        # 索引优化
        create_indexes = [
            "CREATE INDEX IF NOT EXISTS idx_food_detections_patient_id ON food_detections(patient_id);",
            "CREATE INDEX IF NOT EXISTS idx_food_detections_created_at ON food_detections(created_at);",
            "CREATE INDEX IF NOT EXISTS idx_food_detections_session ON food_detections(session_id);",
            "CREATE INDEX IF NOT EXISTS idx_food_items_detection_id ON food_detection_items(detection_id);",
            "CREATE INDEX IF NOT EXISTS idx_food_items_name ON food_detection_items(food_name);",
        ]
        
        # 更新时间戳触发器
        create_trigger = """
        CREATE OR REPLACE FUNCTION update_updated_at_column()
        RETURNS TRIGGER AS $$
        BEGIN
            NEW.updated_at = CURRENT_TIMESTAMP;
            RETURN NEW;
        END;
        $$ language 'plpgsql';
        
        DROP TRIGGER IF EXISTS update_food_detections_updated_at ON food_detections;
        CREATE TRIGGER update_food_detections_updated_at
            BEFORE UPDATE ON food_detections
            FOR EACH ROW
            EXECUTE FUNCTION update_updated_at_column();
        """
        
        try:
            with psycopg2.connect(**self.config) as conn:
                with conn.cursor() as cur:
                    # 创建表
                    cur.execute(create_food_detections_table)
                    cur.execute(create_food_items_table)
                    
                    # 创建索引
                    for index_sql in create_indexes:
                        cur.execute(index_sql)
                    
                    # 创建触发器
                    cur.execute(create_trigger)
                    
                    conn.commit()
                    print("[FoodDetectionDBTool] 数据库表结构创建/更新完成")
                    
        except Exception as e:
            raise Exception(f"创建数据库表失败: {e}")
    
    def store_food_detection(self, 
                           state: GraphState, 
                           patient_id: str,
                           session_id: str = None) -> Dict[str, Any]:
        """
        存储食物检测结果到数据库
        
        Args:
            state: GraphState对象，包含food_detection_json
            patient_id: 患者ID（必填，从编排代理传递）
            session_id: 会话ID（可选）
            
        Returns:
            Dict包含存储结果信息
        """
        
        # 1. 验证必要参数
        if not patient_id:
            return {"success": False, "error": "patient_id 是必填参数"}
        
        # 2. 验证并解析食物检测数据
        if not hasattr(state, 'food_detection_json') or not state.food_detection_json:
            return {"success": False, "error": "没有找到食物检测数据 (food_detection_json)"}
        
        try:
            # 解析JSON数据
            if isinstance(state.food_detection_json, str):
                detection_data = json.loads(state.food_detection_json)
            else:
                detection_data = state.food_detection_json
        except json.JSONDecodeError as e:
            return {"success": False, "error": f"JSON解析失败: {e}"}
        
        # 3. 准备存储数据
        session_id = session_id or getattr(state, 'session_id', None)
        detected_foods = detection_data.get('detected_foods', [])
        total_items = detection_data.get('total_items', len(detected_foods))
        detection_method = detection_data.get('detection_method', 'yolo_gpt_fusion')
        confidence_score = detection_data.get('confidence_score')
        
        # 构建图像元数据
        image_metadata = {}
        if hasattr(state, 'food_vis_path'):
            image_metadata['vis_path'] = state.food_vis_path
        if hasattr(state, 'input_source_debug'):
            image_metadata['input_source'] = state.input_source_debug
        
        # 确保detected_foods是列表格式
        if not isinstance(detected_foods, list):
            detected_foods = []
        
        try:
            with psycopg2.connect(**self.config) as conn:
                with conn.cursor(cursor_factory=RealDictCursor) as cur:
                    
                    # 4. 插入主记录
                    insert_main_sql = """
                    INSERT INTO food_detections 
                    (patient_id, session_id, total_items, detection_method, 
                     detected_foods, raw_detection_data, confidence_score, image_metadata)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                    RETURNING id, created_at, detection_timestamp;
                    """
                    
                    cur.execute(insert_main_sql, (
                        patient_id,
                        session_id, 
                        total_items,
                        detection_method,
                        Json(detected_foods),
                        Json(detection_data),
                        confidence_score,
                        Json(image_metadata) if image_metadata else None
                    ))
                    
                    result = cur.fetchone()
                    detection_id = result['id']
                    created_at = result['created_at']
                    detection_timestamp = result['detection_timestamp']
                    
                    # 5. 插入详细食物项目
                    items_inserted = 0
                    if detected_foods:
                        for food_item in detected_foods:
                            # 处理不同格式的食物数据
                            if isinstance(food_item, dict):
                                food_name = food_item.get('name', '')
                                confidence = food_item.get('confidence')
                                nutrition_data = food_item.get('nutrition')
                            else:
                                food_name = str(food_item)
                                confidence = None
                                nutrition_data = None
                            
                            if food_name.strip():  # 只插入有效的食物名称
                                insert_item_sql = """
                                INSERT INTO food_detection_items 
                                (detection_id, food_name, confidence, detection_source, nutrition_data)
                                VALUES (%s, %s, %s, %s, %s)
                                """
                                cur.execute(insert_item_sql, (
                                    detection_id,
                                    food_name.strip(),
                                    confidence,
                                    detection_method,
                                    Json(nutrition_data) if nutrition_data else None
                                ))
                                items_inserted += 1
                    
                    conn.commit()
                    
                    # 6. 返回成功结果
                    result_info = {
                        "success": True,
                        "detection_id": str(detection_id),
                        "patient_id": patient_id,
                        "session_id": session_id,
                        "created_at": created_at.isoformat(),
                        "total_items": total_items,
                        "items_stored": items_inserted,
                        "detection_method": detection_method
                    }
                    
                    self.logger.info(f"✅ 食物检测数据存储成功: 患者{patient_id}, 记录{detection_id}")
                    return result_info
                    
        except Exception as e:
            error_msg = f"数据库存储失败: {e}"
            self.logger.error(error_msg)
            return {"success": False, "error": error_msg}
    
    def get_user_food_history(self, 
                             patient_id: str, 
                             limit: int = 10, 
                             days: int = 7) -> List[Dict[str, Any]]:
        """
        获取指定患者的食物检测历史
        
        Args:
            patient_id: 患者ID
            limit: 返回记录数量限制
            days: 查询最近几天的数据
            
        Returns:
            食物检测历史记录列表
        """
        
        query_sql = """
        SELECT 
            id,
            created_at,
            detection_timestamp,
            total_items,
            detection_method,
            session_id,
            detected_foods,
            confidence_score
        FROM food_detections
        WHERE patient_id = %s 
        AND created_at >= CURRENT_DATE - INTERVAL '%s days'
        ORDER BY created_at DESC
        LIMIT %s;
        """
        
        try:
            with psycopg2.connect(**self.config) as conn:
                with conn.cursor(cursor_factory=RealDictCursor) as cur:
                    cur.execute(query_sql, (patient_id, days, limit))
                    results = cur.fetchall()
                    
                    # 转换为标准字典格式
                    history = []
                    for row in results:
                        record = dict(row)
                        # 转换UUID为字符串
                        record['id'] = str(record['id'])
                        record['created_at'] = record['created_at'].isoformat()
                        if record.get('detection_timestamp'):
                            record['detection_timestamp'] = record['detection_timestamp'].isoformat()
                        history.append(record)
                    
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
            COUNT(DISTINCT patient_id) as unique_users,
            MAX(created_at) as last_detected
        FROM (
            SELECT 
                patient_id,
                created_at,
                jsonb_array_elements(detected_foods)->>'name' as food_name
            FROM food_detections
            WHERE created_at >= CURRENT_DATE - INTERVAL '%s days'
        ) as food_items
        WHERE food_name IS NOT NULL AND food_name != ''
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
                        record = dict(row)
                        if record.get('last_detected'):
                            record['last_detected'] = record['last_detected'].isoformat()
                        popular_foods.append(record)
                    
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
                              patient_id: str,
                              session_id: str = None) -> Dict[str, Any]:
    """
    便捷函数：存储食物检测结果到数据库
    
    重要：现在需要明确传入patient_id，不再自动生成
    
    Args:
        state: GraphState对象
        patient_id: 患者ID（必填）
        session_id: 会话ID（可选）
        
    Returns:
        存储结果信息
    """
    if not patient_id:
        return {"success": False, "error": "patient_id是必填参数，请从编排代理传递患者ID"}
    
    try:
        db_tool = get_food_db_tool()
        return db_tool.store_food_detection(state, patient_id, session_id)
    except Exception as e:
        return {"success": False, "error": f"数据库工具初始化失败: {e}"}


def create_food_detection_db_node(patient_id: str, session_id: str = None):
    """
    创建LangGraph节点的工厂函数
    
    按照聊天讨论的思路，患者ID通过参数传递，而不是从state中获取
    
    Args:
        patient_id: 患者ID（从编排代理传递）
        session_id: 会话ID（可选）
    
    Returns:
        LangGraph节点函数
    
    使用示例：
        # 在编排代理中，当知道患者ID时：
        store_node = create_food_detection_db_node(patient_id="patient_123")
        sg.add_node("store_to_db", store_node)
    """
    def food_detection_db_node(state: GraphState) -> GraphState:
        """
        LangGraph 节点：存储食物检测数据到数据库
        """
        print(f"[food_detection_db_node] 开始存储食物检测数据 - 患者ID: {patient_id}")
        
        # 存储到数据库，使用传入的患者ID
        result = store_food_detection_to_db(
            state, 
            patient_id=patient_id, 
            session_id=session_id
        )
        
        if result.get("success"):
            # 更新state中的数据库记录ID
            state.db_record_id = result.get("detection_id")
            state.patient_id = patient_id
            print(f"[food_detection_db_node] ✅ 数据存储成功，记录ID: {state.db_record_id}")
        else:
            print(f"[food_detection_db_node] ❌ 数据存储失败: {result.get('error')}")
            state.error = result.get('error')
        
        return state
    
    return food_detection_db_node


# 测试和使用示例
def test_food_detection_db():
    """测试函数 - 演示新的patient_id参数传递方式"""
    print("🧪 测试食物检测数据库工具（重构版 - 使用patient_id）...")
    
    try:
        # 1. 初始化工具
        db_tool = FoodDetectionDBTool()
        print("✅ 数据库工具初始化成功")
        
        # 2. 模拟GraphState
        from langgraph_app.orchestrator.state import GraphState
        
        test_state = GraphState()
        test_state.food_detection_json = json.dumps({
            "detected_foods": [
                {"name": "laksa", "confidence": 0.95},
                {"name": "char kway teow", "confidence": 0.88}
            ],
            "total_items": 2,
            "detection_method": "yolo_gpt_fusion",
            "confidence_score": 0.91
        })
        test_state.session_id = "test_session_001"
        
        # 3. 存储测试数据 - 现在必须明确传入患者ID
        test_patient_id = str(uuid.uuid4())  # 模拟从编排代理传递的患者ID
        result = db_tool.store_food_detection(
            test_state, 
            patient_id=test_patient_id,
            session_id="test_session_001"
        )
        
        if result.get("success"):
            print(f"✅ 测试数据存储成功:")
            print(f"   - 记录ID: {result['detection_id']}")
            print(f"   - 患者ID: {result['patient_id']}")
            print(f"   - 存储项目数: {result['items_stored']}")
            
            # 4. 查询测试
            history = db_tool.get_user_food_history(test_patient_id, limit=5)
            print(f"✅ 查询患者历史成功: {len(history)} 条记录")
            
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
        print("\n✅ 食物检测数据库工具（重构版）已准备就绪！")
        print("\n📋 主要改进:")
        print("1. ✨ 强制要求patient_id参数，符合编排代理架构思路")
        print("2. 🔄 调整数据库字段命名（created_at, updated_at, patient_id）")
        print("3. 🎯 简化存储逻辑，专注于存储传入的数据")
        print("4. 🏗️ 使用UUID主键和TIMESTAMPTZ时间戳")
        print("\n📋 新的使用方式:")
        print("1. 直接调用（推荐）:")
        print("   result = store_food_detection_to_db(state, patient_id='patient123')")
        print("\n2. 在LangGraph中使用:")
        print("   store_node = create_food_detection_db_node(patient_id='patient123')")
        print("   sg.add_node('store_to_db', store_node)")
        print("\n3. 环境变量设置:")
        print("   DB_HOST, DB_PORT, DB_NAME, DB_USER, DB_PASSWORD")
    else:
        print("\n❌ 请检查以上错误并重新测试")
