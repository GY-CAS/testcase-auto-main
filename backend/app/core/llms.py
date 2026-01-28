"""
LLM模型客户端配置
支持通用OpenAI接口兼容模型 (如DeepSeek) 和 QwenVL模型
"""
from typing import Optional
from autogen_ext.models.openai import OpenAIChatCompletionClient
from loguru import logger

from app.core.config import settings


def get_llm_model_client(model_name: Optional[str] = None) -> OpenAIChatCompletionClient:
    """获取通用LLM模型客户端 (OpenAI兼容接口)"""
    try:
        model = model_name or settings.LLM_MODEL
        client = OpenAIChatCompletionClient(
            model=model,
            api_key=settings.LLM_API_KEY,
            base_url=settings.LLM_BASE_URL,
            model_info={
                "vision": False,
                "function_calling": True,
                "json_output": True,
                "structured_output": True,
                "family": "unknown",
                "multiple_system_messages": True
            }
        )
        logger.info(f"LLM模型客户端创建成功: {model}")
        return client
    except Exception as e:
        logger.error(f"创建LLM模型客户端失败: {str(e)}")
        raise


def get_qwenvl_model_client() -> OpenAIChatCompletionClient:
    """获取QwenVL模型客户端"""
    try:
        client = OpenAIChatCompletionClient(
            model="qwen-vl-plus",
            api_key=settings.QWENVL_API_KEY,
            base_url=settings.QWENVL_BASE_URL or "https://dashscope.aliyuncs.com/compatible-mode/v1",
            model_info={
                "vision": True,
                "function_calling": True,
                "json_output": True,
                "structured_output": True,
                "family": "unknown",
                "multiple_system_messages": True
            }
        )
        logger.info("QwenVL模型客户端创建成功")
        return client
    except Exception as e:
        logger.error(f"创建QwenVL模型客户端失败: {str(e)}")
        raise


def get_model_client(model_type: str = "deepseek") -> OpenAIChatCompletionClient:
    """根据类型获取模型客户端"""
    if model_type.lower() == "qwenvl":
        return get_qwenvl_model_client()
    else:
        # 如果是deepseek或其它，尝试作为通用模型名称处理
        # 如果明确是deepseek，使用默认配置（可能在config中指定了LLM_MODEL="deepseek-chat"）
        if model_type.lower() == "deepseek":
             return get_llm_model_client()
        else:
             # 将model_type作为模型名称传递
             return get_llm_model_client(model_name=model_type)
