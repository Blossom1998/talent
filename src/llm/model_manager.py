import logging
from typing import Any, Dict, List, Optional

from Talent.src.config.config import Config
from Talent.src.llm.doubao_client import DoubaoClient, DoubaoClientConfig
from Talent.src.llm.qwen_client import QwenClient, QwenClientConfig


class ModelManager:
    """
    统一模型管理器

    支持多种模型提供商（Doubao、Qwen），根据配置自动选择合适的模型。
    当首选模型失败时，可自动切换到备用模型。

    功能特性：
    - 文本处理：支持 Doubao 和 Qwen
    - 图像处理：仅支持 Doubao（Qwen不支持图片）
    - 自动降级：Qwen 连接失败时自动使用 Doubao
    """

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self._doubao_client = None
        self._qwen_client = None

    def _get_doubao_client(self) -> DoubaoClient:
        """获取或创建 Doubao 客户端"""
        if self._doubao_client is None:
            try:
                doubao_config = DoubaoClientConfig(
                    api_key=self.cfg.DOUBAO_API_KEY,
                    api_base=self.cfg.DOUBAO_API_BASE,
                    max_retries=self.cfg.DOUBAO_MAX_RETRIES,
                    retry_backoff_sec=self.cfg.DOUBAO_RETRY_BACKOFF_SEC,
                )
                self._doubao_client = DoubaoClient(doubao_config)
                logging.info("Doubao 客户端初始化成功")
            except Exception as e:
                logging.error(f"Doubao 客户端初始化失败: {e}")
                raise
        return self._doubao_client

    def _get_qwen_client(self) -> QwenClient:
        """获取或创建 Qwen 客户端"""
        if self._qwen_client is None:
            try:
                qwen_config = QwenClientConfig(
                    api_key=self.cfg.QWEN_API_KEY,
                    api_base=self.cfg.QWEN_API_BASE,
                    max_retries=self.cfg.QWEN_MAX_RETRIES,
                    retry_backoff_sec=self.cfg.QWEN_RETRY_BACKOFF_SEC,
                )
                self._qwen_client = QwenClient(qwen_config)
                logging.info("Qwen 客户端初始化成功")
            except Exception as e:
                logging.error(f"Qwen 客户端初始化失败: {e}")
                raise
        return self._qwen_client

    def get_text_client(self, allow_fallback: bool = True) -> tuple[Any, str]:
        """
        获取文本处理客户端

        返回：(client, provider_name)

        如果 allow_fallback=True 且首选模型失败，会自动降级到 Doubao
        """
        preferred_provider = self.cfg.TEXT_MODEL_PROVIDER.lower()

        # 尝试首选模型
        if preferred_provider == "qwen":
            try:
                client = self._get_qwen_client()
                # 测试连接是否可用
                if client.is_available():
                    logging.info("使用 Qwen 进行文本处理")
                    return client, "qwen"
                else:
                    logging.warning("Qwen 服务不可用")
                    if allow_fallback and self.cfg.AUTO_FALLBACK_TO_DOUBAO:
                        logging.info("自动降级到 Doubao")
                        return self._get_doubao_client(), "doubao"
                    else:
                        raise Exception("Qwen 服务不可用，且未启用自动降级")
            except Exception as e:
                logging.warning(f"Qwen 客户端获取失败: {e}")
                if allow_fallback and self.cfg.AUTO_FALLBACK_TO_DOUBAO:
                    logging.info("降级到 Doubao")
                    return self._get_doubao_client(), "doubao"
                else:
                    raise Exception(f"文本模型 {preferred_provider} 不可用，且未启用自动降级")

        elif preferred_provider == "doubao":
            logging.info("使用 Doubao 进行文本处理")
            return self._get_doubao_client(), "doubao"

        else:
            raise ValueError(f"不支持的文本模型提供商: {preferred_provider}，支持: doubao, qwen")

    def get_vision_client(self) -> tuple[DoubaoClient, str]:
        """
        获取视觉处理客户端

        目前只支持 Doubao（Qwen 不支持图片处理）
        返回：(client, provider_name)
        """
        # 视觉处理目前只支持 Doubao
        vision_provider = self.cfg.VISION_MODEL_PROVIDER.lower()
        if vision_provider != "doubao":
            logging.warning(f"视觉处理不支持 {vision_provider}，强制使用 doubao")
            # vision_provider = "doubao"

        logging.info("使用 Doubao 进行视觉处理")
        return self._get_doubao_client(), "doubao"

    def get_text_model_name(self) -> str:
        """获取当前使用的文本模型名称"""
        if self.cfg.TEXT_MODEL_PROVIDER.lower() == "qwen":
            return self.cfg.QWEN_TEXT_MODEL
        else:
            return self.cfg.DOUBAO_TEXT_MODEL

    def get_vision_model_name(self) -> str:
        """获取当前使用的视觉模型名称"""
        return self.cfg.DOUBAO_VISION_MODEL

    def chat_completions(
        self,
        *,
        messages: List[Dict[str, Any]],
        temperature: float = 0.2,
        max_tokens: Optional[int] = None,
        is_vision: bool = False,  # 是否为视觉任务
        allow_fallback: bool = True,
        **kwargs
    ) -> Dict[str, Any]:
        """
        统一的对话接口，自动选择合适的模型和客户端

        Args:
            messages: 消息列表
            temperature: 温度参数
            max_tokens: 最大token数
            is_vision: 是否为视觉任务（涉及图片）
            allow_fallback: 是否允许自动降级
            **kwargs: 其他参数

        Returns:
            API响应字典
        """
        if is_vision:
            # 视觉任务必须使用 Doubao
            client, provider = self.get_vision_client()
            model = self.get_vision_model_name()
        else:
            # 文本任务根据配置选择
            client, provider = self.get_text_client(allow_fallback=allow_fallback)
            model = self.get_text_model_name()

        logging.warning(f"使用 {provider} 模型 {model} 处理请求")

        return client.chat_completions(
            model=model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            **kwargs
        )

    def get_message_content(self, response: Dict[str, Any]) -> str:
        """
        从API响应中提取消息内容
        支持 Doubao 和 Qwen 的响应格式
        """
        try:
            if "choices" in response and len(response["choices"]) > 0:
                choice = response["choices"][0]
                if "message" in choice and "content" in choice["message"]:
                    return choice["message"]["content"]
                elif "text" in choice:  # 兼容某些API格式
                    return choice["text"]
            return ""
        except Exception as e:
            logging.warning(f"解析模型响应失败: {e}")
            return ""
