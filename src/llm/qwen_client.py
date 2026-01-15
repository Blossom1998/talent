import json
import logging
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional
from urllib import request, error

from Talent.src.config.config import Config


@dataclass
class QwenClientConfig:
    """
    Qwen 本地部署 OpenAI-compatible API 配置。

    默认兼容 OpenAI 接口路径：{api_base}/chat/completions
    """

    api_key: str
    api_base: str = "http://192.168.32.11:7777/v1"
    timeout_sec: int = 300  # Qwen响应可能较慢，设置较长超时时间
    max_retries: int = 2
    retry_backoff_sec: float = 0.5


class QwenClient:
    """
    Qwen 本地部署客户端（仅支持文本处理，不支持图片）
    """

    def __init__(self, cfg: QwenClientConfig):
        if not cfg.api_base:
            raise ValueError("QwenClientConfig.api_base 不能为空")
        self.cfg = cfg
        logging.info(f"初始化 Qwen 客户端: {cfg.api_base}")

    def chat_completions(
        self,
        *,
        model: str,
        messages: List[Dict[str, Any]],
        temperature: float = 0.2,
        max_tokens: Optional[int] = None,
        extra_body: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        调用 Qwen API 进行文本对话

        注意：Qwen 客户端不支持图片输入，仅用于纯文本处理
        """
        if not model:
            raise ValueError("model 不能为空")

        # 检查消息中是否包含图片，如果有则抛出异常
        for msg in messages:
            if isinstance(msg.get("content"), list):
                for content_item in msg["content"]:
                    if isinstance(content_item, dict) and content_item.get("type") == "image_url":
                        raise ValueError("Qwen 客户端不支持图片输入，请使用 Doubao 进行图像处理")

        url = self.cfg.api_base.rstrip("/") + "/chat/completions"

        body: Dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
        }

        if max_tokens:
            body["max_tokens"] = max_tokens

        if extra_body:
            body.update(extra_body)

        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.cfg.api_key}",
        }

        data = json.dumps(body, ensure_ascii=False).encode("utf-8")

        for attempt in range(self.cfg.max_retries + 1):
            try:
                req = request.Request(url, data=data, headers=headers, method="POST")

                with request.urlopen(req, timeout=self.cfg.timeout_sec) as response:
                    response_data = json.loads(response.read().decode("utf-8"))

                # 检查响应是否有效
                if "choices" not in response_data:
                    raise ValueError(f"API 响应格式错误: {response_data}")

                return response_data

            except error.HTTPError as e:
                error_msg = f"HTTP 错误 {e.code}: {e.reason}"
                if e.code == 429:  # 速率限制
                    error_msg += " (速率限制)"
                elif e.code >= 500:  # 服务器错误
                    error_msg += " (服务器错误)"
                else:
                    # 读取错误响应体
                    try:
                        error_body = e.read().decode("utf-8")
                        error_msg += f" - {error_body}"
                    except:
                        pass

                logging.warning(f"Qwen API 请求失败 (尝试 {attempt + 1}/{self.cfg.max_retries + 1}): {error_msg}")

                if attempt == self.cfg.max_retries:
                    raise Exception(f"Qwen API 请求失败，已重试 {self.cfg.max_retries + 1} 次: {error_msg}")

            except error.URLError as e:
                error_msg = f"网络连接错误: {e.reason}"
                logging.warning(f"Qwen API 连接失败 (尝试 {attempt + 1}/{self.cfg.max_retries + 1}): {error_msg}")

                if attempt == self.cfg.max_retries:
                    raise Exception(f"Qwen API 连接失败，已重试 {self.cfg.max_retries + 1} 次: {error_msg}")

            except Exception as e:
                error_msg = f"意外错误: {str(e)}"
                logging.warning(f"Qwen API 请求异常 (尝试 {attempt + 1}/{self.cfg.max_retries + 1}): {error_msg}")

                if attempt == self.cfg.max_retries:
                    raise Exception(f"Qwen API 请求失败，已重试 {self.cfg.max_retries + 1} 次: {error_msg}")

            # 重试前等待
            if attempt < self.cfg.max_retries:
                wait_time = self.cfg.retry_backoff_sec * (2 ** attempt)  # 指数退避
                logging.info(f"等待 {wait_time:.1f} 秒后重试...")
                time.sleep(wait_time)

    def get_message_content(self, response: Dict[str, Any]) -> str:
        """
        从 API 响应中提取消息内容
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
            logging.warning(f"解析 Qwen API 响应失败: {e}")
            return ""

    def image_path_to_data_url(self, image_path: str) -> str:
        """
        Qwen 客户端不支持图片处理，此方法抛出异常
        """
        raise NotImplementedError("Qwen 客户端不支持图片处理，请使用 Doubao 客户端处理图片")

    def is_available(self) -> bool:
        """
        检查 Qwen 服务是否可用
        """
        try:
            # 发送一个简单的测试请求
            test_messages = [{"role": "user", "content": "Hello"}]
            response = self.chat_completions(
                model= Config().QWEN_MODEL_NAME,
                messages=test_messages,
                max_tokens=1,
                temperature=0
            )
            return True
        except Exception as e:
            logging.warning(f"Qwen 服务不可用: {e}")
            return False
