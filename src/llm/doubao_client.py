import base64
import json
import os
import random
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional
from urllib import request, error


@dataclass
class DoubaoClientConfig:
    """
    Doubao/方舟 OpenAI-compatible API 配置。

    默认兼容火山方舟 OpenAI 接口路径：{api_base}/chat/completions
    """

    api_key: str
    api_base: str = "https://ark.cn-beijing.volces.com/api/v3"
    timeout_sec: int = 120
    max_retries: int = 3
    retry_backoff_sec: float = 1.0


class DoubaoClient:
    def __init__(self, cfg: DoubaoClientConfig):
        if not cfg.api_key:
            raise ValueError("DoubaoClientConfig.api_key 不能为空，请设置环境变量 DOUBAO_API_KEY")
        self.cfg = cfg

    def chat_completions(
        self,
        *,
        model: str,
        messages: List[Dict[str, Any]],
        temperature: float = 0.2,
        max_tokens: Optional[int] = None,
        extra_body: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        if not model:
            raise ValueError("model 不能为空，请设置 DOUBAO_MODEL / DOUBAO_TEXT_MODEL / DOUBAO_VISION_MODEL")

        url = self.cfg.api_base.rstrip("/") + "/chat/completions"
        body: Dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "thinking": {"type": "disabled"}
        }
        if max_tokens is not None:
            body["max_tokens"] = max_tokens
        if extra_body:
            body.update(extra_body)

        data = json.dumps(body, ensure_ascii=False).encode("utf-8")
        req = request.Request(
            url=url,
            data=data,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.cfg.api_key}",
            },
            method="POST",
        )

        retryable_codes = {429, 500, 502, 503, 504}
        last_err: Optional[Exception] = None

        for attempt in range(max(0, int(self.cfg.max_retries)) + 1):
            try:
                with request.urlopen(req, timeout=self.cfg.timeout_sec) as resp:
                    raw = resp.read().decode("utf-8", errors="replace")
                    return json.loads(raw)
            except error.HTTPError as e:
                err_body = ""
                try:
                    err_body = e.read().decode("utf-8", errors="replace")
                except Exception:
                    pass

                last_err = RuntimeError(f"Doubao HTTPError {e.code}: {e.reason}\n{err_body}")
                if e.code in retryable_codes and attempt < int(self.cfg.max_retries):
                    backoff = float(self.cfg.retry_backoff_sec) * (2**attempt) + random.random() * 0.2
                    time.sleep(backoff)
                    continue
                raise last_err from e
            except Exception as e:
                last_err = RuntimeError(f"Doubao 调用失败: {e}")
                if attempt < int(self.cfg.max_retries):
                    backoff = float(self.cfg.retry_backoff_sec) * (2**attempt) + random.random() * 0.2
                    time.sleep(backoff)
                    continue
                raise last_err from e

        # 理论上不会到这里
        if last_err:
            raise last_err
        raise RuntimeError("Doubao 调用失败：未知错误")

    @staticmethod
    def get_message_content(resp: Dict[str, Any]) -> str:
        try:
            return resp["choices"][0]["message"]["content"] or ""
        except Exception:
            return ""

    @staticmethod
    def image_path_to_data_url(image_path: str) -> str:
        ext = os.path.splitext(image_path)[1].lower().lstrip(".") or "png"
        mime = "image/png" if ext == "png" else f"image/{ext}"
        with open(image_path, "rb") as f:
            b64 = base64.b64encode(f.read()).decode("ascii")
        return f"data:{mime};base64,{b64}"


