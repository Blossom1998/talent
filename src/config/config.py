import os
from typing import Optional


class Config:
    def __init__(self):
        self.SUPPORTED_EXTENSIONS = {".pdf", ".md", ".txt", ".docx", ".json", ".xlsx", ".xls"}
        # 数据目录（默认指向项目内 Talent/source/dataSource）
        self.DATA_DIR = os.getenv("TALENT_DATA_DIR", r"E:\YanBoot\YanBoot\Talent\source\dataSource")

        # 输出目录：抽取文本 / 白皮书 markdown / QA 文件
        self.OUT_DIR = os.getenv("TALENT_OUT_DIR", r"E:\YanBoot\YanBoot\Talent\output")

        # 图片输出目录：白皮书 PDF 转图片落盘（会按文件名建子目录）
        self.IMG_DIR = os.getenv("TALENT_IMG_DIR", r"E:\YanBoot\YanBoot\Talent\source\imgs")
        # 国家政策-临时文件目录
        self.TEMP_DIR = os.getenv("TALENT_TEMP_DIR", r"E:\YanBoot\YanBoot\Talent\output\tmp")

        # === 模型服务配置 ===

        # Doubao/方舟 OpenAI-compatible 配置（通过环境变量注入，不在代码里写死密钥）
        self.DOUBAO_API_KEY = os.getenv("DOUBAO_API_KEY", "76d96b69-8c97-49f6-bfd5-1379d462b7f3")
        self.DOUBAO_API_BASE = os.getenv("DOUBAO_API_BASE", "https://ark.cn-beijing.volces.com/api/v3")
        self.DOUBAO_THINKING = False

        # Qwen 本地部署配置
        self.QWEN_API_BASE = os.getenv("QWEN_API_BASE", "http://192.168.32.11:7777/v1")
        self.QWEN_MODEL_NAME = os.getenv("QWEN_MODEL_NAME", "/data_tmp/xs/model/Qwen/Qwen3-32B")
        self.QWEN_API_KEY = os.getenv("QWEN_API_KEY", "none")

        # === 模型选择配置 ===
        # 支持的模型提供商：doubao, qwen
        self.TEXT_MODEL_PROVIDER = os.getenv("TEXT_MODEL_PROVIDER", "qwen")  # 文本模型提供商（doubao/qwen）
        self.VISION_MODEL_PROVIDER = os.getenv("VISION_MODEL_PROVIDER", "doubao")  # 视觉模型提供商（目前只支持doubao）

        # Doubao 模型配置（一套模型同时用于 vision/text）
        self.DOUBAO_MODEL = os.getenv("DOUBAO_MODEL", "doubao-seed-1-6-251015")
        self.DOUBAO_VISION_MODEL = os.getenv("DOUBAO_VISION_MODEL", self.DOUBAO_MODEL)
        self.DOUBAO_TEXT_MODEL = os.getenv("DOUBAO_TEXT_MODEL", self.DOUBAO_MODEL)

        # Qwen 模型配置（仅用于文本处理）
        self.QWEN_TEXT_MODEL = os.getenv("QWEN_TEXT_MODEL", self.QWEN_MODEL_NAME)

        # 并发配置（白皮书）
        self.WHITEBOOK_OCR_WORKERS = int(os.getenv("WHITEBOOK_OCR_WORKERS", "10"))
        self.WHITEBOOK_QA_WORKERS = int(os.getenv("WHITEBOOK_QA_WORKERS", "10"))

        # === 重试配置 ===

        # Doubao 重试配置（并发时建议开启）
        self.DOUBAO_MAX_RETRIES = int(os.getenv("DOUBAO_MAX_RETRIES", "3"))
        self.DOUBAO_RETRY_BACKOFF_SEC = float(os.getenv("DOUBAO_RETRY_BACKOFF_SEC", "1.0"))

        # Qwen 重试配置
        self.QWEN_MAX_RETRIES = int(os.getenv("QWEN_MAX_RETRIES", "2"))
        self.QWEN_RETRY_BACKOFF_SEC = float(os.getenv("QWEN_RETRY_BACKOFF_SEC", "0.5"))

        # 模型切换配置：当首选模型失败时，是否自动切换到备用模型
        self.AUTO_FALLBACK_TO_DOUBAO = os.getenv("AUTO_FALLBACK_TO_DOUBAO", "true").lower() == "true"

        # 白皮书最多处理页数（0/空 表示不限制）
        self.WHITEBOOK_MAX_PAGES: Optional[int] = None
        whitebook_max_pages = os.getenv("WHITEBOOK_MAX_PAGES", "").strip()
        if whitebook_max_pages:
            try:
                v = int(whitebook_max_pages)
                self.WHITEBOOK_MAX_PAGES = v if v > 0 else None
            except ValueError:
                self.WHITEBOOK_MAX_PAGES = None

        # 国家政策最多处理页数（0/空 表示不限制）
        self.COUNTRY_POLICY_MAX_PAGES: Optional[int] = None
        country_policy_max_pages = os.getenv("COUNTRY_POLICY_MAX_PAGES", "").strip()
        if country_policy_max_pages:
            try:
                v = int(country_policy_max_pages)
                self.COUNTRY_POLICY_MAX_PAGES = v if v > 0 else None
            except ValueError:
                self.COUNTRY_POLICY_MAX_PAGES = None

        # 并发配置（国家政策）
        self.COUNTRY_POLICY_OCR_WORKERS = int(os.getenv("COUNTRY_POLICY_OCR_WORKERS", "10"))
        self.COUNTRY_POLICY_QA_WORKERS = int(os.getenv("COUNTRY_POLICY_QA_WORKERS", "10"))

        # 技能标准
        self.SKILL_STANDARDS_MAX_PAGES: Optional[int] = None
        skill_standards_max_pages = os.getenv("SKILL_STANDARDS_MAX_PAGES", "").strip()
        if skill_standards_max_pages:
            try:
                v = int(skill_standards_max_pages)
                self.SKILL_STANDARDS_MAX_PAGES = v if v > 0 else None
            except ValueError:
                self.SKILL_STANDARDS_MAX_PAGES = None


        # 期刊论文
        self.PAPER_MAX_PAGES: Optional[int] = None
        paper_max_pages = os.getenv("PAPER_MAX_PAGES", "").strip()
        if paper_max_pages:
            try:
                v = int(paper_max_pages)
                self.PAPER_MAX_PAGES = v if v > 0 else None
            except ValueError:
                self.PAPER_MAX_PAGES = None

        # 专业书籍
        self.BOOK_MAX_PAGES: Optional[int] = None
        book_max_pages = os.getenv("BOOK_MAX_PAGES", "").strip()
        if book_max_pages:
            try:
                v = int(book_max_pages)
                self.BOOK_MAX_PAGES = v if v > 0 else None
            except ValueError:
                self.BOOK_MAX_PAGES = None
        # 专业书籍-临时文件目录
        self.BOOK_TEMP_DIR = os.getenv("BOOK_TEMP_DIR", r"E:\YanBoot\YanBoot\Talent\output\bookTmp")
