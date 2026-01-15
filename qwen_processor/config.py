#!/usr/bin/env python3
"""
Qwen QA 处理器配置文件

配置 Qwen QA 再处理的各项参数
"""

import os
from typing import List


class QwenProcessorConfig:
    """
    Qwen QA 处理器配置
    """

    def __init__(self):
        # 处理类型配置
        self.SUPPORTED_PROCESSING_TYPES = [
            "quality_check",      # QA 对质量检查和评分
            "optimize_questions",  # 优化问题表述
            "expand_answers",     # 扩展示例和解释
            "categorize_qa",      # 按主题分类整理
            "generate_related"    # 生成相关问题
        ]

        # 默认处理类型
        self.DEFAULT_PROCESSING_TYPE = os.getenv("QWEN_PROCESSING_TYPE", "quality_check")

        # 批处理配置
        self.BATCH_SIZE = int(os.getenv("QWEN_BATCH_SIZE", "10"))  # 每批处理的数量
        self.MAX_WORKERS = int(os.getenv("QWEN_MAX_WORKERS", "4"))  # 并发处理数

        # 模型配置
        self.TEMPERATURE = float(os.getenv("QWEN_TEMPERATURE", "0.3"))  # 模型温度参数
        self.MAX_TOKENS = int(os.getenv("QWEN_MAX_TOKENS", "1000"))  # 最大token数

        # 输出配置
        self.OUTPUT_FORMAT = os.getenv("QWEN_OUTPUT_FORMAT", "json")  # 输出格式: json/txt
        self.GENERATE_REPORT = os.getenv("QWEN_GENERATE_REPORT", "true").lower() == "true"

        # 质量检查配置
        self.QUALITY_SCORE_THRESHOLD = float(os.getenv("QUALITY_THRESHOLD", "6.0"))  # 质量评分阈值

        # 文件路径配置
        self.TALENT_OUTPUT_DIR = os.getenv("TALENT_OUT_DIR", "Talent/output")
        self.PROCESSOR_OUTPUT_DIR = os.getenv("PROCESSOR_OUT_DIR", "Talent/qwen_processor/output")

        # 文档类型映射
        self.DOC_TYPE_MAPPING = {
            "book": "专业书籍",
            "whiteBook": "白皮书",
            "countryPolicy": "国家政策",
            "skillStandards": "技能标准",
            "paper": "期刊论文"
        }

    def get_processing_type_description(self, processing_type: str) -> str:
        """
        获取处理类型的描述
        """
        descriptions = {
            "quality_check": "QA 对质量检查和评分 - 评估问答对的质量，给出评分和改进建议",
            "optimize_questions": "优化问题表述 - 改进问题的清晰度和专业性",
            "expand_answers": "扩展示例和解释 - 为答案添加更多细节和实例",
            "categorize_qa": "按主题分类整理 - 按主题对 QA 对进行分类和标签化",
            "generate_related": "生成相关问题 - 基于现有 QA 对生成相关的问题"
        }
        return descriptions.get(processing_type, "未知处理类型")

    def validate_config(self) -> List[str]:
        """
        验证配置的有效性

        Returns:
            错误信息列表
        """
        errors = []

        if self.DEFAULT_PROCESSING_TYPE not in self.SUPPORTED_PROCESSING_TYPES:
            errors.append(f"不支持的处理类型: {self.DEFAULT_PROCESSING_TYPE}")

        if not (0 <= self.TEMPERATURE <= 2.0):
            errors.append(f"温度参数超出范围 (0-2.0): {self.TEMPERATURE}")

        if self.MAX_TOKENS <= 0:
            errors.append(f"最大token数必须大于0: {self.MAX_TOKENS}")

        if self.BATCH_SIZE <= 0:
            errors.append(f"批处理大小必须大于0: {self.BATCH_SIZE}")

        if self.MAX_WORKERS <= 0:
            errors.append(f"最大工作线程数必须大于0: {self.MAX_WORKERS}")

        return errors