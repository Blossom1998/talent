#!/usr/bin/env python3
"""
Qwen QA 再处理程序

读取 Talent/output 目录下的 QA 文件，使用 Qwen 模型进行再处理，
包括质量评估、优化改进、分类整理等操作。

作者: AI Assistant
日期: 2025年1月14日
"""

import json
import logging
import os
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from tqdm import tqdm

# 导入 Talent 项目模块
try:
    from Talent.src.config.config import Config
    from Talent.src.llm.model_manager import ModelManager
except ImportError as e:
    print(f"导入 Talent 模块失败: {e}")
    print("请确保从 Talent 项目根目录运行此程序")
    exit(1)


class QwenQAProcessor:
    """
    Qwen QA 再处理处理器

    支持以下再处理类型：
    1. quality_check: QA 对质量检查和评分
    2. optimize_questions: 优化问题表述
    3. expand_answers: 扩展示例和解释
    4. categorize_qa: 按主题分类整理
    5. generate_related: 生成相关问题
    """

    def __init__(self, config: Config, processing_type: str = "quality_check"):
        """
        初始化处理器

        Args:
            config: 配置对象
            processing_type: 处理类型
        """
        self.config = config
        self.processing_type = processing_type
        self.qa_output_dir = Path(config.OUT_DIR)
        self.processor_output_dir = Path("Talent/qwen_processor/output")

        # 创建输出目录
        self.processor_output_dir.mkdir(parents=True, exist_ok=True)

        # 初始化模型管理器
        self.model_manager = None
        try:
            self.model_manager = ModelManager(config)
            logging.info("Qwen QA 处理器初始化成功")
        except Exception as e:
            logging.error(f"模型管理器初始化失败: {e}")
            raise

    def load_qa_files(self) -> Dict[str, List[Dict[str, str]]]:
        """
        加载所有 QA 文件

        Returns:
            文档类型 -> QA 对列表 的映射
        """
        qa_data = {}

        # 定义文档类型映射
        type_dirs = {
            "book": self.qa_output_dir / "book",
            "whiteBook": self.qa_output_dir / "whiteBook",
            "countryPolicy": self.qa_output_dir / "countryPolicy",
            "skillStandards": self.qa_output_dir / "skillStandards",
            "paper": self.qa_output_dir / "paper"
        }

        for doc_type, qa_dir in type_dirs.items():
            if not qa_dir.exists():
                logging.warning(f"QA 目录不存在: {qa_dir}")
                continue

            qa_files = list(qa_dir.glob("*_qa.txt"))
            if not qa_files:
                logging.info(f"类型 {doc_type} 没有找到 QA 文件")
                continue

            qa_data[doc_type] = []

            for qa_file in qa_files:
                try:
                    qa_pairs = self._parse_qa_file(qa_file)
                    if qa_pairs:
                        qa_data[doc_type].extend(qa_pairs)
                        logging.info(f"从 {qa_file.name} 加载了 {len(qa_pairs)} 个 QA 对")
                except Exception as e:
                    logging.error(f"解析 QA 文件失败 {qa_file}: {e}")

        logging.info(f"总共加载了 {sum(len(qa_list) for qa_list in qa_data.values())} 个 QA 对")
        return qa_data

    def _parse_qa_file(self, qa_file: Path) -> List[Dict[str, str]]:
        """
        解析单个 QA 文件

        Args:
            qa_file: QA 文件路径

        Returns:
            QA 对列表，每个元素包含 question, answer, source, category 等字段
        """
        qa_pairs = []

        try:
            with open(qa_file, 'r', encoding='utf-8') as f:
                content = f.read()

            # 使用正则表达式匹配 Q/A 对
            # 匹配 Q开头和A开头的行
            qa_pattern = r'Q(\d+): (.*?)\nA(\d+): (.*?)(?=\nQ\d+:|\n*$)'
            matches = re.findall(qa_pattern, content, re.DOTALL)

            for match in matches:
                q_num, question, a_num, answer = match
                if q_num == a_num:  # 确保 Q 和 A 编号匹配
                    # 提取场景、任务类型等信息
                    scenario_match = re.search(r'场景：([^，]+)', question)
                    task_match = re.search(r'任务类型：([^，]+)', question)
                    user_question_match = re.search(r'用户问题：(.+)', question)

                    qa_pair = {
                        'id': f"{qa_file.stem}_{q_num}",
                        'question': question.strip(),
                        'answer': answer.strip(),
                        'source_file': qa_file.name,
                        'scenario': scenario_match.group(1) if scenario_match else "",
                        'task_type': task_match.group(1) if task_match else "",
                        'user_question': user_question_match.group(1) if user_question_match else question,
                        'doc_type': self._get_doc_type_from_filename(qa_file.name)
                    }
                    qa_pairs.append(qa_pair)

        except Exception as e:
            logging.error(f"解析文件 {qa_file} 时出错: {e}")

        return qa_pairs

    def _get_doc_type_from_filename(self, filename: str) -> str:
        """从文件名推断文档类型"""
        if filename.startswith("book-"):
            return "book"
        elif filename.startswith("whiteBook-"):
            return "whiteBook"
        elif filename.startswith("CountryPolicy-"):
            return "countryPolicy"
        elif filename.startswith("paper-"):
            return "paper"
        elif filename.startswith("skillStandards-"):
            return "skillStandards"
        else:
            return "unknown"

    def process_qa_pairs(self, qa_data: Dict[str, List[Dict[str, str]]]) -> Dict[str, List[Dict]]:
        """
        处理 QA 对数据

        Args:
            qa_data: QA 数据

        Returns:
            处理结果
        """
        processed_results = {}

        for doc_type, qa_pairs in qa_data.items():
            logging.info(f"开始处理文档类型: {doc_type}, QA 对数量: {len(qa_pairs)}")

            processed_results[doc_type] = []

            for qa_pair in tqdm(qa_pairs, desc=f"处理 {doc_type}"):
                try:
                    processed_pair = self._process_single_qa_pair(qa_pair)
                    if processed_pair:
                        processed_results[doc_type].append(processed_pair)
                except Exception as e:
                    logging.error(f"处理 QA 对失败 {qa_pair.get('id', 'unknown')}: {e}")

        return processed_results

    def _process_single_qa_pair(self, qa_pair: Dict[str, str]) -> Optional[Dict]:
        """
        处理单个 QA 对

        Args:
            qa_pair: QA 对数据

        Returns:
            处理后的 QA 对
        """
        if self.processing_type == "quality_check":
            return self._quality_check_qa(qa_pair)
        elif self.processing_type == "optimize_questions":
            return self._optimize_question(qa_pair)
        elif self.processing_type == "expand_answers":
            return self._expand_answer(qa_pair)
        elif self.processing_type == "categorize_qa":
            return self._categorize_qa(qa_pair)
        elif self.processing_type == "generate_related":
            return self._generate_related_questions(qa_pair)
        else:
            logging.warning(f"未知的处理类型: {self.processing_type}")
            return qa_pair

    def _quality_check_qa(self, qa_pair: Dict[str, str]) -> Dict:
        """
        QA 对质量检查

        使用 Qwen 模型评估 QA 对的质量
        """
        prompt = f"""
请评估以下问答对的质量，给出 1-10 的评分，并简要说明理由：

问题：{qa_pair['user_question']}

答案：{qa_pair['answer']}

请以 JSON 格式返回结果，包含以下字段：
- score: 评分 (1-10)
- reasoning: 评分理由
- suggestions: 改进建议（可选）
"""

        try:
            messages = [{"role": "user", "content": prompt}]
            response = self.model_manager.chat_completions(
                messages=messages,
                temperature=0.3,
                max_tokens=500
            )

            result_text = self.model_manager.get_message_content(response)

            # 尝试解析 JSON
            try:
                quality_result = json.loads(result_text)
            except json.JSONDecodeError:
                # 如果不是有效 JSON，创建默认结果
                quality_result = {
                    "score": 7,
                    "reasoning": "无法解析模型响应",
                    "suggestions": result_text[:200]
                }

            qa_pair_copy = qa_pair.copy()
            qa_pair_copy.update({
                "quality_score": quality_result.get("score", 5),
                "quality_reasoning": quality_result.get("reasoning", ""),
                "quality_suggestions": quality_result.get("suggestions", "")
            })

            return qa_pair_copy

        except Exception as e:
            logging.error(f"质量检查失败: {e}")
            qa_pair_copy = qa_pair.copy()
            qa_pair_copy.update({
                "quality_score": 5,
                "quality_reasoning": f"检查失败: {str(e)}",
                "quality_suggestions": ""
            })
            return qa_pair_copy

    def _optimize_question(self, qa_pair: Dict[str, str]) -> Dict:
        """
        优化问题表述
        """
        prompt = f"""
请优化以下问题的表述，使其更加清晰、准确和专业：

原始问题：{qa_pair['user_question']}

请提供：
1. 优化后的表述
2. 优化理由

以 JSON 格式返回：
{{
    "optimized_question": "优化后的问题",
    "optimization_reason": "优化理由"
}}
"""

        try:
            messages = [{"role": "user", "content": prompt}]
            response = self.model_manager.chat_completions(
                messages=messages,
                temperature=0.3,
                max_tokens=300
            )

            result_text = self.model_manager.get_message_content(response)

            try:
                optimization_result = json.loads(result_text)
            except json.JSONDecodeError:
                optimization_result = {
                    "optimized_question": qa_pair['user_question'],
                    "optimization_reason": "无法解析响应"
                }

            qa_pair_copy = qa_pair.copy()
            qa_pair_copy.update({
                "optimized_question": optimization_result.get("optimized_question", qa_pair['user_question']),
                "optimization_reason": optimization_result.get("optimization_reason", "")
            })

            return qa_pair_copy

        except Exception as e:
            logging.error(f"问题优化失败: {e}")
            return qa_pair

    def _expand_answer(self, qa_pair: Dict[str, str]) -> Dict:
        """
        扩展示例和解释
        """
        prompt = f"""
请为以下问答对扩展示例和更详细的解释：

问题：{qa_pair['user_question']}

原始答案：{qa_pair['answer']}

请提供：
1. 扩展后的答案（包含更多细节和例子）
2. 关键要点总结

以 JSON 格式返回：
{{
    "expanded_answer": "扩展后的答案",
    "key_points": ["要点1", "要点2", ...]
}}
"""

        try:
            messages = [{"role": "user", "content": prompt}]
            response = self.model_manager.chat_completions(
                messages=messages,
                temperature=0.4,
                max_tokens=800
            )

            result_text = self.model_manager.get_message_content(response)

            try:
                expansion_result = json.loads(result_text)
            except json.JSONDecodeError:
                expansion_result = {
                    "expanded_answer": qa_pair['answer'],
                    "key_points": []
                }

            qa_pair_copy = qa_pair.copy()
            qa_pair_copy.update({
                "expanded_answer": expansion_result.get("expanded_answer", qa_pair['answer']),
                "key_points": expansion_result.get("key_points", [])
            })

            return qa_pair_copy

        except Exception as e:
            logging.error(f"答案扩展失败: {e}")
            return qa_pair

    def _categorize_qa(self, qa_pair: Dict[str, str]) -> Dict:
        """
        按主题分类整理
        """
        prompt = f"""
请为以下问题进行主题分类：

问题：{qa_pair['user_question']}

当前场景：{qa_pair.get('scenario', '未知')}

请提供：
1. 主分类
2. 子分类
3. 关键词标签

以 JSON 格式返回：
{{
    "main_category": "主分类",
    "sub_category": "子分类",
    "tags": ["标签1", "标签2", ...]
}}
"""

        try:
            messages = [{"role": "user", "content": prompt}]
            response = self.model_manager.chat_completions(
                messages=messages,
                temperature=0.2,
                max_tokens=200
            )

            result_text = self.model_manager.get_message_content(response)

            try:
                category_result = json.loads(result_text)
            except json.JSONDecodeError:
                category_result = {
                    "main_category": qa_pair.get('scenario', '未知'),
                    "sub_category": qa_pair.get('task_type', '未知'),
                    "tags": []
                }

            qa_pair_copy = qa_pair.copy()
            qa_pair_copy.update({
                "main_category": category_result.get("main_category", ""),
                "sub_category": category_result.get("sub_category", ""),
                "tags": category_result.get("tags", [])
            })

            return qa_pair_copy

        except Exception as e:
            logging.error(f"分类失败: {e}")
            return qa_pair

    def _generate_related_questions(self, qa_pair: Dict[str, str]) -> Dict:
        """
        生成相关问题
        """
        prompt = f"""
基于以下问题和答案，生成 3-5 个相关问题：

原始问题：{qa_pair['user_question']}

答案：{qa_pair['answer']}

请生成相关问题，要求：
1. 与原问题相关但不重复
2. 具有实际价值
3. 难度适中

直接返回问题列表，格式为 JSON 数组：
["问题1", "问题2", "问题3", ...]
"""

        try:
            messages = [{"role": "user", "content": prompt}]
            response = self.model_manager.chat_completions(
                messages=messages,
                temperature=0.6,
                max_tokens=400
            )

            result_text = self.model_manager.get_message_content(response)

            try:
                related_questions = json.loads(result_text)
                if not isinstance(related_questions, list):
                    related_questions = []
            except json.JSONDecodeError:
                related_questions = []

            qa_pair_copy = qa_pair.copy()
            qa_pair_copy["related_questions"] = related_questions

            return qa_pair_copy

        except Exception as e:
            logging.error(f"生成相关问题失败: {e}")
            return qa_pair

    def save_results(self, processed_results: Dict[str, List[Dict]], output_format: str = "json"):
        """
        保存处理结果

        Args:
            processed_results: 处理结果
            output_format: 输出格式 (json/txt)
        """
        timestamp = Path(__file__).parent.stat().st_mtime
        output_file = self.processor_output_dir / f"qwen_processed_{self.processing_type}_{int(timestamp)}.json"

        try:
            with open(output_file, 'w', encoding='utf-8') as f:
                json.dump(processed_results, f, ensure_ascii=False, indent=2)

            logging.info(f"处理结果已保存到: {output_file}")

            # 生成统计报告
            self._generate_summary_report(processed_results)

        except Exception as e:
            logging.error(f"保存结果失败: {e}")

    def _generate_summary_report(self, processed_results: Dict[str, List[Dict]]):
        """
        生成处理统计报告
        """
        report_file = self.processor_output_dir / f"processing_report_{self.processing_type}.txt"

        try:
            with open(report_file, 'w', encoding='utf-8') as f:
                f.write(f"Qwen QA 再处理统计报告\n")
                f.write(f"处理类型: {self.processing_type}\n")
                f.write(f"生成时间: {Path(__file__).parent.stat().st_mtime}\n")
                f.write("-" * 50 + "\n\n")

                total_pairs = 0
                for doc_type, qa_pairs in processed_results.items():
                    f.write(f"文档类型: {doc_type}\n")
                    f.write(f"  处理数量: {len(qa_pairs)}\n")

                    if self.processing_type == "quality_check":
                        if qa_pairs:
                            scores = [pair.get("quality_score", 0) for pair in qa_pairs if "quality_score" in pair]
                            if scores:
                                avg_score = sum(scores) / len(scores)
                                f.write(f"  平均质量评分: {avg_score:.2f}\n")
                                f.write(f"  最高评分: {max(scores)}\n")
                                f.write(f"  最低评分: {min(scores)}\n")

                    f.write("\n")
                    total_pairs += len(qa_pairs)

                f.write(f"总处理数量: {total_pairs}\n")

            logging.info(f"统计报告已保存到: {report_file}")

        except Exception as e:
            logging.error(f"生成统计报告失败: {e}")


def main():
    """
    主函数
    """
    # 配置日志
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s"
    )

    # 支持的处理类型
    supported_types = [
        "quality_check",     # 质量检查
        "optimize_questions", # 优化问题
        "expand_answers",     # 扩展示例
        "categorize_qa",      # 分类整理
        "generate_related"    # 生成相关问题
    ]

    # 从环境变量获取处理类型，默认使用质量检查
    processing_type = os.getenv("QWEN_PROCESSING_TYPE", "quality_check")

    if processing_type not in supported_types:
        logging.error(f"不支持的处理类型: {processing_type}")
        logging.info(f"支持的类型: {', '.join(supported_types)}")
        return

    logging.info(f"开始 Qwen QA 再处理，类型: {processing_type}")

    try:
        # 初始化配置和处理器
        config = Config()
        processor = QwenQAProcessor(config, processing_type)

        # 加载 QA 数据
        qa_data = processor.load_qa_files()

        if not qa_data:
            logging.warning("没有找到 QA 数据")
            return

        # 处理 QA 数据
        processed_results = processor.process_qa_pairs(qa_data)

        # 保存结果
        processor.save_results(processed_results)

        logging.info("Qwen QA 再处理完成")

    except Exception as e:
        logging.error(f"处理过程中发生错误: {e}")
        raise


if __name__ == "__main__":
    main()