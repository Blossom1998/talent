import datetime
import json
import logging
import os
import re
import tempfile
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import fitz  # PyMuPDF
import paddle
from langchain_core.documents import Document
from paddleocr import PaddleOCR, PPStructureV3
from paddleocr import PaddleOCRVL  # 尝试导入PaddleOCR-VL
from tqdm import tqdm
from langchain_text_splitters import MarkdownHeaderTextSplitter
import paddleocr

try:
    import psutil
    HAS_PSUTIL = True
except ImportError:
    HAS_PSUTIL = False
    logging.warning("psutil 未安装，无法进行内存监控")

from Talent.src.config.config import Config
from Talent.src.llm.doubao_client import DoubaoClient
from Talent.src.llm.parsers import parse_qa_json, parse_qa_json_conclusion
from Talent.src.llm.prompts import (
    QA_GENERATION_SYSTEM_PROMPT,
    QA_GENERATION_USER_TEMPLATE,
    WHITEBOOK_OCR_SYSTEM_PROMPT,
    WHITEBOOK_OCR_USER_TEXT, COUNTRY_POLICY_SYSTEM_PROMPT, SKILL_STANDARD_SYSTEM_PROMPT, SKILL_STANDARD_USER_TEMPLATE,
    PAPER_QA_SYSTEM_PROMPT, PAPER_OCR_SYSTEM_PROMPT, PAPER_OCR_USER_PROMPT,
    BOOK_QA_SYSTEM_PROMPT, BOOK_QA_USER_TEMPLATE, BOOK_OCR_USER_PROMPT, BOOK_OCR_SYSTEM_PROMPT
)


class TempFileManager:
    """临时文件管理器，确保临时文件能够被正确清理"""

    def __init__(self, base_dir: str):
        self.base_dir = Path(base_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self.temp_files = set()
        self._lock = threading.Lock()

    def create_temp_file(self, suffix: str = ".md") -> Path:
        """创建唯一的临时文件"""
        with self._lock:
            temp_file = self.base_dir / f"temp_{uuid.uuid4()}{suffix}"
            self.temp_files.add(temp_file)
            return temp_file

    def cleanup(self):
        """清理所有临时文件"""
        with self._lock:
            for temp_file in self.temp_files.copy():
                try:
                    if temp_file.exists():
                        temp_file.unlink()
                        self.temp_files.remove(temp_file)
                except Exception as e:
                    logging.warning(f"清理临时文件失败 {temp_file}: {e}")

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.cleanup()


class OCRManager:
    """OCR对象管理器，实现对象复用和资源管理"""

    def __init__(self):
        self._ocr_instances = {}
        self._lock = threading.Lock()

    def get_paddle_ocr_vl(self) -> PaddleOCRVL:
        """获取或创建PaddleOCR-VL实例（线程安全）"""
        with self._lock:
            if "paddle_vl" not in self._ocr_instances:
                try:
                    self._ocr_instances["paddle_vl"] = PaddleOCRVL()
                    logging.info("PaddleOCR-VL实例已创建")
                except Exception as e:
                    logging.error(f"PaddleOCR-VL初始化失败: {e}")
                    raise
            return self._ocr_instances["paddle_vl"]

    def get_paddle_ocr(self, lang: str = "ch") -> PaddleOCR:
        """获取或创建PaddleOCR实例（线程安全）"""
        key = f"paddle_ocr_{lang}"
        with self._lock:
            if key not in self._ocr_instances:
                try:
                    self._ocr_instances[key] = PaddleOCR(
                        lang=lang,
                        device="gpu" if paddle.device.cuda.device_count() > 0 else "cpu"
                    )
                    logging.info(f"PaddleOCR实例已创建 (lang={lang})")
                except Exception as e:
                    logging.error(f"PaddleOCR初始化失败 (lang={lang}): {e}")
                    raise
            return self._ocr_instances[key]

    def cleanup_gpu_memory(self):
        """清理GPU显存"""
        try:
            if hasattr(paddle, 'device') and paddle.device.cuda.device_count() > 0:
                paddle.device.cuda.empty_cache()
                logging.debug("GPU显存已清理")
        except Exception as e:
            logging.warning(f"GPU显存清理失败: {e}")

    def cleanup_all(self):
        """清理所有OCR实例和GPU内存"""
        with self._lock:
            self._ocr_instances.clear()
            self.cleanup_gpu_memory()
            logging.info("所有OCR实例已清理")


def monitor_memory_usage(threshold_mb: int = 8000) -> bool:
    """监控内存使用，如果超过阈值返回True"""
    if not HAS_PSUTIL:
        return False

    try:
        import psutil
        process = psutil.Process()
        memory_mb = process.memory_info().rss / 1024 / 1024
        if memory_mb > threshold_mb:
            logging.warning(f"内存使用过高: {memory_mb:.1f}MB > {threshold_mb}MB，建议降低并发数")
            return True
        return False
    except Exception as e:
        logging.warning(f"内存监控失败: {e}")
        return False


def get_memory_usage() -> float:
    """获取当前内存使用量（MB）"""
    if not HAS_PSUTIL:
        return 0.0

    try:
        import psutil
        process = psutil.Process()
        return process.memory_info().rss / 1024 / 1024
    except Exception:
        return 0.0


def log_memory_usage(stage: str = ""):
    """记录内存使用情况"""
    memory_mb = get_memory_usage()
    stage_info = f" ({stage})" if stage else ""
    logging.info(f"内存使用情况{stage_info}: {memory_mb:.1f}MB")


def calculate_book_batch_params(total_pages: int) -> tuple[int, int]:
    """
    根据文档大小动态计算批次大小和并发数
    返回: (batch_size, max_workers)
    """
    if total_pages <= 50:
        return 20, 2  # 小文档：中等批次，中等并发
    elif total_pages <= 200:
        return 30, 1  # 中等文档：较大批次，低并发
    else:
        return 50, 1  # 大文档：大批次，单线程



class DataProcess:
    """
    Talent 数据处理入口：
    - 普通材料：保存 DataLoader 抽取的 Markdown 文本
    - 白皮书（whiteBook）：PDF->图片->豆包转 Markdown -> 豆包生成 QA -> QA 质量筛选 -> 输出 QA 文本
    """

    def __init__(self):
        self.memory = None

    # --- 兼容旧接口：PDF 转图片 ---
    def pyMuPDF_fitz(self, pdfPath: str, imagePath: str) -> None:
        self.pdf_to_images(pdf_path=pdfPath, image_dir=imagePath)

    def pdf_to_images(
        self,
        *,
        pdf_path: str,
        image_dir: str,
        zoom: float = 3.0,
        max_pages: Optional[int] = None,
    ) -> List[str]:
        if fitz is None:
            raise RuntimeError("PyMuPDF (fitz) 未安装，无法执行 PDF->图片")

        pdf_path_p = Path(pdf_path)
        image_dir_p = Path(image_dir)
        image_dir_p.mkdir(parents=True, exist_ok=True)

        start = datetime.datetime.now()
        image_paths: List[str] = []
        with fitz.open(str(pdf_path_p)) as pdf_doc:
            page_count = pdf_doc.page_count
            limit = page_count if max_pages is None else min(page_count, max_pages)
            for pg in range(limit):
                page = pdf_doc[pg]
                mat = fitz.Matrix(zoom, zoom).prerotate(0)
                pix = page.get_pixmap(matrix=mat, alpha=False)
                out_path = image_dir_p / f"page_{pg:04d}.png"
                pix.save(str(out_path))
                image_paths.append(str(out_path))

        cost = (datetime.datetime.now() - start).seconds
        logging.info(f"PDF->图片完成: {pdf_path_p.name}, pages={len(image_paths)}, cost={cost}s, dir={image_dir_p}")
        return image_paths

    # --- 普通材料：落盘抽取的文本 ---
    def save_extracted_text_batch(self, batch: Dict[str, Any], out_dir: str) -> str:
        """
        将 DataLoader 抽取到的 Markdown 文本按材料类型落盘。
        返回输出文件路径。
        """
        src_path = batch.get("source_path") or ""
        file_name = batch.get("file_name") or Path(src_path).name
        doc_type = batch.get("type") or "paper"
        text = batch.get("text") or ""

        out_dir_p = Path(out_dir) / str(doc_type)
        out_dir_p.mkdir(parents=True, exist_ok=True)
        out_path = out_dir_p / f"{Path(file_name).stem}.md"

        is_first_batch = int(batch.get("page_start", 0) or 0) == 0
        mode = "w" if is_first_batch else "a"
        with open(out_path, mode, encoding="utf-8") as f:
            if is_first_batch:
                f.write(f"<!-- source: {src_path} -->\n\n")
            f.write(text)
            f.write("\n\n")
        return str(out_path)

    # --- 白皮书：图片 -> Markdown ---
    def whitebook_images_to_markdown(
        self,
        *,
        image_paths: List[str],
        doubao_client: DoubaoClient,
        vision_model: str,
        per_page_sleep_sec: float = 0.0,
        max_workers: int = 4,
        show_progress: bool = True,
    ) -> str:
        if not image_paths:
            return ""

        def ocr_one(idx: int, img_path: str) -> Tuple[int, str]:
            try:
                data_url = doubao_client.image_path_to_data_url(img_path)
                messages = [
                    {"role": "system", "content": WHITEBOOK_OCR_SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": WHITEBOOK_OCR_USER_TEXT},
                            {"type": "image_url", "image_url": {"url": data_url}},
                        ],
                    },
                ]
                resp = doubao_client.chat_completions(
                    model=vision_model, messages=messages, temperature=0.1
                )
                md = doubao_client.get_message_content(resp).strip()
                if not md:
                    md = f"[空白页或未识别] ({Path(img_path).name})"
                return idx, md
            except Exception as e:
                logging.warning(f"白皮书 OCR 失败: page_idx={idx}, img={img_path}, err={e}")
                return idx, f"[识别失败] ({Path(img_path).name})"
            finally:
                if per_page_sleep_sec and per_page_sleep_sec > 0:
                    import time

                    time.sleep(per_page_sleep_sec)

        # 单线程兜底
        if max_workers <= 1 or len(image_paths) == 1:
            pages_md = []
            iterator = enumerate(image_paths)
            if show_progress:
                iterator = tqdm(iterator, total=len(image_paths), desc="whiteBook OCR", unit="page")
            for idx, img_path in iterator:
                _, md = ocr_one(idx, img_path)
                pages_md.append(md)
            return "\n\n---\n\n".join(pages_md).strip()

        results: List[Optional[str]] = [None] * len(image_paths)
        with ThreadPoolExecutor(max_workers=max_workers) as ex:
            futures = [ex.submit(ocr_one, i, p) for i, p in enumerate(image_paths)]
            iterator = as_completed(futures)
            if show_progress:
                iterator = tqdm(iterator, total=len(futures), desc="whiteBook OCR", unit="page")
            for fut in iterator:
                idx, md = fut.result()
                results[idx] = md

        pages_md = [r if r is not None else "[缺失页]" for r in results]
        return "\n\n---\n\n".join(pages_md).strip()

    # --- 国家政策：图片 -> Markdown (使用PPStructureV3) ---
    def country_policy_images_to_markdown(
        self,
        *,
        image_paths: List[str],
        per_page_sleep_sec: float = 0.5,  # 增加默认休眠时间
        max_workers: int = 2,  # 降低默认并发数
        batch_size: int = 50,  # 批处理大小
        show_progress: bool = True,
        debug: bool = False,  # 是否启用调试模式
    ) -> str:
        """
        使用PPStructureV3处理图片转为Markdown，支持文档结构识别
        :param image_paths: 图片路径列表
        :param per_page_sleep_sec: 处理完每个图片的休眠时间（秒）
        :param max_workers: 最大工作线程数
        :param batch_size: 批处理大小，避免一次性处理太多图片
        :param show_progress: 是否显示进度
        :param debug: 是否启用调试模式（显示详细的PPStructureV3结果信息）
        """
        if not image_paths:
            return ""

        # 初始化 PP-Structure V3
        try:
            pp_structure = PPStructureV3(
                lang="ch",  # 中英文混合
                use_doc_orientation_classify=True,  # 文档方向分类
                use_doc_unwarping=True,  # 文档矫正
                use_textline_orientation=True,  # 文本行方向
                device="gpu"  # 使用GPU
            )
        except Exception as e:
            logging.error(f"PaddleStructure 初始化失败: {e}")
            raise RuntimeError(f"[PaddleStructure] 初始化失败]: {e}")

        def ocr_one(idx: int, img_path: str, tmp_md_path: str) -> Tuple[int, str]:
            """单页政策文档 PPStructureV3 处理"""
            try:
                # PPStructureV3 识别 - 获取结构化文档内容
                result = pp_structure.predict(img_path)

                if not result:
                    return idx, f"[PPStructureV3结果为空] ({Path(img_path).name})"

                # PPStructureV3 返回结构化结果，转换为markdown
                # 生成唯一临时文件（避免冲突，自动清理）
                with tempfile.NamedTemporaryFile(
                        mode="w",
                        suffix=".md",
                        dir=tmp_md_path,
                        encoding="utf-8",
                        delete=False  # 先不自动删除，读取后手动删
                ) as tmp_file:
                    tmp_md_path = Path(tmp_file.name)

                result[0].save_to_markdown(tmp_md_path)

                with open(tmp_md_path, "r", encoding="utf-8") as f:
                    markdown_content = f.read().strip()

                # ⑤ 空内容判断
                if not markdown_content:
                    return idx, f"[未提取到内容] ({Path(img_path).name})"

                # 补充页面标题（增强可读性，可选）
                markdown_content = f"# 页面 {idx + 1}：{Path(img_path).name}\n\n{markdown_content}"
                return idx, markdown_content

            except Exception as e:
                logging.warning(f"政策文档 PPStructureV3 处理失败 {img_path}: {e}")
                import traceback
                logging.debug(f"详细错误信息: {traceback.format_exc()}")
                return idx, f"[识别失败] ({Path(img_path).name})"
            finally:
                # 清理临时文件
                try:
                    if os.path.exists(tmp_md_path):
                        os.remove(tmp_md_path)
                except Exception as e:
                    logging.warning(f"清理临时文件失败 {tmp_md_path}: {e}")
                # 强制垃圾回收
                import gc
                gc.collect()
                paddle.device.cuda.empty_cache()
                if per_page_sleep_sec > 0:
                    import time
                    time.sleep(per_page_sleep_sec)

        # 批处理图片，避免一次性处理太多
        all_pages_md = []
        total_images = len(image_paths)

        for batch_start in range(0, total_images, batch_size):
            batch_end = min(batch_start + batch_size, total_images)
            batch_paths = image_paths[batch_start:batch_end]

            logging.info(f"处理批次 {batch_start//batch_size + 1}/{(total_images + batch_size - 1)//batch_size}: {len(batch_paths)} 张图片")

            # 单线程处理批次（减少内存压力）
            batch_pages_md = []
            iterator = enumerate(batch_paths, start=batch_start)
            if show_progress:
                iterator = tqdm(iterator, total=len(batch_paths),
                              desc=f"政策文档 OCR (批次 {batch_start//batch_size + 1})", unit="page")

            for idx, img_path in iterator:
                _, md = ocr_one(idx, img_path, tmp_md_path= Config().TEMP_DIR)
                batch_pages_md.append(md)

            all_pages_md.extend(batch_pages_md)

            # 批次间清理内存
            import gc
            gc.collect()

            # 批次间额外休眠
            if per_page_sleep_sec > 0 and batch_end < total_images:
                import time
                time.sleep(per_page_sleep_sec * 2)

        return "\n\n---\n\n".join(all_pages_md).strip()

    def _ppstructure_to_markdown(self, pp_result: List[Dict[str, Any]], img_name: str, debug: bool = False) -> str:
        """
        PPStructureV3结果转换为Markdown
        :param pp_result: PPStructureV3识别结果，包含结构化文档元素
        :param img_name: 图片文件名
        :return: Markdown格式的文本
        """
        if not pp_result:
            return f"## {img_name}\n\n[PPStructureV3结果为空]"

        try:
            markdown_parts = []

            for item in pp_result:
                # PPStructureV3的返回格式通常是字典，包含type, text, bbox等字段
                if not isinstance(item, dict):
                    continue

                item_type = item.get('type', '')

                if item_type == 'text':
                    # 纯文本段落
                    text_content = item.get('text', '').strip()
                    if text_content:
                        markdown_parts.append(text_content)

                elif item_type == 'title':
                    # 标题元素
                    title_text = item.get('text', '').strip()
                    if title_text:
                        # PPStructureV3通常会识别标题层级
                        level = item.get('level', 1)
                        header_prefix = '#' * min(level + 1, 6)  # 最多6级标题
                        markdown_parts.append(f"{header_prefix} {title_text}")

                elif item_type == 'table':
                    # 表格元素
                    # PPStructureV3通常返回HTML格式的表格
                    table_html = item.get('html', '')
                    if table_html:
                        markdown_parts.append("**表格内容：**\n\n```html\n" + table_html + "\n```")
                    else:
                        # 如果没有HTML，尝试获取表格文本
                        table_text = item.get('text', '').strip()
                        if table_text:
                            markdown_parts.append(f"**表格：**\n\n{table_text}")

                elif item_type == 'figure':
                    # 图片/图表元素
                    figure_caption = item.get('text', '图片').strip()
                    if not figure_caption or figure_caption == '图片':
                        figure_caption = f"图表 ({img_name})"
                    markdown_parts.append(f"![{figure_caption}](figure_placeholder)")

                elif item_type in ['header', 'footer']:
                    # 页眉/页脚，通常可以忽略（除非需要）
                    continue

                elif item_type == 'reference':
                    # 参考文献或脚注
                    ref_text = item.get('text', '').strip()
                    if ref_text:
                        markdown_parts.append(f"*参考：{ref_text}*")

                elif item_type == 'formula':
                    # 公式元素
                    formula_text = item.get('text', '').strip()
                    if formula_text:
                        markdown_parts.append(f"$$\n{formula_text}\n$$")

                else:
                    # 其他类型的元素，尝试提取文本
                    text_content = item.get('text', '').strip()
                    if text_content:
                        # 对于未知类型，加个类型标识
                        if debug:
                            markdown_parts.append(f"[{item_type.upper()}] {text_content}")
                        else:
                            markdown_parts.append(text_content)

            # 合并所有内容
            if markdown_parts:
                content = '\n\n'.join(markdown_parts)
                return content.strip()
            else:
                return "[未提取到有效内容]"

        except Exception as e:
            logging.warning(f"PPStructureV3结果处理失败 {img_name}: {e}")
            return f"## {img_name}\n\n[PPStructureV3结果处理失败: {str(e)}]"

    def _policy_ocr_to_markdown(self, ocr_result: List[List[Any]], img_name: str) -> str:
        """
        国家政策--使用OCR将图片转为Markdown
        :param ocr_result: PaddleOCR识别结果，格式为[[[x1,y1],[x2,y2],[x3,y3],[x4,y4]], (text, confidence)]
        :param img_name: 图片文件名
        :return: Markdown格式的文本
        """
        if not ocr_result:
            return f"## {img_name}\n\n[OCR结果为空]"

        try:
            # 过滤和验证OCR结果
            valid_results = []
            for item in ocr_result:
                # 检查格式：应该是一个包含bbox和(text, confidence)的元组
                if not isinstance(item, (list, tuple)) or len(item) != 2:
                    continue

                bbox, text_conf = item

                # 检查bbox格式
                if not isinstance(bbox, (list, tuple)) or len(bbox) < 4:
                    continue

                # 检查text_conf格式
                if not isinstance(text_conf, (list, tuple)) or len(text_conf) != 2:
                    continue

                text, confidence = text_conf

                # 检查数据类型和有效性
                if not isinstance(text, str) or not isinstance(confidence, (int, float)):
                    continue

                # 检查bbox坐标
                try:
                    y_coords = [point[1] for point in bbox[:4] if len(point) >= 2]
                    if not y_coords:
                        continue
                    y_pos = min(y_coords)  # 使用最小Y坐标作为基准
                except (IndexError, TypeError):
                    continue

                valid_results.append((bbox, text, confidence, y_pos))

            if not valid_results:
                return f"## {img_name}\n\n[未识别到有效文本]"

            # 按Y坐标排序文本块（从上到下）
            sorted_result = sorted(valid_results, key=lambda x: x[3])  # 按Y坐标排序

            # 合并相近的文本行
            merged_lines = []
            current_line = []
            last_y = None
            line_height_threshold = 15  # 行高阈值，用于判断是否是同一行

            for bbox, text, confidence, y_pos in sorted_result:
                if confidence < 0.3:  # 过滤低置信度文本
                    continue

                text = text.strip()
                if not text:
                    continue

                # 判断是否是新行
                if last_y is None or abs(y_pos - last_y) > line_height_threshold:
                    # 保存上一行
                    if current_line:
                        merged_lines.append(" ".join(current_line))
                    current_line = [text]
                    last_y = y_pos
                else:
                    # 同一行，添加到当前行
                    current_line.append(text)

            # 添加最后一行
            if current_line:
                merged_lines.append(" ".join(current_line))

            # 生成markdown
            if merged_lines:
                markdown_content = "\n\n".join(merged_lines)
                return markdown_content.strip()
            else:
                return f"## {img_name}\n\n[未提取到文本内容]"

        except Exception as e:
            logging.warning(f"OCR结果处理失败 {img_name}: {e}")
            return f"## {img_name}\n\n[OCR结果处理失败: {str(e)}]"

    #--- 国家政策：Markdown -> QA ---
    def country_policy_markdown_to_qa_pairs(
        self,
        *,
        markdown: str,
        doubao_client,  # 支持任意实现了chat_completions的客户端
        text_model: str,
        max_workers: int = 3,
        show_progress: bool = True,
        dataSourceName: str = None,
    ) -> List[Dict[str, str]]:
        def split_markdown(md: str, max_chars: int = 12000) -> List[str]:
            md = (md or "").strip()
            if not md:
                return []
            if len(md) <= max_chars:
                return [md]

            # 优先按页面分隔符切块（whitebook_images_to_markdown 用 --- 拼页）
            parts = md.split("\n\n---\n\n")
            chunks: List[str] = []
            buf: List[str] = []
            cur_len = 0
            for p in parts:
                p = p.strip()
                if not p:
                    continue
                add_len = len(p) + (5 if buf else 0)
                if buf and (cur_len + add_len) > max_chars:
                    chunks.append("\n\n---\n\n".join(buf))
                    buf = [p]
                    cur_len = len(p)
                else:
                    buf.append(p)
                    cur_len += add_len
            if buf:
                chunks.append("\n\n---\n\n".join(buf))
            return chunks

        md_chunks = split_markdown(markdown)
        if not md_chunks:
            return []

        def gen_one(i: int, md_chunk: str) -> Tuple[int, List[Dict[str, str]]]:
            try:
                suggest = max(8, min(200, len(md_chunk) // 400))
                user_prompt = (
                    f"请生成约 {suggest} 对高质量 QA。\n\n" +
                    f"数据来源于{dataSourceName}" +
                    QA_GENERATION_USER_TEMPLATE.format(markdown=md_chunk)
                )
                messages = [
                    {"role": "system", "content": COUNTRY_POLICY_SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ]
                resp = doubao_client.chat_completions(
                    model=text_model, messages=messages, temperature=0.2
                )
                content = doubao_client.get_message_content(resp)
                qa_part = parse_qa_json(content)
                return i, qa_part
            except Exception as e:
                logging.warning(f"国家政策 QA 生成失败: chunk={i}, err={e}")
                return i, []

        # 单线程兜底
        if max_workers <= 1 or len(md_chunks) == 1:
            qa_all: List[Dict[str, str]] = []
            iterator = enumerate(md_chunks)
            if show_progress:
                iterator = tqdm(iterator, total=len(md_chunks), desc="Country Policy QA", unit="chunk")
            for i, md_chunk in iterator:
                _, qa_part = gen_one(i, md_chunk)
                qa_all.extend(qa_part)
            return qa_all

        qa_parts: List[Optional[List[Dict[str, str]]]] = [None] * len(md_chunks)
        with ThreadPoolExecutor(max_workers=max_workers) as ex:
            futures = [ex.submit(gen_one, i, c) for i, c in enumerate(md_chunks)]
            iterator = as_completed(futures)
            if show_progress:
                iterator = tqdm(iterator, total=len(futures), desc="Country Policy QA", unit="chunk")
            for fut in iterator:
                i, qa_part = fut.result()
                qa_parts[i] = qa_part

        qa_all: List[Dict[str, str]] = []
        for i, qa_part in enumerate(qa_parts):
            part = qa_part or []
            qa_all.extend(part)
            logging.info(f"国家政策 QA 生成: chunk={i + 1}/{len(md_chunks)}, qa={len(part)}")
        return qa_all

    # --- 白皮书：Markdown -> QA ---
    def white_book_markdown_to_qa_pairs(
        self,
        *,
        markdown: str,
        doubao_client,  # 支持任意实现了chat_completions的客户端
        text_model: str,
        max_workers: int = 3,
        show_progress: bool = True,
        dataSourceName: str = None,
    ) -> List[Dict[str, str]]:
        def split_markdown(md: str, max_chars: int = 12000) -> List[str]:
            md = (md or "").strip()
            if not md:
                return []
            if len(md) <= max_chars:
                return [md]

            # 优先按页面分隔符切块（whitebook_images_to_markdown 用 --- 拼页）
            parts = md.split("\n\n---\n\n")
            chunks: List[str] = []
            buf: List[str] = []
            cur_len = 0
            for p in parts:
                p = p.strip()
                if not p:
                    continue
                add_len = len(p) + (5 if buf else 0)
                if buf and (cur_len + add_len) > max_chars:
                    chunks.append("\n\n---\n\n".join(buf))
                    buf = [p]
                    cur_len = len(p)
                else:
                    buf.append(p)
                    cur_len += add_len
            if buf:
                chunks.append("\n\n---\n\n".join(buf))
            return chunks

        md_chunks = split_markdown(markdown)
        if not md_chunks:
            return []

        def gen_one(i: int, md_chunk: str) -> Tuple[int, List[Dict[str, str]]]:
            try:
                suggest = max(8, min(200, len(md_chunk) // 400))
                user_prompt = (
                    f"请生成约 {suggest} 对高质量 QA。\n\n" +
                    f"数据来源于{dataSourceName}" +
                    QA_GENERATION_USER_TEMPLATE.format(markdown=md_chunk)
                )
                messages = [
                    {"role": "system", "content": QA_GENERATION_SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ]
                resp = doubao_client.chat_completions(
                    model=text_model, messages=messages, temperature=0.2
                )
                content = doubao_client.get_message_content(resp)
                qa_part = parse_qa_json(content)
                return i, qa_part
            except Exception as e:
                logging.warning(f"白皮书 QA 生成失败: chunk={i}, err={e}")
                return i, []

        # 单线程兜底
        if max_workers <= 1 or len(md_chunks) == 1:
            qa_all: List[Dict[str, str]] = []
            iterator = enumerate(md_chunks)
            if show_progress:
                iterator = tqdm(iterator, total=len(md_chunks), desc="whiteBook QA", unit="chunk")
            for i, md_chunk in iterator:
                _, qa_part = gen_one(i, md_chunk)
                qa_all.extend(qa_part)
            return qa_all

        qa_parts: List[Optional[List[Dict[str, str]]]] = [None] * len(md_chunks)
        with ThreadPoolExecutor(max_workers=max_workers) as ex:
            futures = [ex.submit(gen_one, i, c) for i, c in enumerate(md_chunks)]
            iterator = as_completed(futures)
            if show_progress:
                iterator = tqdm(iterator, total=len(futures), desc="whiteBook QA", unit="chunk")
            for fut in iterator:
                i, qa_part = fut.result()
                qa_parts[i] = qa_part

        qa_all: List[Dict[str, str]] = []
        for i, qa_part in enumerate(qa_parts):
            part = qa_part or []
            qa_all.extend(part)
            logging.info(f"白皮书 QA 生成: chunk={i + 1}/{len(md_chunks)}, qa={len(part)}")
        return qa_all

    # --- QA 质量逻辑 ---
    def filter_qa_pairs(self, qa_pairs: List[Dict[str, str]]) -> List[Dict[str, str]]:
        """
        质量过滤：
        - 问答非空，长度合理
        - 去重（按归一化 question）
        - 去掉“无法识别/未提供/如图所示/本页/本文”等弱问答
        Todo 增加重复问题的筛选
        """
        bad_markers = [
            "无法","看不清","未提供","如图","本页","本文","以上内容","根据图片","无法从","倍智", "暂无相关信息", "职业编码"
        ]

        def norm_q(q: str) -> str:
            q = q.lower().strip()
            q = re.sub(r"\s+", "", q)
            q = re.sub(r"[，。！？、,.!?;；:：\"“”'’（）()【】\[\]<>《》]", "", q)
            return q

        seen = set()
        out: List[Dict[str, str]] = []
        for item in qa_pairs:
            q = (item.get("question") or "").strip()
            a = (item.get("answer") or "").strip()
            if not q or not a:
                continue
            if len(q) < 6 or len(q) > 200:
                continue
            if len(a) < 10 or len(a) > 1200:
                continue
            if any(m in q for m in bad_markers) or any(m in a for m in bad_markers):
                continue
            if a.replace(" ", "") == q.replace(" ", ""):
                continue
            k = norm_q(q)
            if not k or k in seen:
                continue
            seen.add(k)
            out.append({"question": q, "answer": a})
        return out

    '''存储QA问答对'''
    def save_qa_text(self, qa_pairs: List[Dict[str, str]], out_path: str) -> None:
        out_p = Path(out_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        with open(out_p, "w", encoding="utf-8") as f:
            for i, qa in enumerate(qa_pairs):
                q = qa.get("question", "").strip()
                a = qa.get("answer", "").strip()
                if not q or not a:
                    continue
                f.write(f"Q{i + 1}: {q}\n")
                f.write(f"A{i + 1}: {a}\n")
                f.write("\n")

    def process_whitebook(
        self,
        *,
        pdf_path: str,
        images_base_dir: str,
        out_dir: str,
        doubao_client,  # 支持任意实现了chat_completions的客户端
        vision_model: str,
        text_model: str,
        text_client=None,  # 文本处理客户端（用于QA生成）
        max_pages: Optional[int] = None,
        ocr_workers: int = 4,
        qa_workers: int = 3,
    ) -> Tuple[str, str]:
        """
        白皮书全流程：PDF->图片->Markdown->QA->质量过滤->输出
        返回：(markdown_path, qa_txt_path)
        """
        pdf_p = Path(pdf_path)
        stem = pdf_p.stem
        dataSourceName = stem.split("-")[1]
        img_dir = Path(images_base_dir) / stem
        out_md = Path(out_dir) / "whiteBook" / f"{stem}.md"
        out_qa = Path(out_dir) / "whiteBook" / f"{stem}_qa.txt"

        # 1) PDF -> 图片
        image_paths = self.pdf_to_images(
            pdf_path=str(pdf_p), image_dir=str(img_dir), max_pages=max_pages
        )

        # 2) 图片 -> Markdown（支持缓存）
        if out_md.exists():
            markdown = out_md.read_text(encoding="utf-8", errors="replace")
            logging.info(f"使用缓存 Markdown: {out_md}")
        else:
            markdown = self.whitebook_images_to_markdown(
                image_paths=image_paths,
                doubao_client=doubao_client,
                vision_model=vision_model,
                max_workers=ocr_workers,
                show_progress=True
            )
            out_md.parent.mkdir(parents=True, exist_ok=True)
            out_md.write_text(markdown, encoding="utf-8")

        # 3) Markdown -> QA
        qa_text_client = text_client if text_client is not None else doubao_client
        qa_pairs = self.white_book_markdown_to_qa_pairs(
            markdown=markdown,
            doubao_client=qa_text_client,  # 使用文本客户端进行QA生成
            text_model=text_model,
            max_workers=qa_workers,
            show_progress=True,
            dataSourceName = dataSourceName
        )

        # 4) 质量过滤 + 输出
        qa_pairs_filtered = self.filter_qa_pairs(qa_pairs)
        self.save_qa_text(qa_pairs_filtered, str(out_qa))

        logging.info(
            f"白皮书处理完成: {pdf_p.name}, qa={len(qa_pairs_filtered)}/{len(qa_pairs)}, out={out_qa}"
        )
        return str(out_md), str(out_qa)

    def process_country_policy(
        self,
        *,
        pdf_path: str,
        images_base_dir: str,
        out_dir: str,
        doubao_client,  # 支持任意实现了chat_completions的客户端
        vision_model: str,
        text_model: str,
        text_client=None,  # 文本处理客户端（用于QA生成）
        max_pages: Optional[int] = None,
        ocr_workers: int = 4,
        qa_workers: int = 3,
    ) -> Tuple[str, str]:
        """
        国家政策全流程：PDF->图片->PPStructureV3 OCR->Markdown->QA生成->质量过滤->输出

        使用PPStructureV3进行文档结构化识别，支持表格、标题等复杂布局。
        视觉模型用于OCR识别，文本模型用于QA生成。
        """
        pdf_p = Path(pdf_path) # 找到文件路径
        stem = pdf_p.stem
        dataSourceName = stem.split("-")[1]
        img_dir = Path(images_base_dir) / stem
        out_md = Path(out_dir) / "countryPolicy" / f"{stem}.md"
        out_qa = Path(out_dir) / "countryPolicy" / f"{stem}_qa.txt"

        # pdf转图片
        if img_dir.exists():
            image_paths = [str(p) for p in img_dir.glob("*.png")]
            logging.info(f"使用缓存图片: {img_dir}")
        else:
            image_paths = self.pdf_to_images(
                pdf_path=str(pdf_p), image_dir=str(img_dir), max_pages=max_pages
            )

        # 图片转Markdown，使用OCR+正则
        if out_md.exists():
            markdown = out_md.read_text(encoding="utf-8", errors="replace")
            logging.info(f"使用缓存 Markdown: {out_md}")
        else:
            markdown = self.country_policy_images_to_markdown(
                image_paths=image_paths,
                max_workers=ocr_workers,
                show_progress=True
            )
            out_md.parent.mkdir(parents=True, exist_ok=True)
            out_md.write_text(markdown, encoding="utf-8")

        # 使用LLM 生成QA问答对
        qa_text_client = text_client if text_client is not None else doubao_client
        qa_pairs = self.country_policy_markdown_to_qa_pairs(
            markdown=markdown,
            doubao_client=qa_text_client,  # 使用文本客户端进行QA生成
            text_model=text_model,
            max_workers=qa_workers,
            show_progress=True,
            dataSourceName = dataSourceName
        )

        # 质量过滤 + 输出
        qa_pairs_filtered = self.filter_qa_pairs(qa_pairs)
        self.save_qa_text(qa_pairs_filtered, str(out_qa))

        logging.info(
            f"国家政策处理完成: {pdf_p.name}, qa={len(qa_pairs_filtered)}/{len(qa_pairs)}, out={out_qa}"
        )

        return str(out_md), str(out_qa)

    def process_skill_standards(
        self,
        *,
        pdf_path: str,
        images_base_dir: str,
        out_dir: str,
        doubao_client,  # 支持任意实现了chat_completions的客户端（主要用于文本处理）
        text_model: str,
        max_pages: Optional[int] = None,
        ocr_workers: int = 4,
    ) -> Tuple[str, str]:
        """
        技能标准全流程：PDF->图片->PaddleOCR->JSON结构化->QA生成->质量过滤->输出

        技能标准有固定的文档格式，通过正则表达式提取结构化信息。
        主要使用文本模型进行QA生成，OCR用于基础文本提取。
        """
        pdf_p = Path(pdf_path)
        stem = pdf_p.stem
        img_dir = Path(images_base_dir) / stem
        out_json = Path(out_dir) / "skillStandards" / f"{stem}.json"
        out_qa = Path(out_dir) / "skillStandards" / f"{stem}_qa.txt"
        dataSourceName = stem.split("-")[1]
        # pdf转图片
        if img_dir.exists():
            image_paths = [str(p) for p in img_dir.glob("*.png")]
            logging.info(f"使用缓存图片: {img_dir}")
        else:
            image_paths = self.pdf_to_images(
                pdf_path=str(pdf_p), image_dir=str(img_dir), max_pages=max_pages
            )

        # 检查缓存的JSON文件是否存在
        if out_json.exists():
            try:
                with open(out_json, 'r', encoding='utf-8') as f:
                    json_data = json.load(f)
                logging.info(f"使用缓存 JSON: {out_json}")
                skill_data = json_data
            except Exception as e:
                logging.warning(f"读取缓存JSON失败，将重新生成: {e}")
                skill_data = None
        else:
            skill_data = None

        # 如果没有缓存，生成结构化文本数据
        if skill_data is None:
            skill_data = self.skill_standards_images_to_json(
                image_paths=image_paths,
                max_workers=ocr_workers,
                show_progress=True
            )
            # 保存JSON数据
            out_json.parent.mkdir(parents=True, exist_ok=True)
            with open(out_json, 'w', encoding='utf-8') as f:
                json.dump(skill_data, f, ensure_ascii=False, indent=2)

        # 生成QA问答对（基于JSON数据）
        qa_pairs = self.skill_standards_json_to_qa_pairs(
            json_data=skill_data,
            memory = self.memory,
            doubao_client=doubao_client,
            data_source_name = dataSourceName,
            text_model=text_model,
            max_workers=ocr_workers,
            show_progress=True
        )

        # 进行质量检查
        qa_pairs_filtered = self.filter_qa_pairs(qa_pairs)
        self.save_qa_text(qa_pairs_filtered, str(out_qa))

        logging.info(
            f"技能标准处理完成: {pdf_p.name}, qa={len(qa_pairs_filtered)}/{len(qa_pairs)}, out={out_qa}"
        )

        return str(out_json), str(out_qa)

    def skill_standards_images_to_json(
        self,
        *,
        image_paths: List[str],
        max_workers: int = 4,
        show_progress: bool = True
    ) -> dict:
        """
        返回的是JSON数据
        职业标准格式已固定，OCR后，进行正则提取即可
        OCR使用PaddleOCR
        跳过前三页的处理，从第4页开始处理
        """
        try:
            ocr = PaddleOCR(
                lang="ch",
                device="gpu",
            )
        except Exception as e:
            logging.error(f"PaddleOCR初始化失败: {e}")
            raise Exception(f"PaddleOCR初始化失败: {e}")

        # 处理所有图片，收集完整文本（跳过前三页）
        all_texts = []
        # 计算实际要处理的页数（跳过后三页）
        pages_to_process = max(0, len(image_paths) - 3)

        pbar = None
        if show_progress:
            from tqdm import tqdm
            pbar = tqdm(total=pages_to_process, desc="技能标准 OCR (跳过前3页)", unit="page")

        for idx, image_path in enumerate(image_paths):
            # 跳过前三页处理
            if idx < 3:
                continue

            try:
                result = ocr.ocr(image_path)

                # 空白页判断
                if not result or not isinstance(result, list) or not result[0]:
                    logging.warning(f"空白页或OCR失败: {Path(image_path).name}")
                    if pbar:
                        pbar.update(1)
                    continue

                # 提取文本
                text_lines = []
                for line in result[0].get("rec_texts"):
                    if len(line) >= 2:
                        text_lines.append(line)
                page_text = "".join(text_lines)

                if page_text.strip():  # 只添加非空文本
                    all_texts.append(page_text)

                if pbar:
                    pbar.update(1)

            except Exception as e:
                logging.warning(f"处理页面失败 {image_path}: {e}")
                if pbar:
                    pbar.update(1)
                continue

        if pbar:
            pbar.close()

        # 分页处理逻辑
        if not all_texts:
            logging.warning("没有提取到有效文本")
            return {}

        # 1. 正则匹配"工作要求"字符，分割内容
        work_requirements_idx = -1
        for i, page_text in enumerate(all_texts):
            if re.search(r'工作要求', page_text, re.IGNORECASE):
                work_requirements_idx = i
                break

        # 返回结构化的文本数据，用于后续QA生成时分页处理
        structured_text_data = {
            "pre_work_texts": [],  # 工作要求前的文本列表
            "work_requirement_batches": [],  # 工作要求后的文本，按5页分组
            "full_texts": []  # 完整文本列表（当没有找到工作要求时使用）
        }

        # 2. "工作要求"之前的内容
        if work_requirements_idx > 0:
            structured_text_data["pre_work_texts"] = all_texts[:work_requirements_idx]
            logging.info(f"工作要求前内容，共 {work_requirements_idx} 页")

        # 3. "工作要求"之后的内容，每次分5页
        if work_requirements_idx >= 0 and work_requirements_idx < len(all_texts):
            post_work_texts = all_texts[work_requirements_idx:]
            # 每5页分组
            for i in range(0, len(post_work_texts), 5):
                batch_texts = post_work_texts[i:i+5]
                structured_text_data["work_requirement_batches"].append({
                    "batch_index": i//5 + 1,
                    "texts": batch_texts,
                    "page_count": len(batch_texts)
                })
                logging.info(f"工作要求批次 {i//5 + 1}，共 {len(batch_texts)} 页")
        elif work_requirements_idx == -1:
            # 如果没有找到"工作要求"，则返回完整文本
            # structured_text_data["full_texts"] = all_texts
            logging.info(f"未找到工作要求关键词，返回完整文本，共 {len(all_texts)} 页")

        # 无论如何，都会返回完整文本
        structured_text_data["full_texts"] = all_texts
        return structured_text_data

    def skill_standards_process_json(self, idx, text) -> dict[str, str]:
        """
        classify: 技能标准
        处理得到的文本，通过正则匹配的方式
        :param idx: 当前文本的页码
        :param text: 当前页面文本内容
        :return:  返回JSONString
        """


        if not text:
            return {}

        result = {}
        # 数据预处理：清理文本格式, 删除回车换行、空格、编号
        text = self.preprocess_text(text)

        # title_pattern = r"(.*?)职业概况"
        # title_match = re.match(title_pattern, text, re.DOTALL)
        # if title_match:
        #     title_content = title_match.group(1)
        #     # 将多行合并成一行，删除多余的空格和换行符
        #     merged_content = re.sub(r"\s+", " ", title_content.strip()).strip()
        #
        #     # 构建字符串
        #     result = {
        #         "title": merged_content,
        #     }
        #
        # # 职业名称
        # skillName_pattern = r"职业名称(.*?)职业编码"
        # skillName_match = re.search(skillName_pattern, text, re.DOTALL)
        # if skillName_match:
        #     skillName_content = skillName_match.group(1)
        #     # 将多行合并成一行，删除多余的空格和换行符
        #     merged_content = re.sub(r"\s+", " ", skillName_content.strip()).strip()
        #     result["skillName"] = merged_content

        # # 职业编码
        # skillCode_pattern = r"职业编码(.*?)职业定义"
        # skillCode_match = re.search(skillCode_pattern, text, re.DOTALL)
        # if skillCode_match:
        #     skillCode_content = skillCode_match.group(1)
        #     # 将多行合并成一行，删除多余的空格和换行符
        #     merged_content = re.sub(r"\s+", " ", skillCode_content.strip()).strip()
        #     result["skillCode"] = merged_content
        #
        # # 职业定义
        # skillDefinition_pattern = r"职业定义(.*?)职业技术等级"
        # skillDefinition_match = re.search(skillDefinition_pattern, text, re.DOTALL)
        # if skillDefinition_match:
        #     skillDefinition_content = skillDefinition_match.group(1)
        #     # 将多行合并成一行，删除多余的空格和换行符
        #     merged_content = re.sub(r"\s+", " ", skillDefinition_content.strip()).strip()
        #     result["skillDefinition"] = merged_content
        #
        # # 专业技术等级
        # skillDefinition_pattern = r"专业技术等级(.*?)职业环境条件"
        # skillLevel_match = re.search(skillDefinition_pattern, text, re.DOTALL)
        # if skillLevel_match:
        #     skillLevel_content = skillLevel_match.group(1)
        #     # 将多行合并成一行，删除多余的空格和换行符
        #     merged_content = re.sub(r"\s+", " ", skillLevel_content.strip()).strip()
        #     result["skillLevel"] = merged_content
        #
        # # 职业环境条件
        # skillEnvironment_pattern = r"职业环境条件(.*?)职业能力特征"
        # skillEnvironment_match = re.search(skillEnvironment_pattern, text, re.DOTALL)
        # if skillEnvironment_match:
        #     skillEnvironment_content = skillEnvironment_match.group(1)
        #     # 将多行合并成一行，删除多余的空格和换行符
        #     merged_content = re.sub(r"\s+", " ", skillEnvironment_content.strip()).strip()
        #     result["skillEnvironment"] = merged_content
        #
        # # 职业能力特征
        # skillAbility_pattern = r"职业能力特征(.*?)普通受教育程度"
        # skillAbility_match = re.search(skillAbility_pattern, text, re.DOTALL)
        # if skillAbility_match:
        #     skillAbility_content = skillAbility_match.group(1)
        #     # 将多行合并成一行，删除多余的空格和换行符
        #     merged_content = re.sub(r"\s+", " ", skillAbility_content.strip()).strip()
        #     result["skillAbility"] = merged_content
        #
        # # 受教育程度
        # skillEducation_pattern = r"受教育程度(.*?)职业培训要求"
        # skillEducation_match = re.search(skillEducation_pattern, text, re.DOTALL)
        # if skillEducation_match:
        #     skillEducation_content = skillEducation_match.group(1)
        #     # 将多行合并成一行，删除多余的空格和换行符
        #     merged_content = re.sub(r"\s+", " ", skillEducation_content.strip()).strip()
        #     result["skillEducation"] = merged_content
        #
        # # 培训期限
        # skillTraining_pattern = r"培训期限(.*?)培训教师"
        # skillTraining_match = re.search(skillTraining_pattern, text, re.DOTALL)
        # if skillTraining_match:
        #     skillTraining_content = skillTraining_match.group(1)
        #     # 将多行合并成一行，删除多余的空格和换行符
        #     merged_content = re.sub(r"\s+", " ", skillTraining_content.strip()).strip()
        #     result["skillTraining"] = merged_content
        #
        # # 培训教师
        # skillTeacher_pattern = r"培训教师(.*?)培训场所设备"
        # skillTeacher_match = re.search(skillTeacher_pattern, text, re.DOTALL)
        # if skillTeacher_match:
        #     skillTeacher_content = skillTeacher_match.group(1)
        #     # 将多行合并成一行，删除多余的空格和换行符
        #     merged_content = re.sub(r"\s+", " ", skillTeacher_content.strip()).strip()
        #     result["skillTeacher"] = merged_content
        #
        # # 培训场所设备
        # skillPlace_pattern = r"培训场所设备(.*?)专业技术考核要求"
        # skillPlace_match = re.search(skillPlace_pattern, text, re.DOTALL)
        # if skillPlace_match:
        #     skillPlace_content = skillPlace_match.group(1)
        #     # 将多行合并成一行，删除多余的空格和换行符
        #     merged_content = re.sub(r"\s+", " ", skillPlace_content.strip()).strip()
        #     result["skillPlace"] = merged_content
        #
        # # （专业技术）申报条件
        # skillDeclare_pattern = r"申报条件(.*?)考核方式"
        # skillDeclare_match = re.search(skillDeclare_pattern, text, re.DOTALL)
        # if skillDeclare_match:
        #     skillDeclare_content = skillDeclare_match.group(1)
        #     # 将多行合并成一行，删除多余的空格和换行符
        #     merged_content = re.sub(r"\s+", " ", skillDeclare_content.strip()).strip()
        #     result["skillDeclare"] = merged_content
        #
        # # 考核方式
        # skillAssessment_pattern = r"考核方式(.*?)监考人员、考评人员"
        # skillAssessment_match = re.search(skillAssessment_pattern, text, re.DOTALL)
        # if skillAssessment_match:
        #     skillAssessment_content = skillAssessment_match.group(1)
        #     # 将多行合并成一行，删除多余的空格和换行符
        #     merged_content = re.sub(r"\s+", " ", skillAssessment_content.strip()).strip()
        #     result["skillAssessment"] = merged_content
        #
        # # 监考人员、考评人员与考生配比
        # skillExam_pattern = r"监考人员、考评人员与考生配比(.*?)考核时间"
        # skillExam_match = re.search(skillExam_pattern, text, re.DOTALL)
        # if skillExam_match:
        #     skillExam_content = skillExam_match.group(1)
        #     # 将多行合并成一行，删除多余的空格和换行符
        #     merged_content = re.sub(r"\s+", " ", skillExam_content.strip()).strip()
        #     result["skillExam"] = merged_content
        #
        # # 考核时间
        # skillExamTime_pattern = r"考核时间(.*?)技能标准"
        # skillExamTime_match = re.search(skillExamTime_pattern, text, re.DOTALL)
        # if skillExamTime_match:
        #     skillExamTime_content = skillExamTime_match.group(1)
        #     # 将多行合并成一行，删除多余的空格和换行符
        #     merged_content = re.sub(r"\s+", " ", skillExamTime_content.strip()).strip()
        #     result["skillExamTime"] = merged_content
        #
        # # 考核场所设备
        # skillDevice_pattern = r"考核场所设备(.*?)技能标准"
        # skillDevice_match = re.search(skillDevice_pattern, text, re.DOTALL)
        # if skillDevice_match:
        #     skillDevice_content = skillDevice_match.group(1)
        #     # 将多行合并成一行，删除多余的空格和换行符
        #     merged_content = re.sub(r"\s+", " ", skillDevice_content.strip()).strip()
        #     result["skillDevice"] = merged_content

        # 全文内容字段
        result["fullText"] = text

        return  result

    def preprocess_text(self, text: str) -> str:
        """预处理技能标准文本，清理多余的空白字符"""
        if not text:
            return ""

        # 1. 去除多余的换行符，将连续的换行替换为单个换行
        text = re.sub(r'\n+', '\n', text)

        # 2. 去除每行开头和结尾的多余空格
        lines = text.split('\n')
        cleaned_lines = []
        for line in lines:
            # 去除行首行尾空格，但保留行内的单个空格
            cleaned_line = line.strip()
            if cleaned_line:  # 只保留非空行
                cleaned_lines.append(cleaned_line)

        # 3. 重新组合文本
        text = '\n'.join(cleaned_lines)

        # 4. 去除多余的连续空格（但保留换行符）
        text = re.sub(r'[ \t]+', ' ', text)

        return text

    def skill_standards_json_to_qa_pairs(
        self,
        *,
        json_data: dict,
        memory: str = None,
        doubao_client,  # 支持任意实现了chat_completions的客户端
        text_model: str,
        data_source_name: str,
        max_workers: int = 4,
        show_progress: bool = True
    ) -> list[Any]:
        """
        基于结构化文本数据生成QA问答对，支持分页处理
        """
        if not json_data:
            return []

        all_qa_pairs = []

        # 标志位，是否应该执行全量数据的QA问答对生成
        flag = False
        # 处理工作要求前的内容（全量）
        if json_data.get("pre_work_texts"):
            full_pre_text = "\n".join(json_data["pre_work_texts"])
            # 先将文本转换为JSON格式
            pre_json_data = self.skill_standards_process_json(0, full_pre_text)
            if pre_json_data:
                qa_pairs = self._generate_qa_from_json_data(
                    json_data=pre_json_data,
                    memory=memory,
                    doubao_client=doubao_client,
                    text_model=text_model,
                    data_source_name= data_source_name
                )
                all_qa_pairs.extend(qa_pairs)
            flag = True

        # 处理工作要求后的内容（按批次，每次5页）
        if json_data.get("work_requirement_batches"):
            for batch in json_data["work_requirement_batches"]:
                batch_text = "\n".join(batch["texts"])
                # 将批次文本转换为JSON格式
                batch_json_data = self.skill_standards_process_json(0, batch_text)
                if batch_json_data:
                    qa_pairs = self._generate_qa_from_json_data(
                        json_data=batch_json_data,
                        memory=self.memory,  # 使用记忆
                        doubao_client=doubao_client,
                        text_model=text_model,
                        data_source_name=data_source_name
                    )
                    all_qa_pairs.extend(qa_pairs)
            flag = True

        # 处理完整内容（当没有找到工作要求时的fallback）
        if flag == False and json_data.get("full_texts"):
            full_text = "\n".join(json_data["full_texts"])
            # 使用原有逻辑处理完整文本
            full_json_data = self.skill_standards_process_json(0, full_text)
            if full_json_data:
                qa_pairs = self._generate_qa_from_json_data(
                    json_data=full_json_data,
                    memory=memory,
                    doubao_client=doubao_client,
                    text_model=text_model,
                    data_source_name=data_source_name
                )
                all_qa_pairs.extend(qa_pairs)

        return all_qa_pairs

    def _generate_qa_from_json_data(
        self,
        *,
        json_data: dict,
        memory: str = None,
        doubao_client: DoubaoClient,
        text_model: str,
        data_source_name: str
    ) -> list[Any]:
        """
        从JSON数据的一个部分生成QA问答对
        """
        if not json_data:
            return []

        # 将JSON数据转换为文本格式用于QA生成
        json_text = json.dumps(json_data, ensure_ascii=False, indent=2)

        # 使用LLM生成QA对
        def gen_qa(data_source_name: str, memory: str = None) -> tuple[Any, Any] | list[Any]:
            try:
                suggest = max(8, min(1000, len(json_text) // 200))  # 一个文档，限制最多生成1000个QA对
                user_prompt = (
                    f"请基于以下技能标准JSON数据生成约 {suggest} 对高质量 QA。\n\n"
                    f"技能标准数据：\n{json_text}\n\n" +
                    f"数据来源于{data_source_name}\n" +
                    SKILL_STANDARD_USER_TEMPLATE.format(content=json_text)
                )
                messages = [
                    {"role": "system", "content": SKILL_STANDARD_SYSTEM_PROMPT.format(memory=memory)},
                    {"role": "user", "content": user_prompt},
                ]
                resp = doubao_client.chat_completions(
                    model=text_model, messages=messages, temperature=0.2
                )
                content = doubao_client.get_message_content(resp)
                memory, qa_part = parse_qa_json_conclusion(content)
                return memory, qa_part
            except Exception as e:
                logging.warning(f"QA生成失败: {e}")
                return None, []

        # 生成QA对
        memory, qa_pairs = gen_qa(data_source_name, memory)
        # 更新记忆
        self.memory = memory

        return qa_pairs

    def process_paper(
            self,
            pdf_path: str,
            images_base_dir: str,
            out_dir: str,
            doubao_client,  # 支持任意实现了chat_completions的客户端
            text_model: str,
            vision_model: str,
            text_client=None,  # 文本处理客户端（用于QA生成）
            ocr_workers: int = 4,
            max_pages: int = 1000
    ) -> Tuple[str, str]:
        """
        期刊论文全流程：PDF->图片->LLM OCR->Markdown->QA生成->质量过滤->输出

        学术论文通常包含复杂的图表和公式，使用LLM进行高质量的OCR识别。
        视觉模型用于OCR，文本模型用于学术性QA生成。
        """
        """先转图片，直接走LLM提取文本内容，最后通过LLM生成QA问答对"""
        pdf_p = Path(pdf_path)  # 找到文件路径
        stem = pdf_p.stem
        dataSourceName = stem.split("-")[1]
        img_dir = Path(images_base_dir) / stem
        out_md = Path(out_dir) / "paper" / f"{stem}.md"
        out_qa = Path(out_dir) / "paper" / f"{stem}_qa.txt"

        # 1. pdf转图片
        if img_dir.exists():
            image_paths = [str(p) for p in img_dir.glob("*.png")]
            logging.info(f"使用缓存图片: {img_dir}")
        else:
            image_paths = self.pdf_to_images(
                pdf_path=str(pdf_p), image_dir=str(img_dir), max_pages=max_pages
            )

        # 2. LLM提取文本内容，图片 -> Markdown（支持缓存）
        if out_md.exists():
            markdown = out_md.read_text(encoding="utf-8", errors="replace")
            logging.info(f"使用缓存 Markdown: {out_md}")
        else:
            markdown = self._paper_images_to_markdown(
                image_paths=image_paths,
                doubao_client=doubao_client,
                vision_model=vision_model,
                max_workers=ocr_workers,
                show_progress=True
            )
            out_md.parent.mkdir(parents=True, exist_ok=True)
            out_md.write_text(markdown, encoding="utf-8")


        # 3. 生成QA问答对
        qa_text_client = text_client if text_client is not None else doubao_client
        qa_pairs = self._paper_markdown_to_qa_pairs(
            full_text=markdown,
            memory=None,
            doubao_client=qa_text_client,  # 使用文本客户端进行QA生成
            text_model=text_model,
            max_workers=ocr_workers,  # 使用ocr_workers作为qa_workers
            show_progress=True,
            data_source_name=dataSourceName
        )
        # 4. 质量过滤 + 输出
        qa_pairs_filtered = self.filter_qa_pairs(qa_pairs)
        self.save_qa_text(qa_pairs_filtered, str(out_qa))

        logging.info(
            f"论文处理完成: {pdf_p.name}, qa={len(qa_pairs_filtered)}/{len(qa_pairs)}, out={out_qa}"
        )

        return str(out_md), str(out_qa)

    """论文内部方法：图片转markdown"""
    def _paper_images_to_markdown(
            self,
            *,
            image_paths: list[str],
            doubao_client: DoubaoClient,
            vision_model: str,
            max_workers: int = 4,
            show_progress: bool = False
    ) -> str:
        if not image_paths:
            return ""

        def ocr_one(idx: int, img_path: str) -> Tuple[int, str]:
            try:
                data_url = doubao_client.image_path_to_data_url(img_path)
                messages = [
                    {"role": "system", "content": PAPER_OCR_SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": PAPER_OCR_USER_PROMPT},
                            {"type": "image_url", "image_url": {"url": data_url}},
                        ],
                    },
                ]
                resp = doubao_client.chat_completions(
                    model=vision_model, messages=messages, temperature=0.1
                )
                md = doubao_client.get_message_content(resp).strip()
                if not md:
                    md = f"[空白页或未识别] ({Path(img_path).name})"
                return idx, md
            except Exception as e:
                logging.warning(f"论文 OCR 失败: page_idx={idx}, img={img_path}, err={e}")
                return idx, f"[识别失败] ({Path(img_path).name})"

        # 单线程兜底
        if max_workers <= 1 or len(image_paths) == 1:
            pages_md = []
            iterator = enumerate(image_paths)
            if show_progress:
                iterator = tqdm(iterator, total=len(image_paths), desc="论文 OCR", unit="page")
            for idx, img_path in iterator:
                _, md = ocr_one(idx, img_path)
                pages_md.append(md)
            return "\n\n---\n\n".join(pages_md).strip()

        results: List[Optional[str]] = [None] * len(image_paths)
        with ThreadPoolExecutor(max_workers=max_workers) as ex:
            futures = [ex.submit(ocr_one, i, p) for i, p in enumerate(image_paths)]
            iterator = as_completed(futures)
            if show_progress:
                iterator = tqdm(iterator, total=len(futures), desc="论文 OCR", unit="page")
            for fut in iterator:
                idx, md = fut.result()
                results[idx] = md

        pages_md = [r if r is not None else "[缺失页]" for r in results]
        return "\n\n---\n\n".join(pages_md).strip()

    """论文内部方法：markdown转QA"""
    def _paper_markdown_to_qa_pairs(
            self,
            *,
            full_text: str,
            memory: str = None,
            doubao_client,  # 支持任意实现了chat_completions的客户端
            text_model: str,
            max_workers: int = 4,
            show_progress: bool = False,
            data_source_name: str = ""
    ) -> list[Any]:
        def split_markdown(md: str, max_chars: int = 12000) -> List[str]:
            md = (md or "").strip()
            if not md:
                return []
            if len(md) <= max_chars:
                return [md]

            # 优先按页面分隔符切块（_paper_images_to_markdown 用 --- 拼页）
            parts = md.split("\n\n---\n\n")
            chunks: List[str] = []
            buf: List[str] = []
            cur_len = 0
            for p in parts:
                p = p.strip()
                if not p:
                    continue
                add_len = len(p) + (5 if buf else 0)
                if buf and (cur_len + add_len) > max_chars:
                    chunks.append("\n\n---\n\n".join(buf))
                    buf = [p]
                    cur_len = len(p)
                else:
                    buf.append(p)
                    cur_len += add_len
            if buf:
                chunks.append("\n\n---\n\n".join(buf))
            return chunks

        md_chunks = split_markdown(full_text)
        if not md_chunks:
            return []

        def gen_one(i: int, md_chunk: str) -> Tuple[int, List[Dict[str, str]]]:
            try:
                suggest = max(10, min(150, len(md_chunk) // 500))
                user_prompt = (
                    f"请基于以下学术论文内容生成约 {suggest} 对高质量 QA。\n\n" +
                    f"论文来源：{data_source_name}\n\n" +
                    f"论文内容：\n{md_chunk}\n\n" +
                    "请生成学术性的问答对，涵盖论文的核心观点、方法、实验结果和结论等关键内容。"
                )
                messages = [
                    {"role": "system", "content": PAPER_QA_SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ]
                resp = doubao_client.chat_completions(
                    model=text_model, messages=messages, temperature=0.2
                )
                content = doubao_client.get_message_content(resp)
                qa_part = parse_qa_json(content)
                return i, qa_part
            except Exception as e:
                logging.warning(f"论文 QA 生成失败: chunk={i}, err={e}")
                return i, []

        # 单线程兜底
        if max_workers <= 1 or len(md_chunks) == 1:
            logging.warning("注意：已使用单线程解决论文 QA 生成问题！")
            qa_all: List[Dict[str, str]] = []
            iterator = enumerate(md_chunks)
            if show_progress:
                iterator = tqdm(iterator, total=len(md_chunks), desc="论文 QA", unit="chunk")
            for i, md_chunk in iterator:
                _, qa_part = gen_one(i, md_chunk)
                qa_all.extend(qa_part)
            return qa_all

        qa_parts: List[Optional[List[Dict[str, str]]]] = [None] * len(md_chunks)
        with ThreadPoolExecutor(max_workers=max_workers) as ex:
            futures = [ex.submit(gen_one, i, c) for i, c in enumerate(md_chunks)]
            iterator = as_completed(futures)
            if show_progress:
                iterator = tqdm(iterator, total=len(futures), desc="论文 QA", unit="chunk")
            for fut in iterator:
                i, qa_part = fut.result()
                qa_parts[i] = qa_part

        qa_all = []
        for part in qa_parts:
            if part:
                qa_all.extend(part)
        return qa_all

    """专业书籍"""
    def process_book(
            self,
            pdf_path: str,
            images_base_dir: str,
            out_dir: str,
            doubao_client,  # 视觉处理客户端（用于OCR）
            vision_model: str,
            text_model: str,
            text_client=None,  # 文本处理客户端（用于OCR后文本处理）
            max_pages: int = 1000
    ) -> tuple[str, str]:
        """
        专业书籍全流程：PDF->图片->PaddleOCR-VL+LLM->Markdown->QA生成->质量过滤->输出

        使用PaddleOCR-VL进行OCR，具有视觉语言理解能力，适合处理包含图片、表格、
        复杂布局的专业书籍。实现批处理和内存优化，避免大文档处理时进程退出。
        """
        pdf_p = Path(pdf_path)
        stem = pdf_p.stem
        dataSourceName = stem.split("-")[1] if "-" in stem else stem
        img_dir = Path(images_base_dir) / stem
        out_md = Path(out_dir) / "book" / f"{stem}.md"
        out_qa = Path(out_dir) / "book" / f"{stem}_qa.txt"

        # 1. PDF转图片
        if img_dir.exists():
            image_paths = [str(p) for p in img_dir.glob("*.png")]
            logging.info(f"使用缓存图片: {img_dir}")
        else:
            image_paths = self.pdf_to_images(
                pdf_path=str(pdf_p), image_dir=str(img_dir), max_pages=max_pages
            )
        # 统计总页数
        total_pages = len(image_paths)

        # 2. 图片转Markdown（使用PaddleOCR-VL + LLM，支持缓存）
        if out_md.exists():
            markdown = out_md.read_text(encoding="utf-8", errors="replace")
            logging.info(f"使用缓存 Markdown: {out_md}")
        else:
            # 根据文档大小动态调整处理参数
            batch_size, adaptive_workers = calculate_book_batch_params(total_pages)

            logging.info(f"专业书籍处理参数: 总页数={total_pages}, 批次大小={batch_size}, 并发数={adaptive_workers}")

            # 使用文本客户端进行OCR后的文本处理，如果没有提供则使用视觉客户端
            ocr_text_client = text_client if text_client is not None else doubao_client

            markdown = self._book_images_to_markdown(
                image_paths=image_paths,
                doubao_client=ocr_text_client,  # 使用文本客户端进行OCR后处理
                text_model=text_model,
                vision_model=vision_model,
                max_workers=adaptive_workers,
                show_progress=True
            )
            out_md.parent.mkdir(parents=True, exist_ok=True)
            out_md.write_text(markdown, encoding="utf-8")

        # 3. Markdown转QA问答对
        # 根据文档大小调整QA生成的并发数
        qa_workers = 2 if total_pages <= 200 else 1
        # 使用文本客户端进行QA生成，如果没有提供则使用传入的客户端
        qa_text_client = text_client if text_client is not None else doubao_client
        qa_pairs = self._book_markdown_to_qa_pairs(
            markdown=markdown,
            doubao_client=qa_text_client,  # 使用正确的文本客户端
            text_model=text_model,
            max_workers=qa_workers,  # 动态调整QA并发数
            show_progress=True,
            data_source_name=dataSourceName
        )

        # 4. 质量过滤 + 输出
        qa_pairs_filtered = self.filter_qa_pairs(qa_pairs)
        self.save_qa_text(qa_pairs_filtered, str(out_qa))

        logging.info(
            f"专业书籍处理完成: {pdf_p.name}, qa={len(qa_pairs_filtered)}/{len(qa_pairs)}, out={out_qa}"
        )

        return str(out_md), str(out_qa)

    """专业书籍内部方法：图片转markdown（使用PaddleOCR-VL + LLM）"""
    def _book_images_to_markdown(
            self,
            *,
            image_paths: List[str],
            doubao_client,  # 文本处理客户端（用于OCR后文本处理）
            text_model: str,
            vision_model: str,
            max_workers: int = 4,
            show_progress: bool = True
    ) -> str:
        """
        使用PaddleOCR-VL + LLM处理专业书籍图片（优化版）
        实现批处理、内存监控和自动降级，确保大文档处理稳定
        """
        if not image_paths:
            return ""

        total_pages = len(image_paths)
        log_memory_usage("专业书籍处理开始")
        logging.info(f"开始处理专业书籍，共 {total_pages} 页")

        # 根据文档大小动态调整参数
        batch_size, adaptive_workers = calculate_book_batch_params(total_pages)
        effective_workers = min(max_workers, adaptive_workers)

        logging.info(f"使用批次大小: {batch_size}, 并发数: {effective_workers}")

        # 初始化OCR管理器
        ocr_manager = OCRManager()

        def process_single_page(idx: int, img_path: str, temp_manager: TempFileManager) -> Tuple[int, str]:
            """单页专业书籍 PaddleOCR-VL + LLM 处理"""
            temp_file = None
            try:
                # 获取OCR实例
                ocr_vl = ocr_manager.get_paddle_ocr_vl()

                # OCR识别
                ocr_result = ocr_vl.predict(img_path)

                # 使用临时文件管理器创建临时文件
                temp_file = temp_manager.create_temp_file(".md")

                # 保存OCR结果为Markdown格式
                ocr_result[0].save_to_markdown(str(temp_file))

                # 读取OCR结果文件
                ocr_text = ""
                if temp_file.exists():
                    try:
                        with open(temp_file, 'r', encoding='utf-8') as f:
                            text = f.read().strip()
                            # 清理HTML标签和多余换行
                            text = re.sub(r'<div[^>]*>.*?</div>', '', text, flags=re.DOTALL | re.IGNORECASE)
                            text = re.sub(r'\n+', '\n', text)
                            ocr_text = text
                    except Exception as e:
                        logging.warning(f"读取OCR临时文件失败 {temp_file}: {e}")
                        ocr_text = "图片内容（OCR文件读取失败）"
                else:
                    ocr_text = "图片内容（OCR文件未生成）"

                # 如果OCR没有提取到有效文本，使用默认提示
                if not ocr_text.strip() or "OCR文件" in ocr_text:
                    ocr_text = "PaddleOCR提取失败"

                # 使用LLM进行智能处理
                messages = [
                    {"role": "system", "content": BOOK_OCR_SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "text",
                                "text": BOOK_OCR_USER_PROMPT.format(ocr_text=ocr_text)
                            }
                        ],
                    },
                ]
                resp = doubao_client.chat_completions(
                    model=text_model, messages=messages, temperature=0.1
                )
                md = doubao_client.get_message_content(resp).strip()

                # 如果是Qwen模型，去除<think></think>标签
                if "Qwen" in text_model:
                    md = re.sub("\s*<think>\s*</think>\s*", "", md)

                if not md:
                    md = f"[空白页或未识别] ({Path(img_path).name})"

                # 添加页面标识
                if idx > 0:
                    md = f"---{md}"

                return idx, md

            except Exception as e:
                logging.warning(f"专业书籍 OCR+LLM 处理失败 {img_path}: {e}")
                import traceback
                logging.debug(f"详细错误信息: {traceback.format_exc()}")
                return idx, f"[识别失败] ({Path(img_path).name})"

        # 批处理逻辑
        all_pages_md = []
        ocr_manager = OCRManager()

        try:
            with TempFileManager(Config().BOOK_TEMP_DIR) as temp_manager:
                for batch_start in range(0, total_pages, batch_size):
                    batch_end = min(batch_start + batch_size, total_pages)
                    batch_paths = image_paths[batch_start:batch_end]
                    batch_indices = list(range(batch_start, batch_end))

                    batch_desc = f"专业书籍批次 {batch_start//batch_size + 1}/{(total_pages + batch_size - 1)//batch_size}"

                    # 内存监控：如果内存使用过高，强制降级到单线程
                    if monitor_memory_usage():
                        effective_workers = 1
                        logging.warning("检测到内存使用过高，自动降级到单线程处理")

                    try:
                        # 处理当前批次
                        if effective_workers <= 1 or len(batch_paths) == 1:
                            # 单线程处理批次
                            batch_results = []
                            iterator = zip(batch_indices, batch_paths)
                            if show_progress:
                                iterator = tqdm(iterator, total=len(batch_paths),
                                              desc=batch_desc, unit="page")

                            for idx, img_path in iterator:
                                try:
                                    _, md = process_single_page(idx, img_path, temp_manager)
                                    batch_results.append((idx, md))
                                except Exception as e:
                                    logging.error(f"处理页面 {idx} 失败: {e}")
                                    batch_results.append((idx, f"[处理失败] ({Path(img_path).name})"))
                        else:
                            # 多线程处理批次
                            batch_results = []
                            with ThreadPoolExecutor(max_workers=effective_workers) as ex:
                                futures = [ex.submit(process_single_page, idx, img_path, temp_manager)
                                         for idx, img_path in zip(batch_indices, batch_paths)]

                                iterator = as_completed(futures)
                                if show_progress:
                                    iterator = tqdm(iterator, total=len(futures),
                                                  desc=batch_desc, unit="page")

                                for fut in iterator:
                                    try:
                                        idx, md = fut.result()
                                        batch_results.append((idx, md))
                                    except Exception as e:
                                        logging.error(f"批次处理任务失败: {e}")
                                        # 无法确定是哪个页面失败，添加通用错误信息
                                        batch_results.append((-1, "[批次处理失败]"))

                        # 按原始顺序排序结果（过滤掉错误结果）
                        valid_results = [(idx, md) for idx, md in batch_results if idx >= 0]
                        valid_results.sort(key=lambda x: x[0])
                        batch_md = [md for _, md in valid_results]
                        all_pages_md.extend(batch_md)

                        # 批次间清理内存和显存
                        import gc
                        gc.collect()
                        ocr_manager.cleanup_gpu_memory()

                        # 批次间休眠，避免API限制
                        if batch_end < total_pages:
                            time.sleep(1.0)

                        logging.info(f"批次 {batch_start//batch_size + 1} 处理完成: {len(valid_results)}/{len(batch_results)} 页成功")

                    except Exception as batch_error:
                        logging.error(f"批次 {batch_start//batch_size + 1} 处理失败: {batch_error}")
                        # 为失败的批次添加错误标记
                        error_pages = [f"[批次处理失败] (页面 {idx})" for idx in batch_indices]
                        all_pages_md.extend(error_pages)
                        continue

        except Exception as main_error:
            logging.error(f"专业书籍处理过程中发生严重错误: {main_error}")
            # 确保OCR资源被清理
            try:
                ocr_manager.cleanup_all()
            except:
                pass
            raise  # 重新抛出异常，让上层处理

        logging.info(f"专业书籍图片转Markdown完成，共处理 {len(all_pages_md)} 页")
        log_memory_usage("专业书籍处理结束")
        return "\n\n---\n\n".join(all_pages_md).strip()


    """专业书籍内部方法：markdown转QA"""
    def _book_markdown_to_qa_pairs(
            self,
            *,
            markdown: str,
            doubao_client,  # 支持任意实现了chat_completions的客户端
            text_model: str,
            max_workers: int = 3,
            show_progress: bool = True,
            data_source_name: str = ""
    ) -> List[Dict[str, str]]:
        """
        基于专业书籍Markdown内容生成QA问答对
        支持智能分块，适合处理长文档
        """
        # 采用LangChain进行分块
        md_chunks = self._split_markdown_with_langchain(markdown)
        if not md_chunks:
            return []

        def gen_one(i: int, md_chunk: str) -> Tuple[int, List[Dict[str, str]]]:
            try:
                # 根据内容长度动态调整QA数量
                suggest = max(3, min(30, len(md_chunk) // 800))
                user_prompt = (f"请基于以下学术论文内容生成约 {suggest} 对高质量 QA。\n\n" +
                    BOOK_QA_USER_TEMPLATE.format(
                        data_source=data_source_name,
                        markdown=md_chunk
                    )
                )

                messages = [
                    {"role": "system", "content": BOOK_QA_SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ]
                resp = doubao_client.chat_completions(
                    model=text_model, messages=messages, temperature=0.2
                )
                content = doubao_client.get_message_content(resp)
                # 如果是Qwen，需要单独处理
                if "Qwen" in text_model:
                    # 删除思考标签
                    content = re.sub(r'\s*<think>\s*</think>\s*', '', content)
                qa_part = parse_qa_json(content)
                return i, qa_part
            except Exception as e:
                logging.warning(f"专业书籍 QA 生成失败: chunk={i}, err={e}")
                return i, []

        # 单线程兜底
        if max_workers <= 1 or len(md_chunks) == 1:
            qa_all: List[Dict[str, str]] = []
            iterator = enumerate(md_chunks)
            if show_progress:
                iterator = tqdm(iterator, total=len(md_chunks), desc="专业书籍 QA", unit="chunk")
            for i, md_chunk in iterator:
                _, qa_part = gen_one(i, md_chunk)
                qa_all.extend(qa_part)
            return qa_all

        qa_parts: List[Optional[List[Dict[str, str]]]] = [None] * len(md_chunks)
        with ThreadPoolExecutor(max_workers=max_workers) as ex:
            futures = [ex.submit(gen_one, i, c) for i, c in enumerate(md_chunks)]
            iterator = as_completed(futures)
            if show_progress:
                iterator = tqdm(iterator, total=len(futures), desc="专业书籍 QA", unit="chunk")
            for fut in iterator:
                i, qa_part = fut.result()
                qa_parts[i] = qa_part

        qa_all = []
        for part in qa_parts:
            if part:
                qa_all.extend(part)
        return qa_all

    @staticmethod
    def _split_markdown_with_langchain(
            markdown: str
    ) -> List[str]:
        markdown = markdown.strip()
        if not markdown:
            return []
        headers_to_split_on = [
            ("#", "Header 1"),
            ("##", "Header 2"),
            ("###", "Header 3"),
            ("####", "Header 4"),
            ("#####", "Header 5"),
            ("######", "Header 6"),
        ]
        markdown_splitter = MarkdownHeaderTextSplitter(
            headers_to_split_on=headers_to_split_on
        )

        md_header_splits: List[Document] = markdown_splitter.split_text(markdown)

        final_chunks = [doc.page_content for doc in md_header_splits]
        return final_chunks
