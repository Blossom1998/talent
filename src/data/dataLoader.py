import os
from pathlib import Path
from typing import List, Generator, Dict, Tuple, Any
import logging
import re
import threading

# 优先级: PyMuPDF (fitz) (极速文本提取，分页读取)
# 尝试导入 fitz 库，这是 PyMuPDF 的模块名
try:
    import fitz  # PyMuPDF

    HAS_FITZ = True
except ImportError:
    HAS_FITZ = False
    logging.error("严重警告: 未安装 PyMuPDF (fitz)。流式分页读取功能依赖此库。请执行 `pip install pymupdf`")


class DataLoader:
    """
    数据加载器类
    负责从指定目录加载 PDF 文件，支持流式读取和智能文本提取。
    核心功能包括：
    1. 自动区分书籍和论文/短文。
    2. 针对书籍，跳过目录和封面，只提取正文内容。
    3. 将 PDF 内容转换为结构化的 Markdown 格式（保留标题层级）。
    4. 过滤图片、表格和页眉页脚等干扰信息。
    5. 智能去重页眉标题，保留正文首次出现的标题。
    """

    def __init__(self, data_dir: str, supported_extensions: set):
        self.data_dir = data_dir
        self.supported_extensions = supported_extensions
        # 书籍判定阈值（页数）：超过此页数的文件被视为书籍，启用分批处理和章节过滤逻辑
        self.BOOK_PAGE_THRESHOLD = 20
        # 批处理页数：每次从磁盘读取并处理的页数，防止内存溢出
        self.BATCH_PAGE_SIZE = 10

        # 线程锁：保护 PyMuPDF 的底层操作，防止多线程并发导致的 C++ 资源冲突
        self._fitz_lock = threading.Lock()

        # 状态标记字典 (Key: file_key string)

        # 1. found_toc: 是否已找到“目录”页
        self.found_toc = {}

        # 2. chapter_one_count: 记录“第1章”出现的次数
        self.chapter_one_count = {}

        # 3. is_in_main_content: 记录是否已进入正文处理模式
        self.is_in_main_content = {}

        # 4. is_chapter_processed: 记录已处理过的章节标题 (Set[str])
        # 用于过滤页眉中重复出现的章节标题
        self.is_chapter_processed = {}

        logging.info("PDF 引擎: 严格结构化 Markdown 转换 (先找目录 -> 再找第1章 -> 进入正文 -> 去重页眉标题)")

    @staticmethod
    def _detect_material_type_from_filename(file_path: Path) -> str:
        """
        基于文件名关键词识别材料类型（不依赖页数）。

        - 书籍：文件名包含 'book'
        - 期刊：文件名包含 'journal'
        - 会议：文件名包含 'conference'
        - 白皮书：保持原有逻辑（文件名包含 'whiteBook'，此处做不区分大小写处理）
        - 国家政策：文件名包含“countrypolicy”
        - 技能标准：文件名包含”skillstandards“

        未命中时返回 'auto'，后续用页数阈值兜底判定为 paper/book。
        """
        name = (file_path.name or "").lower()
        if "whitebook" in name:
            return "whiteBook"
        if "countrypolicy" in name:
            return "countryPolicy"
        if "skillstandards" in name:
            return "skillStandards"
        if "journal" in name:
            return "journal"
        if "conference" in name:
            return "conference"
        if "book" in name:
            return "book"
        return "auto"

    def get_file_paths(self) -> Generator[Path, None, None]:
        """
        生成器：遍历数据目录，逐个返回待处理文件的路径。
        """
        if not os.path.exists(self.data_dir):
            return

        for root, _, files in os.walk(self.data_dir):
            for file in files:
                file_path = Path(root) / file
                if file_path.suffix.lower() in self.supported_extensions:
                    # 初始化状态
                    file_key = str(file_path)
                    self.found_toc[file_key] = False
                    self.chapter_one_count[file_key] = 0
                    self.is_in_main_content[file_key] = False
                    self.is_chapter_processed[file_key] = set()
                    yield file_path

    def load_file_stream(self, file_path: Path) -> Generator[Dict, None, None]:
        """
        流式读取文件内容 (线程安全版)。
        """
        ext = file_path.suffix.lower()
        if ext != ".pdf" or not HAS_FITZ:
            text = self._load_full_text(file_path)
            if text:
                yield {
                    "source_path": str(file_path),
                    "file_name": file_path.name,
                    "text": text,
                    "type": "paper",
                    "page_start": 0,
                    "page_end": -1,
                    "is_last": True,
                }
            return

        try:
            total_pages = 0
            with self._fitz_lock:
                with fitz.open(file_path) as doc:
                    total_pages = doc.page_count

            # 先按文件名关键词识别；未命中再用页数阈值兜底
            material_type = self._detect_material_type_from_filename(file_path)
            if material_type == "auto":
                material_type = "paper" if total_pages <= self.BOOK_PAGE_THRESHOLD else "book"

            # 白皮书：不做文本抽取（交给 dataProcess 做 PDF->图片->LLM）
            if material_type == "whiteBook":
                yield {
                    "source_path": str(file_path),
                    "file_name": file_path.name,
                    "text": None,
                    "type": "whiteBook",
                    "page_start": 0,
                    "page_end": total_pages,
                    "is_last": True,
                }
                return

            # 国家级政策
            if material_type == "countryPolicy":
                yield {
                    "source_path": str(file_path),
                    "file_name": file_path.name,
                    "text": None,
                    "type": "countryPolicy",
                    "page_start": 0,
                    "page_end": total_pages,
                    "is_last": True,
                }

            # 技能标准
            if material_type == "skillStandards":
                yield {
                    "source_path": str(file_path),
                    "file_name": file_path.name,
                    "text": None,
                    "type": "skillStandards",
                    "page_start": 0,
                    "page_end": total_pages,
                    "is_last": True,
                }

            # 期刊/会议：处理方式保持“短文档”逻辑不变（一次性读取全量页）
            if material_type in {"paper", "journal", "conference"}:
                text = self._read_pages_safely(file_path, list(range(total_pages)))
                yield {
                    "source_path": str(file_path),
                    "file_name": file_path.name,
                    "text": text,
                    "type": material_type,
                    "page_start": 0,
                    "page_end": total_pages,
                    "is_last": True,
                }
                return

            # 书籍：处理方式保持现有不变（分批、状态机过滤目录/页眉等）
            file_key = str(file_path)
            self.found_toc[file_key] = False
            self.chapter_one_count[file_key] = 0
            self.is_in_main_content[file_key] = False
            self.is_chapter_processed[file_key] = set()

            for start_page in range(0, total_pages, self.BATCH_PAGE_SIZE):
                end_page = min(start_page + self.BATCH_PAGE_SIZE, total_pages)
                page_indices = list(range(start_page, end_page))

                batch_text = self._read_pages_safely(file_path, page_indices)

                yield {
                    "source_path": str(file_path),
                    "file_name": file_path.name,
                    "text": batch_text,
                    "type": "book",
                    "page_start": start_page,
                    "page_end": end_page,
                    "is_last": (end_page == total_pages),
                }
        except Exception as e:
            logging.error(f"流式读取PDF失败 {file_path.name}: {e}")

    def _read_pages_safely(self, file_path: Path, page_indices: List[int]) -> str:
        """线程安全的页面读取核心函数"""
        text_parts = []
        with self._fitz_lock:
            try:
                with fitz.open(file_path) as doc:
                    for i in page_indices:
                        if i >= doc.page_count: continue
                        page_text = self._convert_page_to_markdown(doc, i, file_path)
                        if page_text: text_parts.append(page_text)
            except Exception as e:
                logging.error(f"页面读取异常 {file_path.name}: {e}")
                return ""
        return self._merge_page_content(text_parts)

    def _convert_page_to_markdown(self, doc: "fitz.Document", page_index: int, file_path: Path) -> str:
        """
        [核心逻辑] 将单页 PDF 内容转换为 Markdown。
        """
        try:
            page = doc[page_index]
            page_height = page.rect.height

            # --- 预处理：获取不需要的区域 ---
            image_bboxes = []
            try:
                for img in page.get_images(full=True):
                    image_bboxes.extend(page.get_image_rects(img[0]))
            except:
                pass

            table_bboxes = []
            try:
                found_tables = page.find_tables()
                if found_tables: table_bboxes = [tab.bbox for tab in found_tables.tables]
            except:
                pass

            # --- 文本提取 ---
            blocks = page.get_text("blocks", flags=0)
            blocks.sort(key=lambda b: (b[1], b[0]))

            # --- 正则表达式 ---

            # 1. 目录标题正则
            toc_pattern = re.compile(
                r'^\s*(?:目\s{0,4}录|Table\s*of\s*Contents?|Contents)\s*$',
                re.IGNORECASE
            )

            # 2. 第一章标题正则 (用于定位正文开始)
            chapter_one_pattern = re.compile(
                r'^\s*(?:第\s*[一1]\s*章|Chapter\s*1\b|1\.\s*(?:引言|绪论|Introduction|Overview))',
                re.IGNORECASE
            )

            # 3. 通用章节标题正则 (用于 Markdown 格式化和去重)
            # 匹配 "第X章", "Chapter X", "1.1", "IV." 等
            general_chapter_pattern = re.compile(
                r'^\s*(?:第\s*[一二三四五六七八九十\d]+\s*章|Chapter\s*\d+|[IVX]+\.?\s*(?:章|Chapter))',
                re.IGNORECASE
            )

            # 4. 多级标题正则 (如 1.1, 1.1.1)
            header_pattern = re.compile(r'^\s*(\d+(\.\d+)+)\s*.*')

            # 调整页眉页脚阈值 (5% - 95%)
            header_threshold = page_height * 0.05
            footer_threshold = page_height * 0.95

            valid_texts = []
            file_key = str(file_path)

            # 获取状态
            found_toc = self.found_toc.get(file_key, False)
            current_count = self.chapter_one_count.get(file_key, 0)
            in_main_content = self.is_in_main_content.get(file_key, False)

            # 确保 Set 已初始化
            if file_key not in self.is_chapter_processed:
                self.is_chapter_processed[file_key] = set()

            for block in blocks:
                x0, y0, x1, y1, text, _, _ = block
                # 初步清洗：压缩多余空白但保留必要间隔，避免句首出现孤立符号
                raw_text = re.sub(r'\s+', ' ', text.strip())
                text_no_space = re.sub(r'\s+', '', raw_text)  # 用于正则判断
                if not raw_text:
                    continue

                # === 逻辑控制 1: 状态机流转 (TOC -> Chapter 1 -> Main Content) ===

                if not in_main_content:
                    # 阶段 0: 寻找目录
                    if not found_toc:
                        if toc_pattern.match(text_no_space) and len(text_no_space) < 20:
                            self.found_toc[file_key] = True
                            found_toc = True
                            logging.info(f"[{file_path.name}] 发现目录页: {raw_text}")
                            continue

                            # 阶段 1: 找到目录后，寻找“第1章”
                    if found_toc:
                        in_main_content = True
                        self.is_in_main_content[file_key] = True
                        # if chapter_one_pattern.match(
                        #         text_no_space) and '.....' not in text_no_space and '…' not in text_no_space:
                        #     if len(text_no_space) < 50:
                        #         current_count += 1
                        #         self.chapter_one_count[file_key] = current_count
                        #         logging.info(
                        #             f"[{file_path.name}] (目录后) 发现第 {current_count} 次 '第1章': {raw_text}")
                        #
                        #         if current_count >= 2:
                        #             in_main_content = True
                        #             self.is_in_main_content[file_key] = True

                    if not in_main_content:
                        continue

                # === 逻辑控制 2: 内容过滤 (仅对正文生效) ===

                # A. 过滤页眉页脚
                is_header_footer = False
                if y1 < header_threshold or y0 > footer_threshold:
                    if re.match(r'^(\d+|page\s*\d+|[^a-z\u4e00-\u9fa5]{1,10})$', text_no_space, re.IGNORECASE):
                        is_header_footer = True
                    elif '.....' in text_no_space or '…' in text_no_space:
                        is_header_footer = True
                if is_header_footer: continue

                # B. 过滤图片/表格区域
                block_rect = fitz.Rect(x0, y0, x1, y1)
                block_area = (x1 - x0) * (y1 - y0)
                if block_area <= 0: continue

                should_skip = False
                for t_bbox in table_bboxes:
                    t_rect = fitz.Rect(t_bbox)
                    intersect = t_rect & block_rect
                    if (intersect.width * intersect.height) > 0.5 * block_area:
                        should_skip = True;
                        break
                if should_skip: continue

                for img_rect in image_bboxes:
                    intersect = img_rect & block_rect
                    if (intersect.width * intersect.height) > 0.5 * block_area:
                        should_skip = True;
                        break
                if should_skip: continue

                # C. 题注过滤
                if len(text_no_space) < 150 and re.match(r'^\s*(?:Figure|Fig\.?|Table|Tab\.?|图|表)\s*\d+',
                                                         text_no_space, re.IGNORECASE):
                    continue

                # === 逻辑控制 3: Markdown 格式化与标题去重 ===

                # 判断是否为章节标题
                is_chapter_title = False
                if general_chapter_pattern.match(text_no_space) and len(text_no_space) < 30:
                    is_chapter_title = True

                is_numeric_header = header_pattern.match(text_no_space)

                if is_chapter_title or is_numeric_header:
                    # 去重检查：如果该标题已经处理过，且再次出现（通常是在页眉），则跳过
                    if text_no_space in self.is_chapter_processed[file_key]:
                        # 这是一个重复的标题，大概率是页眉
                        continue

                    # 首次出现，标记为已处理
                    self.is_chapter_processed[file_key].add(text_no_space)

                    if is_chapter_title:
                        valid_texts.append(f"# {raw_text}")
                    else:  # numeric header
                        dot_count = raw_text.split(' ')[0].count('.')
                        level = min(dot_count + 2, 6)
                        hashes = '#' * level
                        valid_texts.append(f"{hashes} {raw_text}")
                else:
                    valid_texts.append(raw_text)

            return "\n".join(valid_texts)

        except Exception as e:
            logging.error(f"页 {page_index} 转换失败: {e}")
            return ""

    def _merge_page_content(self, page_texts: List[str]) -> str:
        """合并页面内容"""
        raw_text = "\n".join(page_texts)
        if not raw_text: return ""

        lines = raw_text.split('\n')
        merged_lines = []
        buffer = ""

        for line in lines:
            line = line.strip()
            if not line: continue

            if line.startswith('#'):
                if buffer:
                    merged_lines.append(buffer)
                    buffer = ""
                merged_lines.append(line)
                continue

            # 如果当前 buffer 为空，且本行以标点开头，去掉多余的句首标点，避免出现“。开头”
            if not buffer and line[0] in "。！？；，、.,;: ":
                line = line.lstrip("。！？；，、.,;: ")
                if not line:
                    continue

            if not buffer:
                buffer = line
            else:
                last_char = buffer[-1]
                if '\u4e00' <= last_char <= '\u9fff' and last_char not in "。！？：；”’":
                    buffer += line
                elif last_char == '-':
                    buffer = buffer[:-1] + line
                elif last_char not in ".!?;":
                    buffer += " " + line
                else:
                    merged_lines.append(buffer)
                    buffer = line

        if buffer: merged_lines.append(buffer)
        return "\n\n".join(merged_lines)

    def _load_full_text(self, file_path: Path) -> str:
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                return f.read()
        except:
            return ""
