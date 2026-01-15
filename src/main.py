import logging
from tqdm import tqdm

from Talent.src.config.config import Config
from Talent.src.data.dataProcess import DataProcess
from Talent.src.data.dataLoader import DataLoader
from Talent.src.llm.model_manager import ModelManager

def main():
    """
    Talent 数据处理主程序

    支持多种文档类型的智能处理：
    ====================================================
    - 白皮书 (whiteBook): PDF -> 图片 -> OCR -> Markdown -> QA
    - 国家政策 (countryPolicy): PDF -> 图片 -> PPStructureV3 OCR -> Markdown -> QA
    - 技能标准 (skillStandards): PDF -> 图片 -> PaddleOCR -> JSON结构化 -> QA
    - 期刊论文 (paper): PDF -> 图片 -> LLM OCR -> Markdown -> QA
    - 专业书籍 (book): PDF -> 图片 -> PaddleOCR-VL + LLM -> Markdown -> QA

    模型支持：
    ====================================================
    - Doubao: 支持文本和图像处理（云端API）
    - Qwen: 支持文本处理（本地部署），图像处理自动降级到 Doubao

    配置方式：
    ====================================================
    环境变量配置：
    - TEXT_MODEL_PROVIDER: 文本模型提供商 (qwen/doubao, 默认qwen)
    - VISION_MODEL_PROVIDER: 视觉模型提供商 (doubao, 默认doubao)
    - AUTO_FALLBACK_TO_DOUBAO: Qwen失败时自动降级 (true/false, 默认true)

    - DOUBAO_API_KEY: Doubao API密钥
    - QWEN_API_BASE: Qwen服务地址 (默认: http://192.168.32.11:7777/v1)
    - QWEN_MODEL_NAME: Qwen模型名称

    处理流程：
    ====================================================
    1. 初始化数据加载器和模型管理器
    2. 遍历所有待处理文件
    3. 根据文件类型自动选择处理流程
    4. 输出处理结果统计
    """
    cfg = Config()

    # 1. 初始化
    data_loader = DataLoader(
        data_dir=cfg.DATA_DIR,
        supported_extensions=cfg.SUPPORTED_EXTENSIONS
    )

    file_paths = list(data_loader.get_file_paths())
    if not file_paths:
        logging.warning("未找到待处理的文件")
        return

    logging.info(f"发现 {len(file_paths)} 个文件待处理")
    processor = DataProcess()

    # 2. 初始化模型管理器
    logging.info("初始化模型管理器...")
    # model_manager = None
    try:
        model_manager = ModelManager(cfg)
        logging.info("模型管理器初始化成功")
        logging.info(f"文本模型提供商: {cfg.TEXT_MODEL_PROVIDER}")
        logging.info(f"视觉模型提供商: {cfg.VISION_MODEL_PROVIDER}")
        logging.info(f"自动降级到Doubao: {cfg.AUTO_FALLBACK_TO_DOUBAO}")
    except Exception as e:
        logging.error(f"模型管理器初始化失败: {e}")
        logging.error("请检查模型配置（Doubao API密钥、Qwen服务地址等）")
        return

    # 3. 执行处理
    processed_count = 0
    skipped_count = 0

    for file_path in tqdm(file_paths, desc="文档处理"):
        try:
            file_processed = False

            for batch in data_loader.load_file_stream(file_path):
                doc_type = batch.get("type")
                logging.info(f"处理文件: {file_path.name}, 类型: {doc_type}")

                """白皮书处理"""
                if doc_type == "whiteBook":
                    try:
                        # 获取视觉和文本客户端
                        vision_client, vision_provider = model_manager.get_vision_client()
                        text_client, text_provider = model_manager.get_text_client()

                        logging.info(f"白皮书处理 - 视觉模型: {vision_provider}, 文本模型: {text_provider}")

                        processor.process_whitebook(
                            pdf_path=str(file_path),
                            images_base_dir=cfg.IMG_DIR,
                            out_dir=cfg.OUT_DIR,
                            doubao_client=vision_client,  # 视觉处理使用视觉客户端
                            vision_model=model_manager.get_vision_model_name(),
                            text_model=model_manager.get_text_model_name(),
                            text_client=text_client,  # 文本处理使用文本客户端
                            max_pages=cfg.WHITEBOOK_MAX_PAGES,
                            ocr_workers=cfg.WHITEBOOK_OCR_WORKERS,
                            qa_workers=cfg.WHITEBOOK_QA_WORKERS,
                        )
                        logging.info(f"白皮书处理完成: {file_path.name}")
                        file_processed = True
                        processed_count += 1

                    except Exception as e:
                        logging.error(f"白皮书处理失败 {file_path.name}: {e}")
                        skipped_count += 1
                    break
                # 国家政策处理
                elif doc_type == "countryPolicy":
                    try:
                        # 国家政策主要使用视觉处理（OCR），文本处理用于QA生成
                        vision_client, vision_provider = model_manager.get_vision_client()
                        text_client, text_provider = model_manager.get_text_client()

                        logging.info(f"国家政策处理 - 视觉模型: {vision_provider}, 文本模型: {text_provider}")

                        processor.process_country_policy(
                            pdf_path=str(file_path),
                            images_base_dir=cfg.IMG_DIR,
                            out_dir=cfg.OUT_DIR,
                            doubao_client=vision_client,  # 视觉客户端（用于OCR）
                            vision_model=model_manager.get_vision_model_name(),
                            text_model=model_manager.get_text_model_name(),
                            text_client=text_client,  # 文本客户端（用于QA生成）
                            max_pages=cfg.COUNTRY_POLICY_MAX_PAGES,
                            ocr_workers=cfg.COUNTRY_POLICY_OCR_WORKERS,
                            qa_workers=cfg.COUNTRY_POLICY_QA_WORKERS,
                        )
                        logging.info(f"国家政策处理完成: {file_path.name}")
                        file_processed = True
                        processed_count += 1

                    except Exception as e:
                        logging.error(f"国家政策处理失败 {file_path.name}: {e}")
                        skipped_count += 1
                    break
                # 技能标准处理
                elif doc_type == "skillStandards":
                    try:
                        # 技能标准主要使用文本处理（JSON结构化），视觉处理用于OCR
                        text_client, text_provider = model_manager.get_text_client()

                        logging.info(f"技能标准处理 - 文本模型: {text_provider}")

                        processor.process_skill_standards(
                            pdf_path=str(file_path),
                            images_base_dir=cfg.IMG_DIR,
                            out_dir=cfg.OUT_DIR,
                            doubao_client=text_client,  # 主要使用文本处理
                            text_model=model_manager.get_text_model_name(),
                            max_pages=cfg.SKILL_STANDARDS_MAX_PAGES
                        )
                        logging.info(f"技能标准处理完成: {file_path.name}")
                        file_processed = True
                        processed_count += 1

                    except Exception as e:
                        logging.error(f"技能标准处理失败 {file_path.name}: {e}")
                        skipped_count += 1
                    break
                # 期刊论文处理
                elif doc_type == "paper":
                    try:
                        # 论文需要视觉处理（OCR）和文本处理（QA生成）
                        vision_client, vision_provider = model_manager.get_vision_client()
                        text_client, text_provider = model_manager.get_text_client()

                        logging.info(f"论文处理 - 视觉模型: {vision_provider}, 文本模型: {text_provider}")

                        processor.process_paper(
                            pdf_path=str(file_path),
                            images_base_dir=cfg.IMG_DIR,
                            out_dir=cfg.OUT_DIR,
                            doubao_client=vision_client,  # 视觉客户端（用于OCR）
                            vision_model=model_manager.get_vision_model_name(),
                            text_model=model_manager.get_text_model_name(),
                            text_client=text_client,  # 文本客户端（用于QA生成）
                            max_pages=cfg.PAPER_MAX_PAGES
                        )
                        logging.info(f"论文处理完成: {file_path.name}")
                        file_processed = True
                        processed_count += 1

                    except Exception as e:
                        logging.error(f"论文处理失败 {file_path.name}: {e}")
                        skipped_count += 1
                    break

                # 专业书籍处理
                elif doc_type == "book":
                    try:
                        # 书籍需要视觉处理（OCR）和文本处理（QA生成）
                        vision_client, vision_provider = model_manager.get_vision_client()
                        text_client, text_provider = model_manager.get_text_client()

                        logging.info(f"专业书籍处理 - 视觉模型: {vision_provider}, 文本模型: {text_provider}")

                        processor.process_book(
                            pdf_path=str(file_path),
                            images_base_dir=cfg.IMG_DIR,
                            out_dir=cfg.OUT_DIR,
                            doubao_client=vision_client,
                            vision_model=model_manager.get_vision_model_name(),
                            text_model=model_manager.get_text_model_name(),
                            text_client=text_client,
                            max_pages=cfg.BOOK_MAX_PAGES
                        )
                        logging.info(f"专业书籍处理完成: {file_path.name}")
                        file_processed = True
                        processed_count += 1

                    except Exception as e:
                        logging.error(f"专业书籍处理失败 {file_path.name}: {e}")
                        skipped_count += 1
                    break

                # 其他类型：保持现有文本抽取逻辑不变，仅将抽取结果落盘
                else:
                    logging.info(f"其他类型文档处理: {doc_type}")
                    processor.save_extracted_text_batch(batch, cfg.OUT_DIR)
                    logging.info(f"其他类型文档处理完成: {file_path.name}")
                    file_processed = True
                    processed_count += 1
                    break

            # 如果这个文件还没有被处理过，说明可能是其他类型的文档
            if not file_processed:
                logging.warning(f"文件 {file_path.name} 未被识别的文档类型处理: {doc_type}")

        except Exception as e:
            logging.error(f"处理文件 {file_path.name} 时发生错误: {e}")
            skipped_count += 1

    # # 输出处理统计信息
    # logging.info("="*50)
    # logging.info("处理完成统计:")
    # logging.info(f"  总文件数: {len(file_paths)}")
    # logging.info(f"  成功处理: {processed_count}")
    # logging.info(f"  处理失败: {skipped_count}")
    # logging.info("="*50)


if __name__ == "__main__":
    # 修改log日志为INFO
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    main()

