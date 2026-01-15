#!/usr/bin/env python3
"""
Qwen QA 处理器测试脚本

用于测试 Qwen 处理器的基本功能
"""

import sys
import os
from pathlib import Path

# 添加项目路径
sys.path.insert(0, str(Path(__file__).parent.parent))

try:
    from Talent.src.config.config import Config
    from qwen_processor.main import QwenQAProcessor
    from qwen_processor.config import QwenProcessorConfig
except ImportError as e:
    print(f"导入失败: {e}")
    print("请确保从正确的目录运行测试")
    sys.exit(1)


def test_config():
    """测试配置"""
    print("=== 测试配置加载 ===")
    try:
        config = QwenProcessorConfig()
        errors = config.validate_config()
        if errors:
            print("配置错误:")
            for error in errors:
                print(f"  - {error}")
            return False
        else:
            print("✓ 配置验证通过")
            print(f"  支持的处理类型: {config.SUPPORTED_PROCESSING_TYPES}")
            print(f"  默认处理类型: {config.DEFAULT_PROCESSING_TYPE}")
            return True
    except Exception as e:
        print(f"✗ 配置测试失败: {e}")
        return False


def test_processor_initialization():
    """测试处理器初始化"""
    print("\n=== 测试处理器初始化 ===")
    try:
        talent_config = Config()
        processor_config = QwenProcessorConfig()

        processor = QwenQAProcessor(talent_config, processor_config.DEFAULT_PROCESSING_TYPE)
        print("✓ 处理器初始化成功")
        return True
    except Exception as e:
        print(f"✗ 处理器初始化失败: {e}")
        return False


def test_qa_loading():
    """测试 QA 文件加载"""
    print("\n=== 测试 QA 文件加载 ===")
    try:
        talent_config = Config()
        processor = QwenQAProcessor(talent_config, "quality_check")

        qa_data = processor.load_qa_files()

        if qa_data:
            print("✓ QA 文件加载成功")
            total_pairs = 0
            for doc_type, qa_pairs in qa_data.items():
                print(f"  {doc_type}: {len(qa_pairs)} 个 QA 对")
                total_pairs += len(qa_pairs)
            print(f"  总计: {total_pairs} 个 QA 对")
            return True
        else:
            print("⚠ 未找到 QA 文件，请先运行 Talent 主程序生成 QA 数据")
            return True  # 这不是错误，只是没有数据
    except Exception as e:
        print(f"✗ QA 文件加载失败: {e}")
        return False


def main():
    """主测试函数"""
    print("Qwen QA 处理器测试")
    print("=" * 50)

    results = []

    # 运行各项测试
    results.append(("配置测试", test_config()))
    results.append(("初始化测试", test_processor_initialization()))
    results.append(("QA加载测试", test_qa_loading()))

    # 输出测试结果
    print("\n" + "=" * 50)
    print("测试结果汇总:")

    passed = 0
    for test_name, result in results:
        status = "✓ 通过" if result else "✗ 失败"
        print(f"  {test_name}: {status}")
        if result:
            passed += 1

    print(f"\n通过: {passed}/{len(results)}")

    if passed == len(results):
        print("🎉 所有测试通过！")
        return 0
    else:
        print("❌ 部分测试失败，请检查配置和依赖")
        return 1


if __name__ == "__main__":
    sys.exit(main())