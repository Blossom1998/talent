# Qwen QA 再处理程序

这是一个基于 Qwen 模型的 QA 问答对再处理程序，用于对 Talent 项目生成的 QA 数据进行进一步的智能处理和优化。

## 功能特性

- **质量检查**: 评估 QA 对的质量，给出评分和改进建议
- **问题优化**: 改进问题的表述，使其更加清晰和专业
- **答案扩展**: 为答案添加更多细节、例子和解释
- **主题分类**: 按主题对 QA 对进行分类和标签化
- **相关问题生成**: 基于现有 QA 对生成相关的问题

## 支持的文档类型

- **book**: 专业书籍
- **whiteBook**: 白皮书
- **countryPolicy**: 国家政策
- **skillStandards**: 技能标准
- **paper**: 期刊论文

## 环境要求

### 依赖包
```
tqdm
openai  # 用于 API 调用
```

### 环境变量配置
```bash
# Qwen 模型配置（必需）
QWEN_API_BASE=http://192.168.32.11:7777/v1
QWEN_MODEL_NAME=/data_tmp/xs/model/Qwen/Qwen3-32B
QWEN_API_KEY=none

# 处理配置（可选）
QWEN_PROCESSING_TYPE=quality_check  # 处理类型
QWEN_BATCH_SIZE=10                  # 批处理大小
QWEN_MAX_WORKERS=4                  # 并发处理数
QWEN_TEMPERATURE=0.3               # 模型温度参数
QWEN_MAX_TOKENS=1000               # 最大token数
QWEN_OUTPUT_FORMAT=json            # 输出格式
```

## 使用方法

### 1. 基本使用

```bash
# 从项目根目录运行
cd /path/to/Talent
python qwen_processor/main.py
```

### 2. 指定处理类型

```bash
# 质量检查
QWEN_PROCESSING_TYPE=quality_check python qwen_processor/main.py

# 问题优化
QWEN_PROCESSING_TYPE=optimize_questions python qwen_processor/main.py

# 答案扩展
QWEN_PROCESSING_TYPE=expand_answers python qwen_processor/main.py

# 主题分类
QWEN_PROCESSING_TYPE=categorize_qa python qwen_processor/main.py

# 生成相关问题
QWEN_PROCESSING_TYPE=generate_related python qwen_processor/main.py
```

### 3. 高级配置

```bash
# 批量处理配置
QWEN_BATCH_SIZE=20 QWEN_MAX_WORKERS=8 QWEN_PROCESSING_TYPE=quality_check python qwen_processor/main.py

# 模型参数调整
QWEN_TEMPERATURE=0.5 QWEN_MAX_TOKENS=1500 QWEN_PROCESSING_TYPE=expand_answers python qwen_processor/main.py
```

## 输出结果

程序会在 `Talent/qwen_processor/output/` 目录下生成：

1. **处理结果文件**: `qwen_processed_{处理类型}_{时间戳}.json`
   - 包含所有处理后的 QA 对数据
   - 格式为 JSON，包含原始数据和处理结果

2. **统计报告**: `processing_report_{处理类型}.txt`
   - 处理统计信息
   - 质量评分分布（质量检查模式）
   - 分类统计（分类模式）

## 处理类型详解

### quality_check（质量检查）
- 评估每个 QA 对的质量
- 给出 1-10 的评分
- 提供改进建议
- 输出示例：
```json
{
  "quality_score": 8.5,
  "quality_reasoning": "问题清晰，答案准确且详细",
  "quality_suggestions": "可以添加更多实际案例"
}
```

### optimize_questions（问题优化）
- 改进问题表述的清晰度和专业性
- 输出示例：
```json
{
  "optimized_question": "如何在招聘过程中有效评估候选人的领导力？",
  "optimization_reason": "使问题更加具体和可操作"
}
```

### expand_answers（答案扩展）
- 为答案添加更多细节和例子
- 提取关键要点
- 输出示例：
```json
{
  "expanded_answer": "评估领导力需要从多个维度进行...",
  "key_points": [
    "行为观察",
    "情境判断",
    "团队反馈"
  ]
}
```

### categorize_qa（主题分类）
- 按主题进行分类和标签化
- 输出示例：
```json
{
  "main_category": "招聘管理",
  "sub_category": "人才评估",
  "tags": ["领导力", "评估方法", "招聘流程"]
}
```

### generate_related（相关问题生成）
- 生成 3-5 个相关问题
- 输出示例：
```json
{
  "related_questions": [
    "领导力评估的具体指标有哪些？",
    "如何培训招聘人员的评估能力？",
    "领导力评估工具的选择标准是什么？"
  ]
}
```

## 注意事项

1. **依赖检查**: 确保 Talent 项目模块可以正常导入
2. **网络连接**: 确保能访问 Qwen API 服务
3. **内存使用**: 大量 QA 对处理时注意内存使用情况
4. **处理时间**: 不同处理类型耗时不同，扩展答案类型最耗时
5. **输出文件**: 程序会自动创建输出目录，无需手动创建

## 故障排除

### 常见问题

1. **ImportError**: 确保从正确的目录运行程序
   ```bash
   cd /path/to/Talent  # 项目根目录
   python qwen_processor/main.py
   ```

2. **连接失败**: 检查 Qwen API 配置
   ```bash
   # 测试连接
   curl -X POST http://192.168.32.11:7777/v1/chat/completions \
     -H "Content-Type: application/json" \
     -d '{"model": "your-model", "messages": [{"role": "user", "content": "Hello"}]}'
   ```

3. **内存不足**: 减少批处理大小
   ```bash
   QWEN_BATCH_SIZE=5 python qwen_processor/main.py
   ```

4. **处理超时**: 调整超时设置和减少并发数
   ```bash
   QWEN_MAX_WORKERS=2 python qwen_processor/main.py
   ```

## 日志输出

程序运行时会输出详细的日志信息，包括：
- 初始化状态
- 文件加载进度
- 处理进度
- 错误信息
- 统计结果

## 扩展开发

如需添加新的处理类型：

1. 在 `QwenProcessorConfig.SUPPORTED_PROCESSING_TYPES` 中添加类型
2. 在 `QwenQAProcessor._process_single_qa_pair()` 中添加分支
3. 实现对应的处理方法 `_process_{类型}()`
4. 更新 README 文档

## 版本信息

- **版本**: 1.0.0
- **更新日期**: 2025年1月14日
- **作者**: AI Assistant