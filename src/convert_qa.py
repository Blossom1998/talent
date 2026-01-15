import os
import json
import re
import sys


def convert_txt_to_alpaca_zh(input_folder, output_file):
    """
    将指定文件夹下的所有TXT文件转换为单个Alpaca-ZH格式的JSON数组文件
    :param input_folder: 输入文件夹路径
    :param output_file: 输出文件路径（单个JSON文件）
    """
    # 检查输入文件夹是否存在
    if not os.path.isdir(input_folder):
        print(f"错误: 输入文件夹不存在 - {input_folder}")
        print("请确保输入文件夹路径正确")
        sys.exit(1)

    # 确保输出文件有.json后缀
    if not output_file.lower().endswith('.json'):
        output_file = os.path.splitext(output_file)[0] + '.json'

    # 创建输出目录（如果不存在）
    output_dir = os.path.dirname(output_file)
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir, exist_ok=True)

    # 收集所有问答对
    all_data = []

    # 遍历输入文件夹中的所有TXT文件
    for filename in os.listdir(input_folder):
        if filename.lower().endswith('.txt'):
            input_path = os.path.join(input_folder, filename)
            print(f"正在处理: {filename}")

            try:
                # 读取TXT文件
                with open(input_path, 'r', encoding='utf-8') as f:
                    text = f.read()
            except Exception as e:
                print(f"警告: 无法读取文件 {filename} - {str(e)}")
                continue

            # 按行分割并过滤空行
            lines = [line.strip() for line in text.splitlines() if line.strip()]

            current_question = None

            for line in lines:
                clean_line = line.strip("' ").strip()
                if clean_line.startswith('Q'):
                    # 提取用户问题
                    match = re.match(r'Q(\s*\d+)[：:](.*)', clean_line)
                    question = match.group(2).rstrip("？' ")
                    current_question = question
                elif clean_line.startswith('A') and current_question:
                    # 提取答案
                    answer = line.split(':', 1)[1].strip()
                    all_data.append({
                        "instruction": current_question,
                        "input": "",
                        "output": answer
                    })
                    current_question = None

    # 写入输出文件：作为 JSON 数组（而非 JSONL）
    try:
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(all_data, f, ensure_ascii=False, indent=2)
        print(f"\n转换完成！共处理 {len(all_data)} 个问答对")
        print(f"结果已保存至: {output_file}")
    except PermissionError:
        print(f"错误: 无法写入文件 - {output_file}")
        print("请检查以下事项:")
        print("1. 确保输出目录存在且可写")
        print("2. 以管理员权限运行脚本（如果需要）")
        print("3. 尝试将输出路径改为用户目录（如C:\\Users\\YourName\\output.json）")
        sys.exit(1)
    except Exception as e:
        print(f"写入文件时出错: {str(e)}")
        sys.exit(1)


if __name__ == "__main__":
    input_folder = "E:\\YanBoot\\YanBoot\\Talent\\output\\convertQAinput"
    output_file = "E:\\YanBoot\\YanBoot\\Talent\\output\\convertQAoutput"

    convert_txt_to_alpaca_zh(input_folder, output_file)