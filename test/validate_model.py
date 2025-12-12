#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
微调模型验证脚本

验证 LoRA 微调后的 Whisper 模型是否可以用于推理。
包括：配置检查、模型加载、处理器加载、推理测试等。
"""

import os
import sys
import json
import torch
import numpy as np
from datetime import datetime
from pathlib import Path

from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, AutoTokenizer
from peft import PeftConfig, PeftModel


def validate_model(model_dir, output_file=None):
    """
    验证微调模型
    
    Args:
        model_dir: 模型目录路径（包含 adapter_config.json 的目录）
        output_file: 验证结果输出文件路径（可选）
    
    Returns:
        dict: 验证结果字典
    """
    results = {
        "model_dir": model_dir,
        "validation_time": datetime.now().isoformat(),
        "checks": {},
        "overall_status": "FAILED",
        "summary": []
    }
    
    print("=" * 80)
    print("微调模型验证脚本")
    print("=" * 80)
    print(f"模型目录: {model_dir}\n")
    
    # 检查 1: 验证文件存在性
    print("=" * 80)
    print("验证微调模型 - 检查 1: 验证文件存在性")
    print("=" * 80)
    
    required_files = [
        "adapter_config.json",
        "adapter_model.safetensors"
    ]
    
    missing_files = []
    for file in required_files:
        file_path = os.path.join(model_dir, file)
        if os.path.exists(file_path):
            size = os.path.getsize(file_path) / (1024 * 1024)  # MB
            print(f"✓ {file} 存在 ({size:.2f} MB)")
            results["checks"][f"file_{file}"] = {
                "status": "PASS",
                "size_mb": size
            }
        else:
            print(f"✗ {file} 不存在")
            missing_files.append(file)
            results["checks"][f"file_{file}"] = {
                "status": "FAIL",
                "error": "File not found"
            }
    
    if missing_files:
        results["summary"].append(f"缺少必要文件: {', '.join(missing_files)}")
        print(f"\n✗ 验证失败：缺少必要文件")
        return results
    
    # 检查 2: 加载 PEFT 配置
    print("\n" + "=" * 80)
    print("验证微调模型 - 检查 2: 加载 PEFT 配置")
    print("=" * 80)
    
    try:
        peft_config = PeftConfig.from_pretrained(model_dir)
        print(f"✓ PEFT 配置加载成功")
        print(f"  - Base model: {peft_config.base_model_name_or_path}")
        print(f"  - Task type: {peft_config.task_type}")
        print(f"  - LoRA config: r={peft_config.r}, alpha={peft_config.lora_alpha}")
        print(f"  - Target modules: {peft_config.target_modules}")
        
        results["checks"]["peft_config"] = {
            "status": "PASS",
            "base_model": peft_config.base_model_name_or_path,
            "task_type": str(peft_config.task_type),
            "lora_r": peft_config.r,
            "lora_alpha": peft_config.lora_alpha,
            "target_modules": list(peft_config.target_modules) if isinstance(peft_config.target_modules, set) else peft_config.target_modules
        }
        results["summary"].append("PEFT 配置加载成功")
    except Exception as e:
        print(f"✗ PEFT 配置加载失败: {e}")
        results["checks"]["peft_config"] = {
            "status": "FAIL",
            "error": str(e)
        }
        results["summary"].append(f"PEFT 配置加载失败: {e}")
        return results
    
    # 检查 3: 加载基础模型
    print("\n" + "=" * 80)
    print("验证微调模型 - 检查 3: 加载基础模型")
    print("=" * 80)
    
    try:
        base_model = AutoModelForSpeechSeq2Seq.from_pretrained(
            peft_config.base_model_name_or_path,
            load_in_8bit=True,
            device_map="auto"
        )
        device = next(base_model.parameters()).device
        param_count = sum(p.numel() for p in base_model.parameters())
        print(f"✓ 基础模型加载成功")
        print(f"  - 模型设备: {device}")
        print(f"  - 参数量: {param_count:,}")
        
        results["checks"]["base_model"] = {
            "status": "PASS",
            "device": str(device),
            "param_count": param_count
        }
        results["summary"].append("基础模型加载成功")
    except Exception as e:
        print(f"✗ 基础模型加载失败: {e}")
        results["checks"]["base_model"] = {
            "status": "FAIL",
            "error": str(e)
        }
        results["summary"].append(f"基础模型加载失败: {e}")
        return results
    
    # 检查 4: 加载 PEFT 适配器
    print("\n" + "=" * 80)
    print("验证微调模型 - 检查 4: 加载 PEFT 适配器")
    print("=" * 80)
    
    try:
        peft_model = PeftModel.from_pretrained(base_model, model_dir)
        device = next(peft_model.parameters()).device
        trainable_params = sum(p.numel() for p in peft_model.parameters() if p.requires_grad)
        print(f"✓ PEFT 模型加载成功")
        print(f"  - 模型设备: {device}")
        print(f"  - 可训练参数: {trainable_params:,}")
        
        results["checks"]["peft_model"] = {
            "status": "PASS",
            "device": str(device),
            "trainable_params": trainable_params
        }
        results["summary"].append("PEFT 适配器加载成功")
    except Exception as e:
        print(f"✗ PEFT 模型加载失败: {e}")
        import traceback
        traceback.print_exc()
        results["checks"]["peft_model"] = {
            "status": "FAIL",
            "error": str(e)
        }
        results["summary"].append(f"PEFT 适配器加载失败: {e}")
        return results
    
    # 检查 5: 加载处理器和分词器
    print("\n" + "=" * 80)
    print("验证微调模型 - 检查 5: 加载处理器和分词器")
    print("=" * 80)
    
    try:
        processor = AutoProcessor.from_pretrained(
            peft_config.base_model_name_or_path,
            language="Chinese (China)",
            task="transcribe"
        )
        tokenizer = AutoTokenizer.from_pretrained(
            peft_config.base_model_name_or_path,
            language="Chinese (China)",
            task="transcribe"
        )
        vocab_size = len(tokenizer)
        print(f"✓ 处理器和分词器加载成功")
        print(f"  - 词汇表大小: {vocab_size:,} tokens")
        
        results["checks"]["processor"] = {
            "status": "PASS",
            "vocab_size": vocab_size
        }
        results["summary"].append("处理器和分词器加载成功")
    except Exception as e:
        print(f"✗ 处理器加载失败: {e}")
        results["checks"]["processor"] = {
            "status": "FAIL",
            "error": str(e)
        }
        results["summary"].append(f"处理器加载失败: {e}")
        return results
    
    # 检查 6: 推理测试
    print("\n" + "=" * 80)
    print("验证微调模型 - 检查 6: 推理测试")
    print("=" * 80)
    
    try:
        # 创建测试音频（1秒的静音，16kHz采样率）
        print("创建测试音频...")
        test_audio = np.zeros(16000, dtype=np.float32)  # 1秒静音，16kHz
        
        # 提取特征
        print("提取音频特征...")
        inputs = processor(test_audio, sampling_rate=16000, return_tensors="pt")
        input_features = inputs.input_features.to(peft_model.device)
        
        # 设置模型为评估模式
        peft_model.eval()
        
        # 进行推理
        print("执行推理...")
        with torch.no_grad():
            with torch.cuda.amp.autocast():
                generated_ids = peft_model.generate(
                    input_features=input_features,
                    max_new_tokens=50,
                    language="zh",
                    task="transcribe"
                )
        
        # 解码结果
        print("解码结果...")
        transcription = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
        
        print(f"\n✓ 推理测试成功！")
        print(f"  输入: 1秒静音音频")
        print(f"  输出: \"{transcription}\"")
        print(f"  模型设备: {device}")
        print(f"  输入特征形状: {input_features.shape}")
        
        results["checks"]["inference"] = {
            "status": "PASS",
            "test_input": "1秒静音音频 (16kHz)",
            "test_output": transcription,
            "input_shape": list(input_features.shape)
        }
        results["summary"].append("推理测试成功")
    except Exception as e:
        print(f"✗ 推理测试失败: {e}")
        import traceback
        traceback.print_exc()
        results["checks"]["inference"] = {
            "status": "FAIL",
            "error": str(e)
        }
        results["summary"].append(f"推理测试失败: {e}")
        return results
    
    # 所有检查通过
    results["overall_status"] = "PASSED"
    results["summary"].append("所有验证检查通过，模型可以用于推理")
    
    print("\n" + "=" * 80)
    print("✓✓✓ 模型验证通过！可以用于推理 ✓✓✓")
    print("=" * 80)
    
    # 保存结果
    if output_file:
        save_results(results, output_file)
    
    return results


def save_results(results, output_file):
    """保存验证结果到文件"""
    output_path = Path(output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    # 保存 JSON 格式
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    
    # 同时保存人类可读的文本格式
    txt_file = output_file.replace('.json', '.txt')
    with open(txt_file, 'w', encoding='utf-8') as f:
        f.write("=" * 80 + "\n")
        f.write("模型验证结果\n")
        f.write("=" * 80 + "\n\n")
        f.write(f"验证时间: {results['validation_time']}\n")
        f.write(f"模型目录: {results['model_dir']}\n")
        f.write(f"总体状态: {results['overall_status']}\n\n")
        
        f.write("验证检查项:\n")
        f.write("-" * 80 + "\n")
        for check_name, check_result in results['checks'].items():
            status = check_result.get('status', 'UNKNOWN')
            f.write(f"\n{check_name}:\n")
            f.write(f"  状态: {status}\n")
            for key, value in check_result.items():
                if key != 'status':
                    f.write(f"  {key}: {value}\n")
        
        f.write("\n" + "=" * 80 + "\n")
        f.write("验证摘要:\n")
        f.write("-" * 80 + "\n")
        for item in results['summary']:
            f.write(f"  - {item}\n")
        f.write("=" * 80 + "\n")
    
    print(f"\n验证结果已保存到:")
    print(f"  - JSON: {output_file}")
    print(f"  - 文本: {txt_file}")


def main():
    """主函数"""
    if len(sys.argv) < 2:
        print("用法: python validate_model.py <model_dir> [output_file]")
        print("示例: python validate_model.py /path/to/checkpoint-4000")
        print("示例: python validate_model.py /path/to/checkpoint-4000 results/validation.json")
        sys.exit(1)
    
    model_dir = sys.argv[1]
    
    if not os.path.exists(model_dir):
        print(f"错误: 模型目录不存在: {model_dir}")
        sys.exit(1)
    
    # 默认输出文件
    if len(sys.argv) >= 3:
        output_file = sys.argv[2]
    else:
        # 自动生成输出文件名
        model_name = os.path.basename(model_dir.rstrip('/'))
        output_dir = os.path.join(os.path.dirname(__file__), "results")
        os.makedirs(output_dir, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_file = os.path.join(output_dir, f"validation_{model_name}_{timestamp}.json")
    
    # 执行验证
    results = validate_model(model_dir, output_file)
    
    # 返回状态码
    sys.exit(0 if results["overall_status"] == "PASSED" else 1)


if __name__ == "__main__":
    main()

