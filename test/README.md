# 模型验证脚本

## 概述

`validate_model.py` 用于验证 LoRA 微调后的 Whisper 模型是否可以用于推理。

## 功能

验证脚本会执行以下检查：

1. **文件存在性检查** - 验证必要的模型文件是否存在
2. **PEFT 配置加载** - 验证适配器配置是否正确
3. **基础模型加载** - 验证能否加载基础 Whisper 模型
4. **PEFT 适配器加载** - 验证能否加载 LoRA 适配器
5. **处理器加载** - 验证能否加载特征提取器和分词器
6. **推理测试** - 执行实际的推理测试，验证模型能否正常工作

## 使用方法

### 基本用法

```bash
# 激活环境（根据你的 conda 安装路径调整）
source <conda_path>/bin/activate
conda activate whisper

# 运行验证（自动生成输出文件名）
python test/validate_model.py <模型目录>

# 指定输出文件
python test/validate_model.py <模型目录> <输出文件路径>
```

### 示例

```bash
# 验证 checkpoint-4000（使用相对路径）
python test/validate_model.py ../FineTunedModels/whisperlargev2-asr-int8-full/checkpoint-4000

# 验证并指定输出文件
python test/validate_model.py \
    ../FineTunedModels/whisperlargev2-asr-int8-full/checkpoint-4000 \
    test/results/validation_checkpoint-4000.json

# 或者使用绝对路径（根据实际情况调整）
python test/validate_model.py /path/to/your/model/checkpoint-4000
```

## 输出文件

验证脚本会生成两个文件：

1. **JSON 格式** (`*.json`) - 机器可读的详细验证结果
2. **文本格式** (`*.txt`) - 人类可读的验证报告

### 输出文件位置

- 如果指定了输出文件路径，使用指定路径
- 如果未指定，自动生成到 `test/results/` 目录

## 验证结果说明

### 总体状态

- `PASSED` - 所有检查通过，模型可以用于推理
- `FAILED` - 至少一项检查失败，模型可能无法正常使用

### 检查项状态

每个检查项的状态：
- `PASS` - 检查通过
- `FAIL` - 检查失败（会包含错误信息）

## 验证结果示例

```
================================================================================
模型验证结果
================================================================================

验证时间: 2025-12-12T17:50:11.238949
模型目录: ../FineTunedModels/whisperlargev2-asr-int8-full/checkpoint-4000
总体状态: PASSED

验证检查项:
--------------------------------------------------------------------------------
- PEFT 配置加载成功
- 基础模型加载成功
- PEFT 适配器加载成功
- 处理器和分词器加载成功
- 推理测试成功
- 所有验证检查通过，模型可以用于推理
================================================================================
```

## 注意事项

1. 确保已安装所有依赖（transformers, peft, torch 等）
2. 需要 GPU 支持（CUDA）
3. 验证过程会加载模型到 GPU，需要足够的显存
4. 推理测试使用静音音频，输出结果可能不准确，主要用于验证模型能否正常运行

## 退出码

- `0` - 验证通过
- `1` - 验证失败或参数错误

