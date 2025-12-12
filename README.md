# Whisper LoRA 训练脚本

本目录包含使用 PEFT 库的 LoRA 方法在 OpenAI Whisper-large-v2 模型上进行语音识别(ASR)任务微调训练的完整脚本。

## 功能特点

- 使用 LoRA (Low-Rank Adaptation) 进行高效微调
- 结合 int8 量化降低显存需求
- 支持完整数据集或抽样数据集训练
- 包含完整的训练和推理流程

## 文件说明

- `train_whisper_lora.py`: 主训练脚本，包含完整的训练流程

## 训练流程

脚本按照以下步骤执行：

1. **全局参数设置**: 配置模型路径、数据集、语言等参数
2. **数据准备**:
   - 下载数据集（Common Voice）
   - 预处理数据（降采样、移除不必要字段）
   - 数据抽样（演示需要）
   - 应用数据集处理（Dataset.map）
   - 自定义语音数据处理器
3. **模型准备**:
   - 加载和处理 int8 精度 Whisper-Large-v2 模型
   - LoRA Adapter 参数配置
   - 实例化 PEFT Model
4. **模型训练**:
   - 训练参数配置 Seq2SeqTrainingArguments
   - 实例化训练器 Seq2SeqTrainer
   - 训练模型
   - 保存模型
5. **模型推理**（可选）:
   - 使用 PeftModel 加载 LoRA 微调后 Whisper 模型
   - 使用 Pipeline API 部署微调后 Whisper 实现中文语音识别任务

## 使用方法

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

或者手动安装：

```bash
pip install transformers datasets peft accelerate bitsandbytes torch
```

**注意**: 如果遇到 `hf_transfer` 相关的错误，脚本会自动处理。你也可以手动安装 `hf_transfer` 以加速模型下载：

```bash
pip install hf_transfer
```

### 2. 运行训练脚本

```bash
python train_whisper_lora.py
```

### 3. 配置参数

在脚本中修改以下参数以适应你的需求：

- `model_name_or_path`: 模型路径（默认: "openai/whisper-large-v2"）
- `model_dir`: 模型保存目录（默认: "models/whisper-large-v2-asr-int8"）
- `language`: 语言（默认: "Chinese (China)"）
- `language_abbr`: 语言缩写（默认: "zh-CN"）
- `dataset_name`: 数据集名称（默认: "fsicoli/common_voice_15_0"）
- `batch_size`: 批次大小（默认: 64）
- `train_samples`: 训练样本数（默认: 640，用于演示）
- `val_samples`: 验证样本数（默认: 320，用于演示）
- `use_full_dataset`: 是否使用完整数据集（默认: False）

### 4. 使用完整数据集训练

将 `use_full_dataset` 设置为 `True` 以使用完整数据集：

```python
use_full_dataset = True
```

注意：完整数据集训练需要更多时间和显存。

## 模型推理

训练完成后，可以取消脚本末尾的推理代码注释来测试模型：

```python
test_audio_path = "../peft/data/audio/test_zh.flac"  # 根据实际路径调整
peft_model_inference, tokenizer_inference, feature_extractor_inference = load_peft_model_for_inference()
inference_with_pipeline(peft_model_inference, tokenizer_inference, feature_extractor_inference, test_audio_path)
```

## 注意事项

1. **显存要求**: 使用 int8 量化后，显存需求大幅降低，但仍需要足够的 GPU 显存
2. **训练时间**: 使用抽样数据（640 训练样本）在 NVIDIA T4 上大约需要 10-15 分钟
3. **数据集下载**: 首次运行需要下载数据集，可能需要一些时间
4. **模型保存**: 训练完成后，模型会保存到 `model_dir` 指定的目录

## LoRA 参数说明

```python
LoraConfig(
    r=4,  # LoRA的秩，影响LoRA矩阵的大小
    lora_alpha=64,  # LoRA适应的比例因子
    target_modules=["q_proj", "v_proj"],  # 应用LoRA的模块
    lora_dropout=0.05,  # LoRA模块的dropout率
    bias="none",  # bias使用方式
)
```

LoRA 缩放公式：
```
MatMul(B,A) * Scaling
Scaling = LoRA_Alpha / Rank
```

## 参考

- [PEFT 库文档](https://huggingface.co/docs/peft)
- [Whisper 模型文档](https://huggingface.co/docs/transformers/model_doc/whisper)
- [Common Voice 数据集](https://commonvoice.mozilla.org/)
