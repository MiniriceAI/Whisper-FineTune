#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
PEFT 库 LoRA 实战 - OpenAI Whisper-large-v2

本脚本使用 LoRA 在 OpenAI Whisper-large-v2 模型上实现语音识别(ASR)任务的微调训练。
同时结合了 int8 量化进一步降低训练过程资源开销，同时保证了精度几乎不受影响。

训练流程：
1. 全局参数设置
2. 数据准备（下载数据集、预处理、抽样、应用数据集处理、自定义语音数据处理器）
3. 模型准备（加载 int8 精度模型、LoRA Adapter 参数配置、实例化 PEFT Model）
4. 模型训练（训练参数配置、实例化训练器、训练模型、保存模型）
5. 模型推理（使用 PeftModel 加载模型、使用 Pipeline API 部署）
"""

import os
import torch
from dataclasses import dataclass
from typing import Any, Dict, List, Union

from datasets import load_dataset, DatasetDict, Audio
from transformers import (
    AutoModelForSpeechSeq2Seq,
    AutoFeatureExtractor,
    AutoTokenizer,
    AutoProcessor,
    Seq2SeqTrainingArguments,
    Seq2SeqTrainer,
    AutomaticSpeechRecognitionPipeline,
)
from peft import (
    LoraConfig,
    get_peft_model,
    PeftConfig,
    PeftModel,
    prepare_model_for_kbit_training,
)

# 处理 hf_transfer 环境变量问题
# 如果 HF_HUB_ENABLE_HF_TRANSFER 被启用但 hf_transfer 包不可用，则禁用它
if os.environ.get("HF_HUB_ENABLE_HF_TRANSFER") == "1":
    try:
        import hf_transfer
    except ImportError:
        # hf_transfer 不可用，禁用快速下载
        os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "0"
        print("警告: HF_HUB_ENABLE_HF_TRANSFER 已启用但 hf_transfer 包不可用，已禁用快速下载")


# ============================================================================
# 1. 全局参数设置
# ============================================================================
model_name_or_path = "openai/whisper-large-v2"
model_dir = "models/whisperlargev2-asr-int8-full"

language = "Chinese (China)"
language_abbr = "zh-CN"
language_decode = "chinese"
task = "transcribe"

# 数据集配置：只使用 WenetSpeech
dataset_name = "TwinkStart/WenetSpeech"
batch_size = 4  # 小批次用于最小集冒烟

# 数据抽样参数（最小集测试）
train_samples = 32
val_samples = 16

# 是否使用完整数据集（False 表示使用抽样数据）
use_full_dataset = True


# ============================================================================
# 2. 数据准备
# ============================================================================

def download_dataset():
    """下载 WenetSpeech（仅 test_* 分割），合并并划分训练/验证"""
    print("=" * 80)
    print("步骤 1: 下载数据集 (WenetSpeech)")
    print("=" * 80)
    
    # 加载 test_net 与 test_meeting
    print(f"正在加载数据集: {dataset_name}...")
    print("加载 test_net 分割...")
    test_net = load_dataset(dataset_name, split="test_net", trust_remote_code=True)
    print(f"test_net 大小: {len(test_net)}")
    
    print("加载 test_meeting 分割...")
    test_meeting = load_dataset(dataset_name, split="test_meeting", trust_remote_code=True)
    print(f"test_meeting 大小: {len(test_meeting)}")
    
    # 合并并重新划分 80/20
    from datasets import concatenate_datasets
    combined_dataset = concatenate_datasets([test_net, test_meeting])
    print(f"合并后总大小: {len(combined_dataset)}")
    
    combined_dataset = combined_dataset.shuffle(seed=42)
    split_dataset = combined_dataset.train_test_split(test_size=0.2, seed=42)
    
    common_voice = DatasetDict({
        "train": split_dataset["train"],
        "validation": split_dataset["test"],
    })
    
    print(f"\n数据集分割完成:")
    print(f"训练集大小: {len(common_voice['train'])}")
    print(f"验证集大小: {len(common_voice['validation'])}")
    print(f"\n训练集第一个样本:")
    print(common_voice["train"][0])
    
    return common_voice


def preprocess_dataset(common_voice):
    """预处理数据集：移除不必要字段、降采样音频"""
    print("\n" + "=" * 80)
    print("步骤 2: 预处理数据集")
    print("=" * 80)
    
    # 兼容字段：将 text 重命名为 sentence
    def _normalize_columns(ds):
        cols = set(ds.column_names)
        if "text" in cols and "sentence" not in cols:
            ds = ds.rename_column("text", "sentence")
        return ds
    
    common_voice = common_voice.map(lambda batch: batch)  # 触发复制，便于后续重命名
    common_voice["train"] = _normalize_columns(common_voice["train"])
    common_voice["validation"] = _normalize_columns(common_voice["validation"])
    
    # 移除数据集中不必要的字段（只保留 audio 与 sentence）
    print("移除不必要的字段...")
    def _remove_columns(ds):
        keep_cols = {"audio", "sentence"}
        drop_cols = [c for c in ds.column_names if c not in keep_cols]
        return ds.remove_columns(drop_cols) if drop_cols else ds
    
    common_voice["train"] = _remove_columns(common_voice["train"])
    common_voice["validation"] = _remove_columns(common_voice["validation"])
    
    # 降采样音频数据：WenetSpeech 已是 16kHz，仍显式设置
    print("设置音频采样率为 16kHz...")
    common_voice = common_voice.cast_column("audio", Audio(sampling_rate=16000))
    
    print(f"预处理后的第一个样本: {common_voice['train'][0]}")
    
    return common_voice


def sample_dataset(common_voice):
    """数据抽样（演示需要）"""
    print("\n" + "=" * 80)
    print("步骤 3: 数据抽样（演示需要）")
    print("=" * 80)
    
    if use_full_dataset:
        print("使用完整数据集进行训练")
        return common_voice
    else:
        print(f"使用抽样数据: 训练集 {train_samples} 个样本, 验证集 {val_samples} 个样本")
        small_common_voice = DatasetDict()
        small_common_voice["train"] = common_voice["train"].shuffle(seed=16).select(range(train_samples))
        small_common_voice["validation"] = common_voice["validation"].shuffle(seed=16).select(range(val_samples))
        return small_common_voice


def prepare_dataset_function(batch, feature_extractor, tokenizer):
    """数据预处理函数：将音频转换为输入特征，将句子标记化为标签"""
    audio = batch["audio"]
    batch["input_features"] = feature_extractor(
        audio["array"], sampling_rate=audio["sampling_rate"]
    ).input_features[0]
    batch["labels"] = tokenizer(batch["sentence"]).input_ids
    return batch


def apply_dataset_processing(common_voice, feature_extractor, tokenizer):
    """应用数据集处理（Dataset.map）"""
    print("\n" + "=" * 80)
    print("步骤 4: 应用数据集处理")
    print("=" * 80)
    
    # 创建预处理函数（绑定 feature_extractor 和 tokenizer）
    def prepare_dataset(batch):
        return prepare_dataset_function(batch, feature_extractor, tokenizer)
    
    print("应用数据集处理（提取特征和标记化）...")
    tokenized_common_voice = common_voice.map(prepare_dataset)
    
    # 如果使用完整数据集，可以尝试开启多进程并行处理
    # tokenized_common_voice = common_voice.map(prepare_dataset, num_proc=8)
    
    print(f"处理后的数据集特征: {tokenized_common_voice}")
    
    return tokenized_common_voice


@dataclass
class DataCollatorSpeechSeq2SeqWithPadding:
    """自定义语音数据整理器"""
    processor: Any  # 处理器结合了特征提取器和分词器

    def __call__(self, features: List[Dict[str, Union[List[int], torch.Tensor]]]) -> Dict[str, torch.Tensor]:
        # 从特征列表中提取输入特征，并填充以使它们具有相同的形状
        input_features = [{"input_features": feature["input_features"]} for feature in features]
        batch = self.processor.feature_extractor.pad(input_features, return_tensors="pt")

        # 从特征列表中提取标签特征（文本令牌），并进行填充
        label_features = [{"input_ids": feature["labels"]} for feature in features]
        labels_batch = self.processor.tokenizer.pad(label_features, return_tensors="pt")

        # 使用-100替换标签中的填充区域，-100通常用于在损失计算中忽略填充令牌
        labels = labels_batch["input_ids"].masked_fill(labels_batch.attention_mask.ne(1), -100)

        # 如果批次中的所有序列都以句子开始令牌开头，则移除它
        if (labels[:, 0] == self.processor.tokenizer.bos_token_id).all().cpu().item():
            labels = labels[:, 1:]

        # 将处理过的标签添加到批次中
        batch["labels"] = labels

        return batch  # 返回最终的批次，准备好进行训练或评估


# ============================================================================
# 3. 模型准备
# ============================================================================

def load_model():
    """加载预训练模型（int8 精度）"""
    print("\n" + "=" * 80)
    print("步骤 5: 加载预训练模型（int8 精度）")
    print("=" * 80)
    
    print(f"正在加载模型: {model_name_or_path}")
    model = AutoModelForSpeechSeq2Seq.from_pretrained(
        model_name_or_path, load_in_8bit=True, device_map="auto"
    )
    
    # 设置模型配置
    model.config.forced_decoder_ids = None
    model.config.suppress_tokens = []
    
    print("模型加载完成")
    
    return model


def prepare_model_for_training(model):
    """PEFT 微调前的模型处理"""
    print("\n" + "=" * 80)
    print("步骤 6: PEFT 微调前的模型处理")
    print("=" * 80)
    
    print("准备模型用于 int8 训练...")
    model = prepare_model_for_kbit_training(model)
    
    print("模型处理完成")
    
    return model


def setup_lora_config():
    """LoRA Adapter 配置"""
    print("\n" + "=" * 80)
    print("步骤 7: LoRA Adapter 配置")
    print("=" * 80)
    
    config = LoraConfig(
        r=4,  # LoRA的秩，影响LoRA矩阵的大小
        lora_alpha=64,  # LoRA适应的比例因子
        # 指定将LoRA应用到的模型模块，通常是attention和全连接层的投影
        target_modules=["q_proj", "v_proj"],
        lora_dropout=0.05,  # 在LoRA模块中使用的dropout率
        bias="none",  # 设置bias的使用方式，这里没有使用bias
    )
    
    print(f"LoRA 配置: r={config.r}, lora_alpha={config.lora_alpha}, "
          f"target_modules={config.target_modules}, lora_dropout={config.lora_dropout}")
    
    return config


def create_peft_model(model, config):
    """使用 get_peft_model 函数和给定的配置来获取一个 PEFT 模型"""
    print("\n" + "=" * 80)
    print("步骤 8: 实例化 PEFT Model")
    print("=" * 80)
    
    peft_model = get_peft_model(model, config)
    
    # 打印 LoRA 微调训练的模型参数
    peft_model.print_trainable_parameters()
    
    return peft_model


# ============================================================================
# 4. 模型训练
# ============================================================================

def setup_training_args():
    """训练参数配置"""
    print("\n" + "=" * 80)
    print("步骤 9: 训练参数配置")
    print("=" * 80)
    
    training_args = Seq2SeqTrainingArguments(
        output_dir=model_dir,  # 指定模型输出和保存的目录
        per_device_train_batch_size=batch_size,  # 每个设备上的训练批量大小
        learning_rate=1e-3,  # 学习率
        num_train_epochs=1,  # 训练的总轮数
        evaluation_strategy="epoch",  # 设置评估策略，这里是在每个epoch结束时进行评估
        # warmup_steps=50,  # 在训练初期增加学习率的步数，有助于稳定训练
        # fp16=True,  # 启用混合精度训练，可以提高训练速度，同时减少内存使用
        per_device_eval_batch_size=batch_size,  # 每个设备上的评估批量大小
        generation_max_length=128,  # 生成任务的最大长度
        logging_steps=10,  # 指定日志记录的步骤，用于跟踪训练进度
        remove_unused_columns=False,  # 是否删除不使用的列，以减少数据处理开销
        label_names=["labels"],  # 指定标签列的名称，用于训练过程中
        # evaluation_strategy="steps",
        # eval_steps=25,
    )
    
    print(f"训练参数配置完成: output_dir={model_dir}, batch_size={batch_size}, "
          f"learning_rate={training_args.learning_rate}, num_train_epochs={training_args.num_train_epochs}")
    
    return training_args


def train_model(peft_model, tokenized_common_voice, processor, training_args):
    """训练模型"""
    print("\n" + "=" * 80)
    print("步骤 10: 训练模型")
    print("=" * 80)
    
    # 创建数据整理器
    data_collator = DataCollatorSpeechSeq2SeqWithPadding(processor=processor)
    
    # 实例化训练器
    print("实例化 Seq2SeqTrainer...")
    trainer = Seq2SeqTrainer(
        args=training_args,
        model=peft_model,
        train_dataset=tokenized_common_voice["train"],
        eval_dataset=tokenized_common_voice["validation"],
        data_collator=data_collator,
        tokenizer=processor.feature_extractor,
    )
    
    peft_model.config.use_cache = False
    
    # 开始训练
    print("开始训练...")
    trainer.train()
    
    # 保存模型
    print(f"\n保存模型到: {model_dir}")
    trainer.save_model(model_dir)
    
    print("训练完成！")
    
    return trainer


# ============================================================================
# 5. 模型推理
# ============================================================================

def load_peft_model_for_inference():
    """使用 PeftModel 加载 LoRA 微调后 Whisper 模型"""
    print("\n" + "=" * 80)
    print("步骤 11: 加载微调后的模型（用于推理）")
    print("=" * 80)
    
    # 加载 PEFT 配置
    peft_config = PeftConfig.from_pretrained(model_dir)
    
    # 加载基础模型
    print(f"加载基础模型: {peft_config.base_model_name_or_path}")
    base_model = AutoModelForSpeechSeq2Seq.from_pretrained(
        peft_config.base_model_name_or_path, load_in_8bit=True, device_map="auto"
    )
    
    # 加载 PEFT 模型
    print(f"加载 PEFT 模型: {model_dir}")
    peft_model = PeftModel.from_pretrained(base_model, model_dir)
    
    # 加载 tokenizer 和 processor
    tokenizer = AutoTokenizer.from_pretrained(
        peft_config.base_model_name_or_path, language=language, task=task
    )
    processor = AutoProcessor.from_pretrained(
        peft_config.base_model_name_or_path, language=language, task=task
    )
    feature_extractor = processor.feature_extractor
    
    print("模型加载完成")
    
    return peft_model, tokenizer, feature_extractor


def inference_with_pipeline(peft_model, tokenizer, feature_extractor, test_audio_path):
    """使用 Pipeline API 部署微调后 Whisper 实现中文语音识别任务"""
    print("\n" + "=" * 80)
    print("步骤 12: 使用 Pipeline API 进行推理")
    print("=" * 80)
    
    if not os.path.exists(test_audio_path):
        print(f"警告: 测试音频文件不存在: {test_audio_path}")
        print("跳过推理步骤")
        return None
    
    # 创建 Pipeline
    print("创建 AutomaticSpeechRecognitionPipeline...")
    pipeline = AutomaticSpeechRecognitionPipeline(
        model=peft_model, tokenizer=tokenizer, feature_extractor=feature_extractor
    )
    
    # 进行推理
    print(f"对音频文件进行推理: {test_audio_path}")
    with torch.cuda.amp.autocast():
        result = pipeline(test_audio_path, max_new_tokens=255)
    
    text = result["text"]
    print(f"识别结果: {text}")
    
    return text


# ============================================================================
# 主函数
# ============================================================================

def main():
    """主函数：执行完整的训练流程"""
    print("=" * 80)
    print("PEFT 库 LoRA 实战 - OpenAI Whisper-large-v2")
    print("=" * 80)
    
    # 1. 加载特征提取器、分词器和处理器
    print("\n加载特征提取器、分词器和处理器...")
    feature_extractor = AutoFeatureExtractor.from_pretrained(model_name_or_path)
    tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, language=language, task=task)
    processor = AutoProcessor.from_pretrained(model_name_or_path, language=language, task=task)
    
    # 2. 数据准备
    common_voice = download_dataset()
    common_voice = preprocess_dataset(common_voice)
    common_voice = sample_dataset(common_voice)
    tokenized_common_voice = apply_dataset_processing(common_voice, feature_extractor, tokenizer)
    
    # 3. 模型准备
    model = load_model()
    model = prepare_model_for_training(model)
    lora_config = setup_lora_config()
    peft_model = create_peft_model(model, lora_config)
    
    # 4. 模型训练
    training_args = setup_training_args()
    trainer = train_model(peft_model, tokenized_common_voice, processor, training_args)
    
    # 5. 模型推理（可选）
    # 如果需要推理，取消下面的注释
    # test_audio_path = "../peft/data/audio/test_zh.flac"  # 根据实际路径调整
    # peft_model_inference, tokenizer_inference, feature_extractor_inference = load_peft_model_for_inference()
    # inference_with_pipeline(peft_model_inference, tokenizer_inference, feature_extractor_inference, test_audio_path)
    
    print("\n" + "=" * 80)
    print("所有步骤完成！")
    print("=" * 80)


if __name__ == "__main__":
    main()
