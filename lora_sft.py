from unsloth import FastLanguageModel
from unsloth.chat_templates import standardize_sharegpt
import torch
import pandas as pd
from datasets import load_dataset,Dataset
from trl import SFTTrainer, SFTConfig


# ==================== 1、加载模型与分词器（自动优化）===================
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name = "/root/autodl-tmp/pretrained/unsloth/Qwen3-8B-unsloth-bnb-4bit",   # 支持模型ID或本地路径
    max_seq_length = 2048,              # 支持32K+长上下文,是包括了用户输入和模型输出的总长度
    device_map = "auto",
    dtype = torch.float16,              # 自动选择最优精度
    load_in_4bit = True,                # 4bit量化节省70%显存，模型必须是经过4bit量化的，不然会报错
    load_in_8bit = False,
    full_finetuning = False
)
# =============== 添加 Lora Adapter ================
model = FastLanguageModel.get_peft_model(
    model,# 传入模型
    r = 16,           # 这是秩的大小，这个数值是大于0的任意数值，建议8，16，32，64，128，越大模型能力越强，但也越占显存
    target_modules = ["q_proj", "k_proj", "v_proj", "o_proj",
                      "gate_proj", "up_proj", "down_proj",],# 需要添加lora的模块名称列表，也就是模型中哪些些线性层需要添加lora
    #如q_proj是注意力中的q矩阵的线性层，k_proj是k矩阵的线性层，v_proj是v矩阵的线性层，o_proj是注意力输出的线性层，gate_proj是ffn中的门控线性层，up_proj是ffn中的上采样线性层，down_proj是ffn中的下采样线性层
    lora_alpha = 32,  # 这个是lora的缩放系数，建议设置为rank或者rank的2倍
    lora_dropout = 0, # 这个是lora的dropout比例，支持任意数值，但设置为0是最优的
    bias = "none",    # 这个是lora的偏置项设置，支持任意选项，但设置为"none"是最优的
    # [NEW] "unsloth" uses 30% less VRAM, fits 2x larger batch sizes!
    use_gradient_checkpointing = "unsloth", # 这个是梯度检查点设置，支持True或"unsloth"，用于非常长的上下文，通过不保存部分前向激活来节省显存，在反向传播时重新计算这些激活以减小内存占用。
    random_state = 3407,# 随机种子，设置一个固定的数值可以保证每次运行结果一致
    use_rslora = False,   # 这个是是否使用rank stabilized LoRA，默认为False
    loftq_config = None,  # 这个是LoftQ配置，默认为None，作用是用于LoftQ量化
)

# ===================== 3.使用trl库的训练器 ====================
trainer = SFTTrainer(
    model = model,
    # processing_class = tokenizer,
    tokenizer = tokenizer,
    train_dataset =load_dataset(data_dir="data/train/keywords_data_sharegpt_tokenized.jsonl", split="train"),
    eval_dataset = None, # Can set up evaluation!
    args = SFTConfig(
        dataset_text_field = "text",# 数据集中用于训练的文本字段名称
        per_device_train_batch_size = 2,# 每个设备上的训练批次大小
        gradient_accumulation_steps = 4, # 梯度累积步数，用于模拟更大的批次大小
        warmup_steps = 5,# 预热步数，在训练开始时逐渐增加学习率
        num_train_epochs = 1, # 训练的总轮数
        # max_steps = 30,
        learning_rate = 2e-4, # Reduce to 2e-5 for long training runs
        logging_steps = 1,# 日志记录步数间隔
        optim = "adamw_8bit",# 优化器类型
        weight_decay = 0.01,# 权重衰减系数，这里是对于AdamW优化器的正则化，与adam优化器不同，
        lr_scheduler_type = "linear",# 学习率调度器类型
        seed = 3407,# 随机种子，设置一个固定的数值可以保证每次运行结果一致
        report_to = "none", # 禁用自动报告
    ),
)
# 开始训练
trainer_stats = trainer.train()

# =========================4.保存模型=========================

trainer.model.save_pretrained("models/qwen3-8b-lora-keywords-sft")# 保存模型到指定路径
tokenizer.save_pretrained("models/qwen3-8b-lora-keywords-sft")