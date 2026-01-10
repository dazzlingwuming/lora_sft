from datasets import load_dataset

def convert_to_qwen_format(examples):
    '''
    原始数据格式：
            {
        "conversation_id": 501, "category": "dialogue", "conversation":
        [{"human": "高氟铍矿石在熔炼过程中配入氢氧化铝来脱除其中的氟.结果表明,在配入5％Na2CO3、9.3％Al(OH)3、1400～1500℃熔炼20 min的情况下,BeO回收率达到96％以上,
        脱氟效果良好(铍玻璃F/BeO能控制在15％以内).为高氟铍矿石的工业应用探索出新的冶炼途径.\n找出上文中的关键词",
        "assistant": "高氟铍矿;配料;熔炼;回收率;脱氟率"}],
         "dataset": "psychology"
         }
    目标数据格式：
            {
            "conversations":
            [
                {
                    "role": "user",
                    "content": "What is the capital of France?"
                },
                {
                    "role": "assistant",
                    "content": "The capital of France is Paris."
                },
                {
                    "role": "user",
                    "content": "Can you tell me more about Paris?"
                },
                {
                    "role": "assistant",
                    "content": "Paris is the largest city and the capital of France. It is known for its art, culture, and history..."
                }
            ]
        }
    :param examples:
    :return:
    '''
    conversations = []
    # 遍历每个对话样本,注意开启batch时，会自动套一层list
    for conv_list in examples["conversation"]:
        # 重建符合Qwen3标准的消息结构
        for conv in conv_list:#因为开启了batched，所以这里是一个列表，所以还需要再遍历一次得到具体的对话
            conversations.append([
                {"role": "user", "content": conv['human'].strip()},
                {"role": "assistant", "content": conv['assistant'].strip()}
            ])

    return {"conversations": conversations}

def tokenize_function(examples , tokenizer):
    '''
                {
            "conversations":
            [
                {
                    "role": "user",
                    "content": "What is the capital of France?"
                },
                {
                    "role": "assistant",
                    "content": "The capital of France is Paris."
                },
                {
                    "role": "user",
                    "content": "Can you tell me more about Paris?"
                },
                {
                    "role": "assistant",
                    "content": "Paris is the largest city and the capital of France. It is known for its art, culture, and history..."
                }
            ]
        }
    :param examples:
    :return:
    '''
    for conv in examples["conversation"]:
        tokenize_text = []
        tokenize_text.append(
        tokenizer.apply_chat_template(
        conv,
        tokenize=False,         # 训练时部分词，true返回的是张量
        add_generate_prompt=False,# 训练期间要关闭，如果是推理则设为True,作用是添加模型生成标识
        ))


if __name__ == '__main__':

    #导入词典
    local_model_path = 'Qwen3-8B-unsloth-bnb-4bit'

    _, tokenizer = FastLanguageModel.from_pretrained(
        model_name=local_model_path,
        max_seq_length=2048,  # 支持32K+长上下文
        device_map="auto",
        dtype=None,  # 自动选择最优精度
        load_in_4bit=True,  # 4bit量化节省70%显存
        load_in_8bit=False,
        full_finetuning=False
    )

    data_files = "data/keywords_data_train.jsonl"
    dataset = load_dataset("json", data_files=data_files,split="train")
    # 格式化数据为 Chatgpt 格式
    # dataset= dataset.select(range(10))
    dataset = dataset.map(
        convert_to_qwen_format,
        batched=True,
        remove_columns=dataset.column_names # 移除原有列
    )
    # print(dataset[0])
    # dataset.to_json("data/keywords_data_sharegpt.json",force_ascii=False)
    # 对数据进行tokenize
    dataset = dataset.map(
        tokenize_function,
        batched=True,
        remove_columns=dataset.column_names # 移除原有列
    )
    print(dataset[0])
    dataset.to_json("data/keywords_data_sharegpt_tokenized.json",force_ascii=False)
