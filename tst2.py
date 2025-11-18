from transformers import AutoModelForCausalLM, AutoTokenizer
import torch
model_name = r"E:\LLM\models--Qwen--Qwen3-0.6B\snapshots\c1899de289a04d12100db370d81485cdf75e47ca"

tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    dtype="auto",
    device_map="auto"
)

sys_prompt = "你是一个乐于助人的助手"
query = "你是谁"
messages = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": query}
    ]
prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
# inputs: {'input_ids': tensor([[151644, 8948, ... ,77091, 198]]), 'attention_mask': tensor([[1, 1, ... ,1, 1]]
# type_inputs: <class 'transformers.tokenization_utils_base.BatchEncoding'>

past_key_values = None  # KV cache的注意力矩阵
generated = inputs["input_ids"]  # 取出生成部分
# print(generated) # tensor([[xxx, xxx, xxx]])

# 用于拼接完整生成
full_text = tokenizer.decode(generated[0], skip_special_tokens=False)
print(full_text)



for step in range(2048):  # 最多生成 N 步，每步生成一个新的token
    # 第一步input_ids=generated因为没有KV cache，后面每次只传入新生成的token，因为有KV cache的存在
    # 一步一步生成 token
    outputs = model(
        input_ids=generated,
        past_key_values=past_key_values,
        use_cache=True
    )
    # print(outputs.logits.shape)  # (batch_size, seq_len, vocab_size)  -> torch.Size([1, 22, 151936])
    """outputs:
    ==================================
    CausalLMOutputWithPast(
    loss=None,
    logits=tensor([...]), # logits.shape == (batch_size, seq_len, vocab_size)  -> torch.Size([1, 22, 151936])
    past_key_values=DynamicCache(layers=[...]),
    hidden_states=None,
    attentions=None 
    )
    ==================================
    1. 生成步骤没有标签，因此loss = None
    2. logits: 模型对每个token的预测分布，包括已经生成的token。只需要采样最后一行，才是next token的分布
    3. past_key_values: KV cache
    """

    logits = outputs.logits[:, -1, :] # logits.shape = torch.Size(batch_size=1, seq_len, vocab_size)
    # print(logits.shape)  (batch_size, vocab_size)  -> torch.Size([1, 151936])

    # 更新KV缓存
    past_key_values = outputs.past_key_values

    next_token = torch.argmax(logits, dim=-1).unsqueeze(0)
    print(next_token)   
    # dim=-1:最后一维
    # 模型下一轮生成期望输入是：[batch_size, seq_len]，因此要unsqueeze(0)
    generated = next_token # tensor([[]])

    decoded = tokenizer.decode(next_token[0])

    full_text += decoded

    


# print('='*20)
# for i in range(151620, 151661):
#     print(i)
#     print(tokenizer.decode(torch.tensor([i])))