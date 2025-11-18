from transformers import AutoModelForCausalLM, AutoTokenizer
import torch
model_name = r"E:\LLM\models--Qwen--Qwen3-0.6B\snapshots\c1899de289a04d12100db370d81485cdf75e47ca"

tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype="auto",
    device_map="auto"
)
'''
prompt = "你可以调用搜索引擎工具，判断是否需要调用，如果有的话，要在回答里写<tools>"
messages = [
    {"role": "user", "content": prompt}
]
text = tokenizer.apply_chat_template(
    messages,
    tokenize=False,
    add_generation_prompt=True,
    enable_thinking=False # Switches between thinking and non-thinking modes. Default is True.
)
model_inputs = tokenizer([text], return_tensors="pt").to(model.device)

# conduct text completion
generated_ids = model.generate(
    **model_inputs,
    max_new_tokens=32768
)
output_ids = generated_ids[0][len(model_inputs.input_ids[0]):].tolist() 

# parsing thinking content
try:
    # rindex finding 151668 (</think>)
    index = len(output_ids) - output_ids[::-1].index(151668)
except ValueError:
    index = 0

thinking_content = tokenizer.decode(output_ids[:index], skip_special_tokens=True).strip("\n")
content = tokenizer.decode(output_ids[index:], skip_special_tokens=True).strip("\n")

print("thinking content:", thinking_content)
print("content:", content)
'''

def my_tool():
    pass

def search_agent(query):
    messages = [
        # {"role": "system", "content": prompt},
        {"role": "user", "content": query}
    ]

    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)  # 用来把 messages 这个“结构化对话”转换成模型实际需要的纯文本 prompt。
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    generated = inputs["input_ids"]
    past_key_values = None

    tool_triggered = False
    tool_expr = ""

    # 用于拼接完整生成
    full_text = tokenizer.decode(generated[0], skip_special_tokens=False)

    for step in range(2048):  # 最多生成 N 步
        # 一步一步生成 token
        outputs = model(
            input_ids=generated,
            past_key_values=past_key_values,
            use_cache=True
        )

        logits = outputs.logits[:, -1, :]
        past_key_values = outputs.past_key_values

        next_token = torch.argmax(logits, dim=-1).unsqueeze(0)
        generated = next_token

        decoded = tokenizer.decode(next_token[0])

        full_text += decoded

        # ----------------------------
        # 关键：检测工具触发词
        # ----------------------------
        if "调用计算器" in full_text or "<tool>" in full_text:
            print("\n[发现工具调用信号！中断生成]\n")
            tool_triggered = True

            # 模拟抽取表达式
            # 假设 LLM 会输出： <tool>123+456</tool>
            if "<tool>" in full_text and "</tool>" in full_text:
                tool_expr = full_text.split("<tool>")[1].split("</tool>")[0]

            break

    # ----------------------------
    # 没触发工具，正常返回
    # ----------------------------
    if not tool_triggered:
        return full_text

    # ----------------------------
    # 工具调用阶段
    # ----------------------------
    print("工具调用表达式:", tool_expr)
    tool_result = my_tool(tool_expr)
    print("工具结果:", tool_result)

    # ----------------------------
    # 再构造新 prompt，让模型继续生成
    # ----------------------------
    new_messages = [
        {"role": "user", "content": query},
        {"role": "assistant", "content": full_text},
        {"role": "tool", "content": tool_result},
        {"role": "assistant", "content": "继续回答："}
    ]

    new_prompt = tokenizer.apply_chat_template(new_messages, tokenize=False)
    new_inputs = tokenizer(new_prompt, return_tensors="pt").to(model.device)

    final_output = model.generate(new_inputs["input_ids"], max_new_tokens=256)
    ans = tokenizer.decode(final_output[0], skip_special_tokens=True)

    return ans