import os
import torch
from fastapi import FastAPI
from pydantic import BaseModel
from transformers import AutoTokenizer, AutoModelForCausalLM

# ✅ run 阶段禁止联网：强制离线模式
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"

# 这个路径必须和 download_model.py 里的 TARGET_DIR 一致
MODEL_DIR = "/app/local-model/merged_16bit"

app = FastAPI()

class PredictRequest(BaseModel):
    prompt: str

# 全局变量，懒加载
tokenizer = None
model = None

def load_model():
    global tokenizer, model
    if tokenizer is not None and model is not None:
        return

    print(f"Loading model from {MODEL_DIR}...")
    
    # 加载 Tokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_DIR,
        trust_remote_code=True,
        local_files_only=True
    )

    # 加载模型 (BF16 + Flash Attention 如果可用)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_DIR,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
        local_files_only=True
    )
    model.eval()
    print("Model loaded successfully.")

@app.get("/")
def root():
    return {"status": "ok", "model": "qwen2.5-1.5b-finetuned"}

@app.post("/predict")
def predict(req: PredictRequest):
    load_model()

    prompt = req.prompt.strip()
    if not prompt:
        return {"response": ""}

    # 构造对话历史
    messages = [
        {"role": "system", "content": "你是GPU编程教材助教，请用清晰准确的方式回答。"},
        {"role": "user", "content": prompt}
    ]

    # 使用 Qwen 的模板处理
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )

    inputs = tokenizer([text], return_tensors="pt").to(model.device)

    # 推理参数
    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=512,  # 适当增加长度
            temperature=0.3,     # 稍微降低温度，让回答更稳
            top_p=0.9,
            do_sample=True
        )

    # 解码
    full_response = tokenizer.decode(output_ids[0], skip_special_tokens=True)
    
    # 提取回答部分（Qwen2.5 的模板通常处理得很好，这里做个简单清洗）
    # 如果 full_response 包含了 prompt，我们需要截断它
    # 但是 apply_chat_template 输出的 text 和 skip_special_tokens 的 decode 格式可能不完全匹配
    # 最稳妥的方法是看 output_ids 里新生成的部分
    
    generated_ids = output_ids[0][len(inputs.input_ids[0]):]
    response_text = tokenizer.decode(generated_ids, skip_special_tokens=True)

    return {"response": response_text.strip()}
