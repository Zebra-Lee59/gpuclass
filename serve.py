import os
from fastapi import FastAPI, Request
from pydantic import BaseModel
from vllm import LLM, SamplingParams
from transformers import AutoTokenizer

# 1. 强制离线模式
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"

# 模型路径 (必须与 download_model.py 下载路径一致)
MODEL_DIR = "/app/local-model/merged_16bit"

app = FastAPI()

class PredictRequest(BaseModel):
    prompt: str

# 全局变量
llm_engine = None
tokenizer = None
sampling_params = None

def init_model():
    """
    初始化 vLLM 引擎
    """
    global llm_engine, tokenizer, sampling_params
    
    if llm_engine is not None:
        return

    print("==> Initializing vLLM Engine (v0.11.0)...")
    
    # 1. 加载 Tokenizer (用于正确处理 Qwen2.5 的对话模板)
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_DIR, 
        trust_remote_code=True
    )

    # 2. 初始化 vLLM 引擎
    # max_model_len: 限制上下文长度防止 OOM，Qwen2.5 支持很长，但在评测中 4096 足够
    llm_engine = LLM(
        model=MODEL_DIR,
        trust_remote_code=True,
        gpu_memory_utilization=0.9, # 占用 90% 显存
        max_model_len=4096, 
        tensor_parallel_size=1,     # 单卡运行
        dtype="bfloat16",           # 5090 支持 bf16
    )

    # 3. 设置采样参数
    # stop_token_ids: 这一点对准确率至关重要，防止模型停不下来
    stop_tokens = [tokenizer.eos_token_id]
    
    # 尝试添加 Qwen 特有的停止符 <|im_end|> 等
    if hasattr(tokenizer, "additional_special_tokens_ids"):
        stop_tokens.extend(tokenizer.additional_special_tokens_ids)

    sampling_params = SamplingParams(
        temperature=0.7,      # 0.7 适合问答，既有创造性又不会太发散
        top_p=0.9,
        max_tokens=1024,      # 允许生成的最大长度
        stop_token_ids=stop_tokens
    )
    
    print("==> vLLM Engine Initialized.")

# 在应用启动时加载模型，避免首次请求超时
@app.on_event("startup")
async def startup_event():
    init_model()

@app.get("/")
def root():
    return {"status": "ok", "engine": "vllm-0.11.0"}

@app.post("/predict")
async def predict(req: PredictRequest):
    # 1. 校验输入
    prompt = req.prompt.strip()
    if not prompt:
        return {"response": ""}

    # 2. 应用 Chat Template (准确率提升的关键！)
    # 将用户问题转化为 Qwen2.5 训练时的标准格式: <|im_start|>system...<|im_start|>user...
    messages = [
        {"role": "system", "content": "你是GPU编程教材助教，请用清晰准确的方式回答。"},
        {"role": "user", "content": prompt}
    ]
    
    prompt_token_ids = tokenizer.apply_chat_template(
        messages, 
        tokenize=True, 
        add_generation_prompt=True
    )

    # 3. vLLM 推理
    # 这里的 generate 是阻塞调用，但在 Docker 容器单 workers 模式下效率很高
    outputs = llm_engine.generate(
        prompt_token_ids=[prompt_token_ids],
        sampling_params=sampling_params,
        use_tqdm=False
    )

    # 4. 提取结果
    generated_text = outputs[0].outputs[0].text
    
    return {"response": generated_text.strip()}