import os
from fastapi import FastAPI, Request
from pydantic import BaseModel
from vllm import LLM, SamplingParams
from transformers import AutoTokenizer

# 1. 强制离线模式
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"
# 减少日志干扰
os.environ["VLLM_LOGGING_LEVEL"] = "ERROR" 

# 模型路径
MODEL_DIR = "/app/local-model/merged_16bit"

app = FastAPI()

class PredictRequest(BaseModel):
    prompt: str

llm_engine = None
tokenizer = None
sampling_params = None

def init_model():
    global llm_engine, tokenizer, sampling_params
    
    if llm_engine is not None:
        return

    print("==> Initializing vLLM Engine (Optimized Mode)...")
    
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_DIR, 
        trust_remote_code=True
    )

    # 🚀 修正后的配置 🚀
    llm_engine = LLM(
        model=MODEL_DIR,
        trust_remote_code=True,
        dtype="bfloat16",
        tensor_parallel_size=1,
        
        # 🔴 关键修正：从 0.98 降到 0.90
        # 留出 10% (约 3GB) 给 PyTorch 运行时和 CUDA Graph 编译，防止 OOM
        # 剩下的 29GB 跑 1.5B 模型依然绰绰有余，速度不会受影响
        gpu_memory_utilization=0.90, 
        
        # 保持块大小优化
        block_size=16, 
        
        # 限制上下文，节省显存
        max_model_len=4096,
        
        # 开启 CUDA Graph (False = 开启)，获得极速推理
        enforce_eager=False,
        
        # 适当降低最大并发，防止瞬间显存峰值
        max_num_seqs=128,
    )

    # 采样参数优化
    stop_tokens = [tokenizer.eos_token_id]
    if hasattr(tokenizer, "additional_special_tokens_ids"):
        stop_tokens.extend(tokenizer.additional_special_tokens_ids)

    sampling_params = SamplingParams(
        # 贪婪采样，速度最快
        temperature=0.0,
        max_tokens=512,
        stop_token_ids=stop_tokens,
        ignore_eos=False
    )
    
    # 预热
    print("==> Warming up...")
    llm_engine.generate(prompts=["Warmup"], sampling_params=sampling_params)
    print("==> vLLM Engine Ready.")

@app.on_event("startup")
async def startup_event():
    init_model()

@app.post("/predict")
async def predict(req: PredictRequest):
    prompt = req.prompt.strip()
    if not prompt:
        return {"response": ""}

    messages = [
        {"role": "system", "content": "你是GPU编程教材助教，请用清晰准确的方式回答。"},
        {"role": "user", "content": prompt}
    ]
    
    # 1. 应用模板，获取文本
    prompt_text = tokenizer.apply_chat_template(
        messages, 
        tokenize=False, 
        add_generation_prompt=True
    )

    # 2. 传入 prompts 列表 (修复之前的 TypeError)
    outputs = llm_engine.generate(
        prompts=[prompt_text],
        sampling_params=sampling_params,
        use_tqdm=False
    )

    generated_text = outputs[0].outputs[0].text
    return {"response": generated_text.strip()}