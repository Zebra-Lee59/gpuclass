import os
import socket
import json
from typing import Union, List
from functools import lru_cache

# ====== 性能相关环境变量 ======
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["TORCH_CUDA_ARCH_LIST"] = "12.0"

from fastapi import FastAPI
from pydantic import BaseModel
from transformers import AutoTokenizer, set_seed
from vllm import LLM, SamplingParams

def check_internet(host="8.8.8.8", port=53, timeout=3):
    try:
        socket.setdefaulttimeout(timeout)
        socket.socket(socket.AF_INET, socket.SOCK_STREAM).connect((host, port))
        return True
    except Exception:
        return False


# ===================== 配置区 =====================
LOCAL_MODEL_PATH = "./local-model/mxy333333/Qwen3-0.6B-GPU-basic"
DATASET_PATH = "./local-model/mxy333333/Qwen3-0.6B-GPU-basic/qwen-zh-basic.json"

# 1 = 更快（牺牲一点准确率）；0 = 保持原来的 apply_chat_template
FAST_PROMPT = int(os.getenv("FAST_PROMPT", "1"))

# 如果你的真实任务基本不需要长上下文，强烈建议降到 512/768
MAX_MODEL_LEN = int(os.getenv("MAX_MODEL_LEN", "512"))

# KV cache 也用 fp8：更快/更省带宽（通常会轻微影响准确率）
KV_CACHE_DTYPE = os.getenv("KV_CACHE_DTYPE", "fp8")
# =================================================


internet_ok = check_internet()
print("【Internet Connectivity Test】:",
      "CONNECTED" if internet_ok else "OFFLINE / BLOCKED")

print(f"从本地加载模型：{LOCAL_MODEL_PATH}")
model_dir = LOCAL_MODEL_PATH

tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True, use_fast=True)

# -------- prompt 处理（两种模式）--------
# 极速模式：绕开 apply_chat_template（CPU 省很多），但可能会掉一点准确率
# 这个模板对 Qwen 系列通常是可用的；如果你发现输出格式异常，把 FAST_PROMPT=0 即可回退
@lru_cache(maxsize=20000)
def format_prompt_fast(msg: str) -> str:
    # 轻量 chat 格式（牺牲一部分对齐/格式鲁棒性来换速度）
    return f"<|im_start|>user\n{msg}<|im_end|>\n<|im_start|>assistant\n"

@lru_cache(maxsize=20000)
def format_prompt_template(msg: str) -> str:
    message = [{"role": "user", "content": msg}]
    return tokenizer.apply_chat_template(
        message,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False
    )

def format_prompt(msg: str) -> str:
    return format_prompt_fast(msg) if FAST_PROMPT else format_prompt_template(msg)


# -------- 预热数据准备（保持你的逻辑）--------
with open(DATASET_PATH, 'r', encoding='utf-8') as f:
    data = json.load(f)
input_text = [item["instruction"] for item in data]

prompt_list = [format_prompt(item) for item in input_text]
warmup_prompt_list = prompt_list * 3


# -------- 采样参数：你已经接近最快了 --------
# 想更激进：把 max_tokens 下调会显著降低总体延迟（但 tok/s 指标未必大幅变化）
sampling_params = SamplingParams(
    temperature=0,
    top_k=1,
    max_tokens=256,
    stop=["\n\n", "<|endoftext|>", "<|im_end|>"],
    # stop_token_ids=[tokenizer.eos_token_id],  # 可选：少一次检查，收益很小
)

# -------- vLLM 引擎：更激进的吞吐配置 --------
llm = LLM(
    model=model_dir,
    trust_remote_code=True,

    # dtype：如果你的 GPU 对 bf16 不如 fp16 快，可以试试 float16（half）
    dtype=os.getenv("MODEL_DTYPE", "float16"),

    # 权重量化你已经是 fp8，这里继续保留
    quantization="fp8",

    # 关键：KV cache 也 fp8（更快/更省显存带宽，可能略掉准）
    kv_cache_dtype=KV_CACHE_DTYPE,

    tensor_parallel_size=1,
    gpu_memory_utilization=0.95,

    enforce_eager=False,
    max_model_len=MAX_MODEL_LEN,

    # 如果你主要追求吞吐，可以保持大；追求单请求延迟反而可以降一点
    max_num_seqs=1024,

    enable_prefix_caching=True,
    disable_log_stats=True,
)

print("开始预热推理")
_ = llm.generate(warmup_prompt_list, sampling_params)

set_seed(42)

# -------- FastAPI --------
app = FastAPI(
    title="Simple Inference Server",
    description="A simple API to run a small language model."
)

class PromptRequest(BaseModel):
    prompt: Union[str, List[str]]

class PredictResponse(BaseModel):
    response: Union[str, List[str]]

@app.post("/predict", response_model=PredictResponse)
async def predict(request: PromptRequest):
    if isinstance(request.prompt, str):
        real_input_list = [request.prompt]
    else:
        real_input_list = request.prompt

    final_prompt_texts = [format_prompt(msg) for msg in real_input_list]
    outputs = llm.generate(final_prompt_texts, sampling_params)
    generated = [output.outputs[0].text for output in outputs]
    return PredictResponse(response=generated)

@app.get("/")
def health_check():
    return {"status": "batch", "fast_prompt": FAST_PROMPT, "max_model_len": MAX_MODEL_LEN, "kv_cache_dtype": KV_CACHE_DTYPE}
