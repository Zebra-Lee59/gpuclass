cat > download_model.py <<'PY'
import os
import traceback
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

# build 阶段允许联网：优先 hf-mirror
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

BASE_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
ADAPTER_DIR = "/app/lora_adapter"
OUT_DIR = "/app/local-model/merged_16bit"
CACHE_DIR = "/app/local-model/hf_cache"

def download_with_hf():
    from huggingface_hub import snapshot_download
    print("==> [HF] snapshot_download base model:", BASE_MODEL)
    snapshot_download(
        repo_id=BASE_MODEL,
        revision="main",
        cache_dir=CACHE_DIR,
        local_files_only=False,
    )
    print("==> [HF] download done.")

def download_with_modelscope():
    from modelscope import snapshot_download
    print("==> [ModelScope] snapshot_download base model:", BASE_MODEL)
    snapshot_download(
        model_id=BASE_MODEL,
        cache_dir=CACHE_DIR,
        revision="master",
    )
    print("==> [ModelScope] download done.")

def main():
    os.makedirs("/app/local-model", exist_ok=True)
    if os.path.exists(os.path.join(OUT_DIR, "config.json")):
        print("✅ Found merged model already exists. Skip downloading/merging.")
        return

    # 1) 下载 base 模型
    try:
        download_with_hf()
    except Exception:
        print("⚠️ HF download failed, fallback to ModelScope.")
        traceback.print_exc()
        download_with_modelscope()

    # 2) 加载 base 模型并合并 LoRA（CPU 上合并，build 环境更稳）
    print("==> Loading base model...")
    tokenizer = AutoTokenizer.from_pretrained(
        BASE_MODEL,
        cache_dir=CACHE_DIR,
        trust_remote_code=True,
    )

    # fp16 CPU 不行就回退 fp32
    try:
        model = AutoModelForCausalLM.from_pretrained(
            BASE_MODEL,
            cache_dir=CACHE_DIR,
            device_map="cpu",
            torch_dtype=torch.float16,
            trust_remote_code=True,
        )
    except Exception:
        print("⚠️ fp16 load failed, fallback to fp32.")
        model = AutoModelForCausalLM.from_pretrained(
            BASE_MODEL,
            cache_dir=CACHE_DIR,
            device_map="cpu",
            torch_dtype=torch.float32,
            trust_remote_code=True,
        )

    print("==> Loading LoRA adapter:", ADAPTER_DIR)
    from peft import PeftModel
    model = PeftModel.from_pretrained(model, ADAPTER_DIR)

    print("==> Merging adapter into base...")
    model = model.merge_and_unload()

    print("==> Saving merged model to:", OUT_DIR)
    os.makedirs(OUT_DIR, exist_ok=True)
    model.save_pretrained(OUT_DIR, safe_serialization=True)
    tokenizer.save_pretrained(OUT_DIR)

    print("✅ Build-stage model preparation done!")

if __name__ == "__main__":
    main()
PY
