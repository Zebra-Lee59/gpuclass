cat > serve.py <<'PY'
import os
import torch
from fastapi import FastAPI
from pydantic import BaseModel
from transformers import AutoTokenizer, AutoModelForCausalLM

# ✅ run 阶段禁止联网：强制离线
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"

MODEL_DIR = "/app/local-model/merged_16bit"

app = FastAPI()

class PredictRequest(BaseModel):
    prompt: str

tokenizer = None
model = None

def load_model():
    global tokenizer, model
    if tokenizer is not None and model is not None:
        return

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_DIR,
        trust_remote_code=True,
        local_files_only=True,
    )

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_DIR,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
        local_files_only=True,
    )
    model.eval()

@app.get("/")
def root():
    return {"status": "ok"}

@app.post("/predict")
def predict(req: PredictRequest):
    load_model()

    prompt = req.prompt.strip()
    if not prompt:
        return {"response": ""}

    messages = [
        {"role": "system", "content": "你是GPU编程教材助教，请用清晰准确的方式回答。"},
        {"role": "user", "content": prompt},
    ]

    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )

    inputs = tokenizer([text], return_tensors="pt").to(model.device)

    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=256,
            temperature=0.2,
            top_p=0.9,
            do_sample=True,
        )

    full = tokenizer.decode(output_ids[0], skip_special_tokens=True)

    # 尽量截取回答部分
    if prompt in full:
        resp = full.split(prompt, 1)[-1].strip()
    else:
        resp = full.strip()

    return {"response": resp}
PY
