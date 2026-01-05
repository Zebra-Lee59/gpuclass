FROM swr.cn-north-4.myhuaweicloud.com/ddn-k8s/docker.io/vllm/vllm-openai:v0.11.0

ENTRYPOINT []
WORKDIR /app

# 1) 依赖层缓存
COPY requirements.txt .
RUN pip config set global.index-url https://mirrors.tuna.tsinghua.edu.cn/pypi/web/simple \
 && pip install --no-cache-dir -r requirements.txt

# 2) 先拷贝下载脚本并下载模型（避免被后续 COPY . . 影响缓存）
COPY download_model.py .
RUN python3 download_model.py

# 3) 再拷贝其余代码/资源
COPY . .

EXPOSE 8000
CMD ["uvicorn", "serve:app", "--host", "0.0.0.0", "--port", "8000"]
