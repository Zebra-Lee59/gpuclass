# 使用指定的 v0.11.0 镜像 (通过华为云 SWR 镜像源加速下载)
FROM swr.cn-north-4.myhuaweicloud.com/ddn-k8s/docker.io/vllm/vllm-openai:v0.11.0

# 设置工作目录
WORKDIR /app

# 1. 配置 pip 清华源
RUN pip config set global.index-url https://pypi.tuna.tsinghua.edu.cn/simple

# 2. 关键：升级 transformers 以支持 Qwen2.5
# 同时安装 modelscope 用于下载，fastapi/uvicorn 用于服务
RUN pip install --no-cache-dir "transformers>=4.37.0" modelscope fastapi uvicorn

# 3. 复制并运行下载脚本 (Build 阶段)
COPY download_model.py .
RUN python download_model.py

# 4. 复制剩余代码
COPY . .

# 暴露端口
EXPOSE 8000

# 启动命令
# --workers 1 是为了防止多进程争抢 GPU 显存
CMD ["uvicorn", "serve:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]