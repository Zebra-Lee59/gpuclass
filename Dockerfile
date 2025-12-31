# for GPU
FROM swr.cn-north-4.myhuaweicloud.com/ddn-k8s/docker.io/vllm/vllm-openai:v0.11.0

# 设置工作目录
WORKDIR /app

# 1. 配置 pip 清华源
RUN pip config set global.index-url https://pypi.tuna.tsinghua.edu.cn/simple

# 2. 安装依赖
RUN pip install --no-cache-dir "transformers>=4.37.0" modelscope fastapi uvicorn

# 3. 复制并运行下载脚本
COPY download_model.py .
# ✅ 关键：只要这行之前的内容（包括这行）和上次成功构建时一样，Docker 就会直接用缓存，瞬间完成！
RUN python3 download_model.py

# 4. 复制剩余代码
COPY . .

# 暴露端口
EXPOSE 8000

# 🔴 修正点：把重置入口点放在最后，这样不会破坏前面的下载缓存
ENTRYPOINT []

# 启动命令
CMD ["uvicorn", "serve:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]