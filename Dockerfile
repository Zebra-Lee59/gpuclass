# 使用官方 PyTorch 镜像
FROM nvcr.io/nvidia/pytorch:25.04-py3

# 设置工作目录
WORKDIR /app

# 1. 安装依赖
COPY requirements.txt .
RUN pip config set global.index-url https://pypi.tuna.tsinghua.edu.cn/simple
RUN pip install --no-cache-dir -r requirements.txt

# 2. 下载模型 (这是 Build 阶段最重要的一步)
# 这一步会执行 download_model.py，把模型从 ModelScope 拉到镜像里
COPY download_model.py .
RUN python download_model.py

# 3. 复制剩余代码
COPY . .

# 暴露端口
EXPOSE 8000

# 启动命令
CMD ["uvicorn", "serve:app", "--host", "0.0.0.0", "--port", "8000"]
