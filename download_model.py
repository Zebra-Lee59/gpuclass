import os
import shutil
from modelscope import snapshot_download

# 这是 serve.py 预期的模型路径，请勿更改
TARGET_DIR = "/app/local-model/merged_16bit"
# 你的 ModelScope 模型 ID
MODEL_ID = "BojackLee/gpuclass"

def main():
    print(f"==> [Build Stage] Starting download from ModelScope: {MODEL_ID}")

    # 1. 使用 ModelScope 下载模型
    # cache_dir 指定临时缓存目录
    try:
        download_path = snapshot_download(
            MODEL_ID,
            cache_dir='/app/model_cache',
            revision='master' 
        )
        print(f"==> Download successful. Temporary path: {download_path}")
    except Exception as e:
        print(f"!! Download Failed: {e}")
        raise e

    # 2. 将下载的模型移动到 TARGET_DIR
    # 这样 serve.py 就可以直接加载，不需要关心 ModelScope 的缓存结构
    print(f"==> Moving model files to fixed path: {TARGET_DIR}")
    
    if os.path.exists(TARGET_DIR):
        shutil.rmtree(TARGET_DIR)
    
    # 将下载的文件夹内容复制到目标目录
    shutil.copytree(download_path, TARGET_DIR)

    # 3. 验证文件
    print(f"==> Verifying contents of {TARGET_DIR}:")
    files = os.listdir(TARGET_DIR)
    print(files)
    
    if "model.safetensors" in files and "config.json" in files:
        print("✅ Model prepared successfully for offline inference!")
    else:
        # 有些模型可能是 .bin，只要有权重文件就行
        print("⚠️ Warning: Standard model files check. Please ensure weights exist.")

if __name__ == "__main__":
    main()
