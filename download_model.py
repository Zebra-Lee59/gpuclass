#验证 ModelScope token
from modelscope.hub.api import HubApi
api = HubApi()
api.login('ms-bcdb844e-a2b4-4004-bb8c-f6674def3ba0')

model_name = 'mxy333333/Qwen3-0.6B-GPU-basic'
local_model_path = './local-model'

#模型下载
from modelscope import snapshot_download
model_dir = snapshot_download(
    model_id=model_name,
    cache_dir=local_model_path,
    revision="master"
)