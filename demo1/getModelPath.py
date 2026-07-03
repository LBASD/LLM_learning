from huggingface_hub import snapshot_download

model_id = "Qwen/Qwen1.5-0.5B-Chat"
local_dir = r"E:\LLM_learning\bigModel\Qwen1.5-0.5B-Chat"

path = snapshot_download(model_id, local_dir=local_dir)
print(path)