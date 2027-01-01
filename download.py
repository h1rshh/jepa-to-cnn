"""Fetch the three frozen models and DROID-100 (exterior cameras + metadata)."""
from huggingface_hub import snapshot_download
W = ["*.json", "model.safetensors"]
for m in ["microsoft/resnet-50", "facebook/dinov2-large", "facebook/vjepa2-vitl-fpc64-256"]:
    p = snapshot_download(m, allow_patterns=W); print(m, p)
print(snapshot_download("lerobot/droid_100", repo_type="dataset", local_dir="data/droid_100"))
