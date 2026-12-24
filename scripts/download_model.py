import os
from pathlib import Path
from huggingface_hub import hf_hub_download

repo_id = os.environ.get("HF_REPO_ID", "").strip()
filename = os.environ.get("HF_FILENAME", "").strip()
token = os.environ.get("HF_TOKEN") or None
target = Path("/models")
target.mkdir(parents=True, exist_ok=True)

if not repo_id or not filename:
    raise SystemExit(
        "Set HF_REPO_ID and HF_FILENAME in .env to the exact GGUF model repository and file."
    )

downloaded = hf_hub_download(
    repo_id=repo_id,
    filename=filename,
    token=token,
    local_dir=str(target),
)
source = Path(downloaded)
destination = target / "model.gguf"
if source.resolve() != destination.resolve():
    if destination.exists():
        destination.unlink()
    source.replace(destination)
print(f"Model ready: {destination} ({destination.stat().st_size} bytes)")
