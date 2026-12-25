"""
Publish the exported model (outputs/release) and the browser demo (space/) to
Hugging Face under the logged-in account.

Run export_onnx.py first and log in with `hf auth login`.
Usage: python publish_hf.py
"""

import json
import os
import shutil
import tempfile

from huggingface_hub import HfApi

import config

MODEL_NAME = "distilbert-tweet-emotion-robust"
SPACE_NAME = "tweet-emotion-classifier"
RELEASE_DIR = os.path.join(config.OUTPUT_DIR, "release")


def fill(source, target, values):
    with open(source) as f:
        text = f.read()
    for key, value in values.items():
        text = text.replace(key, value)
    with open(target, "w") as f:
        f.write(text)


def main():
    api = HfApi()
    user = api.whoami()["name"]
    values = {"__MODEL_ID__": f"{user}/{MODEL_NAME}", "__SPACE_ID__": f"{user}/{SPACE_NAME}",
              "__DTYPE__": "q8"}
    model_id, space_id = values["__MODEL_ID__"], values["__SPACE_ID__"]

    with tempfile.TemporaryDirectory() as tmp:
        model_dir = os.path.join(tmp, "model")
        shutil.copytree(RELEASE_DIR, model_dir)
        fill(os.path.join(config.PROJECT_ROOT, "model_card.md"), os.path.join(model_dir, "README.md"), values)
        # Drop settings that only describe how the tokenizer was loaded locally.
        path = os.path.join(model_dir, "tokenizer_config.json")
        with open(path) as f:
            tokenizer_config = json.load(f)
        for key in ("is_local", "local_files_only"):
            tokenizer_config.pop(key, None)
        with open(path, "w") as f:
            json.dump(tokenizer_config, f, indent=2)

        space_dir = os.path.join(tmp, "space")
        os.makedirs(space_dir)
        for name in ("index.html", "README.md"):
            fill(os.path.join(config.PROJECT_ROOT, "space", name), os.path.join(space_dir, name), values)

        api.create_repo(model_id, private=False, exist_ok=True)
        api.upload_folder(repo_id=model_id, folder_path=model_dir, commit_message="Add model, ONNX files and card")
        print(f"Model: https://huggingface.co/{model_id}")

        api.create_repo(space_id, repo_type="space", space_sdk="static", private=False, exist_ok=True)
        api.upload_folder(repo_id=space_id, repo_type="space", folder_path=space_dir, commit_message="Add demo")
        print(f"Demo:  https://huggingface.co/spaces/{space_id}")


if __name__ == "__main__":
    main()
