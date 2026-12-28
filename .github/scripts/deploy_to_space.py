import os

from huggingface_hub import HfApi

REPO_ID = "AliRF/rag-research-assistant"
FILES = ["app.py", "requirements.txt", "src/*.py"]

SPACE_README = """---
title: Research Paper Assistant
emoji: 🚀
colorFrom: purple
colorTo: red
sdk: gradio
sdk_version: 6.15.2
python_version: "3.12.12"
app_file: app.py
pinned: false
short_description: RAG assistant for research papers with cross-paper citations
---

Full write-up, source, and demo GIF: https://github.com/Ali-Rafiaei/rag-research-assistant
"""


def main():
    api = HfApi(token=os.environ["HF_TOKEN"])

    # One commit for all the code, so the Space never builds a half-updated version.
    # delete_patterns removes Python files that no longer exist in this repo.
    api.upload_folder(
        folder_path=".",
        allow_patterns=FILES,
        delete_patterns=["*.py"],
        repo_id=REPO_ID,
        repo_type="space",
    )

    api.upload_file(
        path_or_fileobj=SPACE_README.encode(),
        path_in_repo="README.md",
        repo_id=REPO_ID,
        repo_type="space",
    )


if __name__ == "__main__":
    main()
