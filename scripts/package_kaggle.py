import json
import zipfile
import os
from pathlib import Path

def create_notebook():
    with open("kaggle_package/run_kaggle_eval.py", "r", encoding="utf-8") as f:
        code_content = f.read()

    nb = {
        "cells": [
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "# CodeSaathi: Authentic GPU Evaluation (Stage 5 & Stage 10)\n",
                    "### Model: Qwen/Qwen3.5-2B + Fine-Tuned Checkpoint `5aad89f0-16df-4f95-b5ca-4d72f24dbc15`\n",
                    "\n",
                    "**Prerequisites on Kaggle:**\n",
                    "1. In the right panel under **Notebook settings**:\n",
                    "   - **Accelerator**: Select **GPU T4 x1** or **GPU T4 x2**\n",
                    "   - **Internet**: Toggle **Internet On** (required to download base model weights from Hugging Face)\n",
                    "2. Under **Input**: Click **Add Input** -> upload `codesaathi_data.zip` as a dataset."
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": code_content.splitlines(keepends=True)
            }
        ],
        "metadata": {
            "accelerator": "GPU",
            "kaggle": {
                "accelerator": "nvidiaTeslaT4",
                "dataSources": [],
                "isGpuEnabled": True,
                "isInternetEnabled": True,
                "language": "python"
            },
            "language_info": {
                "name": "python",
                "version": "3.10"
            }
        },
        "nbformat": 4,
        "nbformat_minor": 4
    }

    with open("kaggle_package/codesaathi_gpu_eval.ipynb", "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=2)
    print("Created kaggle_package/codesaathi_gpu_eval.ipynb")

def create_zip():
    zip_path = "codesaathi_kaggle_data.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for folder in ["r1_lora_adapter", "data"]:
            folder_path = os.path.join("kaggle_package", folder)
            for root, _, files in os.walk(folder_path):
                for f in files:
                    full_p = os.path.join(root, f)
                    rel_p = os.path.relpath(full_p, "kaggle_package")
                    print(f"Adding {rel_p}...")
                    zf.write(full_p, rel_p)
    print(f"\nCreated {zip_path} ({os.path.getsize(zip_path) / (1024*1024):.2f} MB)")

if __name__ == "__main__":
    create_notebook()
    create_zip()
