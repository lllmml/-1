# -1
# Transformer from Scratch – Quickstart

This project trains a decoder-only Transformer from scratch and evaluates it with simple generation.

## 1) Environment

```bash
# Create and activate a Conda environment
conda create -n work python=3.10 -y
conda activate work

# Install dependencies
pip install -r requirements.txt
```

## 2) Dataset

Download **TinyStories** to the `./data` directory:

- Hugging Face page: https://huggingface.co/datasets/roneneldan/TinyStories
- Create a local folder (if not exists):
  ```bash
  mkdir -p data
  ```
- Place/download the dataset files under `./data`.
  *(Alternatively, you can use the `datasets` library to load and save it to disk.)*

## 3) Run Scripts

### 3.1 Train BPE tokenizer
```bash
python scripts/train_bpe.py
```

### 3.2 Tokenize the dataset
```bash
python scripts/text_tokenize.py
```

### 3.3 Train the model
```bash
python scripts/train.py
```

### 3.4 Evaluate / Generate
Given a prompt, generate text with the trained model:
```bash
python scripts/generate.py
```

## Notes

- Make sure `./data` contains the TinyStories dataset before tokenization/training.
- Configs (e.g., vocab size, context length, model depth) and paths can be adjusted in the corresponding config files or script arguments if provided.
- For GPU training, ensure CUDA is available and PyTorch is installed with the correct CUDA version.
