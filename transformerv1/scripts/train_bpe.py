import os
import sys
import pickle
import pathlib

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.tokenizer import run_train_bpe

# 数据集路径
DATA_DIR = pathlib.Path(__file__).resolve().parent.parent / "data"
INPUT_PATH = os.path.join(DATA_DIR, "TinyStoriesV2-GPT4-train.txt")
#INPUT_PATH = os.path.join(DATA_DIR, "owt_train.txt")
# Tokenizer保存路径
TOKENIZER_DIR = pathlib.Path(__file__).resolve().parent.parent / "tokenized"
VOCAB_PATH = os.path.join(TOKENIZER_DIR, "TinyStories_bpe_vocab.pkl")
MERGES_PATH = os.path.join(TOKENIZER_DIR, "TinyStories_bpe_merges.pkl")

vocab_size = 10000
special_tokens = ["<|endoftext|>"]
try:
    # 训练
    print(f"输入文件: {INPUT_PATH}")
    print(f"输出目录: {TOKENIZER_DIR}")
    
    # 检查输入文件是否存在
    if not os.path.exists(INPUT_PATH):
        print(f"错误: 输入文件不存在: {INPUT_PATH}")
        sys.exit(1)
    
    vocab, merges = run_train_bpe(
        input_path=INPUT_PATH,
        vocab_size=vocab_size,
        special_tokens=special_tokens
    )

    # 序列化到磁盘
    print("保存文件...")
    os.makedirs(TOKENIZER_DIR, exist_ok=True)
    
    with open(VOCAB_PATH, "wb") as f:
        pickle.dump(vocab, f)
    print(f"词汇表保存到: {VOCAB_PATH}")
    
    with open(MERGES_PATH, "wb") as f:
        pickle.dump(merges, f)
    print(f"合并规则保存到: {MERGES_PATH}")

    # 统计最长 token
    longest_token = max(vocab.values(), key=len)
    print("最长token:", longest_token, "长度:", len(longest_token))
    print(f"词汇表大小: {len(vocab)}")

except Exception as e:
    print(f"发生错误: {e}")
    import traceback
    traceback.print_exc()