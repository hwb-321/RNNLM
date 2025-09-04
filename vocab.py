import os
import yaml
import pandas as pd
from collections import Counter

class Vocab:
    def __init__(self, min_freq=1):
        self.min_freq = min_freq
        self.stoi = {}
        self.itos = []
        self.special_tokens = ["<PAD>", "<BOS>", "<EOS>", "<UNK>"]

    def size(self):
        return len(self.itos)

    def build_from_csv(self, train_file, cv_file=None, test_file=None):
        """从 CSV 文件构建词表，包含 Question/Answer 两列"""
        # 收集所有文本
        files = [train_file]
        if cv_file: 
            files.append(cv_file)
        if test_file: 
            files.append(test_file)

        all_text = ""
        for f in files:
            if os.path.exists(f):
                df = pd.read_csv(f)
                # all_text += "".join(df["Question"].astype(str))
                # all_text += "".join(df["Answer"].astype(str))
                all_text += "".join(df["sentence1"].astype(str))
                all_text += "".join(df["sentence2"].astype(str))

        # 统计字频
        counter = Counter(all_text)
        chars = [ch for ch, freq in counter.items() if freq >= self.min_freq]

        # 构建词表
        self.itos = self.special_tokens + chars
        self.stoi = {ch: idx for idx, ch in enumerate(self.itos)}

        print(f"词表大小: {self.size()}")
        return self

    def text_to_ids(self, text):
        unk_id = self.stoi["<UNK>"]
        return [self.stoi.get(ch, unk_id) for ch in text]

    def ids_to_text(self, ids):
        return "".join([self.itos[i] for i in ids if i < len(self.itos)])

    def save(self, path):
        """保存词表到 yaml"""
        with open(path, "w", encoding="utf-8") as f:
            yaml.safe_dump({"itos": self.itos}, f, allow_unicode=True)
        print(f"词表已保存到 {path}")

    def load(self, path):
        """从 yaml 加载词表"""
        with open(path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
        self.itos = data["itos"]
        self.stoi = {ch: idx for idx, ch in enumerate(self.itos)}
        print(f"已从 {path} 加载词表，大小 {len(self.itos)}")
        return self
