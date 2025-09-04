import os
import yaml
import sys

# 保证能 import 到同目录下的 vocab.py
sys.path.append(os.path.dirname(__file__) or ".")

from vocab import Vocab  # 你的类文件：vocab.py

def main():
    # 1) 读取配置
    with open("config.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    csv_dir = cfg.get("csv_dir")
    train_file = os.path.join(csv_dir, cfg.get("train_file"))
    cv_file    = os.path.join(csv_dir, cfg.get("cv_file"))
    test_file  = os.path.join(csv_dir, cfg.get("test_file"))
    vocab_file = cfg.get("vocab_file")

    # 2) 基础存在性检查
    for p in [train_file, cv_file, test_file]:
        if p and not os.path.exists(p):
            print(f"[WARN] 文件不存在：{p}")

    # 3) 构建词表
    vocab = Vocab(min_freq=1).build_from_csv(train_file, cv_file, test_file)

    # 4) 基本断言：特殊符号必须存在
    for tok in ["<PAD>", "<BOS>", "<EOS>", "<UNK>"]:
        assert tok in vocab.stoi, f"缺少特殊符号：{tok}"
    assert vocab.stoi["<PAD>"] == 0, "建议将 <PAD> 固定为 0（便于 embedding 的 padding_idx）"

    # 5) 简单编码/解码回环测试
    sample_texts = [
        "你好",           # 常见字
        "Hello世界",      # 含 OOV 的混合文本，英文可能会走 <UNK>
    ]
    for s in sample_texts:
        ids = vocab.text_to_ids(s)
        back = vocab.ids_to_text(ids)
        print(f"[RoundTrip] {s} -> {ids} -> {back}")

    pad_id = vocab.stoi["<PAD>"]
    bos_id = vocab.stoi["<BOS>"]
    ids = [pad_id, bos_id] + vocab.text_to_ids("测试")
    print(vocab.ids_to_text(ids))  # 这时会得到 "<PAD><BOS>测试"

    # 6) 保存与加载一致性测试
    save_path = "./data/chinese/vocab.yaml"
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    vocab.save(vocab_file)

    vocab2 = Vocab().load(vocab_file)
    assert vocab2.itos == vocab.itos, "加载后的 itos 不一致"
    assert vocab2.stoi == vocab.stoi, "加载后的 stoi 不一致"

    # 7) 打印关键信息
    pad_id = vocab.stoi["<PAD>"]
    bos_id = vocab.stoi["<BOS>"]
    eos_id = vocab.stoi["<EOS>"]
    unk_id = vocab.stoi["<UNK>"]

    print("\n=== Vocab Check ===")
    print(f"Vocab size: {len(vocab.itos)}")
    print(f"PAD/BOS/EOS/UNK ids: {pad_id}, {bos_id}, {eos_id}, {unk_id}")
    print(f"前 20 个 itos: {vocab.itos[:20]}")
    print("✅ 一切正常！")

if __name__ == "__main__":
    main()
