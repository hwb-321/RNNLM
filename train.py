# train.py
import os
import yaml
import math
import random
import argparse
import pandas as pd
from typing import List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence

from vocab import Vocab
from models.encoder import Encoder
from models.decoder import Decoder


# ----------------------------
# Utils
# ----------------------------
def set_seed(seed: int = 42):
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def unique_params(*modules):
    """把多个 module 的参数去重（按 id），避免共享权重被优化器重复注册。"""
    seen, uniq = set(), []
    for m in modules:
        for p in m.parameters():
            if id(p) not in seen:
                uniq.append(p)
                seen.add(id(p))
    return uniq


# ----------------------------
# Data
# ----------------------------
def load_pairs_from_csv(path: str) -> List[Tuple[str, str]]:
    """从 CSV 读取 (Question, Answer) 文本对"""
    df = pd.read_csv(path)
    q = df["sentence1"].astype(str).fillna("").tolist()
    a = df["sentence2"].astype(str).fillna("").tolist()
    pairs = [(qi.strip(), ai.strip())
             for qi, ai in zip(q, a) if qi.strip() and ai.strip()]
    return pairs


class ChineseQADataset(Dataset):
    """把 (q, a) 文本对转为 (src_ids, tgt_ids)，tgt 含 <BOS>...<EOS>"""

    def __init__(
        self,
        pairs: List[Tuple[str, str]],
        vocab: Vocab,
        bos_id: int,
        eos_id: int,
        max_src_len: int = 256,
        max_tgt_len: int = 256,
    ):
        self.samples = []
        unk_id = vocab.stoi.get("<UNK>", 3)

        for q, a in pairs:
            src_ids = vocab.text_to_ids(q)[:max_src_len]
            tgt_core = vocab.text_to_ids(a)[: (max_tgt_len - 2)]  # 预留 BOS/EOS
            tgt_ids = [bos_id] + tgt_core + [eos_id]
            if len(src_ids) == 0 or len(tgt_ids) < 2:
                continue
            self.samples.append((src_ids, tgt_ids))

        if len(self.samples) == 0:
            raise ValueError("数据集中没有有效样本，请检查 CSV 内容。")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]


def make_collate_fn(pad_id: int):
    def collate_fn(batch):
        src_list, tgt_list = zip(*batch)
        src = [torch.tensor(x, dtype=torch.long) for x in src_list]
        tgt = [torch.tensor(y, dtype=torch.long) for y in tgt_list]
        src_pad = pad_sequence(src, batch_first=True,
                               padding_value=pad_id)  # [B, T_src]
        tgt_pad = pad_sequence(tgt, batch_first=True,
                               padding_value=pad_id)  # [B, T_tgt]
        lengths = torch.tensor([len(x)
                               for x in src], dtype=torch.long)      # [B]
        return src_pad, lengths, tgt_pad
    return collate_fn


# ----------------------------
# Vocab
# ----------------------------
def get_or_build_vocab(cfg: dict) -> Vocab:
    csv_dir = cfg.get("csv_dir")
    train_path = os.path.join(csv_dir, cfg["train_file"])
    cv_path = os.path.join(csv_dir, cfg["cv_file"])
    test_path = os.path.join(csv_dir, cfg["test_file"])
    vocab_file = cfg.get("vocab_file")

    vocab = Vocab(min_freq=1)

    if os.path.exists(vocab_file):
        vocab.load(vocab_file)
    else:
        # 构建并保存
        vocab.build_from_csv(train_path, cv_path, test_path)
        os.makedirs(os.path.dirname(vocab_file), exist_ok=True)
        vocab.save(vocab_file)

    # 基本校验
    for tok in ["<PAD>", "<BOS>", "<EOS>", "<UNK>"]:
        assert tok in vocab.stoi, f"缺少特殊符号：{tok}"
    assert vocab.stoi["<PAD>"] == 0, "建议将 <PAD> 固定为 0（便于 embedding 的 padding_idx）"

    return vocab


# ----------------------------
# Model
# ----------------------------
def build_model(vocab: Vocab, cfg: dict, device: torch.device):
    PAD = vocab.stoi["<PAD>"]
    V = vocab.size()

    emb_dim = cfg.get("emb_dim", 256)
    enc_hid = cfg.get("enc_hidden", 256)
    dec_hid = cfg.get("dec_hidden", 256)
    num_layers = cfg.get("num_layers", 3)
    dropout = cfg.get("dropout", 0.1)
    bidir = cfg.get("bidirectional", True)
    merge_bi = cfg.get("merge_bi", "concat")
    attn_dim = cfg.get("attn_dim", 256)

    shared_emb = nn.Embedding(V, emb_dim, padding_idx=PAD)

    encoder = Encoder(
        vocab_size=V, emb_dim=emb_dim,
        hidden_size=enc_hid, num_layers=num_layers,
        padding_idx=PAD, dropout=dropout,
        bidirectional=bidir, merge_bi=merge_bi,
        embedding=shared_emb
    ).to(device)

    enc_out_dim = encoder.output_size

    decoder = Decoder(
        vocab_size=V, emb_dim=emb_dim,
        dec_hidden_size=dec_hid, enc_out_dim=enc_out_dim,
        num_layers=num_layers, dropout=dropout,
        padding_idx=PAD, attn_dim=attn_dim,
        embedding=shared_emb, tie_weights=True
    ).to(device)

    return encoder, decoder, shared_emb


# ----------------------------
# Eval
# ----------------------------
@torch.no_grad()
def evaluate(encoder, decoder, data_loader, device, pad_id):
    encoder.eval()
    decoder.eval()
    criterion = nn.CrossEntropyLoss(ignore_index=pad_id)
    total_loss, n_batch = 0.0, 0

    for src_ids, lengths, tgt_ids in data_loader:
        src_ids = src_ids.to(device)
        lengths = lengths.to(device)
        tgt_ids = tgt_ids.to(device)

        enc_outputs, h_last, c_last, src_mask = encoder(src_ids, lengths)
        h0, c0 = decoder.init_state_from_encoder(h_last, c_last)
        logits, y_out = decoder(tgt_ids, enc_outputs,
                                src_mask, init_state=(h0, c0))

        loss = criterion(logits.reshape(-1, logits.size(-1)),
                         y_out.reshape(-1))
        total_loss += loss.item()
        n_batch += 1

    encoder.train()
    decoder.train()
    return total_loss / max(n_batch, 1)

# ----------------------------
# Train
# ----------------------------


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="config.yaml")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--clip", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max_src_len", type=int, default=256)
    parser.add_argument("--max_tgt_len", type=int, default=256)
    args = parser.parse_args()

    set_seed(args.seed)

    # 加载配置
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] device = {device}")

    # 词表
    vocab = get_or_build_vocab(cfg)
    PAD = vocab.stoi["<PAD>"]
    BOS = vocab.stoi["<BOS>"]
    EOS = vocab.stoi["<EOS>"]
    V = vocab.size()
    print(f"[INFO] vocab size = {V}")

    # 数据
    csv_dir = cfg.get("csv_dir")
    train_csv = os.path.join(csv_dir, cfg["train_file"])
    cv_csv = os.path.join(csv_dir, cfg["cv_file"])

    train_pairs = load_pairs_from_csv(train_csv)
    cv_pairs = load_pairs_from_csv(cv_csv)

    train_ds = ChineseQADataset(
        train_pairs, vocab, BOS, EOS, args.max_src_len, args.max_tgt_len)
    cv_ds = ChineseQADataset(cv_pairs,    vocab, BOS,
                             EOS, args.max_src_len, args.max_tgt_len)

    collate_fn = make_collate_fn(PAD)
    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,  collate_fn=collate_fn)
    cv_loader = DataLoader(cv_ds,    batch_size=args.batch_size,
                           shuffle=False, collate_fn=collate_fn)

    # 模型
    # 可在 config.yaml 里放入这些可选字段：emb_dim/enc_hidden/dec_hidden/num_layers/dropout/bidirectional/merge_bi/attn_dim
    encoder, decoder, shared_emb = build_model(vocab, cfg, device)

    # 优化器（去重后参数，避免共享 embedding 被重复注册）
    params = unique_params(encoder, decoder)
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=1e-2)
    criterion = nn.CrossEntropyLoss(ignore_index=PAD)

    # 训练
    best_val = float("inf")
    save_path = cfg.get("save_model", "./checkpoints/model.pt")
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    encoder.train()
    decoder.train()
    for epoch in range(1, args.epochs + 1):
        total_loss, n_batch = 0.0, 0
        for src_ids, lengths, tgt_ids in train_loader:
            src_ids = src_ids.to(device)   # [B, T_src]
            lengths = lengths.to(device)   # [B]
            tgt_ids = tgt_ids.to(device)   # [B, T_tgt]

            optimizer.zero_grad()

            # 1) 编码
            enc_outputs, h_last, c_last, src_mask = encoder(src_ids, lengths)

            # 2) 用 encoder 的状态初始化 decoder
            h0, c0 = decoder.init_state_from_encoder(h_last, c_last)

            # 3) 解码（Teacher Forcing）
            logits, y_out = decoder(
                tgt_ids, enc_outputs, src_mask, init_state=(h0, c0))

            # 4) 计算损失
            loss = criterion(
                logits.reshape(-1, logits.size(-1)),  # [(B*(T-1)), V]
                y_out.reshape(-1)                     # [(B*(T-1))]
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, args.clip)
            optimizer.step()

            total_loss += loss.item()
            n_batch += 1

        train_loss = total_loss / max(n_batch, 1)
        val_loss = evaluate(encoder, decoder, cv_loader, device, PAD)

        print(
            f"[Epoch {epoch:02d}] train_loss={train_loss:.4f} | val_loss={val_loss:.4f} | ppl={math.exp(min(val_loss, 20)):.2f}")

        # 保存最优
        if val_loss < best_val:
            best_val = val_loss
            torch.save(
                {
                    "encoder": encoder.state_dict(),
                    "decoder": decoder.state_dict(),
                    "vocab_itos": vocab.itos,
                    "config": cfg,
                },
                save_path
            )
            print(f"[INFO] 已保存最优模型到 {save_path}")

    print("[DONE] 训练完成。")


if __name__ == "__main__":
    main()
