# predict.py
import os
import yaml
import argparse
import pandas as pd
from typing import List, Tuple

import torch
import torch.nn as nn
from torch.nn.utils.rnn import pad_sequence

from vocab import Vocab
from models.encoder import Encoder
from models.decoder import Decoder


def load_cfg(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def ensure_vocab(cfg, ckpt):
    """优先从 cfg['vocab_file'] 加载；若缺失则从 checkpoint 的 itos 恢复。"""
    vocab = Vocab()
    vocab_file = cfg.get("vocab_file")
    if vocab_file and os.path.exists(vocab_file):
        vocab.load(vocab_file)
        return vocab

    if ckpt is not None and "vocab_itos" in ckpt:
        vocab.itos = ckpt["vocab_itos"]
        vocab.stoi = {ch: i for i, ch in enumerate(vocab.itos)}
        print("[WARN] 未找到 vocab_file，已从 checkpoint 恢复词表（itos）。")
        return vocab

    raise FileNotFoundError(
        "无法加载词表：既没有 cfg['vocab_file']，checkpoint 也没有 vocab_itos。")


def build_model(vocab: Vocab, cfg: dict, device: torch.device):
    PAD = vocab.stoi["<PAD>"]
    V = vocab.size()

    # 与 train.py 中一致的默认值；也允许从保存的 ckpt['config'] 中覆盖（见下面的 load_checkpoint）
    emb_dim = cfg.get("emb_dim", 256)
    enc_hidden = cfg.get("enc_hidden", 256)
    dec_hidden = cfg.get("dec_hidden", 256)
    num_layers = cfg.get("num_layers", 1)
    dropout = cfg.get("dropout", 0.1)
    bidir = cfg.get("bidirectional", True)
    merge_bi = cfg.get("merge_bi", "concat")
    attn_dim = cfg.get("attn_dim", 256)

    shared_emb = nn.Embedding(V, emb_dim, padding_idx=PAD)

    encoder = Encoder(
        vocab_size=V, emb_dim=emb_dim,
        hidden_size=enc_hidden, num_layers=num_layers,
        padding_idx=PAD, dropout=dropout,
        bidirectional=bidir, merge_bi=merge_bi,
        embedding=shared_emb
    ).to(device)

    enc_out_dim = encoder.output_size

    decoder = Decoder(
        vocab_size=V, emb_dim=emb_dim,
        dec_hidden_size=dec_hidden, enc_out_dim=enc_out_dim,
        num_layers=num_layers, dropout=dropout,
        padding_idx=PAD, attn_dim=attn_dim,
        embedding=shared_emb, tie_weights=True
    ).to(device)

    return encoder, decoder


def load_checkpoint(save_path: str, device: torch.device):
    if not os.path.exists(save_path):
        raise FileNotFoundError(f"未找到模型文件：{save_path}")
    ckpt = torch.load(save_path, map_location=device)
    return ckpt


@torch.no_grad()
def greedy_generate(
    questions: List[str],
    encoder: Encoder,
    decoder: Decoder,
    vocab: Vocab,
    device: torch.device,
    max_len: int = 128,
    batch_size: int = 64,
) -> List[str]:
    PAD = vocab.stoi["<PAD>"]
    BOS = vocab.stoi["<BOS>"]
    EOS = vocab.stoi["<EOS>"]
    results: List[str] = []

    # 分批推理，避免一次性显存过大
    for i in range(0, len(questions), batch_size):
        batch_q = questions[i: i + batch_size]
        # 文本 -> id
        src_seqs = [torch.tensor(vocab.text_to_ids(
            q), dtype=torch.long) for q in batch_q]
        # padding
        src_pad = pad_sequence(src_seqs, batch_first=True,
                               padding_value=PAD).to(device)  # [B, T]
        lengths = torch.tensor([len(s) for s in src_seqs],
                               dtype=torch.long, device=device)

        # 编码
        enc_outputs, h_last, c_last, src_mask = encoder(src_pad, lengths)
        h0, c0 = decoder.init_state_from_encoder(h_last, c_last)

        # 贪心解码
        pred_ids, _ = decoder.greedy_decode(
            bos_id=BOS, eos_id=EOS, max_len=max_len,
            enc_outputs=enc_outputs, enc_mask=src_mask, init_state=(h0, c0)
        )

        # id -> 文本
        for seq in pred_ids.tolist():
            results.append(vocab.ids_to_text(seq))

    return results


def predict_text(
    text: str,
    encoder: Encoder,
    decoder: Decoder,
    vocab: Vocab,
    device: torch.device,
    max_len: int = 128
) -> str:
    return greedy_generate([text], encoder, decoder, vocab, device, max_len=max_len, batch_size=1)[0]


def predict_csv(
    in_csv: str,
    out_csv: str,
    encoder: Encoder,
    decoder: Decoder,
    vocab: Vocab,
    device: torch.device,
    max_len: int = 128
):
    df = pd.read_csv(in_csv)
    if "Question" not in df.columns:
        raise ValueError(f"{in_csv} 必须包含 'Question' 列")

    questions = df["Question"].astype(str).fillna("").tolist()
    answers = greedy_generate(
        questions, encoder, decoder, vocab, device, max_len=max_len)
    out = pd.DataFrame({"Question": questions, "PredAnswer": answers})
    out.to_csv(out_csv, index=False, encoding="utf-8-sig")
    print(f"[OK] 已写出推理结果到 {out_csv} ，共 {len(out)} 条。")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str,
                        default="config.yaml", help="训练时的配置文件路径")
    parser.add_argument("--ckpt", type=str, default=None,
                        help="模型权重路径（默认读取 config.save_model）")
    parser.add_argument("--input_text", type=str,
                        default=None, help="单条输入的问题文本")
    parser.add_argument("--input_csv", type=str, default=None,
                        help="批量推理输入 CSV（需有 Question 列）")
    parser.add_argument("--output_csv", type=str,
                        default="pred.csv", help="批量推理输出 CSV")
    parser.add_argument("--max_len", type=int, default=128, help="生成最大长度")
    parser.add_argument("--batch_size", type=int,
                        default=64, help="批量推理时的 batch 大小")
    args = parser.parse_args()

    cfg = load_cfg(args.config)
    ckpt_path = args.ckpt or cfg.get("save_model", "./checkpoints/model.pt")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] device = {device}")

    # 载入 checkpoint（用于恢复权重，也可取回当时保存的 config）
    ckpt = load_checkpoint(ckpt_path, device)
    # 若保存了训练时 config，用它覆盖当前 cfg 中的模型结构字段，防止不一致
    if "config" in ckpt and isinstance(ckpt["config"], dict):
        # 只覆盖模型相关键，数据路径保持当前 cfg
        for k in ["emb_dim", "enc_hidden", "dec_hidden", "num_layers", "dropout",
                  "bidirectional", "merge_bi", "attn_dim"]:
            if k in ckpt["config"]:
                cfg[k] = ckpt["config"][k]

    # 词表
    vocab = ensure_vocab(cfg, ckpt)

    # 构建模型并载入权重
    encoder, decoder = build_model(vocab, cfg, device)
    encoder.load_state_dict(ckpt["encoder"], strict=True)
    decoder.load_state_dict(ckpt["decoder"], strict=True)
    encoder.eval()
    decoder.eval()

    # 单条文本
    if args.input_text:
        ans = predict_text(args.input_text, encoder, decoder,
                           vocab, device, max_len=args.max_len)
        print(ans)
        return

    # 批量 CSV
    if args.input_csv:
        predict_csv(args.input_csv, args.output_csv, encoder,
                    decoder, vocab, device, max_len=args.max_len)
        return

    # 交互式
    print("进入交互式推理（输入空行回车退出）")
    while True:
        try:
            q = input("Q> ").strip()
        except EOFError:
            break
        if not q:
            break
        a = predict_text(q, encoder, decoder, vocab,
                         device, max_len=args.max_len)
        print("A>", a)


if __name__ == "__main__":
    main()
