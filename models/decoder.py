import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple


class AdditiveAttention(nn.Module):
    """
    Bahdanau-style 加性注意力：
    score(q, k) = v^T tanh(W_q q + W_k k)
    - q: [B, H_dec]
    - k: [B, T_enc, H_enc]
    - mask: [B, T_enc] (True=有效, False=PAD)
    """
    def __init__(self, query_dim: int, key_dim: int, attn_dim: int):
        super().__init__()
        self.W_q = nn.Linear(query_dim, attn_dim, bias=False)
        self.W_k = nn.Linear(key_dim, attn_dim, bias=False)
        self.v = nn.Linear(attn_dim, 1, bias=False)

    def forward(self, query: torch.Tensor, keys: torch.Tensor, mask: Optional[torch.Tensor]=None
               ) -> Tuple[torch.Tensor, torch.Tensor]:
        # query: [B, H_dec] -> [B, 1, H_dec]
        q = self.W_q(query).unsqueeze(1)                 # [B, 1, A]
        k = self.W_k(keys)                               # [B, T_enc, A]
        e = self.v(torch.tanh(q + k)).squeeze(-1)        # [B, T_enc]

        if mask is not None:
            e = e.masked_fill(~mask, float('-inf'))      # 屏蔽 PAD 位置

        alpha = F.softmax(e, dim=-1)                     # [B, T_enc]
        context = torch.bmm(alpha.unsqueeze(1), keys).squeeze(1)  # [B, H_enc]
        return context, alpha


class Decoder(nn.Module):
    """
    带注意力的 LSTM 解码器（Attention 在 LSTM 与输出 affine 之间）
    - 与 Embedding 权重共享（tied softmax）
    - 可用 Encoder 的状态初始化解码器
    - 训练：teacher forcing；推理：greedy
    """
    def __init__(
        self,
        vocab_size: int,
        emb_dim: int,
        dec_hidden_size: int,
        enc_out_dim: int,         # = encoder.output_size（时间步输出维度/方向合并后）
        num_layers: int = 1,
        dropout: float = 0.1,
        padding_idx: int = 0,
        attn_dim: int = 256,
        embedding: Optional[nn.Embedding] = None,  # 传入与 Encoder 共享的 embedding
        tie_weights: bool = True                    # 输出层与 embedding 权重共享
    ):
        super().__init__()
        # 共享 / 或内部创建 embedding
        self.embedding = embedding if embedding is not None else nn.Embedding(
            num_embeddings=vocab_size, embedding_dim=emb_dim, padding_idx=padding_idx
        )
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

        self.lstm = nn.LSTM(
            input_size=emb_dim,
            hidden_size=dec_hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )

        # 注意力：query=dec_hidden, keys/values=enc_outputs
        self.attn = AdditiveAttention(query_dim=dec_hidden_size, key_dim=enc_out_dim, attn_dim=attn_dim)

        # readout：把 [h_t; ctx_t] 压到 emb_dim，再用 tied softmax
        self.readout = nn.Linear(dec_hidden_size + enc_out_dim, emb_dim, bias=False)

        self.out = nn.Linear(emb_dim, vocab_size, bias=False)
        if tie_weights:
            # tying：形状天然匹配 [V, E]，无需 .t()
            self.out.weight = self.embedding.weight

        # 可选：用 encoder 的状态初始化 decoder（桥接到 dec_hidden_size）
        self.bridge_h = nn.Linear(enc_out_dim, dec_hidden_size, bias=False)
        self.bridge_c = nn.Linear(enc_out_dim, dec_hidden_size, bias=False)

        self.padding_idx = padding_idx
        self.num_layers = num_layers
        self.dec_hidden_size = dec_hidden_size
        self.emb_dim = emb_dim
        self.enc_out_dim = enc_out_dim

        # 缓存（可视化/调试）
        self.cache = {}

    def init_state_from_encoder(self, h_last: torch.Tensor, c_last: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        用 Encoder 的最终状态初始化 Decoder：
        - 期望 h_last/c_last: [num_layers_enc(=N_e), B, enc_out_dim]
        - 我们将逐层映射到 Decoder 的层数（简单做法：只用最顶层 enc 状态）
        """
        # 取 encoder 顶层（最后一层）
        h_top = h_last[-1]  # [B, enc_out_dim]
        c_top = c_last[-1]  # [B, enc_out_dim]

        h0 = torch.tanh(self.bridge_h(h_top))            # [B, H_dec]
        c0 = torch.tanh(self.bridge_c(c_top))            # [B, H_dec]

        # 复制到 decoder 的每一层（简单稳妥）
        h0 = h0.unsqueeze(0).repeat(self.num_layers, 1, 1)  # [L_dec, B, H_dec]
        c0 = c0.unsqueeze(0).repeat(self.num_layers, 1, 1)
        return h0.contiguous(), c0.contiguous()

    def forward(
        self,
        tgt_ids: torch.Tensor,                 # 训练用：包含 <BOS> 开头，形状 [B, T_dec]
        enc_outputs: torch.Tensor,             # [B, T_enc, enc_out_dim]
        enc_mask: torch.Tensor,                # [B, T_enc]，True=有效
        init_state: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ):
        """
        返回：
          logits: [B, T_dec-1, V] —— 预测 t=1..T_dec-1 的下一个词（与 tgt_ids[:,1:] 对齐）
          attn_weights: [B, T_dec-1, T_enc]
        """
        B, T_dec = tgt_ids.shape
        device = tgt_ids.device

        # y_in: 训练时的输入；y_out: 对齐的目标
        y_in  = tgt_ids[:, :-1]   # [B, T-1]，以 <BOS> 开头，删除结尾
        y_out = tgt_ids[:,  1:]   # [B, T-1]，以 下一个词/EOS 对齐，删除开头

        emb = self.dropout(self.embedding(y_in))  # [B, T-1, E]

        # 初始状态
        if init_state is None:
            # 如果不传，就默认全 0
            h_t = torch.zeros(self.num_layers, B, self.dec_hidden_size, device=device)
            c_t = torch.zeros(self.num_layers, B, self.dec_hidden_size, device=device)
        else:
            h_t, c_t = init_state

        # 逐步解码（teacher forcing）
        logits_list, attn_list = [], []
        for t in range(emb.size(1)):
            x_t = emb[:, t:t+1, :]                     # [B, 1, E]
            out_t, (h_t, c_t) = self.lstm(x_t, (h_t, c_t))
            h_top = out_t.squeeze(1)                   # [B, H_dec] （顶层1个时间步输出）

            # Attention 放在 LSTM 和输出层之间
            ctx_t, alpha_t = self.attn(h_top, enc_outputs, enc_mask)   # [B, H_enc], [B, T_enc]
            fused = torch.cat([h_top, ctx_t], dim=-1)                   # [B, H_dec+H_enc]
            readout = torch.tanh(self.readout(self.dropout(fused)))     # [B, E]
            logit_t = self.out(self.dropout(readout))                   # [B, V]

            logits_list.append(logit_t.unsqueeze(1))   # [B, 1, V]
            attn_list.append(alpha_t.unsqueeze(1))     # [B, 1, T_enc]

        logits = torch.cat(logits_list, dim=1)         # [B, T-1, V]
        attn_weights = torch.cat(attn_list, dim=1)     # [B, T-1, T_enc]

        # 缓存
        self.cache["y_in"] = y_in.detach()
        self.cache["emb"] = emb.detach()
        self.cache["attn"] = attn_weights.detach()

        return logits, y_out  # y_out 方便外面直接算 CrossEntropy(ignore_index=PAD)

    @torch.no_grad()
    def greedy_decode(
        self,
        bos_id: int,
        eos_id: int,
        max_len: int,
        enc_outputs: torch.Tensor,            # [B, T_enc, enc_out_dim]
        enc_mask: torch.Tensor,               # [B, T_enc]
        init_state: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ):
        """
        简单贪心解码（逐步取 argmax）
        返回：
          pred_ids: [B, L]（不含 BOS，遇 EOS 早停）
          attn_weights: [B, L, T_enc]
        """
        B = enc_outputs.size(0)
        device = enc_outputs.device

        if init_state is None:
            h_t = torch.zeros(self.num_layers, B, self.dec_hidden_size, device=device)
            c_t = torch.zeros(self.num_layers, B, self.dec_hidden_size, device=device)
        else:
            h_t, c_t = init_state

        y_t = torch.full((B, 1), bos_id, dtype=torch.long, device=device)  # [B,1]
        finished = torch.zeros(B, dtype=torch.bool, device=device)

        preds, attn_traj = [], []

        for _ in range(max_len):
            x_t = self.embedding(y_t)                          # [B,1,E]
            out_t, (h_t, c_t) = self.lstm(x_t, (h_t, c_t))     # [B,1,H_dec]
            h_top = out_t.squeeze(1)                           # [B,H_dec]

            ctx_t, alpha_t = self.attn(h_top, enc_outputs, enc_mask)    # [B,H_enc], [B,T_enc]
            fused = torch.cat([h_top, ctx_t], dim=-1)                    # [B,H_dec+H_enc]
            readout = torch.tanh(self.readout(fused))                    # [B,E]
            logit_t = self.out(readout)                                  # [B,V]
            next_id = logit_t.argmax(dim=-1)                             # [B]

            finished |= (next_id == eos_id)
            if finished.all():
                break

            preds.append(next_id.unsqueeze(1))           # [B,1]
            attn_traj.append(alpha_t.unsqueeze(1))       # [B,1,T_enc]

            y_t = next_id.unsqueeze(1)

        pred_ids = torch.cat(preds, dim=1)                   # [B,L]
        attn_weights = torch.cat(attn_traj, dim=1) if attn_traj else torch.empty(B,0,enc_outputs.size(1), device=device)
        return pred_ids, attn_weights
