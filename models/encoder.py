from typing import Optional, Tuple, Dict
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


class Encoder(nn.Module):
    """
    Encoder: Embedding -> (Bi)LSTM
    - 支持注入外部 embedding（便于与 Decoder 权重共享）；否则内部创建
    - 支持动态 padding（给 lengths 则自动 pack/pad）
    - 缓存中间变量，方便调试/可视化（self.cache）
    - 提供双向状态合并策略：'concat' 或 'sum'
    """

    def __init__(
        self,
        # 仅在内部创建nn.Embedding时使用，表示词表大小（num_embeddings）。如果传入了embedding，这个值不会被真正用到
        vocab_size: int,
        emb_dim: int = 256,
        hidden_size: int = 256,
        num_layers: int = 1,
        padding_idx: int = 0,
        dropout: float = 0.1,
        bidirectional: bool = True,
        merge_bi: str = "concat",           # 'concat' 或 'sum'
        embedding: Optional[nn.Embedding] = None  # 传同一个 embedding 以实现权重共享
    ):
        super().__init__()

        assert merge_bi in ("concat", "sum"), "merge_bi 必须是 'concat' 或 'sum'"

        # Embedding（可注入以便与 Decoder 共享）
        if embedding is None:
            self.embedding = nn.Embedding(
                num_embeddings=vocab_size,
                embedding_dim=emb_dim,
                padding_idx=padding_idx
            )
        else:
            self.embedding = embedding

        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity() # nn.Identity()是一个恒等映射（占位符）

        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.bidirectional = bidirectional
        self.merge_bi = merge_bi
        self.padding_idx = padding_idx

        self.lstm = nn.LSTM(
            input_size=emb_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True, # batch_size放在第一维
            dropout=dropout if num_layers > 1 else 0.0,  # PyTorch 约定：num_layers>1 才生效
            bidirectional=bidirectional
        )

        # 缓存中间变量（最近一次 forward）
        self.cache: Dict[str, torch.Tensor] = {}

    @property
    def output_size(self) -> int:
        """
        返回时间步输出特征维度（合并双向后的维度）
        """
        if not self.bidirectional:
            return self.hidden_size
        return self.hidden_size * 2 if self.merge_bi == "concat" else self.hidden_size

    def forward(
        self,
        src_ids: torch.Tensor,            # [B, T]
        lengths: Optional[torch.Tensor] = None  # [B]（真实长度，未补齐的长度）
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        前向计算
        Args:
            src_ids:  输入序列 id，形状 [B, T]
            lengths:  每个序列的真实长度（可选；提供则使用 pack 提速）
        Returns:
            outputs:  时间步输出，形状 [B, T, D_out]，D_out = output_size
            h_last:   合并方向后的最终隐状态，形状 [num_layers, B, H_out]
            c_last:   合并方向后的最终记忆状态，形状 [num_layers, B, H_out]
            src_mask: padding 位置为 False 的 mask，形状 [B, T]
        """
        device = src_ids.device
        src_mask = (src_ids != self.padding_idx)  # [B, T]，逐元素

        # 1) Embedding
        emb = self.embedding(src_ids)            # [B, T, emb_dim]
        emb = self.dropout(emb)

        # 2) (可选) pack 以跳过 PAD 的无效计算
        if lengths is not None:
            # enforce_sorted=False 允许未按长度排序的 batch
            packed = pack_padded_sequence(
                emb, lengths.cpu(), batch_first=True, enforce_sorted=False
            )
            packed_out, (h_n, c_n) = self.lstm(packed)
            outputs, _ = pad_packed_sequence(packed_out, batch_first=True)
            # pad 回来后，outputs 形状 [B, T_max_in_batch, H*dir]
        else:
            outputs, (h_n, c_n) = self.lstm(emb)  # outputs: [B, T, H*dir]

        # 3) 处理双向与层合并
        # h_n/c_n: 形状 [num_layers * num_directions, B, hidden_size]
        if self.bidirectional:
            # 拆成 [num_layers, num_directions, B, hidden_size]
            num_directions = 2
            h_n = h_n.view(self.num_layers, num_directions, -
                           1, self.hidden_size)
            c_n = c_n.view(self.num_layers, num_directions, -
                           1, self.hidden_size)

            if self.merge_bi == "concat":
                # 拼接方向维度 -> [num_layers, B, hidden*2]
                h_last = torch.cat([h_n[:, 0], h_n[:, 1]], dim=-1)
                c_last = torch.cat([c_n[:, 0], c_n[:, 1]], dim=-1)
                # 同时把时间步输出也从 H*2 保持为 H*2，无需再处理
            else:  # 'sum'
                h_last = h_n[:, 0] + h_n[:, 1]  # [num_layers, B, hidden]
                c_last = c_n[:, 0] + c_n[:, 1]
                # 时间步输出也需要把两个方向相加（outputs 当前是 H*2）
                B, T, HD2 = outputs.shape
                assert HD2 == self.hidden_size * 2
                outputs = outputs.view(B, T, 2, self.hidden_size).sum(
                    dim=2)  # -> [B, T, hidden]
        else:
            # 单向，形状直接整理为 [num_layers, B, hidden]
            h_last = h_n
            c_last = c_n
            # outputs: [B, T, hidden]

        # 4) 缓存中间变量，便于调试/可视化
        self.cache["src_ids"] = src_ids.detach()
        self.cache["src_mask"] = src_mask.detach()
        self.cache["emb"] = emb.detach()
        self.cache["outputs"] = outputs.detach()
        self.cache["h_last"] = h_last.detach()
        self.cache["c_last"] = c_last.detach()

        return outputs, h_last, c_last, src_mask
