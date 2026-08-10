"""
模型推理服务 — 加载导出的模型权重，提供推荐接口。

用法:
    from src.rec_service import RecService
    svc = RecService("model/")
    results = svc.recommend(user_id="12345", top_k=10)
    # results: [(item_id, item_name, score), ...]

    # 无历史用户（冷启动）：用热门或默认推荐
    results = svc.recommend(user_id=None, top_k=10)
"""

import json
import os
import numpy as np
import torch
import torch.nn as nn
from typing import List, Tuple, Optional, Dict


# ── 模型定义（与 pipeline_real.py 中的 SeqUserEncoder 严格一致）──

class SeqUserEncoder(nn.Module):
    """序列用户编码器 — 与 pipeline_real.py 完全一致的结构"""
    def __init__(self, embed_dim: int = 64, num_heads: int = 4, decay_gamma: float = 0.96):
        super().__init__()
        self.embed_dim = embed_dim
        self.decay_gamma = decay_gamma
        self.query = nn.Parameter(torch.randn(1, 1, embed_dim) * 0.02)
        self.attn = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True)
        self.decay_scale = nn.Parameter(torch.tensor(0.3))
        self.out_proj = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.ReLU(),
            nn.Linear(embed_dim, embed_dim),
        )

    def forward(self, seq_embs, mask):
        batch_size, max_len = seq_embs.size(0), seq_embs.size(1)
        positions = torch.arange(max_len, device=seq_embs.device, dtype=torch.float32)
        decay = self.decay_gamma ** (max_len - 1 - positions).clamp(min=0)
        decay = decay.unsqueeze(0).unsqueeze(-1)
        decay_weight = 1.0 - self.decay_scale * (1.0 - decay)
        seq_embs = seq_embs * decay_weight
        q = self.query.expand(batch_size, -1, -1)
        attn_out, _ = self.attn(q, seq_embs, seq_embs, key_padding_mask=~mask)
        user_emb = attn_out.squeeze(1)
        return self.out_proj(user_emb)


class RecService:
    """推荐服务：加载导出模型，提供 user_id → top-k 推荐"""

    def __init__(self, model_dir: str, device: str = "cpu"):
        self.model_dir = model_dir
        self.device = device

        # 加载元数据
        meta_path = os.path.join(model_dir, "metadata.json")
        with open(meta_path, "r") as f:
            self.meta = json.load(f)

        self.item_ids = self.meta["item_ids"]
        self.item_names = self.meta["item_names"]
        self.item_cats = self.meta.get("item_cats", {})
        self.embed_dim = self.meta["embed_dim"]
        self.default_user_emb = self.meta.get("default_user_emb", None)

        # 加载 item embeddings
        self.item_embs = torch.load(
            os.path.join(model_dir, "item_embeddings.pt"),
            map_location=device, weights_only=True,
        )

        # 构建 item_tower
        self.item_tower = nn.Sequential(
            nn.Linear(self.embed_dim, 128), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(128, self.embed_dim),
        ).to(device).eval()

        self.item_tower.load_state_dict(
            torch.load(os.path.join(model_dir, "item_tower.pt"),
                       map_location=device, weights_only=True)
        )

        # 构建 user_encoder
        self.user_encoder = SeqUserEncoder(
            embed_dim=self.embed_dim, num_heads=4,
        ).to(device).eval()

        self.user_encoder.load_state_dict(
            torch.load(os.path.join(model_dir, "user_encoder.pt"),
                       map_location=device, weights_only=True)
        )

        # 构建 item_id → embedding index 快速查找表
        self.id_to_idx = {iid: idx for idx, iid in enumerate(self.item_ids)}

        # 预计算 item tower 输出（推理时不变）
        with torch.no_grad():
            self.item_tower_embs = self.item_tower(self.item_embs.to(device))
        self.item_tower_embs = self.item_tower_embs / (
            self.item_tower_embs.norm(dim=1, keepdim=True) + 1e-8
        )

        # 计算 item 频率（用于 logQ debias）
        self.item_freq = self._compute_item_freq()

        print(f"RecService 已加载: {len(self.item_ids)} items, embed_dim={self.embed_dim}")

    def _compute_item_freq(self) -> torch.Tensor:
        """从 label 统计估算 item 流行度（简单均分）"""
        # 导出时未存精确频率，用均匀分布占位
        return torch.ones(len(self.item_ids), device=self.device) / len(self.item_ids)

    def _encode_user_sequence(self, item_ids: List[str]) -> torch.Tensor:
        """将用户行为序列编码为 user embedding"""
        if not item_ids:
            if self.default_user_emb is not None:
                return torch.tensor(self.default_user_emb, device=self.device).unsqueeze(0)
            # 回退：零向量
            return torch.zeros(1, self.embed_dim, device=self.device)

        # 收集序列中 item 的 embedding
        embs = []
        valid_ids = []
        for iid in item_ids:
            if iid in self.id_to_idx:
                embs.append(self.item_embs[self.id_to_idx[iid]])
                valid_ids.append(iid)
            else:
                continue

        if not embs:
            return torch.zeros(1, self.embed_dim, device=self.device)

        seq = torch.stack(embs).unsqueeze(0).to(self.device)  # [1, seq_len, D]
        mask = torch.ones(1, seq.size(1), dtype=torch.bool, device=self.device)

        with torch.no_grad():
            user_emb = self.user_encoder(seq, mask)
        return user_emb  # [1, D]

    def recommend(
        self,
        user_id: Optional[str] = None,
        user_seq: Optional[List[str]] = None,
        top_k: int = 10,
        exclude_seen: bool = True,
    ) -> List[Tuple[str, str, float]]:
        """
        推荐 top_k 个商品。

        参数:
            user_id: 用户 ID（日志用，不影响推荐）
            user_seq: 用户历史行为 item_id 列表（按时间顺序）
            top_k: 返回数量
            exclude_seen: 是否排除用户已见过的 item

        返回:
            [(item_id, item_name, score), ...]
        """
        # 编码用户
        user_emb = self._encode_user_sequence(user_seq or [])
        user_emb = user_emb / (user_emb.norm(dim=1, keepdim=True) + 1e-8)

        # 计算与所有 item 的余弦相似度
        with torch.no_grad():
            scores = (user_emb @ self.item_tower_embs.T).squeeze(0)  # [N]

            # logQ 推理 debias
            logQ = torch.log(self.item_freq + 1e-8)
            scores = scores - logQ

        scores = scores.cpu().numpy()

        # 排除已见过的 item
        seen_ids = set()
        if exclude_seen and user_seq:
            seen_ids = set(user_seq)

        # 排序取 top-k
        ranked_idx = np.argsort(scores)[::-1]
        results = []
        for idx in ranked_idx:
            iid = self.item_ids[idx]
            if iid in seen_ids:
                continue
            name = self.item_names.get(iid, iid)
            results.append((iid, name, float(scores[idx])))
            if len(results) >= top_k:
                break

        return results

    def recommend_for_user(
        self,
        user_id: str,
        user_behavior: Dict[str, List[str]],
        top_k: int = 10,
    ) -> List[Tuple[str, str, float]]:
        """
        用预加载的用户行为字典做推荐。

        参数:
            user_id: 用户 ID
            user_behavior: {user_id: [item_id, ...]} 字典
            top_k: 返回数量

        返回:
            [(item_id, item_name, score), ...]
        """
        seq = user_behavior.get(user_id, [])
        return self.recommend(user_id=user_id, user_seq=seq, top_k=top_k)

    def get_item_info(self, item_id: str) -> dict:
        """获取单个商品信息"""
        return {
            "item_id": item_id,
            "name": self.item_names.get(item_id, "未知"),
            "category": self.item_cats.get(item_id, ""),
        }


# ── 命令行测试 ──
if __name__ == "__main__":
    import sys
    model_dir = sys.argv[1] if len(sys.argv) > 1 else "model"
    svc = RecService(model_dir)

    # 演示：随机商品作为"用户兴趣"查询
    print("\n" + "=" * 60)
    print("🎯 冷启动用户（无历史）推荐 Top-10")
    print("=" * 60)
    for i, (iid, name, score) in enumerate(svc.recommend(top_k=10)):
        cat = svc.item_cats.get(iid, "")
        print(f"  {i+1:2d}. [{cat}] {name[:40]} (score={score:.4f})")

    # 用某个 item 作为"假用户兴趣"
    print("\n" + "=" * 60)
    sample_iid = svc.item_ids[0]
    print(f"🎯 以「{svc.item_names[sample_iid][:30]}」为兴趣推荐 Top-10")
    print("=" * 60)
    seq = [sample_iid]
    for i, (iid, name, score) in enumerate(svc.recommend(user_seq=seq, top_k=10, exclude_seen=True)):
        cat = svc.item_cats.get(iid, "")
        print(f"  {i+1:2d}. [{cat}] {name[:40]} (score={score:.4f})")
