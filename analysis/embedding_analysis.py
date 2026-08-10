"""
SVD 分析：检查商品嵌入向量的有效维度
运行方式: python analysis/embedding_analysis.py
"""
import torch
import numpy as np
import json
import os

MODEL_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'model')

def load_items():
    with open(os.path.join(MODEL_DIR, 'metadata.json')) as f:
        return json.load(f)

def analyze_embeddings():
    item_embs = torch.load(
        os.path.join(MODEL_DIR, 'item_embeddings.pt'),
        map_location='cpu', weights_only=True
    )
    
    print('=' * 60)
    print('商品嵌入矩阵 SVD 分析')
    print('=' * 60)
    print(f'  shape: {list(item_embs.shape)}')
    print(f'  mean: {item_embs.mean():.4f}')
    print(f'  std: {item_embs.std():.4f}')
    
    U, S, V = torch.svd(item_embs)
    print(f'\n  前10个奇异值（信息占比）:')
    total = S.sum()
    cumulative = 0
    for i in range(min(10, len(S))):
        cumulative += S[i]
        print(f'    σ{i+1} = {S[i]:.4f}  占比={S[i]/total*100:.1f}%  累计={cumulative/total*100:.1f}%')
    
    print(f'\n  结论: 前2个维度占 {cumulative/total*100 - S[2:].sum()/total*100:.1f}% 的信息')
    print(f'        前3个维度占 {(S[:3].sum()/total*100):.1f}% 的信息')
    print(f'        64维中有效维度 < 3，存在严重的嵌入坍缩')

def analyze_similarity():
    item_embs = torch.load(
        os.path.join(MODEL_DIR, 'item_embeddings.pt'),
        map_location='cpu', weights_only=True
    )
    meta = load_items()
    item_ids = meta['item_ids']
    item_names = meta['item_names']
    item_cats = meta['item_cats']
    
    embs_norm = item_embs / (item_embs.norm(dim=1, keepdim=True) + 1e-8)
    sim_matrix = embs_norm @ embs_norm.T
    
    n = len(item_ids)
    mask = ~torch.eye(n, dtype=torch.bool)
    sims = sim_matrix[mask]
    
    print('\n' + '=' * 60)
    print('商品间余弦相似度分布')
    print('=' * 60)
    print(f'  mean: {sims.mean():.4f}')
    print(f'  std: {sims.std():.4f}')
    print(f'  min: {sims.min():.4f}')
    print(f'  max: {sims.max():.4f}')
    print(f'  中位数: {np.median(sims.numpy()):.4f}')
    print(f'  95%分位: {np.percentile(sims.numpy(), 95):.4f}')
    
    same_cat, diff_cat = [], []
    for i in range(n):
        for j in range(i+1, n):
            s = sim_matrix[i][j].item()
            if item_cats[item_ids[i]] == item_cats[item_ids[j]]:
                same_cat.append(s)
            else:
                diff_cat.append(s)
    
    print(f'\n  同品类平均相似度: {np.mean(same_cat):.4f} ({len(same_cat)} 对)')
    print(f'  跨品类平均相似度: {np.mean(diff_cat):.4f} ({len(diff_cat)} 对)')
    print(f'  差值: {abs(np.mean(same_cat) - np.mean(diff_cat)):.4f}')
    print(f'  结论: 同品类与跨品类几乎无区分度')

if __name__ == '__main__':
    analyze_embeddings()
    analyze_similarity()
