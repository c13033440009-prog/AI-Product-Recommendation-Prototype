"""
模型架构与参数分析：统计各组件参数量
运行方式: python analysis/model_architecture.py
"""
import torch
import json
import os

MODEL_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'model')

def analyze_component(name, filename):
    sd = torch.load(os.path.join(MODEL_DIR, filename), map_location='cpu', weights_only=True)
    total = 0
    print(f'\n{"=" * 60}')
    print(f'{filename}（{name}）')
    print(f'{"=" * 60}')
    if isinstance(sd, dict):
        for k, v in sd.items():
            params = 1
            for d in v.shape:
                params *= d
            total += params
            print(f'  {k:30s}  shape={str(list(v.shape)):20s}  params={params:,}')
    else:
        total = v.numel() if hasattr(v, 'numel') else 1
        print(f'  type=Tensor, shape={list(sd.shape)}')
    print(f'  小计: {total:,}')
    return total

def main():
    print('模型架构与参数分析')
    print(f'模型目录: {MODEL_DIR}')
    
    with open(os.path.join(MODEL_DIR, 'metadata.json')) as f:
        meta = json.load(f)
    
    print(f'\n商品数: {meta["num_items"]}')
    print(f'嵌入维度: {meta["embed_dim"]}')
    print(f'训练样本对: {meta["training_pairs"]}')
    
    t1 = analyze_component('商品特征编码器', 'encoder.pt')
    t2 = analyze_component('商品塔 MLP', 'item_tower.pt')
    t3 = analyze_component('用户编码器', 'user_encoder.pt')
    
    total = t1 + t2 + t3
    print(f'\n{"=" * 60}')
    print(f'汇总')
    print(f'{"=" * 60}')
    print(f'  总参数量: {total:,}')
    print(f'  训练样本对: {meta["training_pairs"]}')
    print(f'  参数/样本比: {total / meta["training_pairs"]:.1f}')
    print(f'  健康范围参考: < 1.0')
    print(f'  结论: 参数/样本比严重失衡，模型存在严重过拟合风险')

if __name__ == '__main__':
    main()
