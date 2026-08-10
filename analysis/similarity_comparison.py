"""
多品类推荐对比：验证模型对不同输入的区分能力
运行方式: python analysis/similarity_comparison.py
"""
import torch
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(__file__)), 'src'))
from rec_service import RecService

MODEL_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'model')

def main():
    svc = RecService(MODEL_DIR)
    
    test_keywords = ['牛奶', '洗衣液', '螺蛳粉', '鸡蛋', '牙膏', '大米']
    
    print('=' * 70)
    print('多品类推荐对比测试')
    print('=' * 70)
    
    all_results = []
    for kw in test_keywords:
        matches = [(iid, name) for iid, name in svc.item_names.items() if kw in name]
        if not matches:
            print(f'\n未找到包含「{kw}」的商品')
            continue
        
        iid = matches[0][0]
        name = matches[0][1]
        results = svc.recommend(user_seq=[iid], top_k=5, exclude_seen=True)
        
        print(f'\n输入: 「{name[:40]}」')
        for i, (rid, rname, score) in enumerate(results):
            cat = svc.item_cats.get(rid, '')
            print(f'  {i+1}. [{cat}] {rname[:40]}  score={score:.4f}')
            all_results.append({
                'input': name[:40],
                'rank': i+1,
                'category': cat,
                'item': rname[:40],
                'score': round(score, 4)
            })
    
    first_items = set()
    for r in all_results:
        if r['rank'] == 1:
            first_items.add(r['item'])
    
    print(f'\n{"=" * 70}')
    print(f'结论: {len(test_keywords)} 个不同品类输入，Top-1 推荐去重后仅 {len(first_items)} 种')
    if len(first_items) <= 2:
        print(f'      模型对不同品类输入几乎输出相同推荐，无区分能力')
    
    output_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'results', 'comparison_results.json')
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(all_results, f, ensure_ascii=False, indent=2)
    print(f'\n结果已保存到 results/comparison_results.json')

if __name__ == '__main__':
    main()
