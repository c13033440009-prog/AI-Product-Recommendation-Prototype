"""
统一推荐流水线 — 主入口

用法:
    # Mode A（仅商品数据，当前状态）
    python3 main_unified.py

    # Mode B（有交互统计 CSV）
    python3 main_unified.py --stats raw/item_stats.csv

    # Mode C（有用户行为 CSV）
    python3 main_unified.py --stats raw/item_stats.csv --behavior raw/user_behavior.csv
"""

import sys
import os
import argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.pipeline_real import UnifiedPipeline

EXCEL_PATH = os.path.expanduser(
    "~/Downloads/券商品_25375_882efb7a5f584ca89f9ac4ef991ee2d5.xlsx"
)


def main():
    parser = argparse.ArgumentParser(description="统一推荐流水线")
    parser.add_argument("--stats", type=str, default=None,
                        help="交互统计 CSV（SQL导出）")
    parser.add_argument("--behavior", type=str, default=None,
                        help="用户行为 CSV（user_id,item_id,label）")
    parser.add_argument("--top-k", type=int, default=10,
                        help="推荐数量")
    parser.add_argument("--export", type=str, default=None,
                        help="导出模型到指定目录（如 --export model/）")
    parser.add_argument("--demo", type=str, default=None,
                        help="加载已导出模型并交互演示（如 --demo model/）")
    args = parser.parse_args()

    pipeline = UnifiedPipeline(
        excel_path=EXCEL_PATH,
        interaction_csv=args.stats,
        behavior_csv=args.behavior,
        top_k=args.top_k,
    )
    if args.export:
        print(f"\n{'='*60}")
        print(f"📦 导出模型到: {args.export}")
        print(f"{'='*60}")
        pipeline.export_model(args.export)
    elif args.demo:
        from src.rec_service import RecService
        svc = RecService(args.demo)
        _run_demo(svc)
    else:
        pipeline.run()


def _run_demo(svc):
    """交互演示：冷启动 / 按商品 / 按用户 / 搜索"""
    print("\n" + "=" * 60)
    print("🛍️  电商推荐系统 — 交互演示")
    print("=" * 60)
    print(f"  · {len(svc.item_ids)} 个商品已就绪")
    print(f"  · embed_dim = {svc.embed_dim}")
    print()
    print("  命令:")
    print("    cold          — 冷启动推荐（无历史用户）")
    print("    cat <关键词>  — 搜索商品名，取其同类推荐")
    print("    show <序号>   — 查看冷启动列表第 N 个的相似推荐")
    print("    q             — 退出")
    print()

    last_cold = []  # 缓存上次 cold 结果用于 show 命令

    while True:
        try:
            cmd = input("demo> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n再见！")
            break

        if not cmd:
            continue
        if cmd == "q":
            break

        if cmd == "cold":
            results = svc.recommend(top_k=10)
            last_cold = results
            print(f"\n  🎯 冷启动推荐 Top-10（热门多样商品）")
            print(f"  {'─'*50}")
            for i, (iid, name, score) in enumerate(results):
                cat = svc.item_cats.get(iid, "—")
                print(f"  {i+1:2d}. [{cat}] {name[:40]}")
                print(f"       item_id={iid}  score={score:.4f}")
            print()

        elif cmd.startswith("cat "):
            keyword = cmd[4:].strip()
            matches = [
                iid for iid, name in svc.item_names.items()
                if keyword.lower() in name.lower()
            ]
            if not matches:
                print(f"  未找到包含「{keyword}」的商品\n")
                continue

            # 展示匹配结果
            print(f"\n  匹配 {len(matches)} 个商品:")
            for i, iid in enumerate(matches[:5]):
                print(f"    [{i}] {svc.item_names[iid][:50]}")
            print()

            sel = input(f"  选择序号 (0-{min(4, len(matches)-1)}): ").strip()
            try:
                idx = int(sel)
                query_id = matches[idx]
            except (ValueError, IndexError):
                print("  无效序号\n")
                continue

            results = svc.recommend(user_seq=[query_id], top_k=10, exclude_seen=True)
            print(f"\n  🎯 基于「{svc.item_names[query_id][:35]}」的推荐")
            print(f"  {'─'*55}")
            for i, (iid, name, score) in enumerate(results):
                cat = svc.item_cats.get(iid, "—")
                print(f"  {i+1:2d}. [{cat}] {name[:40]}")
                print(f"       score={score:.4f}")
            print()

        elif cmd.startswith("show "):
            try:
                idx = int(cmd[5:]) - 1
                if not last_cold:
                    print("  请先运行 cold 命令\n")
                    continue
                if idx < 0 or idx >= len(last_cold):
                    print(f"  序号需在 1-{len(last_cold)} 之间\n")
                    continue
                query_id = last_cold[idx][0]
                results = svc.recommend(user_seq=[query_id], top_k=10, exclude_seen=True)
                print(f"\n  🎯 基于「{svc.item_names[query_id][:35]}」的推荐")
                print(f"  {'─'*55}")
                for i, (iid, name, score) in enumerate(results):
                    cat = svc.item_cats.get(iid, "—")
                    print(f"  {i+1:2d}. [{cat}] {name[:40]}")
                    print(f"       score={score:.4f}")
                print()
            except ValueError:
                print("  用法: show <序号>\n")

        else:
            print("  未知命令。可用: cold, cat <关键词>, show <序号>, q\n")


if __name__ == "__main__":
    main()
