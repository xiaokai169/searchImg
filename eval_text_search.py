"""
文本搜索评测回归 —— 跑一组固定 query，检查两个核心指标：

  1) 类型准确率 path_precision：top-N 结果里落在期望类型路径（category_path_cn 前缀）的比例
  2) 首屏命中率 top_hit：期望商品 id 有多少出现在前 top_k 名里

用法:
  python eval_text_search.py                              # 默认打本机 http://127.0.0.1:5000
  python eval_text_search.py --base http://150.158.35.28:5000
  python eval_text_search.py --limit 20 --top-k 5

改完搜索逻辑（类型匹配 / 重排 / 权重）后跑一下，对比前后两次的指标，别凭感觉。
"""
import argparse

import requests

# query 期望：path = 期望结果所在的 category_path_cn 前缀；top_ids = 期望排在前 top_k 的商品 id
QUERIES = [
    {"q": "手机", "path": "电子产品 / 手机", "top_ids": [2655, 2656, 2657]},
    {"q": "手机配件", "path": "电子产品 / 手机配件"},
    {"q": "电视机", "path": "电子产品 / 电视机", "top_ids": [2675, 2676, 2677]},
    {"q": "冰箱", "path": "家用电器 / 冰箱冰柜"},
    {"q": "洗衣机", "path": "家用电器 / 洗衣设备", "top_ids": [4921, 4923]},
    {"q": "空调", "path": "装饰装修 / 空调系统及配件"},
    {"q": "吹风机", "path": "家用电器 / 小家电", "top_ids": [5035, 5036, 5037]},
    {"q": "无人机", "path": "电子产品 / 相机，无人机配件"},
    {"q": "椅子", "path": "家居家具"},
    {"q": "沙发", "path": "家居家具 / 沙发"},
    {"q": "床", "path": "家居家具 / 床"},
    {"q": "茶几", "path": "家居家具 / 客厅家具"},
    {"q": "办公桌", "path": "家居家具 / 书房/办公"},
    {"q": "床垫", "path": "家居家具 / 家纺布艺"},
    {"q": "衣柜", "path": "家居家具 / 储物收纳用具"},
    {"q": "手表", "path": "珠宝钟表 / 手表"},
    {"q": "智能手表", "path": "珠宝钟表 / 手表"},
    {"q": "充电宝", "path": "电子产品 / 智能设备"},
    {"q": "婴儿车", "path": "父母、儿童与玩具 / 婴童用品"},
    {"q": "瓷砖", "path": "装饰装修 / 瓷砖及配件"},
    {"q": "阀门", "path": "工具和硬件 / 阀门"},
    {"q": "连衣裙", "path": "服装配饰"},
    {"q": "macbook", "path": "电子产品 / 计算机软硬件"},
    {"q": "A95 backpack", "top_ids": [40]},
    {"q": "Xiaomi Pad 7S Pro", "top_ids": [4995]},
    {"q": "平板", "path": "电子产品", "top_ids": [2658, 2659, 2660, 4995]},
]

# 跨品类下拉回归：
#   应返回 category_options（结果跨多个顶层大类、无单一主导）；
#   不应弹下拉（共识已定到单一品类，或第二大类太小）。
AMBIGUOUS_QUERIES = ["插座", "电源", "充电器"]
UNAMBIGUOUS_QUERIES = ["手机", "空调", "椅子", "瓷砖"]


def run_one(base: str, q: str, limit: int, top_k: int) -> dict:
    r = requests.get(f"{base.rstrip('/')}/api/text_search",
                     params={"q": q, "limit": limit}, timeout=30)
    r.raise_for_status()
    payload = r.json()
    if payload.get("code") != 0:
        raise RuntimeError(f"接口错误: {payload}")
    data = payload["data"]
    return data


def check_ambiguous_queries(base: str, limit: int) -> list[str]:
    """跨品类下拉回归：返回问题列表（空 = 全部通过）"""
    problems = []
    print("\n===== 跨品类下拉 =====")
    for q in AMBIGUOUS_QUERIES:
        try:
            data = run_one(base, q, limit, 5)
        except Exception as e:
            problems.append(f"{q}: 请求失败 {e}")
            print(f"{q}: [ERR] {e}")
            continue
        opts = data.get("category_options") or []
        if not data.get("ambiguous") or len(opts) < 2:
            problems.append(f"{q}: 应返回跨品类候选，实际 ambiguous={data.get('ambiguous')} options={opts}")
            print(f"{q:<8} 未返回候选 ⚠ (ambiguous={data.get('ambiguous')})")
            continue
        # 选第一个候选再搜：结果应全部落在该大类
        opt = opts[0]
        ok, d2 = False, {}
        try:
            r = requests.get(f"{base.rstrip('/')}/api/text_search",
                             params={"q": q, "limit": limit,
                                     opt["field"]: opt["value"]}, timeout=30)
            d2 = r.json().get("data") or {}
            hits = d2.get("results") or []
            ok = bool(hits) and all(h.get("top_category_cn") == opt["value"] for h in hits)
        except Exception as e:
            print(f"{q}: 选中后重搜失败 {e}")
        print(f"{q:<8} options={[(o['label'], o['count']) for o in opts]} "
              f"→ 选「{opt['label']}」后 total={d2.get('total', 0)} "
              f"{'✅' if ok else '⚠ 结果与所选大类不一致'}")
        if not ok:
            problems.append(f"{q}: 选「{opt['label']}」后结果未全部落在该大类")
    for q in UNAMBIGUOUS_QUERIES:
        try:
            data = run_one(base, q, limit, 5)
        except Exception as e:
            problems.append(f"{q}: 请求失败 {e}")
            print(f"{q}: [ERR] {e}")
            continue
        opts = data.get("category_options") or []
        print(f"{q:<8} ambiguous={data.get('ambiguous')} "
              f"options={[(o['label'], o['count']) for o in opts]}")
        if data.get("ambiguous"):
            problems.append(f"{q}: 不应返回跨品类候选，实际 options={opts}")
    return problems


def main() -> None:
    ap = argparse.ArgumentParser(description="文本搜索评测回归")
    ap.add_argument("--base", default="http://127.0.0.1:5000", help="服务地址")
    ap.add_argument("--limit", type=int, default=20, help="每次请求返回条数")
    ap.add_argument("--top-k", type=int, default=5, help="首屏命中看前多少名")
    ap.add_argument("--verbose", action="store_true",
                    help="每条 query 打印前 top_k 名的 sales/price/stock，便于排查排序")
    args = ap.parse_args()

    n_path = n_top = 0
    sum_path = sum_top = 0.0
    problems = []

    for item in QUERIES:
        q = item["q"]
        try:
            data = run_one(args.base, q, args.limit, args.top_k)
        except Exception as e:
            print(f"[ERR] {q}: {e}")
            continue
        hits = data.get("results") or []
        applied = data.get("category_consensus_applied")
        names = data.get("category_consensus_names") or []

        path_prec = None
        if item.get("path") and hits:
            prefix = item["path"]
            ok = sum(1 for h in hits if str(h.get("category_path_cn") or "").startswith(prefix))
            path_prec = ok / len(hits)
            sum_path += path_prec
            n_path += 1
        elif item.get("path"):
            path_prec = 0.0
            sum_path += 0.0
            n_path += 1

        top_hit = None
        if item.get("top_ids"):
            top_ids = [h.get("id") for h in hits[: args.top_k]]
            got = sum(1 for i in item["top_ids"] if i in top_ids)
            top_hit = got / len(item["top_ids"])
            sum_top += top_hit
            n_top += 1

        flags = []
        if path_prec is not None and path_prec < 0.8:
            flags.append("类型混杂")
        if top_hit is not None and top_hit < 0.6:
            flags.append("首屏未命中")
        if flags:
            problems.append((q, flags))

        print(f"{q:<20} total={data.get('total', 0):<4} applied={str(applied):<5} "
              f"path_prec={'%.2f' % path_prec if path_prec is not None else '  - '} "
              f"top_hit={'%.2f' % top_hit if top_hit is not None else '  - '} "
              f"{('names=%s' % (names[:2],)) if names else ''} {('⚠' + '/'.join(flags)) if flags else ''}")
        shown = hits[: args.top_k if args.verbose else 3]
        for i, h in enumerate(shown, 1):
            extra = (f" | sales={h.get('sales')} price={h.get('price')} stock={h.get('stock')}"
                     if args.verbose else "")
            print(f"    {i}. {h.get('id'):>6} | {(h.get('category_path_cn') or '')[:22]:<22} | "
                  f"{(h.get('title_cn') or h.get('title') or '')[:30]}{extra}")

    print("\n===== 汇总 =====")
    if n_path:
        print(f"类型准确率(path_precision) 平均: {sum_path / n_path:.3f} ({n_path} 条 query)")
    if n_top:
        print(f"首屏命中率(top_{args.top_k})   平均: {sum_top / n_top:.3f} ({n_top} 条 query)")
    if problems:
        print(f"待改进 query {len(problems)} 条: {problems}")
    else:
        print("全部达标 ✅")

    amb_problems = check_ambiguous_queries(args.base, args.limit)
    if amb_problems:
        print(f"跨品类下拉问题 {len(amb_problems)} 条: {amb_problems}")
    else:
        print("跨品类下拉校验 ✅")


if __name__ == "__main__":
    main()
