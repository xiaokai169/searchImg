"""
类目数据清洗 —— 把商城 app_category 原始表清洗成标准类目表，供商品同步时归一化类目。

数据来源: data/app_category.jsonl
  由 biz_prod.app_category 的 INSERT 导出逐行转成 JSON 数组，字段顺序:
  [id, parent_id, name(中文), name_en(英文), deleted]

清洗规则:
  1. deleted != 0 的行视为已删除（原表 deleted 存的是 id，非 0 即删），不进入标准类目表；
  2. 字符串规范化：NBSP/全角空格 → 普通空格、去首尾空白、合并连续空格；
     name_en 里的中文标点（，、）→ ", "，统一 ", " 与 " & " 两侧空格；
  3. 修正原表明显写错的 name_en（见 NAME_EN_FIXES，如 17「手机」原表写成 Headphone）；
  4. 父节点已删除/缺失的孤儿节点（如 112 农耕牧渔被删后的 113-123）挂为顶层，
     并标记 orphan，保证每条类目都有可用的 path；
  5. 计算类目路径 path_cn/path_en（顶层 > ... > 叶子）与顶层类目 top_cn/top_en——
     path 在"同名/重名类目"（卫生用品 x2、电源 x2、女性护理 x2…）下仍唯一，可作类型约束。

对外接口:
  clean_category(category_id=None, name_cn=None, name_en=None) -> dict
      返回 category_id / category_name / category_name_cn /
           category_path_cn / category_path_en / top_category_cn / top_category_en

命令行: python category_clean.py
  打印清洗报告，并生成 data/app_category_clean.json
"""
import json
import os
import re
from functools import lru_cache

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
RAW_PATH = os.path.join(ROOT_DIR, "data", "app_category.jsonl")
CLEAN_PATH = os.path.join(ROOT_DIR, "data", "app_category_clean.json")

# 原表明显写错/含义不符的 name_en（按 id 覆盖）
NAME_EN_FIXES = {
    17: "Smartphone",                  # 手机：原表写成 Headphone
    63: "Jewelry & Watches",           # 珠宝钟表：原表写成 luxury goods
    78: "Cleaning & Care",             # 清洁洗护：原表与 77 装饰摆件 重复
    115: "Dried Goods & Specialties",  # 干货特产：原表写成 Essential information
    136: "Anime, Games & Cards",       # 二次元&卡牌：原表写成 Anime & Game&Cards
    160: "Feminine Care",              # 女性护理：原表拼错 Feminie Care
    404: "Charging Equipment",         # 充电设备：原表写成 charging point
}

_WS_RE = re.compile(r"\s+")


def _norm_cn(s) -> str:
    """中文类目名清洗：统一空白"""
    s = str(s or "")
    for ch in (" ", "　", "\t", "\r", "\n"):
        s = s.replace(ch, " ")
    return _WS_RE.sub(" ", s).strip()


def _norm_en(s) -> str:
    """英文类目名清洗：统一空白 + 中文标点/& 两侧空格"""
    s = str(s or "")
    for ch in (" ", "　", "\t", "\r", "\n"):
        s = s.replace(ch, " ")
    s = _WS_RE.sub(" ", s).strip()
    s = s.replace("，", ", ").replace("、", ", ")
    s = re.sub(r"\s*,\s*", ", ", s)
    s = re.sub(r"\s*&\s*", " & ", s)
    return _WS_RE.sub(" ", s).strip()


def _to_int(v, default=0) -> int:
    try:
        return int(v)
    except (TypeError, ValueError):
        return default


def load_raw_rows(path: str = RAW_PATH) -> list[list]:
    """读取原始类目表（JSONL，每行 [id, parent_id, name, name_en, deleted]）"""
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            if len(r) < 5:
                continue
            rows.append(r)
    return rows


def build_clean_catalog(rows: list[list]) -> tuple[list[dict], dict]:
    """原始行 → (清洗后的类目列表, 清洗报告)"""
    raw = {}
    for r in rows:
        cid = _to_int(r[0], -1)
        if cid < 0:
            continue
        raw[cid] = {
            "id": cid,
            "parent_id": _to_int(r[1], 0) or None,
            "name_cn": _norm_cn(r[2]),
            "name_en": _norm_en(r[3]),
            "deleted": _to_int(r[4], 0),
        }

    report = {
        "total": len(raw),
        "deleted": 0,
        "active": 0,
        "orphans": [],          # 父节点已删/缺失，挂为顶层
        "name_en_fixed": [],    # [(id, 中文名, 旧英文, 新英文)]
        "dup_name_en": [],      # 重名英文（不同类目同名）
        "dup_name_cn": [],
    }

    active = {}
    for cid, r in raw.items():
        if r["deleted"] != 0:
            report["deleted"] += 1
            continue
        name_en = r["name_en"]
        if cid in NAME_EN_FIXES and name_en != NAME_EN_FIXES[cid]:
            report["name_en_fixed"].append([cid, r["name_cn"], name_en, NAME_EN_FIXES[cid]])
            name_en = NAME_EN_FIXES[cid]
        active[cid] = {
            "id": cid,
            "parent_id": r["parent_id"],
            "name_cn": r["name_cn"],
            "name_en": name_en,
            "raw_name_cn": r["name_cn"],
            "raw_name_en": r["name_en"],   # 修正前的原始英文名（用于判断接口给的名字是否与 id 匹配）
            "orphan": False,
        }

    # 孤儿节点：父节点不存在或已删除 → 挂为顶层
    for cid, c in active.items():
        pid = c["parent_id"]
        if pid is not None and pid not in active:
            report["orphans"].append([cid, c["name_cn"], pid])
            c["parent_id"] = None
            c["orphan"] = True

    report["active"] = len(active)

    # 计算路径（带环保护）
    def chain(cid: int) -> list[dict]:
        out, seen = [], set()
        cur = cid
        while cur is not None and cur in active and cur not in seen:
            seen.add(cur)
            out.append(active[cur])
            cur = active[cur]["parent_id"]
        out.reverse()
        return out

    cats = []
    for cid, c in active.items():
        ch = chain(cid)
        top = ch[0]
        cats.append({
            "id": cid,
            "parent_id": c["parent_id"],
            "name_cn": c["name_cn"],
            "name_en": c["name_en"],
            "raw_name_cn": c["raw_name_cn"],
            "raw_name_en": c["raw_name_en"],
            "path_cn": " / ".join(x["name_cn"] for x in ch),
            "path_en": " / ".join(x["name_en"] for x in ch),
            "top_id": top["id"],
            "top_cn": top["name_cn"],
            "top_en": top["name_en"],
            "depth": len(ch),
            "orphan": c["orphan"],
        })
    cats.sort(key=lambda x: x["id"])

    # 重名检测（name_en / name_cn）
    def dups(field: str):
        m: dict[str, list[int]] = {}
        for c in cats:
            m.setdefault(c[field], []).append(c["id"])
        return [[k, v] for k, v in m.items() if k and len(v) > 1]

    report["dup_name_en"] = dups("name_en")
    report["dup_name_cn"] = dups("name_cn")
    return cats, report


@lru_cache(maxsize=1)
def _catalog():
    cats, _ = build_clean_catalog(load_raw_rows())
    by_id = {c["id"]: c for c in cats}
    by_en: dict[str, list[dict]] = {}
    by_cn: dict[str, list[dict]] = {}
    for c in cats:
        by_en.setdefault(c["name_en"].casefold(), []).append(c)
        by_cn.setdefault(c["name_cn"], []).append(c)
    return cats, by_id, by_en, by_cn


def list_categories() -> list[dict]:
    """清洗后的全部标准类目（只读，供输入补全等场景使用）"""
    cats, _, _, _ = _catalog()
    return cats


def match_categories_by_name(query: str) -> list[dict]:
    """按查询词匹配标准类目名，作为「先匹配类型」的第一信号。

    三级匹配，命中靠前的一级就不往下一级找：
      1. 精确：类目中文名/英文名 == 查询词（如 手机→电子产品/手机、沙发→家居家具/沙发）；
      2. 前缀：类目名以查询词开头（如 电视机→电视机，家用音频…、冰箱→冰箱冰柜）；
      3. 包含：类目名包含查询词（如 无人机→相机，无人机配件、空调→空调系统及配件）。
    可能命中多个类目（如「空调」同时命中 空调系统及配件 / 空调系统），由调用方决定怎么用；
    匹配不到返回 []（如 椅子/吹风机/洗衣机 —— 它们不在类目名里，交给结果投票兜底）。
    """
    cats, _, _, _ = _catalog()
    q_cn = _norm_cn(query)
    q_en = _norm_en(query).casefold()
    if not q_cn and not q_en:
        return []

    exact = [c for c in cats
             if (q_cn and c["name_cn"] == q_cn) or (q_en and c["name_en"].casefold() == q_en)]
    if exact:
        return exact

    prefix = [c for c in cats
              if (q_cn and c["name_cn"].startswith(q_cn))
              or (q_en and c["name_en"].casefold().startswith(q_en))]
    if prefix:
        return prefix

    contains = [c for c in cats
                if (len(q_cn) >= 2 and q_cn in c["name_cn"])
                or (len(q_en) >= 3 and q_en in c["name_en"].casefold())]
    return contains


def _compatible(entry: dict, name_cn, name_en) -> bool:
    """接口给的类目名是否与标准类目表里的该类目一致（防止旧类目体系的 id 撞上标准表 id）"""
    in_en = _norm_en(name_en).casefold()
    in_cn = _norm_cn(name_cn)
    if not in_en and not in_cn:
        return True
    cand_en = {entry.get("name_en", "").casefold(), entry.get("raw_name_en", "").casefold()} - {""}
    cand_cn = {entry.get("name_cn", ""), entry.get("raw_name_cn", "")} - {""}
    return bool((in_en and in_en in cand_en) or (in_cn and in_cn in cand_cn))


def clean_category(category_id=None, name_cn=None, name_en=None) -> dict:
    """把商品携带的类目信息按清洗后的标准类目表归一化。

    解析优先级:
      1. category_id 命中标准类目表，且接口给的类目名与表里一致（或接口没给名字）
         → 直接取表里的干净类目（顺带纠正接口给的脏 name_en，如 17 手机 Headphone→Smartphone）；
         ⚠️ 商品数据里存在旧类目体系的 id（如 id=1 旧义是 Electronics & Appliances，
         标准表 id=1 是服装配饰），名字对不上时不能按 id 硬套，否则会张冠李戴；
      2. 否则按 name_en / name_cn 反查，唯一命中才采用（同名类目有歧义时不用）；
      3. 都不命中 → 原样清洗输入的名称，作为未知类目返回。

    返回字段可直接写进搜索文档:
      category_id, category_name, category_name_cn,
      category_path_cn, category_path_en, top_category_cn, top_category_en
    """
    _, by_id, by_en, by_cn = _catalog()
    cid = _to_int(category_id, 0)

    entry = by_id.get(cid)
    if entry is not None and not _compatible(entry, name_cn, name_en):
        entry = None
    if entry is None:
        for key, index in ((_norm_en(name_en).casefold(), by_en), (_norm_cn(name_cn), by_cn)):
            if key and key in index and len(index[key]) == 1:
                entry = index[key][0]
                break

    if entry is not None:
        return {
            "category_id": entry["id"],
            "category_name": entry["name_en"],
            "category_name_cn": entry["name_cn"],
            "category_path_cn": entry["path_cn"],
            "category_path_en": entry["path_en"],
            "top_category_cn": entry["top_cn"],
            "top_category_en": entry["top_en"],
        }

    # 未收录：退化为清洗后的原始名称
    n_cn = _norm_cn(name_cn)
    n_en = _norm_en(name_en)
    path_cn = n_cn or n_en
    path_en = n_en or n_cn
    return {
        "category_id": cid if cid > 0 else 0,
        "category_name": n_en,
        "category_name_cn": n_cn,
        "category_path_cn": path_cn,
        "category_path_en": path_en,
        "top_category_cn": path_cn,
        "top_category_en": path_en,
    }


def main() -> None:
    cats, report = build_clean_catalog(load_raw_rows())
    with open(CLEAN_PATH, "w", encoding="utf-8") as f:
        json.dump({"source": "data/app_category.jsonl", "categories": cats}, f,
                  ensure_ascii=False, separators=(",", ":"))

    print(f"原始类目 {report['total']} 条 → 有效 {report['active']} 条（删除 {report['deleted']} 条）")
    print(f"name_en 修正 {len(report['name_en_fixed'])} 条:")
    for cid, cn, old, new in report["name_en_fixed"]:
        print(f"  [{cid}] {cn}: {old!r} -> {new!r}")
    print(f"孤儿节点(父类目已删，挂为顶层) {len(report['orphans'])} 条: "
          f"{[o[0] for o in report['orphans']]}")
    print(f"重名 name_en {len(report['dup_name_en'])} 组:")
    for name, ids in report["dup_name_en"]:
        print(f"  {name!r}: ids={ids}")
    print(f"重名 name_cn {len(report['dup_name_cn'])} 组:")
    for name, ids in report["dup_name_cn"]:
        print(f"  {name!r}: ids={ids}")
    print(f"已写出清洗后的标准类目表: {CLEAN_PATH}")

    # 自检几条
    for cid in (17, 26, 78, 9, 113, 573):
        print(f"  clean_category({cid}) = {clean_category(category_id=cid)}")


if __name__ == "__main__":
    main()
