"""
商城商品 → Meilisearch 同步（文本搜索第二档）
从商城 MySQL 商品表读数据 → 拼搜索文档 + 算 embedding 向量 → 写入 Meilisearch

用法:
  python text_sync.py                # 全量重建（临时索引构建完成后原子切换，线上不中断）
  python text_sync.py --ids 1,2,3    # 增量更新指定商品（改标题/价格/库存后调用）
  python text_sync.py --delete 4,5   # 删除指定商品

依赖环境变量（或直接改 config.py）:
  MALL_DB_HOST / MALL_DB_PORT / MALL_DB_USER / MALL_DB_PASSWORD / MALL_DB_NAME
  MALL_PRODUCT_SQL   （按实际表名/列名改，需返回约定别名列，见 config.py）
  MEILI_URL / MEILI_MASTER_KEY
"""
import argparse
import os
import re
import sys
import time
from datetime import datetime

import requests

from config import (
    MALL_DB_HOST, MALL_DB_PORT, MALL_DB_USER, MALL_DB_PASSWORD, MALL_DB_NAME,
    MALL_PRODUCT_SQL, MEILI_PRODUCTS_INDEX, TEXT_EMBED_BATCH_SIZE,
    ARAB_BEE_API_URL, ARAB_BEE_TOKEN, SYNC_PAGE_SIZE, DATABASE_PATH,
)
from text_utils import (
    strip_single_cjk_tokens,
    extract_keywords_cn, extract_keywords_en, extract_latin_tokens,
)
from category_clean import clean_category
from text_translate import fill_missing_english
import text_search


def _to_int(v, default=0):
    try:
        return int(v)
    except (TypeError, ValueError):
        return default


def _to_float(v, default=0.0):
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


def _to_ts(v) -> int:
    """时间 → unix 秒（Meilisearch 排序字段要求数值）。兼容 datetime / iso 字符串 / 毫秒时间戳"""
    if v is None:
        return 0
    if hasattr(v, "timestamp"):
        return int(v.timestamp())
    s = str(v).strip()
    if not s:
        return 0
    try:
        f = float(s)
        return int(f / 1000) if f > 1e12 else int(f)
    except ValueError:
        pass
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%d"):
        try:
            return int(datetime.strptime(s[:19], fmt).timestamp())
        except ValueError:
            continue
    return 0


def fetch_products_db(ids=None) -> list[dict]:
    """数据源：商城 MySQL（按 config.MALL_PRODUCT_SQL）"""
    try:
        import pymysql
    except ImportError:
        print("[ERROR] 缺少依赖 pymysql，请先执行: pip install pymysql")
        sys.exit(1)

    if not MALL_DB_USER or not MALL_DB_NAME:
        print("[ERROR] 请设置环境变量 MALL_DB_USER / MALL_DB_PASSWORD / MALL_DB_NAME"
              "（以及 MALL_DB_HOST / MALL_DB_PORT）")
        sys.exit(1)

    try:
        conn = pymysql.connect(
            host=MALL_DB_HOST, port=MALL_DB_PORT, user=MALL_DB_USER,
            password=MALL_DB_PASSWORD, database=MALL_DB_NAME, charset="utf8mb4",
            cursorclass=pymysql.cursors.DictCursor,
            connect_timeout=10, read_timeout=120,
        )
    except Exception as e:
        print(f"[ERROR] 连接商城 MySQL 失败: {e}")
        sys.exit(1)

    try:
        with conn.cursor() as cur:
            cur.execute(MALL_PRODUCT_SQL)
            rows = cur.fetchall()
    except Exception as e:
        print(f"[ERROR] 执行商品查询失败: {e}")
        print("  请检查 config.py 的 MALL_PRODUCT_SQL（或环境变量）与你们的表名/列名")
        sys.exit(1)
    finally:
        conn.close()

    if ids is not None:
        idset = {int(i) for i in ids}
        rows = [r for r in rows if _to_int(r.get("id"), -1) in idset]
    return [dict(r) for r in rows]


def _api_category(item: dict) -> str:
    """类目英文名：category（商城 app_category 新分类）优先，tags 只做兜底

    接口的 tags[0] 是旧类目体系（如 id=1 Electronics & Appliances / 电子家电），
    与商城 app_category 表不是一套；category 字段才是 app_category（如 id=4 男装）。
    """
    cat = item.get("category") or {}
    name = (cat.get("nameEn") or "").strip()
    if name:
        return name
    tags = item.get("tags") or []
    if tags:
        name = (tags[0].get("nameEn") or "").strip()
        if name:
            return name
    return "其他"


def _api_category_id(item: dict) -> int:
    """类目 id：category（app_category 新分类）优先，tags 兜底"""
    cat = item.get("category") or {}
    cid = _to_int(cat.get("id"), 0)
    if cid > 0:
        return cid
    tags = item.get("tags") or []
    if tags:
        cid = _to_int(tags[0].get("id"), 0)
        if cid > 0:
            return cid
    return 0


# 类目中文名候选字段（接口没有中文类目名时取不到就留空）
_CATEGORY_CN_KEYS = ("nameCn", "name_cn", "name")


def _api_category_cn(item: dict) -> str:
    """类目中文名：category（新分类）.nameCn/name_cn/name → tags[0] 兜底"""
    objs = []
    cat = item.get("category") or {}
    if cat:
        objs.append(cat)
    tags = item.get("tags") or []
    if tags:
        objs.append(tags[0])
    for obj in objs:
        if not isinstance(obj, dict):
            continue
        for k in _CATEGORY_CN_KEYS:
            v = str(obj.get(k) or "").strip()
            if v:
                # 若“中文名”值其实和英文名相同（接口只有一种语言），视为没有中文名
                en = str(obj.get("nameEn") or "").strip()
                return "" if v == en else v
    return ""


def _api_price(item: dict) -> float:
    """价格：启用变体里的最低价 → lowestPrice → statistic.price（单位分）/100"""
    prices = []
    for v in item.get("variants") or []:
        if v.get("enabled") is False:
            continue
        p = _to_float(v.get("price"), 0.0)
        if p > 0:
            prices.append(p)
    if prices:
        return min(prices)
    lp = _to_float(item.get("lowestPrice"), 0.0)
    if lp > 0:
        return lp
    st = item.get("statistic") or {}
    sp = _to_float(st.get("price"), 0.0)
    return round(sp / 100.0, 2) if sp > 0 else 0.0


def _api_stock(item: dict) -> int:
    """库存：启用变体的 stock 之和（变体 stock 为 null 视为无库存信息）"""
    total = 0
    found = False
    for v in item.get("variants") or []:
        if v.get("enabled") is False:
            continue
        s = v.get("stock")
        if s is None:
            continue
        found = True
        total += _to_int(s, 0)
    if found:
        return total
    return _to_int(item.get("stock"), 0)


def _api_sales(item: dict) -> int:
    """销量：item.sales 为 0/空时退化用 statistic.year_sale_num（年销量）"""
    s = item.get("sales")
    val = _to_int(s, 0) if s is not None else 0
    if val > 0:
        return val
    st = item.get("statistic") or {}
    return _to_int(st.get("year_sale_num"), val)


def fetch_products_from_api(ids=None) -> list[dict]:
    """数据源：Arab-Bee 产品列表接口（与 sync_products.py 同源：state=approved，分页拉到底）

    可用字段: id / nameEn(标题) / name(中文名) / img / category{id,name,nameEn} / tags
    类目: category 是商城 app_category 新分类（优先），tags 是旧类目体系（兜底）
    价格: variants[].price（最低）或 statistic.price(分)；库存: variants[].stock 之和；
    销量: item.sales 或 statistic.year_sale_num
    """
    if not ARAB_BEE_TOKEN:
        print("[ERROR] 未设置 ARAB_BEE_TOKEN 环境变量")
        sys.exit(1)

    auth = ARAB_BEE_TOKEN if ARAB_BEE_TOKEN.lower().startswith("bearer ") else f"Bearer {ARAB_BEE_TOKEN}"
    rows: list[dict] = []
    page = 1
    while True:
        try:
            resp = requests.get(
                ARAB_BEE_API_URL,
                params={"page": page, "size": SYNC_PAGE_SIZE, "state": "approved"},
                headers={"Authorization": auth}, timeout=30,
            )
            resp.raise_for_status()
            data = resp.json()
        except Exception as e:
            print(f"[ERROR] 第 {page} 页请求失败: {e}")
            sys.exit(1)
        items = data.get("items", [])
        if not items:
            break
        for item in items:
            # 规格属性值（颜色/容量等）：options[].values[].name + variants[].name
            attrs = []
            for opt in item.get("options") or []:
                for v in opt.get("values") or []:
                    nm = str(v.get("name") or "").strip()
                    if nm:
                        attrs.append(nm)
            for v in item.get("variants") or []:
                nm = str(v.get("name") or "").strip()
                if nm:
                    attrs.append(nm)
            ent = item.get("enterprise") or {}
            rows.append({
                "id": item.get("id"),
                "title": (item.get("nameEn") or "").strip(),
                "title_cn": (item.get("name") or "").strip(),
                # 摘要/卖点、规格属性、品牌 —— 生成关键词的原料
                "summary": (item.get("summary") or "").strip(),
                "summary_en": (item.get("summaryEn") or "").strip(),
                "attrs": " ".join(dict.fromkeys(attrs)),
                "brand": str(ent.get("name") or "").strip(),
                "brand_en": str(ent.get("nameEn") or "").strip(),
                "keywords": "",
                "category_id": _api_category_id(item),
                "category_name": _api_category(item),
                "category_name_cn": _api_category_cn(item),
                "price": _api_price(item),
                "stock": _api_stock(item),
                "sales": _api_sales(item),
                "image": (item.get("img") or "").split("?")[0],
                "created_at": (item.get("createTime") or item.get("createdAt")
                               or item.get("created_at") or 0),
            })
        page += 1
        time.sleep(0.5)     # 页间延迟，与 sync_products.py 一致，避免打爆接口

    print(f"[Sync] Arab-Bee API 拉取 {len(rows)} 条（{page - 1} 页）")
    if ids is not None:
        idset = {int(i) for i in ids}
        rows = [r for r in rows if _to_int(r.get("id"), -1) in idset]
    return rows


def fetch_products_from_image_db(ids=None) -> list[dict]:
    """数据源：图搜项目自己的 data/images.db（已由 sync_products.py 同步好的 approved 商品）"""
    import sqlite3

    if not os.path.exists(DATABASE_PATH):
        print(f"[ERROR] 找不到 {DATABASE_PATH}，请先跑 sync_products.py 同步图库")
        sys.exit(1)

    conn = sqlite3.connect(DATABASE_PATH)
    conn.row_factory = sqlite3.Row
    try:
        rows = conn.execute("""
            SELECT product_id AS id,
                   product_name AS title,
                   product_name_cn AS title_cn,
                   TRIM(COALESCE(keywords_cn, '') || ' ' || COALESCE(keywords_en, '')) AS keywords,
                   category AS category_name,
                   image_url AS image,
                   create_time AS created_at
            FROM images
            WHERE product_id IS NOT NULL AND product_id != ''
            ORDER BY id
        """).fetchall()
    finally:
        conn.close()

    out, seen = [], set()
    for r in rows:
        d = dict(r)
        pid = _to_int(d.get("id"), -1)
        if pid < 0 or pid in seen:
            continue
        seen.add(pid)
        d["category_id"] = 0        # images.db 只有类目名，没有类目 id
        out.append(d)

    print(f"[Sync] images.db 读取 {len(out)} 条")
    if ids is not None:
        idset = {int(i) for i in ids}
        out = [r for r in out if _to_int(r.get("id"), -1) in idset]
    return out


def apply_category_clean(row: dict) -> dict:
    """按清洗后的标准类目表（category_clean）归一化一行商品的类目字段。

    同步拿到数据后先做这一步：用 app_category 清洗表纠正/补全类目名、类目路径、
    顶层类目，再进入建文档、算向量等后续流程。
    """
    info = clean_category(
        category_id=row.get("category_id"),
        name_cn=row.get("category_name_cn"),
        name_en=row.get("category_name"),
    )
    row.update(info)
    return row


def fetch_products(ids=None, source: str = "db") -> list[dict]:
    """按数据源取商品: db=商城MySQL, api=Arab-Bee产品接口, image-db=图搜 data/images.db

    数据处理流水线（先处理完再做建文档/算向量/写入）:
      拉取 → ① 类目清洗（apply_category_clean）→ ② 英文名缺失用中文翻译补
      （fill_missing_english）→ ③ build_doc 里生成中英关键词 → ④ 算向量/写索引
    """
    if source == "api":
        rows = fetch_products_from_api(ids)
    elif source == "image-db":
        rows = fetch_products_from_image_db(ids)
    else:
        rows = fetch_products_db(ids)
    rows = [apply_category_clean(r) for r in rows]
    rows = fill_missing_english(rows)   # 英文标题缺失 → 用中文翻译补上
    return rows


def _gen_keywords_cn(*texts: str) -> set[str]:
    """中文关键词：对各段文本分别提取 bigram/trigram（不生成单字）后合并去重"""
    toks: set[str] = set()
    for t in texts:
        t = str(t or "").strip()
        if t:
            toks.update(extract_keywords_cn(t, include_single=False).split())
    return toks


_SUM_APP_CN_RE = re.compile(r"(适用|适用于|适配|兼容|可用于|广泛用于|应用于|用于)")
_SUM_APP_EN_RE = re.compile(
    r"\b(suitable for|applicable|compatible with|used for|for use with|widely used)\b", re.I)


def _summary_keyword_text(text: str, is_en: bool = False) -> str:
    """summary / summaryEn 生成关键词前，去掉「适用/适配/兼容…」应用场景分句。

    避免把场景词当商品关键词：如电线 summary 写「适用于微波炉、洗衣机等」→ 搜「洗衣机」
    会把 6 条电线搜出来，甚至把类型投票带偏。
    """
    if not text:
        return ""
    sep = r"[.;\n]" if is_en else r"[。；;\n]"
    rx = _SUM_APP_EN_RE if is_en else _SUM_APP_CN_RE
    parts = [p.strip() for p in re.split(sep, str(text)) if p.strip()]
    return " ".join(p for p in parts if not rx.search(p))


def _gen_keywords_en(*texts: str) -> set[str]:
    """英文关键词：分词去停用词后合并去重（带数字的型号 token 保留）"""
    toks: set[str] = set()
    for t in texts:
        t = str(t or "").strip()
        if t:
            toks.update(extract_keywords_en(t).split())
    return toks


def build_doc(row: dict) -> tuple[dict, str]:
    """一行商品 → (搜索文档, 计算向量用的 passage 文本)"""
    title = str(row.get("title") or "").strip()
    title_cn = str(row.get("title_cn") or "").strip()
    category_name = str(row.get("category_name") or "").strip()
    category_name_cn = str(row.get("category_name_cn") or "").strip()

    summary_cn = str(row.get("summary") or "").strip()
    summary_en = str(row.get("summary_en") or "").strip()
    attrs = str(row.get("attrs") or "").strip()
    # summary 里的「适用/适配」应用场景分句不进关键词（避免场景词跨类型污染）
    summary_cn_kw = _summary_keyword_text(summary_cn)
    summary_en_kw = _summary_keyword_text(summary_en, is_en=True)

    # 中英双语关键词：标题 + 卖点/规格摘要 + 规格属性(颜色等) + 类目
    # 不保留单字：Meilisearch 会把相邻单字当短语匹配，导致跨词误命中
    # （「机械手」的单字排成 `手 机` → 搜「手机」命中）；外部 keywords 串里的单字同样剔掉
    # 注：不把 enterprise（企业/经销商名）放进关键词，避免「贸易」「代理」「有限公司」这类噪声
    kw_cn_toks = _gen_keywords_cn(title_cn, summary_cn_kw, attrs, category_name_cn)
    # 英文关键词只喂英文文本：extract_keywords_en 只按 ASCII 标点切分，中文整句（逗号/顿号
    # 不切）会被当成一个超长 token 收进来（如「组电池仓，采用…降落伞、抛」），69% 的商品都中招；
    # 中文标题/摘要里的型号/拉丁词由下面的 extract_latin_tokens 单独抽（REDMI / S1 / 4GB…）
    kw_en_toks = _gen_keywords_en(title, summary_en_kw, category_name)
    # 英文标题缺失/翻译不全时，从中文文本里抽型号/拉丁词兜底（6C / S1 / REDMI / 4GB / 850W）
    kw_en_toks |= set(extract_latin_tokens(title_cn)) | set(extract_latin_tokens(summary_cn_kw))
    extra_kw = strip_single_cjk_tokens(row.get("keywords"))
    keywords = " ".join(x for x in (
        extra_kw,
        " ".join(sorted(kw_cn_toks)),
        " ".join(sorted(kw_en_toks)),
    ) if x).strip()

    doc = {
        "id": _to_int(row.get("id"), -1),
        "title": title,
        "title_cn": title_cn,
        "keywords": keywords,
        "category_id": _to_int(row.get("category_id"), 0),
        "category_name": category_name,
        "category_name_cn": category_name_cn,
        "category_path_cn": str(row.get("category_path_cn") or "").strip(),
        "category_path_en": str(row.get("category_path_en") or "").strip(),
        "top_category_cn": str(row.get("top_category_cn") or "").strip(),
        "top_category_en": str(row.get("top_category_en") or "").strip(),
        "price": _to_float(row.get("price"), 0.0),
        "stock": _to_int(row.get("stock"), 0),
        "sales": _to_int(row.get("sales"), 0),
        "image": str(row.get("image") or ""),
        "created_at": _to_ts(row.get("created_at")),
    }
    passage = " ".join(x for x in (title, title_cn, category_name_cn, category_name) if x).strip()
    return doc, passage or title


def build_docs(rows: list[dict]) -> tuple[list[dict], list[str]]:
    docs, passages = [], []
    for r in rows:
        doc, passage = build_doc(r)
        if doc["id"] < 0:
            continue
        docs.append(doc)
        passages.append(passage)
    return docs, passages


def embed_into_docs(docs: list[dict], passages: list[str]) -> None:
    """批量算文档向量，写进 doc['_vectors']"""
    from text_embedder import get_text_embedder
    embedder = get_text_embedder()
    total = len(passages)
    t0 = time.time()
    for i in range(0, total, TEXT_EMBED_BATCH_SIZE):
        chunk = passages[i:i + TEXT_EMBED_BATCH_SIZE]
        vecs = embedder.embed_documents(chunk)
        for j, vec in enumerate(vecs):
            docs[i + j]["_vectors"] = {
                text_search.EMBEDDER_NAME: [float(x) for x in vec]
            }
        done = min(i + TEXT_EMBED_BATCH_SIZE, total)
        if done % (TEXT_EMBED_BATCH_SIZE * 10) == 0 or done == total:
            print(f"  embedding {done}/{total}  耗时 {time.time() - t0:.1f}s")


def push_docs(index: str, docs: list[dict], batch_size: int = 200) -> None:
    total = len(docs)
    for i in range(0, total, batch_size):
        chunk = docs[i:i + batch_size]
        task = text_search.add_documents(chunk, index=index)
        if task.get("taskUid") is not None:
            text_search.wait_for_task(task["taskUid"], timeout=300)
        print(f"  写入 {min(i + batch_size, total)}/{total}")


def sync_full(source: str = "db") -> None:
    """全量重建：先建临时索引灌数据，完成后原子 swap，避免线上空窗"""
    rows = fetch_products(source=source)
    print(f"[Sync] 数据源 {source}，共 {len(rows)} 条商品")
    if not rows:
        print("[Sync] 没有商品，退出")
        return

    docs, passages = build_docs(rows)
    print(f"[Sync] 构建 {len(docs)} 条文档，开始计算向量...")
    embed_into_docs(docs, passages)

    main_idx = MEILI_PRODUCTS_INDEX
    tmp_idx = f"{main_idx}_rebuild_tmp"

    if text_search.index_exists(tmp_idx):
        text_search.delete_index(tmp_idx)

    if not text_search.index_exists(main_idx):
        # 首次：直接建主索引
        text_search.ensure_index(main_idx)
        push_docs(main_idx, docs)
        print(f"[Sync] 首次构建完成: {main_idx} = {len(docs)} 条")
        return

    # 已存在：临时索引（带同样设置）→ 灌数据 → 原子切换 → 删旧
    text_search.ensure_index(tmp_idx)
    push_docs(tmp_idx, docs)
    text_search.swap_indexes([main_idx, tmp_idx])
    text_search.delete_index(tmp_idx)     # 切换后 tmp 里是旧数据
    print(f"[Sync] 全量重建完成并已切换: {main_idx} = {len(docs)} 条")


def sync_ids(ids: list[int], source: str = "db") -> None:
    """增量更新：按商品 id 重新生成文档并覆盖写入"""
    rows = fetch_products(ids, source=source)
    print(f"[Sync] 增量更新 {len(ids)} 个 id，数据源 {source} 命中 {len(rows)} 条")
    if not rows:
        return
    docs, passages = build_docs(rows)
    embed_into_docs(docs, passages)
    text_search.ensure_index(MEILI_PRODUCTS_INDEX)
    push_docs(MEILI_PRODUCTS_INDEX, docs)
    print(f"[Sync] 增量更新完成: {len(docs)} 条")


def delete_ids(ids: list[int]) -> None:
    text_search.delete_documents(ids, index=MEILI_PRODUCTS_INDEX)
    print(f"[Sync] 已删除 {len(ids)} 个文档: {ids}")


def _parse_ids(s: str) -> list[int]:
    out = []
    for x in s.split(","):
        x = x.strip()
        if x:
            out.append(int(x))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="商品 → Meilisearch 同步（文本搜索第二档）")
    ap.add_argument("--source", choices=["db", "api", "image-db"],
                    default=os.environ.get("TEXT_SYNC_SOURCE", "db"),
                    help="数据源: db=商城MySQL(默认), api=Arab-Bee产品接口, image-db=图搜data/images.db")
    ap.add_argument("--ids", help="增量更新指定商品 id，逗号分隔")
    ap.add_argument("--delete", help="删除指定商品 id，逗号分隔")
    args = ap.parse_args()

    if args.delete:
        delete_ids(_parse_ids(args.delete))
        return
    if args.ids:
        sync_ids(_parse_ids(args.ids), source=args.source)
        return
    sync_full(source=args.source)


if __name__ == "__main__":
    main()
