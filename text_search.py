"""
文本搜索 — Meilisearch 关键词 + 向量混合检索（第二档）
- 索引设置：字段权重 / 可过滤可排序字段 / userProvided embedder
- 被 app.py 的 /api/text_search 调用；索引数据由 text_sync.py 写入
"""
import math
import re
import time
from collections import Counter

import requests

from config import (
    MEILI_URL, MEILI_MASTER_KEY, MEILI_PRODUCTS_INDEX, TEXT_EMBED_DIM,
    TEXT_SEARCH_SEMANTIC_RATIO, TEXT_SEARCH_SEMANTIC_MIN_COS,
    TEXT_SEARCH_SEMANTIC_REL_MARGIN,
    TEXT_SEARCH_SEMANTIC_FALLBACK, TEXT_SEARCH_SEMANTIC_FALLBACK_RATIO,
    TEXT_SEARCH_CATEGORY_CONSENSUS, TEXT_SEARCH_CATEGORY_CONSENSUS_TOP_N,
    TEXT_SEARCH_CATEGORY_CONSENSUS_MIN_SHARE,
    TEXT_SEARCH_CATEGORY_CONSENSUS_PATH_MIN_SHARE,
    TEXT_SEARCH_CATEGORY_CONSENSUS_FALLBACK_SHARE,
    TEXT_SEARCH_AMBIGUOUS_ENABLED, TEXT_SEARCH_AMBIGUOUS_MIN_COUNT,
    TEXT_SEARCH_AMBIGUOUS_SECOND_RATIO, TEXT_SEARCH_AMBIGUOUS_MAX_OPTIONS,
    TEXT_SEARCH_TAXONOMY_MIN_HITS,
    TEXT_SEARCH_RERANK_ENABLED, TEXT_SEARCH_RERANK_MIN_POOL,
    TEXT_SEARCH_RERANK_WEIGHTS,
)
from category_clean import match_categories_by_name

# 返回给前端的字段（不返回 _vectors，避免几百个浮点占满响应）
DOC_FIELDS = [
    "id", "title", "title_cn", "keywords", "category_id", "category_name",
    "category_name_cn", "category_path_cn", "category_path_en",
    "top_category_cn", "top_category_en",
    "price", "stock", "sales", "image", "created_at",
]

EMBEDDER_NAME = "default"

# 友好的排序别名 → Meilisearch 排序表达式
_ALLOWED_SORTS = {
    "price_asc": "price:asc",
    "price_desc": "price:desc",
    "sales_desc": "sales:desc",
    "newest": "created_at:desc",
    "created_desc": "created_at:desc",
}
_SORT_FIELDS = {"price", "sales", "created_at"}


class MeiliError(RuntimeError):
    def __init__(self, message: str, status_code: int | None = None):
        super().__init__(message)
        self.status_code = status_code


def _request(method: str, path: str, payload=None, timeout: int = 30):
    """Meilisearch HTTP 请求（统一错误处理）"""
    url = f"{MEILI_URL.rstrip('/')}{path}"
    headers = {"Content-Type": "application/json"}
    if MEILI_MASTER_KEY:
        headers["Authorization"] = f"Bearer {MEILI_MASTER_KEY}"
    resp = requests.request(method, url, json=payload, headers=headers, timeout=timeout)
    if resp.status_code >= 400:
        raise MeiliError(
            f"Meilisearch {method} {path} 失败: {resp.status_code} {resp.text[:300]}",
            resp.status_code,
        )
    try:
        return resp.json() if resp.content else {}
    except ValueError:
        return {}


def wait_for_task(task_uid: int, timeout: float = 120.0, interval: float = 0.2):
    """轮询 Meilisearch 异步任务，直到 succeeded / failed / 超时"""
    deadline = time.time() + timeout
    while time.time() < deadline:
        task = _request("GET", f"/tasks/{task_uid}")
        status = task.get("status")
        if status == "succeeded":
            return task
        if status == "failed":
            err = task.get("error") or {}
            raise MeiliError(
                f"Meilisearch 任务失败: {err.get('code')} {err.get('message')}"
            )
        time.sleep(interval)
    raise MeiliError(f"Meilisearch 任务超时: taskUid={task_uid}")


def index_exists(index: str | None = None) -> bool:
    idx = index or MEILI_PRODUCTS_INDEX
    try:
        _request("GET", f"/indexes/{idx}")
        return True
    except MeiliError as e:
        if e.status_code == 404:
            return False
        raise


def ensure_index(index: str | None = None, wait: bool = True):
    """
    建索引并写入检索设置（幂等，可重复调用）。
    - searchableAttributes 顺序 = 权重：标题 > 中文标题 > 关键词
      （category_name 只作过滤/展示，不参与全文检索 —— 类目名只有英文，
        让它参与检索会导致中英文搜同一类目时命中数严重不对称）
    - filterable / sortable：供筛选和排序
    - synonyms：置空（跨语言匹配交给语义向量，不维护手工同义词表）
    - embedders：userProvided，维度 = TEXT_EMBED_DIM（向量由 text_sync.py 写入）
    """
    idx = index or MEILI_PRODUCTS_INDEX

    # 创建索引（已存在则忽略）
    try:
        task = _request("POST", "/indexes", {"uid": idx, "primaryKey": "id"})
        if wait and task.get("taskUid") is not None:
            wait_for_task(task["taskUid"])
    except MeiliError as e:
        if "index_already_exists" not in str(e):
            raise

    # 旧版 Meilisearch 的向量功能需要先开实验开关；新版无此字段则忽略
    try:
        _request("POST", "/experimental-features", {"vectorStore": True})
    except Exception:
        pass

    settings = {
        "searchableAttributes": ["title", "title_cn", "keywords"],
        "filterableAttributes": [
            "id", "category_id", "category_name", "category_name_cn",
            "category_path_cn", "category_path_en",
            "top_category_cn", "top_category_en",
            "price", "stock", "sales",
        ],
        "sortableAttributes": ["price", "sales", "created_at"],
        # sort 放最前：无 sort 参数时该规则不生效（正常走相关性）；
        # 传了 sort（用户点"价格/销量排序"）时严格按该字段排序，不被相关性打散。
        # exactness 提到 words 前面（「搜药出药柜」）：默认 words 在前 + 前缀匹配下，
        # 单字/短词查询靠前缀连带的词（药→药品/药柜/药水…）与整词命中同等对待；
        # 先按精确词命中排，前缀/错字命中的靠后（前缀匹配本身保留，不影响边输边搜）。
        "rankingRules": ["sort", "exactness", "words", "typo", "proximity", "attribute"],
        "synonyms": {},   # 清掉旧版写入的同义词表
        "embedders": {
            EMBEDDER_NAME: {"source": "userProvided", "dimensions": TEXT_EMBED_DIM}
        },
    }
    task = _request("PATCH", f"/indexes/{idx}/settings", settings)
    if wait and task.get("taskUid") is not None:
        wait_for_task(task["taskUid"], timeout=180)
    return task


def _quote(value: str) -> str:
    """Meilisearch filter 字符串字面量转义"""
    return '"' + str(value).replace("\\", "\\\\").replace('"', '\\"') + '"'


def build_filter(category_id=None, category_name=None,
                 price_min=None, price_max=None, in_stock=None,
                 category_path_cn=None, top_category_cn=None) -> str:
    """拼 Meilisearch filter 表达式；参数非法时抛 ValueError（接口层转 400）

    category_path_cn / top_category_cn 支持单个值或列表（跨品类下拉选中的候选大类走这里过滤）。
    """
    clauses = []
    if category_id not in (None, ""):
        try:
            clauses.append(f"category_id = {int(category_id)}")
        except (TypeError, ValueError):
            raise ValueError(f"category_id 非法: {category_id}")
    if category_name:
        clauses.append(f"category_name = {_quote(category_name)}")
    for field, value in (("category_path_cn", category_path_cn),
                         ("top_category_cn", top_category_cn)):
        if value in (None, "", [], ()):
            continue
        values = value if isinstance(value, (list, tuple, set)) else [value]
        values = [str(v).strip() for v in values if str(v).strip()]
        if values:
            clauses.append(field + " IN [" + ", ".join(_quote(v) for v in values) + "]")
    if price_min not in (None, ""):
        try:
            clauses.append(f"price >= {float(price_min)}")
        except (TypeError, ValueError):
            raise ValueError(f"price_min 非法: {price_min}")
    if price_max not in (None, ""):
        try:
            clauses.append(f"price <= {float(price_max)}")
        except (TypeError, ValueError):
            raise ValueError(f"price_max 非法: {price_max}")
    if in_stock in (True, "1", "true", "True", 1):
        clauses.append("stock > 0")
    return " AND ".join(clauses)


def _normalize_sort(sort: str | None) -> str | None:
    if not sort:
        return None
    expr = _ALLOWED_SORTS.get(sort, sort)
    field, _, direction = expr.partition(":")
    direction = direction.lower()
    if field not in _SORT_FIELDS or direction not in ("asc", "desc"):
        allowed = sorted(_ALLOWED_SORTS) + sorted(f"{f}:asc" for f in _SORT_FIELDS)
        raise ValueError(f"不支持的排序: {sort}（可选: {', '.join(allowed)}）")
    return f"{field}:{direction}"


def _probe_dominant_categories(idx: str, payload: dict):
    """品类共识探测：拿首轮 top-N 结果按类目投票。

    返回 (主导类目路径, 路径过滤字段, 主导顶层大类, 大类过滤字段)。
    - 类目路径 category_path_cn（如「电子产品 / 手机」，唯一）：占比 >= PATH_MIN_SHARE 才算主导；
    - 路径不够集中时（如「椅子」散在 书房/办公、客厅家具 等多个子类）用顶层大类
      top_category_cn（如「家居家具」，占比 >= MIN_SHARE）兜底，避免过细的子类把同类商品切碎；
    - 老索引没有路径/大类字段时回退到 category_name 投票并用 category_name 过滤。
    探测查询与主查询一样用 matchingStrategy=all，避免丢词补位的结果污染投票。
    """
    probe_payload = {
        k: payload[k] for k in ("q", "vector", "hybrid") if k in payload
    }
    probe_payload["matchingStrategy"] = "all"
    probe_payload["limit"] = TEXT_SEARCH_CATEGORY_CONSENSUS_TOP_N
    probe_payload["attributesToRetrieve"] = [
        "id", "category_id", "category_name", "category_path_cn", "top_category_cn",
    ]
    # 类型投票只在 title / title_cn 上搜：summary 派生的 keyword 常含"适用/适配"场景词
    # （如电线 summary 写「适用于微波炉、洗衣机等」→ 搜洗衣机把 6 条电线投成主导类目），
    # 用标题命中投票能避免类型被这类噪声带偏；标题没命中时再退回全字段探测。
    title_probe = dict(probe_payload, attributesToSearchOn=["title", "title_cn"])
    probe = _request("POST", f"/indexes/{idx}/search", title_probe, timeout=30)
    if not probe.get("hits"):
        probe = _request("POST", f"/indexes/{idx}/search", probe_payload, timeout=30)

    path_counts: Counter = Counter()
    top_counts: Counter = Counter()
    path_real = top_real = False
    for h in probe.get("hits", []):
        raw_path = str(h.get("category_path_cn") or "").strip()
        raw_top = str(h.get("top_category_cn") or "").strip()
        fallback = str(h.get("category_name") or "").strip()
        if raw_path:
            path_real = True
        if raw_top:
            top_real = True
        path = raw_path or fallback
        top = raw_top or fallback
        if path:
            path_counts[path] += 1
        if top:
            top_counts[top] += 1

    path_field = "category_path_cn" if path_real else "category_name"
    top_field = "top_category_cn" if top_real else "category_name"
    counted = sum(path_counts.values())
    if counted < 2:
        return [], path_field, [], top_field
    dom_paths = [p for p, c in path_counts.items()
                 if c / counted >= TEXT_SEARCH_CATEGORY_CONSENSUS_PATH_MIN_SHARE]
    dom_tops = [t for t, c in top_counts.items()
                if c / counted >= TEXT_SEARCH_CATEGORY_CONSENSUS_MIN_SHARE]
    # 兜底（相对多数）：细类路径和大类都没过线时，若最大类明显领先（占比 >= 0.35、
    # 条数 >= 3、严格多于第二名）也采用 —— 避免「药」(医疗器械 4/10 vs 机械设备 3/10)
    # 这种边界结果因排序微调就整个丢掉类目过滤。
    if not dom_paths and not dom_tops and counted >= 3 and top_counts:
        ranked = top_counts.most_common(2)
        top1, c1 = ranked[0]
        c2 = ranked[1][1] if len(ranked) > 1 else 0
        if c1 >= 3 and c1 / counted >= TEXT_SEARCH_CATEGORY_CONSENSUS_FALLBACK_SHARE and c1 > c2:
            dom_tops = [top1]
    return dom_paths, path_field, dom_tops, top_field


def _in_clause(field: str, values) -> str:
    """字符串字段 IN (...) 过滤子句"""
    if not values:
        return ""
    return f"{field} IN [" + ", ".join(_quote(v) for v in values) + "]"


def _ambiguous_top_options(idx: str, query: str, filt: str) -> list[dict]:
    """跨品类候选（下拉选项）：对同一查询 + 过滤条件的结果集按 top_category_cn 做 facet 统计。

    仅当同时满足以下条件才返回选项（否则返回 []，不打扰用户）：
      - 命中数 >= TEXT_SEARCH_AMBIGUOUS_MIN_COUNT 的顶层大类 >= 2 个；
      - 且第二大类命中数 / 第一大类命中数 >= TEXT_SEARCH_AMBIGUOUS_SECOND_RATIO。
    每个选项: {"label", "field": "top_category_cn", "value", "count"}
    （field/value 直接作为前端过滤参数回传：?top_category_cn=xxx）
    """
    if not TEXT_SEARCH_AMBIGUOUS_ENABLED:
        return []
    payload = {
        "q": query,
        "limit": 0,                          # 只要 facet 计数，不要 hit
        "matchingStrategy": "all",           # 与主检索口径一致
        "facets": ["top_category_cn"],
    }
    if filt:
        payload["filter"] = filt
    data = _request("POST", f"/indexes/{idx}/search", payload, timeout=30)
    dist = (data.get("facetDistribution") or {}).get("top_category_cn") or {}
    ranked = sorted(
        ((str(k), int(v or 0)) for k, v in dist.items() if k),
        key=lambda kv: (-kv[1], kv[0]),
    )
    qualified = [(name, cnt) for name, cnt in ranked
                 if cnt >= TEXT_SEARCH_AMBIGUOUS_MIN_COUNT]
    if len(qualified) < 2:
        return []
    if qualified[1][1] / qualified[0][1] < TEXT_SEARCH_AMBIGUOUS_SECOND_RATIO:
        return []
    return [
        {"label": name, "field": "top_category_cn", "value": name, "count": cnt}
        for name, cnt in qualified[:TEXT_SEARCH_AMBIGUOUS_MAX_OPTIONS]
    ]


# 输入补全：从商品标题切短词段的分隔符，超长词直接丢弃
_SUGGEST_SPLIT_RE = re.compile(r"[/\\|｜,，、;；:：+＋(（\[【\-—–\s]+")
_SUGGEST_TERM_MAX_LEN = 16


def _segments(title: str) -> list[str]:
    """把商品标题按分隔符切成短词段（如「无人机 油电混合 BJH…」→ [「无人机」,「油电混合」,…]）"""
    return [s.strip() for s in _SUGGEST_SPLIT_RE.split(str(title or "")) if s.strip()]


def suggest_terms(prefix: str, limit: int = 10, index: str | None = None) -> list[str]:
    """输入框包含补全词（实时部分；历史词 + 选中次数 + 删除隐藏在前端 localStorage 维护）。

    匹配方式是「包含」：输入的字/词在候选词中间也行（『机』→ 手机 / 电视机 / 麻醉机 / 无人机…）。
    两个来源，按优先级去重合并（均排除与输入完全相同的词）：
      1) 标准类目名（category_clean 目录，中文/英文包含匹配，短词优先）——
         如「机」→ 手机 / 台式机 / 电视机 / 洗衣机…
      2) 商品标题短词（Meili 按词前缀召回标题，标题按分隔符切段，取含查询词的段，
         按命中频次降序）—— 如「灯」→ 投光灯 / 泛光灯 / 户外灯 / 手术灯…，
         「椅」→ 培训椅 / 休闲椅 / 办公椅…（类目名覆盖不到的日常词靠这个补）。
    """
    p = str(prefix or "").strip()
    if not p:
        return []
    limit = max(1, min(int(limit or 10), 20))
    p_cf = p.casefold()
    out: list[str] = []
    seen: set[str] = set()

    def add(term: str) -> None:
        t = str(term or "").strip()
        if not t or t.casefold() == p_cf or t.casefold() in seen:
            return
        seen.add(t.casefold())
        out.append(t)

    # 1) 标准类目名（包含匹配）
    try:
        from category_clean import list_categories
        cat_hits = []
        for c in list_categories():
            cn, en = c.get("name_cn") or "", c.get("name_en") or ""
            if (cn and p in cn) or (en and p_cf in en.casefold()):
                cat_hits.append(cn if p in cn else en)
        for t in sorted(dict.fromkeys(cat_hits), key=lambda s: (len(s), s))[:6]:
            add(t)
    except Exception:
        pass

    # 2) 商品标题短词（含查询词的段，按命中频次）
    if len(out) < limit:
        idx = index or MEILI_PRODUCTS_INDEX
        try:
            data = _request("POST", f"/indexes/{idx}/search", {
                "q": p,
                "limit": 200,   # 含查询词的短词在相关性排序里可能靠后（如「椅」→「椅子」排到 90+）
                "matchingStrategy": "all",
                "attributesToSearchOn": ["title", "title_cn"],
                "attributesToRetrieve": ["title", "title_cn"],
            }, timeout=30)
        except Exception:
            data = {}
        counts: Counter = Counter()
        for h in data.get("hits", []):
            for field in ("title_cn", "title"):
                for seg in _segments(h.get(field)):
                    if len(seg) <= _SUGGEST_TERM_MAX_LEN and p_cf in seg.casefold():
                        counts[seg] += 1
        for term, _cnt in sorted(counts.items(),
                                 key=lambda kv: (-kv[1], len(kv[0]), kv[0])):
            if len(out) >= limit:
                break
            add(term)

    return out[:limit]


def _category_clause(ids, names) -> str:
    """类目集合 → Meilisearch filter 子句（category_id / category_name 用 OR 合并）"""
    clauses = []
    if ids:
        clauses.append("category_id IN [" + ", ".join(str(c) for c in ids) + "]")
    if names:
        clauses.append("category_name IN [" + ", ".join(_quote(n) for n in names) + "]")
    if not clauses:
        return ""
    return clauses[0] if len(clauses) == 1 else "(" + " OR ".join(clauses) + ")"


def _type_clause(entries) -> tuple[str, list[str]]:
    """标准类目条目 → 类型过滤子句 + 名称列表

    顶层类目（depth==1，如「美妆」）用 top_category_cn 过滤（覆盖其下所有子类）；
    子类目（如「电子产品 / 手机」）用 category_path_cn 精确过滤。
    """
    paths = [c["path_cn"] for c in entries if int(c.get("depth") or 2) > 1]
    tops = [c["name_cn"] for c in entries if int(c.get("depth") or 2) <= 1]
    clauses, names = [], []
    if paths:
        clauses.append(_in_clause("category_path_cn", paths))
        names.extend(paths)
    if tops:
        clauses.append(_in_clause("top_category_cn", tops))
        names.extend(tops)
    if not clauses:
        return "", []
    combined = clauses[0] if len(clauses) == 1 else "(" + " OR ".join(clauses) + ")"
    return combined, names


def _is_accessory_path(path: str) -> bool:
    """类目路径是否属于配件类（手机配件/电脑配件/零配件…）"""
    return any(t in str(path or "") for t in ("配件", "附件", "零配件", "零件", "周边"))


def _query_wants_accessory(query: str) -> bool:
    """查询本身是否在搜配件/耗材（如 手机壳、保护膜、电容笔、数据线）"""
    q = str(query or "")
    if any(t in q for t in _ACCESSORY_TERMS):
        return True
    return any(t in q for t in ("壳", "套", "膜", "笔", "线", "配件", "附件", "耗材"))


def _categories_of_hits(hits) -> tuple[list[int], list[str]]:
    """提取一批结果里出现的类目，作为语义补位的「类型锚」"""
    ids, names = set(), set()
    for h in hits:
        raw_id = str(h.get("category_id") or "").strip()
        if raw_id.lstrip("-").isdigit() and int(raw_id) > 0:
            ids.add(int(raw_id))
        name = str(h.get("category_name") or "").strip()
        if name:
            names.add(name)
    return sorted(ids), sorted(names)


# 配件/服务类词：默认排序里，查询本身不含这些词时，标题带这些词的降权
# （解决「小米平板 7S Pro」搜出来前面全是键盘/保护壳/钢化膜/换新服务的问题）
_ACCESSORY_TERMS = (
    "保护壳", "保护套", "保护膜", "钢化膜", "贴膜", "皮套", "键盘", "触控笔", "手写笔",
    "支架", "数据线", "充电线", "充电器", "挂绳", "挂链", "换新", "维修", "服务",
    "配件", "零配件", "零件", "适用", "适用于", "适配", "用于", "专用",
)


def _num(v, default=0.0) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


_ASCII_QUERY_RE = re.compile(r'^[a-z0-9][a-z0-9 .\-]*$')


def _phrase_hit(q_low: str, title: str, title_cn: str) -> bool:
    """查询是否连续出现在标题（title / title_cn）里，用于重排的 phrase 项。

    英文/数字 query 要求词边界：Meilisearch 对最后一个词做前缀匹配，
    「dress」会匹配「Dressing table」并排在真正的「breastfeeding dress」前面；
    加词边界后 dress 只认独立单词 dress。
    中文 query（无词边界概念）沿用子串判断。
    """
    if not q_low:
        return False
    t1, t2 = title.lower(), title_cn.lower()
    if _ASCII_QUERY_RE.match(q_low):
        pat = re.compile(r'(?<![a-z0-9])' + re.escape(q_low) + r'(?![a-z0-9])')
        return bool(pat.search(t1) or pat.search(t2))
    return q_low in t1 or q_low in t2


def _rerank_hits(hits: list[dict], query: str) -> list[dict]:
    """默认排序下的规则重排（只在 Meilisearch 召回的候选池内重新排序）

    得分 = relevance(Meili _rankingScore) + 标题短语命中 + 类目名命中
         + 销量(log 归一) + 有价有货 + 非配件（权重见 config.TEXT_SEARCH_RERANK_WEIGHTS）
    """
    if not hits:
        return hits
    q = str(query or "").strip()
    q_low = q.lower()
    q_has_accessory = any(t in q for t in _ACCESSORY_TERMS)
    max_sales = max((max(0, int(_num(h.get("sales"), 0))) for h in hits), default=0)
    log_max = math.log1p(max_sales) if max_sales > 0 else 0.0
    w = TEXT_SEARCH_RERANK_WEIGHTS

    def score(h: dict) -> float:
        rel = _num(h.get("_rankingScore"), 0.0)
        title = str(h.get("title") or "")
        title_cn = str(h.get("title_cn") or "")
        phrase = 1.0 if _phrase_hit(q_low, title, title_cn) else 0.0
        cat_text = str(h.get("category_path_cn") or "") + " " + str(h.get("category_name_cn") or "")
        cat_hit = 1.0 if q and q in cat_text else 0.0
        sales = max(0, int(_num(h.get("sales"), 0)))
        sales_n = (math.log1p(sales) / log_max) if log_max > 0 else 0.0
        avail = 1.0 if (_num(h.get("price"), 0) > 0 and int(_num(h.get("stock"), 0)) > 0) else 0.0
        is_acc = any(t in title or t in title_cn for t in _ACCESSORY_TERMS)
        not_acc = 0.0 if (is_acc and not q_has_accessory) else 1.0
        return (w.get("relevance", 0.50) * rel
                + w.get("phrase", 0.15) * phrase
                + w.get("category", 0.10) * cat_hit
                + w.get("sales", 0.10) * sales_n
                + w.get("available", 0.05) * avail
                + w.get("not_accessory", 0.10) * not_acc)

    # 同分并列时按 id 大者优先（一般即后上架/较新的商品），最后才回退 Meili 原序。
    # 同名同类的重复商品（如 8 条「电视机」）所有信号完全相等，若非确定性地沿用
    # Meilisearch 内部插入序，top5 会随 re-sync 的入库顺序漂移；用确定的并列规则保证可复现。
    indexed = sorted(enumerate(hits), key=lambda it: (
        -score(it[1]),
        -_num(it[1].get("id"), 0),
        it[0],
    ))
    out = []
    for _, h in indexed:
        h.pop("_rankingScore", None)
        out.append(h)
    return out


def search(query: str, limit: int = 20, page: int = 1,
           category_id=None, category_name=None,
           price_min=None, price_max=None, in_stock=None,
           sort=None, semantic_ratio: float | None = None,
           use_category_consensus: bool | None = None,
           category_path_cn=None, top_category_cn=None,
           index: str | None = None) -> dict:
    """
    关键词为主 + 语义补缺的检索。

    - 关键词（title / title_cn / keywords）为主：命中足够填满一页时只返回关键词结果；
    - 语义（向量）只在关键词命中不足一页时补位，且必须：
        1) 与关键词命中同类型（锚定关键词命中商品的类目）；
        2) 相似度高（绝对门槛 + 相对本轮最高分的门槛，见 config）；
    - semantic_ratio: None=默认关键词模式，关键词 0 命中时自动用语义补位再搜一次
      （config.TEXT_SEARCH_SEMANTIC_FALLBACK）；0=只要关键词（不回退）；
      >0 时允许语义补位（也作为混合融合权重）
    - use_category_consensus: None=按 config 开关；True 时用首轮 top-N 结果的类目
      投票识别"查询意图类目"并过滤（强类型约束，类目树干净的数据才建议开）。
    - category_path_cn / top_category_cn: 按类目路径/顶层大类过滤（跨品类下拉选中项），
      显式传入时跳过品类共识探测。
    - 跨品类：结果跨多个顶层大类（且没有单一主导）时，响应里 ambiguous=True 并带
      category_options（候选大类 + 条数），前端可展示下拉让用户选，选中后带
      top_category_cn=<value> 重搜。
    """
    query = (query or "").strip()
    if not query:
        raise ValueError("搜索词不能为空")

    limit = max(1, min(int(limit), 50))
    page = max(1, int(page))
    idx = index or MEILI_PRODUCTS_INDEX

    ratio = TEXT_SEARCH_SEMANTIC_RATIO if semantic_ratio is None else float(semantic_ratio)
    ratio = max(0.0, min(1.0, ratio))

    explicit_cat = (category_id not in (None, "") or bool(category_name)
                    or bool(category_path_cn) or bool(top_category_cn))
    filt = build_filter(category_id, category_name, price_min, price_max, in_stock,
                        category_path_cn=category_path_cn, top_category_cn=top_category_cn)
    sort_expr = _normalize_sort(sort)

    qvec = None
    if ratio > 0:
        from text_embedder import get_text_embedder
        qvec = [float(x) for x in get_text_embedder().embed_query(query)]

    # 类型匹配（先匹配类型，再在类型内匹配产品）：
    #   第一步：查询词能对上标准类目名的（手机→电子产品/手机、电视机→电视机…），
    #          直接按该类目过滤；要求该类目下确实有足够关键词命中，否则视为误匹配
    #          （如「背包」匹配到只有 2 件的 背包及电脑包，实际背包多在 运动户外箱包）
    #   第二步：类目名匹配不到（椅子/吹风机/洗衣机…）→ 用首轮 top-N 结果类目投票定类型
    consensus_applied = False
    consensus_ids: list[int] = []
    consensus_names: list[str] = []
    want_consensus = (TEXT_SEARCH_CATEGORY_CONSENSUS
                      if use_category_consensus is None else use_category_consensus)
    if want_consensus and not explicit_cat:
        try:
            clause, names = "", []
            tax = match_categories_by_name(query)
            if tax:
                clause, names = _type_clause(tax)
                if clause:
                    cnt = _request("POST", f"/indexes/{idx}/search", {
                        "q": query, "limit": 1, "matchingStrategy": "all",
                        "attributesToSearchOn": ["title", "title_cn"],
                        "filter": clause, "attributesToRetrieve": ["id"],
                    }, timeout=30)
                    got = cnt.get("estimatedTotalHits", 0) or 0
                    if got < TEXT_SEARCH_TAXONOMY_MIN_HITS:
                        clause, names = "", []
            if not clause:
                probe_payload = {"q": query}
                if qvec is not None:
                    probe_payload["vector"] = qvec
                    probe_payload["hybrid"] = {"embedder": EMBEDDER_NAME, "semanticRatio": ratio}
                dom_paths, path_field, dom_tops, top_field = _probe_dominant_categories(idx, probe_payload)
                if (dom_paths
                        and not _query_wants_accessory(query)
                        and all(_is_accessory_path(p) for p in dom_paths)
                        and dom_tops):
                    # 命中的主导路径全是配件类（如「Xiaomi Pad 7S Pro」命中的 3 条都在 手机配件），
                    # 而查询本身不是在搜配件 → 退回顶层大类过滤（电子产品），别把主商品挡在外面
                    clause = _in_clause(top_field, dom_tops)
                    names = dom_tops
                elif dom_paths:
                    # 类目路径足够集中：按细类目过滤
                    clause = _in_clause(path_field, dom_paths)
                    names = dom_paths
                elif dom_tops:
                    # 路径分散（如「椅子」→ 家居家具 多个子类）：按顶层大类兜底过滤
                    clause = _in_clause(top_field, dom_tops)
                    names = dom_tops
            if clause:
                filt = f"{filt} AND {clause}" if filt else clause
                consensus_applied = True
                consensus_names = names
        except Exception:
            # 探测失败不阻断正常搜索
            consensus_applied = False
            consensus_ids, consensus_names = [], []

    # ---------- 1) 关键词检索（当前页）----------
    # matchingStrategy=all：必须命中查询的所有词。默认策略 "last" 在全词命中不足时
    # 会丢掉末尾词、用只命中一部分词的结果补位（「蓝牙耳机」丢「耳机」→ 出蓝牙锁、
    # 「洗衣机」丢「机」→ 出洗衣液、「washing machine」→ 洗手衣/洁面乳），
    # 全词命中不了时宁可返回空，也不混入别的类型。
    #
    # 默认排序（未显式传 sort）时：多拉一批候选（>= TEXT_SEARCH_RERANK_MIN_POOL），
    # 拿 _rankingScore 后在 _rerank_hits 里按规则重排再切片当前页。
    use_rerank = (TEXT_SEARCH_RERANK_ENABLED and not sort_expr
                  and page * limit <= 1000)
    pool_limit = (min(1000, max(TEXT_SEARCH_RERANK_MIN_POOL, page * limit))
                  if use_rerank else limit)
    kw_payload = {
        "q": query,
        "limit": pool_limit,
        "offset": 0 if use_rerank else (page - 1) * limit,
        "matchingStrategy": "all",
        "attributesToRetrieve": DOC_FIELDS,
    }
    if use_rerank:
        kw_payload["showRankingScore"] = True
    if filt:
        kw_payload["filter"] = filt
    if sort_expr:
        kw_payload["sort"] = [sort_expr]
    kw_data = _request("POST", f"/indexes/{idx}/search", kw_payload, timeout=30)
    kw_hits = kw_data.get("hits", [])
    kw_total = kw_data.get("estimatedTotalHits", len(kw_hits)) or 0
    if use_rerank:
        kw_hits = _rerank_hits(kw_hits, query)
        start = (page - 1) * limit
        kw_hits = kw_hits[start:start + limit]

    # 跨品类候选（下拉）：共识没定出单一类目时才判断是否歧义
    # （没用类目过滤 / 用了多个候选类目 union 过滤；单一类目过滤不可能跨品类）。
    # 用户已显式传类目参数（含下拉选中的 top_category_cn）时不再返回选项；
    # 关键词 0 命中（走语义回退）时不判断，省一次 facet 请求。
    ambiguous_options: list[dict] = []
    if (kw_total > 0 and want_consensus and not explicit_cat
            and (not consensus_applied or len(consensus_names) >= 2)):
        try:
            ambiguous_options = _ambiguous_top_options(idx, query, filt)
        except Exception:
            ambiguous_options = []   # 探测失败不影响正常搜索

    results = kw_hits
    total = kw_total
    used_semantic = False

    # ---------- 2) 语义补位（只有关键词命中不足一页时才启用）----------
    if ratio > 0 and qvec is not None and kw_total < limit:
        needed = limit - len(kw_hits)
        if needed > 0:
            # 类型锚：关键词命中商品所在类目（翻页后 kw_hits 可能为空，用首页补锚）
            anchor_hits = kw_hits
            if not anchor_hits and page > 1:
                try:
                    anchor_probe = _request("POST", f"/indexes/{idx}/search", {
                        "q": query, "limit": limit, "offset": 0,
                        "matchingStrategy": "all",
                        "attributesToRetrieve": ["id", "category_id", "category_name"],
                        **({"filter": filt} if filt else {}),
                    }, timeout=30)
                    anchor_hits = anchor_probe.get("hits", [])
                except MeiliError:
                    anchor_hits = []
            anchor_ids, anchor_names = _categories_of_hits(anchor_hits)
            anchor_clause = _category_clause(anchor_ids, anchor_names)
            sem_filter = filt
            if anchor_clause:
                sem_filter = f"{filt} AND {anchor_clause}" if filt else anchor_clause

            # 固定从第 0 条取一批语义候选（同一批候选算出稳定的 total 与分页切片）
            fetch_limit = min(100, max(limit * 4, 20))
            sem_payload = {
                "q": query,
                "limit": fetch_limit,
                "offset": 0,
                "matchingStrategy": "all",
                "vector": qvec,
                "hybrid": {"embedder": EMBEDDER_NAME, "semanticRatio": ratio},
                "retrieveVectors": True,     # 结果带回向量，用于下面的相似度过滤
                "attributesToRetrieve": DOC_FIELDS,
            }
            if sem_filter:
                sem_payload["filter"] = sem_filter
            if sort_expr:
                sem_payload["sort"] = [sort_expr]
            try:
                sem_data = _request("POST", f"/indexes/{idx}/search", sem_payload, timeout=30)
            except MeiliError:
                sem_data = {}

            # 语义候选 → 计算余弦 → 双门槛（绝对 + 相对本轮最高分）过滤
            # 关键词命中的 id 全部排除（翻页时 kw_hits 为空，用首页锚点里的 id）
            kw_ids = {h.get("id") for h in anchor_hits}
            sims: list[tuple[float | None, dict]] = []
            for h in sem_data.get("hits", []):
                vec = ((h.get("_vectors") or {}).get(EMBEDDER_NAME) or {}).get("embeddings")
                h.pop("_vectors", None)
                sim = sum(a * b for a, b in zip(qvec, vec[0])) if vec else None
                sims.append((sim, h))
            top_sim = max((s for s, _ in sims if s is not None), default=0.0)
            min_sim = max(TEXT_SEARCH_SEMANTIC_MIN_COS,
                          top_sim - TEXT_SEARCH_SEMANTIC_REL_MARGIN)
            kept = [(sim, h) for sim, h in sims
                    if sim is not None and sim >= min_sim and h.get("id") not in kw_ids]
            if not sort_expr:
                # 无显式排序时：越相似的语义补位排越前
                kept.sort(key=lambda x: x[0], reverse=True)
            if kept:
                used_semantic = True
                # 关键词结果排前，语义补位接在后面；翻页按整体偏移切片
                sem_start = max(0, (page - 1) * limit - kw_total)
                add = [h for _, h in kept[sem_start:sem_start + needed]]
                results = kw_hits + add
                total = kw_total + len(kept)

    if used_semantic:
        mode = "hybrid" if ratio < 1 else "vector"
    else:
        mode = "keyword"

    # 自动语义回退：未显式传 semantic_ratio（按默认关键词模式搜）且关键词 0 命中时，
    # 自动带语义补位再搜一次，避免用户看到空结果。
    # 显式传 semantic_ratio=0 的调用方不走回退（等于明确只要关键词）。
    if (semantic_ratio is None and TEXT_SEARCH_SEMANTIC_FALLBACK
            and ratio == 0 and total == 0):
        fallback = search(
            query, limit=limit, page=page,
            category_id=category_id, category_name=category_name,
            price_min=price_min, price_max=price_max, in_stock=in_stock,
            sort=sort, semantic_ratio=TEXT_SEARCH_SEMANTIC_FALLBACK_RATIO,
            use_category_consensus=use_category_consensus,
            category_path_cn=category_path_cn, top_category_cn=top_category_cn,
            index=index,
        )
        fallback["semantic_fallback"] = True
        return fallback

    return {
        "query": query,
        "results": results,
        "total": total,
        "limit": limit,
        "page": page,
        "mode": mode,
        "semantic_ratio": ratio,
        "semantic_fallback": False,
        "category_consensus_applied": consensus_applied,
        "category_consensus_ids": consensus_ids,
        "category_consensus_names": consensus_names,
        "ambiguous": bool(ambiguous_options),
        "category_options": ambiguous_options,
        "processing_time_ms": kw_data.get("processingTimeMs"),
    }


def fetch_by_ids(ids, index: str | None = None) -> list[dict]:
    """按商品 id 批量取文档（拍照搜图结果 → 商品卡片回查用）"""
    int_ids, str_ids = [], []
    for i in ids or []:
        s = str(i).strip()
        if not s:
            continue
        if s.lstrip("-").isdigit():
            int_ids.append(int(s))
        else:
            str_ids.append(s)
    if not int_ids and not str_ids:
        return []

    idx = index or MEILI_PRODUCTS_INDEX
    parts = []
    if int_ids:
        parts.append("id IN [" + ", ".join(str(i) for i in int_ids[:100]) + "]")
    if str_ids:
        parts.append("id IN [" + ", ".join(_quote(s) for s in str_ids[:100]) + "]")
    data = _request("POST", f"/indexes/{idx}/search", {
        "q": "",
        "limit": 100,
        "filter": " OR ".join(parts),
        "attributesToRetrieve": DOC_FIELDS,
    })
    return data.get("hits", [])


def add_documents(docs: list[dict], index: str | None = None) -> dict:
    """写入/更新文档（按主键 id 幂等覆盖），返回 Meilisearch 任务对象"""
    idx = index or MEILI_PRODUCTS_INDEX
    return _request("POST", f"/indexes/{idx}/documents?primaryKey=id",
                    docs, timeout=60)


def delete_documents(ids: list, index: str | None = None) -> None:
    idx = index or MEILI_PRODUCTS_INDEX
    task = _request("POST", f"/indexes/{idx}/documents/delete-batch", list(ids))
    if task.get("taskUid") is not None:
        wait_for_task(task["taskUid"], timeout=120)


def swap_indexes(names: list[str]) -> None:
    task = _request("POST", "/swap-indexes", [{"indexes": names}])
    if task.get("taskUid") is not None:
        wait_for_task(task["taskUid"], timeout=120)


def delete_index(index: str) -> None:
    task = _request("DELETE", f"/indexes/{index}")
    if task.get("taskUid") is not None:
        wait_for_task(task["taskUid"], timeout=60)
