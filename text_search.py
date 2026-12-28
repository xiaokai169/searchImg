"""
文本搜索 — Meilisearch 关键词 + 向量混合检索（第二档）
- 索引设置：字段权重 / 可过滤可排序字段 / userProvided embedder
- 被 app.py 的 /api/text_search 调用；索引数据由 text_sync.py 写入
"""
import time
from collections import Counter

import requests

from config import (
    MEILI_URL, MEILI_MASTER_KEY, MEILI_PRODUCTS_INDEX, TEXT_EMBED_DIM,
    TEXT_SEARCH_SEMANTIC_RATIO, TEXT_SEARCH_SEMANTIC_MIN_COS,
    TEXT_SEARCH_CATEGORY_CONSENSUS, TEXT_SEARCH_CATEGORY_CONSENSUS_TOP_N,
    TEXT_SEARCH_CATEGORY_CONSENSUS_MIN_SHARE,
)

# 返回给前端的字段（不返回 _vectors，避免几百个浮点占满响应）
DOC_FIELDS = [
    "id", "title", "title_cn", "keywords", "category_id", "category_name",
    "category_name_cn", "price", "stock", "sales", "image", "created_at",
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
        "filterableAttributes": ["id", "category_id", "category_name", "category_name_cn", "price", "stock", "sales"],
        "sortableAttributes": ["price", "sales", "created_at"],
        # sort 放最前：无 sort 参数时该规则不生效（正常走相关性）；
        # 传了 sort（用户点"价格/销量排序"）时严格按该字段排序，不被相关性打散
        "rankingRules": ["sort", "words", "typo", "proximity", "attribute", "exactness"],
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
                 price_min=None, price_max=None, in_stock=None) -> str:
    """拼 Meilisearch filter 表达式；参数非法时抛 ValueError（接口层转 400）"""
    clauses = []
    if category_id not in (None, ""):
        try:
            clauses.append(f"category_id = {int(category_id)}")
        except (TypeError, ValueError):
            raise ValueError(f"category_id 非法: {category_id}")
    if category_name:
        clauses.append(f"category_name = {_quote(category_name)}")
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


def _probe_dominant_categories(idx: str, payload: dict) -> tuple[list[int], list[str]]:
    """品类共识探测：拿首轮 top-N 结果按类目投票，返回 (主导类目 id 列表, 主导类目名列表)

    优先按 category_id（数值）投票；文档没有 category_id（如数据源来自
    Arab-Bee 接口/images.db 只有类目名）时退回按 category_name 投票。
    """
    probe_payload = {
        k: payload[k] for k in ("q", "vector", "hybrid") if k in payload
    }
    probe_payload["limit"] = TEXT_SEARCH_CATEGORY_CONSENSUS_TOP_N
    probe_payload["attributesToRetrieve"] = ["category_id", "category_name"]
    probe = _request("POST", f"/indexes/{idx}/search", probe_payload, timeout=30)

    id_counts: Counter = Counter()
    name_counts: Counter = Counter()
    for h in probe.get("hits", []):
        raw_id = str(h.get("category_id") or "").strip()
        cid = int(raw_id) if raw_id.lstrip("-").isdigit() else 0
        name = str(h.get("category_name") or "").strip()
        if cid > 0:
            id_counts[cid] += 1
        elif name:
            name_counts[name] += 1

    counted = sum(id_counts.values()) + sum(name_counts.values())
    if counted < 2:
        return [], []
    dom_ids = [cid for cid, c in id_counts.items()
               if c / counted >= TEXT_SEARCH_CATEGORY_CONSENSUS_MIN_SHARE]
    dom_names = [n for n, c in name_counts.items()
                 if c / counted >= TEXT_SEARCH_CATEGORY_CONSENSUS_MIN_SHARE]
    return dom_ids, dom_names


def search(query: str, limit: int = 20, page: int = 1,
           category_id=None, category_name=None,
           price_min=None, price_max=None, in_stock=None,
           sort=None, semantic_ratio: float | None = None,
           use_category_consensus: bool | None = None,
           index: str | None = None) -> dict:
    """
    混合检索：关键词匹配 + 向量语义相似度，由 Meilisearch 融合排序。

    semantic_ratio: 0=纯关键词, 1=纯向量, None=config.TEXT_SEARCH_SEMANTIC_RATIO
    use_category_consensus: None=按 config 开关；False 可单次关闭
      用首轮 top-N 结果的类目投票识别"查询意图类目"，并过滤掉跑偏类目的
      商品（如标题堆砌"无人机"的厨房用品）。
    """
    query = (query or "").strip()
    if not query:
        raise ValueError("搜索词不能为空")

    limit = max(1, min(int(limit), 50))
    page = max(1, int(page))
    idx = index or MEILI_PRODUCTS_INDEX

    ratio = TEXT_SEARCH_SEMANTIC_RATIO if semantic_ratio is None else float(semantic_ratio)
    ratio = max(0.0, min(1.0, ratio))

    payload = {
        "q": query,
        "limit": limit,
        "offset": (page - 1) * limit,
        "attributesToRetrieve": DOC_FIELDS,
    }
    filt = build_filter(category_id, category_name, price_min, price_max, in_stock)
    if filt:
        payload["filter"] = filt
    sort_expr = _normalize_sort(sort)
    if sort_expr:
        payload["sort"] = [sort_expr]

    mode = "keyword"
    if ratio > 0:
        from text_embedder import get_text_embedder
        qvec = get_text_embedder().embed_query(query)
        payload["vector"] = [float(x) for x in qvec]
        payload["hybrid"] = {"embedder": EMBEDDER_NAME, "semanticRatio": ratio}
        payload["retrieveVectors"] = True     # 结果带回向量，用于下面的相似度过滤
        mode = "hybrid" if ratio < 1 else "vector"

    # 品类共识：调用方没指定类目时，按 top-N 投票找主导类目再加类目过滤
    consensus_applied = False
    consensus_ids: list[int] = []
    consensus_names: list[str] = []
    want_consensus = (TEXT_SEARCH_CATEGORY_CONSENSUS
                      if use_category_consensus is None else use_category_consensus)
    if want_consensus and category_id in (None, "") and not category_name:
        try:
            dom_ids, dom_names = _probe_dominant_categories(idx, payload)
            clauses = []
            if dom_ids:
                clauses.append("category_id IN [" + ", ".join(str(c) for c in dom_ids) + "]")
            if dom_names:
                clauses.append("category_name IN [" + ", ".join(_quote(n) for n in dom_names) + "]")
            if clauses:
                clause = " OR ".join(clauses)
                if len(clauses) > 1:
                    clause = f"({clause})"
                payload["filter"] = f"{filt} AND {clause}" if filt else clause
                consensus_applied = True
                consensus_ids, consensus_names = dom_ids, dom_names
        except Exception:
            # 探测失败不阻断正常搜索
            consensus_applied = False
            consensus_ids, consensus_names = [], []

    data = _request("POST", f"/indexes/{idx}/search", payload, timeout=30)
    hits = data.get("hits", [])
    total = data.get("estimatedTotalHits", len(hits))

    if ratio > 0:
        # 混合检索的两个 Meilisearch 行为要修正：
        # 1) 向量分支没有相似度阈值 —— 关键词没命中的"最近邻"也会混进结果
        #    （搜"航拍"能出"心电图机"）；
        # 2) estimatedTotalHits 把全库文档都算进来 —— total 变成全库条数，
        #    前端分页显示几百页。
        # 处理：再跑一次纯关键词查询，拿关键词命中数(当 total)和当前页的关键词命中 id；
        #      关键词未命中的语义候选，余弦相似度 >= 阈值才保留。
        qvec_list = payload["vector"]
        kw_payload = {k: v for k, v in payload.items()
                      if k not in ("vector", "hybrid", "retrieveVectors")}
        kw_payload["limit"] = (page - 1) * limit + limit
        kw_payload["attributesToRetrieve"] = ["id"]
        try:
            kw_probe = _request("POST", f"/indexes/{idx}/search", kw_payload, timeout=30)
        except MeiliError:
            kw_probe = {}
        kw_total = kw_probe.get("estimatedTotalHits", 0) or 0
        kw_ids = {h.get("id") for h in kw_probe.get("hits", [])}

        kept = []
        for h in hits:
            vec = ((h.get("_vectors") or {}).get(EMBEDDER_NAME) or {}).get("embeddings")
            h.pop("_vectors", None)
            if h.get("id") in kw_ids:
                kept.append(h)
            elif vec:
                sim = sum(a * b for a, b in zip(qvec_list, vec[0]))
                if sim >= TEXT_SEARCH_SEMANTIC_MIN_COS:
                    kept.append(h)

        # 关键词命中少而语义近邻多时，混合排序会把关键词命中的商品挤出 top-N
        # （如搜 "耳机"/"medicines"），过滤后页面会空。用关键词结果补齐当前页，
        # 关键词命中的排在最前面。
        if len(kept) < limit and kw_total > 0:
            fill_payload = {k: v for k, v in payload.items()
                            if k not in ("vector", "hybrid", "retrieveVectors")}
            fill_payload["offset"] = (page - 1) * limit
            fill_payload["limit"] = limit
            try:
                fill = _request("POST", f"/indexes/{idx}/search", fill_payload, timeout=30)
            except MeiliError:
                fill = {}
            seen = {h.get("id") for h in kept}
            extra = [h for h in fill.get("hits", []) if h.get("id") not in seen]
            kept = extra[:limit - len(kept)] + kept

        hits = kept
        total = max(kw_total, len(hits))

    return {
        "query": query,
        "results": hits,
        "total": total,
        "limit": limit,
        "page": page,
        "mode": mode,
        "semantic_ratio": ratio,
        "category_consensus_applied": consensus_applied,
        "category_consensus_ids": consensus_ids,
        "category_consensus_names": consensus_names,
        "processing_time_ms": data.get("processingTimeMs"),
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
