"""
英文标题补全 —— 商品英文名（nameEn）缺失时，用中文名（name）翻译生成英文标题。

用于同步流程「拉取 → 清洗 → 补英文 → 生成关键词 → 建文档/算向量/写入」中的补英文一步。

翻译接口走 OpenAI 兼容的 chat/completions（可选配置，环境变量，不配置则跳过）:
  TRANSLATE_API_URL   例如 https://api.deepseek.com/v1/chat/completions
  TRANSLATE_API_KEY
  TRANSLATE_MODEL     例如 deepseek-chat / qwen-turbo / glm-4-flash / gpt-4o-mini

翻译结果按中文标题缓存到 data/title_en_cache.json：全量重建 / 重复同步不会重复调用。
"""
import json
import os
import re
import time

import requests

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
CACHE_PATH = os.path.join(ROOT_DIR, "data", "title_en_cache.json")

TRANSLATE_API_URL = os.environ.get("TRANSLATE_API_URL", "").strip()
TRANSLATE_API_KEY = os.environ.get("TRANSLATE_API_KEY", "").strip()
TRANSLATE_MODEL = os.environ.get("TRANSLATE_MODEL", "").strip() or "gpt-4o-mini"
BATCH_SIZE = 30
TIMEOUT = 60

_SYSTEM_PROMPT = (
    "你是电商商品标题翻译助手。把用户给的中文商品标题逐条翻译成简洁的英文电商标题："
    "保留品牌、型号、数字和英文缩写，去掉营销词；"
    "只输出一个 JSON 字符串数组，数组长度与输入完全一致、顺序一致，不要输出任何解释。"
)


def is_configured() -> bool:
    return bool(TRANSLATE_API_URL and TRANSLATE_API_KEY)


def _load_cache() -> dict:
    try:
        with open(CACHE_PATH, encoding="utf-8") as f:
            d = json.load(f)
            return d if isinstance(d, dict) else {}
    except Exception:
        return {}


def _save_cache(cache: dict) -> None:
    try:
        os.makedirs(os.path.dirname(CACHE_PATH), exist_ok=True)
        with open(CACHE_PATH, "w", encoding="utf-8") as f:
            json.dump(cache, f, ensure_ascii=False)
    except Exception as e:
        print(f"[Translate] 写缓存失败: {e}")


def _call_api(titles: list[str]) -> list[str]:
    """调用 OpenAI 兼容 chat/completions 批量翻译，返回与输入等长的英文列表"""
    payload = {
        "model": TRANSLATE_MODEL,
        "temperature": 0,
        "messages": [
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user", "content": json.dumps({"titles": titles}, ensure_ascii=False)},
        ],
    }
    headers = {
        "Authorization": f"Bearer {TRANSLATE_API_KEY}",
        "Content-Type": "application/json",
    }
    resp = requests.post(TRANSLATE_API_URL, json=payload, headers=headers, timeout=TIMEOUT)
    resp.raise_for_status()
    content = (resp.json()["choices"][0]["message"]["content"] or "").strip()
    m = re.search(r"```(?:json)?\s*([\s\S]*?)```", content)
    if m:
        content = m.group(1).strip()
    try:
        out = json.loads(content)
    except ValueError:
        i, j = content.find("["), content.rfind("]")
        out = json.loads(content[i:j + 1])
    if isinstance(out, dict):
        out = out.get("titles") or out.get("translations") or []
    if not isinstance(out, list) or len(out) != len(titles):
        raise ValueError(f"翻译返回格式不符: {str(out)[:200]}")
    return [str(x or "").strip() for x in out]


def translate_titles(zh_titles: list[str]) -> dict[str, str]:
    """中文标题 → 英文标题（带本地缓存）。未配置接口时返回空 dict。"""
    cache = _load_cache()
    pending = []
    for t in zh_titles:
        t = str(t or "").strip()
        if t and t not in cache and t not in pending:
            pending.append(t)

    result = {str(t or "").strip(): cache.get(str(t or "").strip(), "") for t in zh_titles if str(t or "").strip()}
    if not pending:
        return result
    if not is_configured():
        print("[Translate] 未配置 TRANSLATE_API_URL / TRANSLATE_API_KEY，跳过英文翻译")
        return result

    done = 0
    for i in range(0, len(pending), BATCH_SIZE):
        chunk = pending[i:i + BATCH_SIZE]
        try:
            out = _call_api(chunk)
        except Exception as e:
            print(f"[Translate] 第 {i // BATCH_SIZE + 1} 批翻译失败: {e}")
            continue
        for zh, en in zip(chunk, out):
            if en:
                cache[zh] = en
                result[zh] = en
        done += len(chunk)
        if done % (BATCH_SIZE * 5) == 0 or done == len(pending):
            print(f"[Translate] 英文标题翻译 {done}/{len(pending)}")
        time.sleep(0.3)
    _save_cache(cache)
    return result


def fill_missing_english(rows: list[dict]) -> list[dict]:
    """英文标题缺失（title/nameEn 为空）但有中文名时，用中文翻译补上 title。

    同步流程中在类目清洗之后、生成关键词之前调用。
    """
    todo = [r for r in rows
            if not str(r.get("title") or "").strip() and str(r.get("title_cn") or "").strip()]
    if not todo:
        return rows
    mapping = translate_titles([str(r.get("title_cn") or "").strip() for r in todo])
    filled = 0
    for r in todo:
        en = mapping.get(str(r.get("title_cn") or "").strip(), "")
        if en:
            r["title"] = en
            filled += 1
    if filled:
        print(f"[Translate] 补全英文标题 {filled}/{len(todo)} 条")
    elif not is_configured():
        print(f"[Translate] {len(todo)} 条缺英文标题，未配置翻译接口，保留空英文")
    else:
        print(f"[Translate] {len(todo)} 条缺英文标题，翻译结果为空")
    return rows
