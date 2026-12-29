"""
文本处理工具 — 中英文关键字提取
"""
import re


# ========== 中文停用字 ==========
CN_STOP_CHARS: set[str] = {
    '的', '了', '在', '是', '我', '有', '和', '就', '不', '人', '都', '一',
    '个', '上', '也', '很', '到', '说', '要', '去', '你', '会', '着', '没',
    '看', '好', '自', '这', '他', '她', '它', '那', '们', '与', '及', '或',
    '为', '以', '而', '从', '被', '把', '让', '向', '对', '于', '由', '其',
    '可', '能', '所', '但', '只', '各', '如', '此', '之', '后', '前', '中',
    '大', '小', '多', '少', '新', '旧', '高', '低', '长', '短', '快', '慢',
    '款', '型', '号', '色', '码', '尺', '寸', '品', '牌', '货', '价', '格',
    '包', '邮', '现', '批', '零', '售', '正', '保', '证', '原', '单', '装',
    '韩', '版', '欧', '美', '日', '风', '潮', '流', '百', '搭', '休', '闲',
    '春', '夏', '秋', '冬', '季', '男', '女', '通', '儿', '童', '老', '少',
    '轻', '奢', '简', '约', '复', '古', '刺', '绣', '印', '花', '纯', '棉',
}


# ========== 英文停用词 ==========
EN_STOP_WORDS: set[str] = {
    'inch', 'with', 'and', 'for', 'the', 'new', 'hot', 'best',
    'high', 'quality', 'premium', 'sale', 'free', 'size', 'color',
    'large', 'small', 'medium', 'style', 'model', 'brand', 'made',
    'china', 'product', 'goods', 'item', 'type', 'set', 'pack',
    'piece', 'unit', 'each', 'per', 'cm', 'mm', 'meter', 'gram',
    'kg', 'dual', 'sim', 'ram', 'rom', 'version', 'global', 'middle',
    'east', 'black', 'white', 'blue', 'grey', 'gold', 'silver',
    'red', 'green', 'pink', 'brown', 'yellow', 'purple', 'orange',
    'portable', 'smart', 'magnetic', 'liquid', 'silicone', 'matte',
    'flash', 'magic', 'tempered', 'glass', 'screen', 'protector',
}

# ========== 英文品牌名（跨品类通用，不能用作搜索词） ==========
EN_BRANDS: set[str] = {
    'xiaomi', 'redmi', 'samsung', 'apple', 'macbook', 'galaxy',
    'black', 'shark', 'huawei', 'honor', 'oneplus', 'oppo', 'vivo',
    'realme', 'nokia', 'motorola', 'google', 'pixel', 'lenovo',
    'dell', 'asus', 'acer', 'sony', 'lg', 'philips', 'panasonic',
    'bosch', 'siemens',
}


# 中文句段：连续汉字（标点/空白/英数字都是天然分隔，不跨它们拼词）
_CN_RUN_RE = re.compile(r'[一-鿿]+')
# 停用字字符类：句内再按停用字分段（去停用字的同时不把两侧的字拼到一起）
_CN_STOP_RE = re.compile('[' + re.escape(''.join(CN_STOP_CHARS)) + ']')


def extract_keywords_cn(text: str, min_len: int = 2, include_single: bool = True) -> str:
    """
    从中文文本提取搜索关键字。
    按非汉字（标点/空白/英数字）分句 → 句内再按停用字分段 → 段内生成字符级 bigram / trigram。
    - 不跨标点拼词：避免「降落伞、抛投装置」把标点删掉后拼出 伞抛/伞抛投 这类假词；
    - 不跨停用字拼词：「手持的吹风机」不会拼出 持吹；
    - include_single: 是否保留单个字。Meilisearch 会把「单字相邻」当短语匹配
      （如「机械手」的单字排成 `手 机`，搜「手机」就误命中），
      全文检索用的 keywords 应传 False（见 text_sync.build_doc）。
    返回空格分隔的关键字串，可直接存入 DB。
    """
    if not text:
        return ''
    keywords: set[str] = set()
    for run in _CN_RUN_RE.findall(text):
        for seg in _CN_STOP_RE.split(run):
            if not seg:
                continue
            if include_single:
                keywords.update(seg)
            for i in range(len(seg) - 1):          # bigram（2-gram）
                keywords.add(seg[i:i + 2])
            for i in range(len(seg) - 2):          # trigram（3-gram）— 更精确的关键词
                keywords.add(seg[i:i + 3])
    return ' '.join(sorted(keywords))


# 单个汉字 token（用于从已有 keywords 串中剔除）
_SINGLE_CJK_TOKEN = re.compile(r'^[一-鿿]$')


def strip_single_cjk_tokens(text: str) -> str:
    """去掉 keywords 串里的单个汉字 token（避免单字相邻被当成短语误命中）"""
    return ' '.join(t for t in str(text or '').split() if not _SINGLE_CJK_TOKEN.match(t))


_VOWELS = set('aeiou')


def _en_plural_variants(t: str) -> set[str]:
    """英文单复数变体（仅纯字母 token、长度 >= 3）。

    Meilisearch 没有词干化，只支持「query 是文档 token 的前缀」：
    搜 chair 能命中 chairs，但搜 chairs 命中不了 chair（反向不行，实测 chairs 仅 8 条 vs chair 126 条，
    batteries 4 条全错配）。建索引时把单/复数两种形式都写进 keywords。
    """
    if len(t) < 3 or not t.isalpha():
        return set()
    out = set()
    if t.endswith('s'):
        if t.endswith('ies') and len(t) > 4:
            out.add(t[:-3] + 'y')          # batteries -> battery
        if t.endswith(('ss', 'us', 'is')):
            return set()                   # glass / bonus / basis 不做单数还原
        if t.endswith('es') and t[:-2].endswith(('s', 'x', 'z', 'ch', 'sh')):
            out.add(t[:-2])                # boxes -> box
        out.add(t[:-1])                    # chairs -> chair
    else:
        if t.endswith('y') and len(t) > 2 and t[-2] not in _VOWELS:
            out.add(t[:-1] + 'ies')        # battery -> batteries
        elif t.endswith(('s', 'x', 'z', 'ch', 'sh')):
            out.add(t + 'es')              # box -> boxes
        else:
            out.add(t + 's')               # chair -> chairs
    return out


def extract_keywords_en(text: str, min_len: int = 3) -> str:
    """
    从英文文本提取搜索关键字。
    分词 → 去停用词/品牌名 → 保留长度 > min_len 的 token；
    带数字的型号 token（6C / S1 / 7A / 4GB / 850W）即使短于 min_len 也保留。
    分隔符包含全角标点（，、；：（）· 等）：英文 summary 里常夹全角标点
    （如 accessories：handheld、battery、charger、㎡，80），不切会成带标点的 token。
    返回空格分隔的关键字串。
    """
    if not text:
        return ''

    tokens = re.split(r'[\s\-/,.;:()\[\]{}|，、；：（）【】《》「」『』！？．·—“”‘’…]+', text.lower())
    base = {
        t for t in tokens
        if (len(t) > min_len or (len(t) >= 2 and any(c.isdigit() for c in t) and any(c.isalpha() for c in t)))
        and t not in EN_STOP_WORDS
        and t not in EN_BRANDS
        and not t.isdigit()
        and not t.replace('.', '').isdigit()
    }
    # 单/复数变体一起进 keywords，搜复数（chairs / batteries）也能命中单数 token
    keywords = set(base)
    for t in base:
        keywords |= _en_plural_variants(t)

    return ' '.join(sorted(keywords))


_LATIN_TOKEN_RE = re.compile(r'[A-Za-z0-9]+')


def extract_latin_tokens(text: str) -> list[str]:
    """从中文文本里抽出英文/型号/数字 token（如 REDMI、Black Shark、6C、S1、4GB、850W）

    用于英文标题缺失时补充英文关键词。纯数字 token 丢弃，长度 >= 2。
    """
    out: set[str] = set()
    for t in _LATIN_TOKEN_RE.findall(str(text or "")):
        if len(t) < 2 or t.isdigit():
            continue
        low = t.lower()
        if low in EN_STOP_WORDS or low in EN_BRANDS:
            continue
        out.add(low)
    return sorted(out)


def build_keywords(product_name_cn: str, product_name_en: str,
                   include_single: bool = True) -> tuple[str, str]:
    """
    便捷函数：同时提取中英文关键字。
    返回 (keywords_cn, keywords_en)
    include_single 透传给 extract_keywords_cn（全文检索场景传 False）
    """
    return (extract_keywords_cn(product_name_cn, include_single=include_single),
            extract_keywords_en(product_name_en))
