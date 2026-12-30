"""
以图搜图 v2.0 — CLIP 粗召回 + ResNet50 精排
不存本地文件，只存向量 + OBS URL
"""
import os
import time
import hashlib
import threading
from flask import Flask, request, jsonify, render_template_string

from config import (
    FINAL_TOP_K, CACHE_SIZE, CACHE_TTL, DATA_DIR,
    CLIP_FEATURE_DIM, RESNET_FEATURE_DIM, FUSION_ALPHA,
    MIN_TOP_SCORE, MAX_CONCURRENT_REQUESTS, REQUEST_TIMEOUT,
    AUTO_CATEGORY_FILTER, SHARPNESS_ENFORCE, MIN_SHARPNESS,
    CLIENT_MAX_EDGE, CLIENT_JPEG_QUALITY, MAX_IMAGE_SIZE,
    SEARCH_ZOOMS, ZOOM_EARLY_STOP_SCORE, NAME_ANCHOR_MIN_TOP_SCORE,
    CONSENSUS_RERANK_ENABLE, CONSENSUS_RERANK_WEIGHT,
)
from database import init_database, get_total_count, get_category_stats
from engine import get_engine
from extractor import get_extractor
from preprocess import (
    validate_image, check_sharpness_image, load_work_image, center_zoom_crops,
)
from indexer import add_single_image, add_images_batch, rebuild_index, get_index_progress

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024
os.makedirs(DATA_DIR, exist_ok=True)

_init_done = False
_init_lock = threading.Lock()

# ====== 并发保护 ======
_semaphore = threading.BoundedSemaphore(MAX_CONCURRENT_REQUESTS)


def _guard(f):
    """并发限流 + 超时保护装饰器"""
    from functools import wraps

    @wraps(f)
    def wrapper(*args, **kwargs):
        acquired = _semaphore.acquire(blocking=False)
        if not acquired:
            return jsonify({
                "code": -1,
                "msg": f"服务器繁忙（当前并发 {MAX_CONCURRENT_REQUESTS}），请稍后重试"
            }), 503
        try:
            return f(*args, **kwargs)
        finally:
            _semaphore.release()

    return wrapper


def _ensure_init():
    global _init_done
    if _init_done:
        return
    with _init_lock:
        if _init_done:
            return
        init_database()
        engine = get_engine()
        if not engine.load():
            print("[Init] 创建新索引")
        # 后台预热 OCR（已禁用，内存不足）
        # try:
        #     from ocr_extract import warmup_ocr
        #     warmup_ocr()
        # except Exception:
        #     pass
        _init_done = True


class LRUCache:
    def __init__(self, maxsize: int = CACHE_SIZE, ttl: int = CACHE_TTL):
        self._cache, self._order, self._maxsize = {}, [], maxsize
        self._ttl = ttl
        self._lock = threading.Lock()

    def get(self, key):
        with self._lock:
            if key in self._cache:
                value, ts = self._cache[key]
                if self._ttl and time.time() - ts > self._ttl:
                    # 已过期：清掉，避免陈旧结果（如空结果）被永久命中
                    del self._cache[key]
                    self._order.remove(key)
                    return None
                self._order.remove(key)
                self._order.append(key)
                return value
        return None

    def put(self, key, value):
        with self._lock:
            if key in self._cache:
                self._order.remove(key)
            elif len(self._cache) >= self._maxsize:
                del self._cache[self._order.pop(0)]
            self._cache[key] = (value, time.time())
            self._order.append(key)

    def clear(self):
        with self._lock:
            self._cache.clear()
            self._order.clear()

    def __len__(self):
        return len(self._cache)


_search_cache = LRUCache(CACHE_SIZE)
_prototypes_cache: dict | None = None       # 品类原型缓存
_prototypes_lock = threading.Lock()


def _get_prototypes() -> dict:
    """获取或构建品类CLIP原型向量（懒加载，有锁缓存）"""
    global _prototypes_cache
    if _prototypes_cache is not None:
        return _prototypes_cache
    with _prototypes_lock:
        if _prototypes_cache is not None:
            return _prototypes_cache
        engine = get_engine()
        _prototypes_cache = engine.build_category_prototypes()
        print(f"[Prototypes] 已构建 {len(_prototypes_cache)} 个品类原型")
        return _prototypes_cache


def _cache_key(data: bytes, cat: str = '') -> str:
    return f"{hashlib.md5(data).hexdigest()}:{cat}"


def _find_consensus_word(all_results: list[dict], filtered: list[dict]) -> str:
    """找出用于过滤的共识词（用于前端展示）"""
    if not filtered or len(filtered) >= len(all_results):
        return ''
    # 从被过滤掉的结果中找出差异词
    import re
    STOP_WORDS = {
        'inch', 'with', 'and', 'for', 'the', 'new', 'hot', 'best',
        'high', 'quality', 'premium', 'sale', 'free', 'size', 'color',
        'large', 'small', 'medium', 'style', 'model', 'brand', 'made',
        'china', 'product', 'goods', 'item', 'type', 'set', 'pack',
        'piece', 'unit', 'each', 'per', 'cm', 'mm', 'meter', 'gram', 'kg',
    }
    def extract_words(name: str) -> set[str]:
        if not name:
            return set()
        tokens = re.split(r'[\s\-/,.;:()\[\]{}]+', name.lower())
        return {t for t in tokens if len(t) > 3 and t not in STOP_WORDS
                and not t.isdigit() and not t.replace('.', '').isdigit()}

    filtered_words = set()
    for r in filtered:
        filtered_words |= extract_words(r.get('product_name', ''))
    removed_words = set()
    for r in all_results:
        if r not in filtered:
            removed_words |= extract_words(r.get('product_name', ''))

    # 共识词 = 在保留结果中出现但在被移除结果中不出现的词
    consensus = filtered_words - removed_words
    return max(consensus, key=len) if consensus else ''


def _resolve(engine_results: list[dict]) -> list[dict]:
    from database import get_image_by_faiss_id
    results = []
    for item in engine_results:
        img = get_image_by_faiss_id(item['faiss_id'])
        if img is None:
            continue
        results.append({
            "id": int(img['id']),
            "image_url": str(img['image_url']),
            "category": str(img['category']),
            "product_name": str(img.get('product_name', '') or ''),
            "product_name_cn": str(img.get('product_name_cn', '') or ''),
            "product_id": str(img.get('product_id', '') or ''),
            "clip_score": float(item['clip_score']),
            "resnet_score": float(item['resnet_score']),
            "fused_score": float(item['fused_score']),
            # 共识重排的输入信号，重排后由 _strip_rerank_fields 剥离，不进 API 响应
            "keywords_en": str(img.get('keywords_en', '') or ''),
            "keywords_cn": str(img.get('keywords_cn', '') or ''),
        })
    return results


def _strip_rerank_fields(results: list[dict]) -> None:
    """剥离仅用于共识重排的字段，保持 API 响应形状稳定"""
    for r in results:
        r.pop('keywords_en', None)
        r.pop('keywords_cn', None)


# ==================== API ====================

@app.route('/api/init', methods=['GET'])
def api_init():
    try:
        _ensure_init()
        e = get_engine()
        return jsonify({"code": 0, "msg": "系统就绪",
                        "data": {"indexed_vectors": e.total, "db_records": get_total_count(),
                                 "clip_dim": CLIP_FEATURE_DIM, "resnet_dim": RESNET_FEATURE_DIM}})
    except Exception as ex:
        return jsonify({"code": -1, "msg": str(ex)}), 500


@app.route('/api/add_image', methods=['POST'])
@_guard
def api_add_image():
    """入库单张：图片 bytes + image_url + category + 产品中英文名 + 关键字"""
    _ensure_init()
    try:
        if 'file' not in request.files:
            return jsonify({"code": -1, "msg": "请上传图片文件"}), 400
        file = request.files['file']
        image_url = request.form.get('image_url', '').strip()
        category = request.form.get('category', '其他').strip() or '其他'
        product_name = request.form.get('product_name', '').strip()
        product_name_cn = request.form.get('product_name_cn', '').strip()
        product_id = request.form.get('product_id', '').strip()
        keywords_cn = request.form.get('keywords_cn', '').strip()
        keywords_en = request.form.get('keywords_en', '').strip()
        if not image_url:
            image_url = file.filename or 'unknown'
        result = add_single_image(file.read(), image_url, category, product_name,
                                  product_name_cn, product_id, keywords_cn, keywords_en)
        _search_cache.clear()
        return jsonify({"code": 0, "msg": "入库成功", "data": result})
    except ValueError as e:
        return jsonify({"code": -1, "msg": str(e)}), 400
    except Exception as e:
        return jsonify({"code": -1, "msg": str(e)}), 500


@app.route('/api/add_batch', methods=['POST'])
@_guard
def api_add_batch():
    """批量入库：files[] + image_urls(JSON) + category"""
    _ensure_init()
    try:
        files = request.files.getlist('files')
        if not files:
            return jsonify({"code": -1, "msg": "请上传图片文件"}), 400
        import json as _json
        urls = _json.loads(request.form.get('image_urls', '[]'))
        names = _json.loads(request.form.get('product_names', '[]'))
        names_cn = _json.loads(request.form.get('product_names_cn', '[]'))
        product_ids = _json.loads(request.form.get('product_ids', '[]'))
        keywords_cn_list = _json.loads(request.form.get('keywords_cn_list', '[]'))
        keywords_en_list = _json.loads(request.form.get('keywords_en_list', '[]'))
        category = request.form.get('category', '其他').strip() or '其他'
        items = []
        for i, f in enumerate(files):
            if not f.filename:
                continue
            url = urls[i] if i < len(urls) else f.filename
            pname = names[i] if i < len(names) else ''
            pname_cn = names_cn[i] if i < len(names_cn) else ''
            pid = str(product_ids[i]) if i < len(product_ids) else ''
            kw_cn = keywords_cn_list[i] if i < len(keywords_cn_list) else ''
            kw_en = keywords_en_list[i] if i < len(keywords_en_list) else ''
            items.append((f.read(), url, category, pname, pname_cn, pid, kw_cn, kw_en))
        if not items:
            return jsonify({"code": -1, "msg": "没有有效图片"}), 400
        result = add_images_batch(items)
        _search_cache.clear()
        return jsonify({"code": 0, "msg": f"{result['success']}成功 {result['failed']}失败", "data": result})
    except Exception as e:
        return jsonify({"code": -1, "msg": str(e)}), 500


@app.route('/api/search', methods=['POST'])
@_guard
def api_search():
    """以图搜图：上传图片 → 品类识别 → CLIP粗召回 → ResNet精排"""
    _ensure_init()
    t0 = time.time()
    try:
        if 'file' not in request.files:
            return jsonify({"code": -1, "msg": "请上传图片"}), 400
        file = request.files['file']
        image_bytes = file.read()
        category = request.form.get('category', '').strip()
        top_k = request.form.get('top_k', FINAL_TOP_K, type=int)
        auto_category = request.form.get('auto_category', '1') == '1'

        ok, err = validate_image(image_bytes)
        if not ok:
            return jsonify({"code": -1, "msg": err}), 400

        # 缓存检查放在解码之前：命中时连解码都省掉
        ck = _cache_key(image_bytes, category)
        cached = _search_cache.get(ck)
        if cached:
            cached['cached'] = True
            return jsonify({"code": 0, "data": cached})

        # ====== 唯一一次解码 ======
        # 清晰度检测与双模型共用这张「工作图」。改造前这里解了 3 遍全分辨率：
        # 清晰度 1 遍（还要转 float64，实测瞬时峰值 386MB）+ CLIP/ResNet 各 1 遍。
        t_decode = time.time()
        try:
            work_image = load_work_image(image_bytes)
        except ValueError as e:                 # 像素数超限
            return jsonify({"code": -1, "msg": str(e)}), 400
        decode_ms = round((time.time() - t_decode) * 1000, 1)

        # 清晰度检测（在工作分辨率下计算，见 config.MIN_SHARPNESS 的语义说明）
        t_sharp = time.time()
        sharpness, is_clear, sharp_msg = check_sharpness_image(work_image)
        sharp_ms = round((time.time() - t_sharp) * 1000, 1)
        if not is_clear:
            return jsonify({"code": -1, "msg": sharp_msg, "sharpness": sharpness,
                            "sharpness_threshold": float(MIN_SHARPNESS)}), 400

        extractor = get_extractor()
        t_feat = time.time()

        # ====== 多尺度裁切 ======
        # 单尺度中心裁切隐含假设"商品占满画面"（库图正是如此）。手机实拍时商品
        # 在画面中的占比由拍摄距离决定，占比不足 60% 就完全搜不到 —— 调阈值救不
        # 回来（实测把 MIN_TOP_SCORE 从 0.70 降到 0.40，命中数依然是 0）。
        # 这里按多档 zoom 各自裁切，后面分别检索再取最可信的一档。
        crops, used_zooms = center_zoom_crops(work_image, SEARCH_ZOOMS)
        if not crops:                                   # 极小图兜底
            crops, used_zooms = [work_image], [1.0]
        zoom_vecs = []                                  # [(zoom, clip, resnet)]
        for z, crop in zip(used_zooms, crops):
            zoom_vecs.append((z,
                              extractor.extract_clip_from_image(crop),
                              extractor.extract_resnet_from_image(crop)))
        feat_ms = round((time.time() - t_feat) * 1000, 1)

        # 品类识别与手动品类过滤都用第一档（zoom 最小、保留最多画面上下文）
        clip_vec = zoom_vecs[0][1]

        # ====== OCR 文字提取（已禁用） ======
        ocr_keywords = []
        ocr_raw_texts = []
        # try:
        #     from ocr_extract import extract_text
        #     ocr_raw = extract_text(image_bytes)
        #     if ocr_raw:
        #         ocr_raw_texts = [t for t, _ in ocr_raw]
        #         import re
        #         raw_keywords = set()
        #         for t, conf in ocr_raw:
        #             for tok in re.split(r'[\s\-/,.;:()\[\]{}]+', t.lower()):
        #                 tok = tok.strip()
        #                 if len(tok) > 2 and not tok.isdigit():
        #                     raw_keywords.add(tok)
        #         if raw_keywords:
        #             from database import get_all_images
        #             all_imgs = get_all_images()
        #             all_names = ' '.join(
        #                 (img.get('product_name') or '').lower() for img in all_imgs
        #             )
        #             ocr_keywords = [kw for kw in raw_keywords if kw in all_names]
        #             if ocr_keywords:
        #                 print(f"[Search] OCR 有效关键词: {ocr_keywords}")
        #             elif raw_keywords:
        #                 print(f"[Search] OCR 全部被过滤: {list(raw_keywords)[:10]}")
        # except Exception as ex:
        #     print(f"[Search] OCR 未就绪: {ex}")

        # ====== 品类自动识别 ======
        predicted_cat = None
        predict_confidence = 0.0
        predict_scores = None
        if auto_category and not category:
            # 用户未手动选品类时才自动识别
            try:
                prototypes = _get_prototypes()
                if prototypes:
                    predicted_cat, predict_confidence, predict_scores = (
                        get_engine().classify_category(clip_vec, prototypes)
                    )
            except Exception as ex:
                print(f"[Search] 品类识别失败: {ex}")

        # 品类过滤：手动选择优先，否则用自动识别结果
        cat_filter = None
        filter_source = 'none'
        if category:
            from database import get_all_images
            imgs = get_all_images(category=category)
            cat_filter = [img['faiss_id'] for img in imgs]
            filter_source = 'manual'
            if not cat_filter:
                response_data = {
                    "results": [], "total_db": get_total_count(), "query_time_ms": 0,
                    "predicted_category": category, "filter_source": "manual"
                }
                return jsonify({"code": 0, "data": response_data})
        elif predicted_cat and AUTO_CATEGORY_FILTER:
            from database import get_all_images
            imgs = get_all_images(category=predicted_cat)
            cat_filter = [img['faiss_id'] for img in imgs]
            filter_source = 'auto'
            if not cat_filter:
                # 品类下无数据，fallback 到全库搜索
                cat_filter = None
                filter_source = 'auto_empty'

        # ====== 多尺度检索：取 top1 分数最高的档 ======
        # 各档传 min_top=0.0 拿到完整排序供跨档比较，最后统一套用 MIN_TOP_SCORE ——
        # 否则"分数刚好差一点但确实是最好的一档"会被提前丢掉，误判成"库中无匹配"。
        # 注意不能"过了阈值就返回"：实测错误档位（商品占比不足）也会给出 0.767 这样
        # 过阈值的 top1，必须所有档比完取最高分。
        t_s = time.time()
        best = None                 # (top_score, zoom, results)
        for z, cv, rv in zoom_vecs:
            r = get_engine().search(cv, rv, top_k=top_k,
                                    category_filter=cat_filter, min_top=0.0)
            if not r:
                continue
            top = r[0]['fused_score']
            if best is None or top > best[0]:
                best = (top, z, r)
            if ZOOM_EARLY_STOP_SCORE and top >= ZOOM_EARLY_STOP_SCORE:
                break               # 已是高置信匹配，无需再试更紧的档位
        search_ms = round((time.time() - t_s) * 1000, 1)

        zoom_used = best[1] if best else None
        eng_results = best[2] if (best and best[0] >= MIN_TOP_SCORE) else []

        results = _resolve(eng_results)

        # ====== OCR 文案加分（辅助，不影响视觉搜图主流程） ======
        text_boost_applied = False
        if ocr_keywords and results:
            for r in results:
                pname = (r.get('product_name') or '').lower()
                if not pname:
                    continue
                # 每个匹配到的关键词 +0.05 分（最多 +0.15）
                hits = sum(1 for kw in ocr_keywords if kw in pname)
                if hits > 0:
                    boost = min(hits * 0.05, 0.15)
                    old_score = r['fused_score']
                    r['fused_score'] = round(min(1.0, old_score + boost), 4)
                    r['text_boost'] = round(boost, 4)
                    text_boost_applied = True
            # 按加权后的分数重排
            if text_boost_applied:
                results.sort(key=lambda x: x['fused_score'], reverse=True)

        # 门控基准：重排【之前】的原始视觉分。
        # NAME_ANCHOR_MIN_TOP_SCORE=0.80 是按原始 ResNet 余弦分标定的（白底图自匹配
        # ≈1.0，手机实拍只有 0.65~0.68）。重排后的分 = 原始分 + 品类共识加分，两者
        # 量纲不同，不能拿同一个阈值去卡 —— 实测重排把手机实拍 top1 抬到 0.81~0.82，
        # 误开门控后硬过滤把 99 条砍到 3 条（无人机召回 24→3），反而吃掉重排收益。
        raw_top_score = results[0]['fused_score'] if results else 0.0

        # ====== 共识重排（只改顺序，不删结果） ======
        # 手机实拍 top1 分数只有 0.65~0.68，错误品类（Office chair / Delivery cart）
        # 会挤进前 3，而正确答案稳定出现在 top-15 内 —— 瓶颈在头部排序而非召回。
        # 用 top-K 全体词频投票把它们提上来，对单个错误的 top1 免疫。
        # 详见 config.CONSENSUS_RERANK_ENABLE 的实测依据。
        rerank_applied = False
        consensus_terms: list[str] = []
        if results and CONSENSUS_RERANK_ENABLE:
            results, terms, boosted = get_engine().rerank_by_consensus(
                results, weight=CONSENSUS_RERANK_WEIGHT)
            if boosted:
                rerank_applied = True
                consensus_terms = sorted(terms)[:8]

        # 记录最高分（用于前端展示"是真的没匹配还是被过滤了"）
        top_result_score = results[0]['fused_score'] if results else 0.0

        # ====== 产品名称共识过滤 ======
        consensus_applied = False
        consensus_word = ''
        results_before = len(results)
        # 仅在"锚"可靠时启用共识过滤：低分场景 top1 本身可能就是错的，用它当锚
        # 反而会砍掉正确答案（详见 config.NAME_ANCHOR_MIN_TOP_SCORE 的实测说明）
        if results and raw_top_score >= NAME_ANCHOR_MIN_TOP_SCORE:
            filtered = get_engine().filter_by_product_name(results)
            if len(filtered) < len(results):
                # 找出共识词用于前端显示
                for r in filtered:
                    if r.get('product_name'):
                        # 取第一个有意义词作为展示
                        break
                consensus_applied = True
                consensus_word = _find_consensus_word(results, filtered)
                results = filtered

        # 重排与过滤都已用完 keywords_*，剥离后再进响应/缓存，保持 API 形状稳定
        _strip_rerank_fields(results)

        total_ms = round((time.time() - t0) * 1000, 1)

        data = {
            "results": results, "total_db": int(get_total_count()),
            "query_time_ms": float(total_ms),
            "breakdown": {
                "decode_ms": float(decode_ms),
                "sharpness_ms": float(sharp_ms),
                "feature_extraction_ms": float(feat_ms),
                "search_rerank_ms": float(search_ms),
            },
            # 多尺度诊断：最终采用哪一档、有哪些档可用、该档的 top1 分数
            "zoom_used": zoom_used,
            "zooms_available": used_zooms,
            "best_zoom_score": round(float(best[0]), 4) if best else 0.0,
            "model": "CLIP-ViT-B/32 + ResNet50", "fusion_alpha": float(FUSION_ALPHA), "cached": False,
            # 清晰度分数始终透出（影子模式下也记录），用于标定阈值
            "sharpness": round(float(sharpness), 2),
            "sharpness_threshold": float(MIN_SHARPNESS),
            "sharpness_enforced": bool(SHARPNESS_ENFORCE),
            "predicted_category": predicted_cat,
            "predict_confidence": predict_confidence,
            "predict_scores": predict_scores,
            "filter_source": filter_source,
            "consensus_applied": consensus_applied,
            "consensus_word": consensus_word,
            "results_before_consensus": results_before,
            # 共识重排诊断：是否生效 + 参与投票的品类共识词
            "rerank_applied": rerank_applied,
            "consensus_terms": consensus_terms,
            "top_score": round(top_result_score, 4),
            "min_threshold": float(MIN_TOP_SCORE),
            "ocr_keywords": ocr_keywords,
            "ocr_raw_texts": ocr_raw_texts,
            "text_boost_applied": text_boost_applied,
        }
        _search_cache.put(ck, data)
        return jsonify({"code": 0, "data": data})
    except Exception as e:
        return jsonify({"code": -1, "msg": str(e)}), 500


@app.route('/api/stats', methods=['GET'])
def api_stats():
    _ensure_init()
    try:
        e = get_engine()
        return jsonify({"code": 0, "data": {
            "db_records": get_total_count(), "indexed_vectors": e.total,
            "resnet_features": e.resnet_count, "by_category": get_category_stats(),
            "cache_size": len(_search_cache),
            "clip_dim": CLIP_FEATURE_DIM, "resnet_dim": RESNET_FEATURE_DIM,
        }})
    except Exception as ex:
        return jsonify({"code": -1, "msg": str(ex)}), 500


@app.route('/api/index/status', methods=['GET'])
def api_index_status():
    return jsonify({"code": 0, "data": get_index_progress()})


@app.route('/api/index/rebuild', methods=['POST'])
def api_rebuild_index():
    _ensure_init()
    try:
        rebuild_index()
        return jsonify({"code": 0, "msg": "已启动索引重建"})
    except RuntimeError as e:
        return jsonify({"code": -1, "msg": str(e)}), 409


@app.route('/api/health', methods=['GET'])
def api_health():
    """健康检查（不占并发名额，供负载均衡探测）"""
    return jsonify({
        "code": 0,
        "status": "ok",
        "concurrency": {
            "max": MAX_CONCURRENT_REQUESTS,
            "in_use": MAX_CONCURRENT_REQUESTS - _semaphore._value
        }
    })


@_guard
@app.route('/api/save_index', methods=['POST'])
def api_save_index():
    """手动保存索引到磁盘"""
    _ensure_init()
    try:
        e = get_engine()
        if e.total > 0:
            e.save()
            return jsonify({"code": 0, "msg": f"索引已保存, {e.total} 个向量"})
        return jsonify({"code": 0, "msg": "索引为空，跳过保存"})
    except Exception as ex:
        return jsonify({"code": -1, "msg": str(ex)}), 500


# ==================== 文本搜索（第二档：关键词 + 向量混合检索） ====================

def _parse_bool(value):
    """表单/查询参数转 bool；None 表示交给下游默认值"""
    if value is None or value == '':
        return None
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in ('1', 'true', 'yes', 'on')


def _text_search_from_request():
    """/api/text_search* 共用：解析请求参数并执行检索。
    返回 (data, None) 或 (None, (payload_dict, http_status))"""
    src = request.args if request.method == 'GET' else (
        request.get_json(silent=True) or request.form
    )
    q = str(src.get('q') or '').strip()
    if not q:
        return None, ({"code": -1, "msg": "缺少搜索词 q"}, 400)
    try:
        limit = int(src.get('limit', 20) or 20)
        page = int(src.get('page', 1) or 1)
        raw_ratio = src.get('semantic_ratio')
        semantic_ratio = float(raw_ratio) if raw_ratio not in (None, '') else None
    except (TypeError, ValueError):
        return None, ({"code": -1, "msg": "limit / page / semantic_ratio 参数非法"}, 400)

    from text_search import search as text_search_fn
    try:
        data = text_search_fn(
            q, limit=limit, page=page,
            category_id=src.get('category_id'),
            category_name=src.get('category_name'),
            price_min=src.get('price_min'),
            price_max=src.get('price_max'),
            in_stock=src.get('in_stock'),
            sort=src.get('sort') or None,
            semantic_ratio=semantic_ratio,
            use_category_consensus=_parse_bool(src.get('category_consensus')),
            category_path_cn=src.get('category_path_cn'),
            top_category_cn=src.get('top_category_cn'),
        )
    except ValueError as ve:
        return None, ({"code": -1, "msg": str(ve)}, 400)
    return data, None


@app.route('/api/text_search', methods=['POST', 'GET'])
@_guard
def api_text_search():
    """文字搜商品：Meilisearch 混合检索（关键词 + embedding 向量）

    参数: q* 搜索词; limit(默认20, 最大50); page(默认1);
          category_id / category_name / price_min / price_max / in_stock 过滤;
          sort(price_asc|price_desc|sales_desc|newest 或 price:asc 等);
          semantic_ratio(0=关闭语义补位, >0=关键词命中不足一页时用向量补位,
                         默认 config.TEXT_SEARCH_SEMANTIC_RATIO)
    """
    try:
        data, err = _text_search_from_request()
        if err:
            return jsonify(err[0]), err[1]
        return jsonify({"code": 0, "data": data})
    except Exception as ex:
        return jsonify({"code": -1, "msg": str(ex)}), 500


@app.route('/api/text_search_ids', methods=['POST', 'GET'])
@_guard
def api_text_search_ids():
    """文字搜商品（ID 版）：参数同 /api/text_search，只返回匹配商品的 id 列表

    供前端先拿 id，再按 id 回查商品详情（与以图搜图返回 product_id 的用法一致）。
    返回: {"code":0,"data":{"query","ids":[2471,...],"total","limit","page",
                            "mode","semantic_ratio","processing_time_ms"}}
    """
    try:
        data, err = _text_search_from_request()
        if err:
            return jsonify(err[0]), err[1]
        return jsonify({"code": 0, "data": {
            "query": data.get("query"),
            "ids": [r.get("id") for r in data.get("results", [])],
            "total": data.get("total"),
            "limit": data.get("limit"),
            "page": data.get("page"),
            "mode": data.get("mode"),
            "semantic_ratio": data.get("semantic_ratio"),
            "ambiguous": data.get("ambiguous", False),
            "category_options": data.get("category_options") or [],
            "processing_time_ms": data.get("processing_time_ms"),
        }})
    except Exception as ex:
        return jsonify({"code": -1, "msg": str(ex)}), 500


@app.route('/api/text_suggest', methods=['POST', 'GET'])
@_guard
def api_text_suggest():
    """输入框前缀补全（实时部分）：标准类目名 + 商品标题短词。

    参数: q* 前缀; limit(默认10, 最大20)
    返回: {"code":0,"data":{"q":"手","suggestions":["手机","手表","手机配件",...]}}
    历史词 / 选中次数 / 删除隐藏由前端 localStorage 维护，不经过本接口。
    """
    try:
        src = request.args if request.method == 'GET' else (
            request.get_json(silent=True) or request.form)
        q = str(src.get('q') or '').strip()
        try:
            limit = int(src.get('limit', 10) or 10)
        except (TypeError, ValueError):
            limit = 10
        limit = max(1, min(limit, 20))
        if not q:
            return jsonify({"code": 0, "data": {"q": q, "suggestions": []}})
        from text_search import suggest_terms
        return jsonify({"code": 0, "data": {
            "q": q, "suggestions": suggest_terms(q, limit=limit)}})
    except Exception as ex:
        return jsonify({"code": -1, "msg": str(ex)}), 500


# ==================== Web 搜索界面 ====================

_HTML = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8"><meta name="viewport" content="width=device-width,initial-scale=1.0">
<title>以图搜图 v2.0</title>
<style>
*{margin:0;padding:0;box-sizing:border-box}
body{font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif;background:#f0f2f5;color:#333}
.header{background:linear-gradient(135deg,#1a1a2e,#16213e,#0f3460);color:#fff;padding:24px;text-align:center}
.header h1{font-size:24px;margin-bottom:4px}
.header p{font-size:13px;opacity:.7}
.container{max-width:960px;margin:0 auto;padding:20px}
.zone{border:2px dashed #d0d5dd;border-radius:12px;padding:36px;text-align:center;background:#fff;cursor:pointer;transition:all .2s}
.zone:hover,.zone.dragover{border-color:#0f3460;background:#f0f4ff}
.zone img.preview{max-width:260px;max-height:260px;border-radius:8px;margin-bottom:8px;display:none}
.zone .icon{font-size:40px;margin-bottom:8px}
.zone .text{font-size:14px;color:#666}
.zone .hint{font-size:11px;color:#999;margin-top:4px}
.row{display:flex;gap:10px;margin-top:16px;justify-content:center;flex-wrap:wrap}
.row select{padding:8px 14px;border:1px solid #d0d5dd;border-radius:8px;font-size:14px}
.row button{padding:10px 28px;background:#0f3460;color:#fff;border:none;border-radius:8px;font-size:15px;cursor:pointer}
.row button:disabled{opacity:.4;cursor:not-allowed}
.stats{display:flex;gap:12px;justify-content:center;margin:16px 0;flex-wrap:wrap}
.stat-item{background:#fff;border-radius:10px;padding:14px 20px;text-align:center;box-shadow:0 1px 3px rgba(0,0,0,.08)}
.stat-item .num{font-size:22px;font-weight:700;color:#0f3460}
.stat-item .label{font-size:11px;color:#999}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(180px,1fr));gap:10px;margin-top:14px}
.card{background:#fff;border-radius:10px;overflow:hidden;box-shadow:0 1px 4px rgba(0,0,0,.08);transition:transform .15s}
.card:hover{transform:translateY(-2px)}
.card img{width:100%;aspect-ratio:1;object-fit:cover;display:block}
.card .info{padding:10px}
.card .score{font-size:20px;font-weight:700;color:#e94560}
.card .cat{font-size:11px;color:#888}
.card .bar{height:3px;background:#eee;border-radius:2px;margin-top:4px}
.card .bar div{height:100%;background:#4caf50;border-radius:2px}
.loading{text-align:center;padding:40px}
.spinner{width:36px;height:36px;border:3px solid #e0e0e0;border-top-color:#e94560;border-radius:50%;animation:spin .8s linear infinite;margin:0 auto 10px}
@keyframes spin{to{transform:rotate(360deg)}}
.info-line{text-align:center;font-size:12px;color:#888;margin:8px 0}
input[type=file]{display:none}
</style>
</head>
<body>
<div class="header"><h1>以图搜图 v2.0</h1><p>CLIP ViT-B/32 + ResNet50 | 双模型融合 · <a href="/text" style="color:#8ecae6;text-decoration:none">文字搜索 →</a></p></div>
<div class="container">
<div class="stats" id="stats">
<div class="stat-item"><div class="num" id="stat-total">-</div><div class="label">已索引</div></div>
<div class="stat-item"><div class="num" id="stat-clip">512d</div><div class="label">CLIP</div></div>
<div class="stat-item"><div class="num" id="stat-resnet">2048d</div><div class="label">ResNet</div></div>
</div>
<div class="zone" id="zone">
<div class="icon" id="icon">&#128228;</div>
<img class="preview" id="pv" alt="">
<div class="text" id="ut">点击上传或拖拽图片到此处</div>
<div class="hint" id="hint">JPG/PNG/WebP，最大 {{ max_upload_mb }}MB · 上传前自动压缩</div>
</div>
<input type="file" id="fi" accept="image/*">
<div class="row">
<select id="cat"><option value="">自动识别品类</option></select>
<button id="sb" disabled>搜索相似图片</button>
</div>
<div class="info-line" id="bd"></div>
<div class="info-line" id="cat-info" style="color:#0f3460;font-weight:500"></div>
<div id="res"></div>
</div>
<script>
var sf=null;          // 待上传的文件（已压缩）
var rawSize=0;        // 压缩前体积，用于展示压缩比

// 前端压缩参数（由后端注入，与 config.py 同源）
var MAX_EDGE = {{ client_max_edge }};
var JPEG_Q   = {{ client_quality }};

var sb=document.getElementById('sb');
var fi=document.getElementById('fi');
var cat=document.getElementById('cat');
var res=document.getElementById('res');
var bd=document.getElementById('bd');
var catInfo=document.getElementById('cat-info');
var zone=document.getElementById('zone');
var ut=document.getElementById('ut');
var pv=document.getElementById('pv');
var icon=document.getElementById('icon');

zone.addEventListener('click',function(){fi.click()});
fi.addEventListener('change',function(){if(this.files[0])h(this.files[0])});

// 上传前压缩：长边限制到 MAX_EDGE 并转 JPEG
// canvas 重绘会把 EXIF 方向烧进像素 —— 手机竖拍照片靠这一步顺带摆正
function compress(file){
  return new Promise(function(resolve){
    if(!file||!/^image\//.test(file.type)){resolve({file:file});return;}
    var settled=false;
    function finish(blob){
      if(settled)return; settled=true;
      // 兜底：压缩失败、或压完反而更大 → 回退原文件
      if(!blob||blob.size>=file.size){resolve({file:file});return;}
      resolve({file:new File([blob],'query.jpg',{type:'image/jpeg'})});
    }
    function draw(src,w,h){
      // 只缩不放：小图保持原样，避免无谓的放大插值
      var s=Math.min(1,MAX_EDGE/Math.max(w,h));
      var cw=Math.max(1,Math.round(w*s)),ch=Math.max(1,Math.round(h*s));
      var cv=document.createElement('canvas');
      cv.width=cw; cv.height=ch;
      cv.getContext('2d').drawImage(src,0,0,cw,ch);
      cv.toBlob(finish,'image/jpeg',JPEG_Q);
    }
    function viaImg(){
      var url=URL.createObjectURL(file);
      var im=new Image();
      im.onload=function(){draw(im,im.naturalWidth,im.naturalHeight);URL.revokeObjectURL(url);};
      im.onerror=function(){URL.revokeObjectURL(url);finish(null);};
      im.src=url;
    }
    // createImageBitmap 可显式按 EXIF 解码；不支持时回退 <img>（现代浏览器同样应用 EXIF）
    if(window.createImageBitmap){
      createImageBitmap(file,{imageOrientation:'from-image'})
        .then(function(bmp){draw(bmp,bmp.width,bmp.height);})
        .catch(viaImg);
    }else{
      viaImg();
    }
  });
}

function bytes(n){
  return n<1024 ? n+'B'
       : n<1048576 ? (n/1024).toFixed(0)+'KB'
       : (n/1048576).toFixed(1)+'MB';
}

function h(f){
  if(!f)return;
  rawSize=f.size;
  sf=null;
  sb.disabled=true;
  icon.style.display='none';
  ut.textContent=f.name+'  压缩中...';

  compress(f).then(function(res){
    sf=res.file;
    sb.disabled=false;
    if(res.file.size<rawSize){
      var pct=(100-res.file.size/rawSize*100).toFixed(0);
      ut.textContent=f.name+'  '+bytes(rawSize)+' → '+bytes(res.file.size)+'（缩小 '+pct+'%）';
    }else{
      ut.textContent=f.name+'  '+bytes(rawSize)+'（原图上传）';
    }
    // 预览压缩后的结果，所见即所传
    var u=URL.createObjectURL(res.file);
    pv.onload=function(){URL.revokeObjectURL(u);};
    pv.src=u;
    pv.style.display='block';
  });
}

zone.addEventListener('dragover',function(e){e.preventDefault();zone.classList.add('dragover')});
zone.addEventListener('dragleave',function(){zone.classList.remove('dragover')});
zone.addEventListener('drop',function(e){
  e.preventDefault();zone.classList.remove('dragover');
  if(e.dataTransfer.files[0])h(e.dataTransfer.files[0]);
});

async function s(){
  if(!sf)return;
  sb.disabled=true;
  sb.textContent='搜索中...';
  bd.textContent='';
  res.innerHTML='<div class="loading"><div class="spinner"></div><div>双模型推理中...</div></div>';

  var fd=new FormData();
  fd.append('file',sf);
  if(cat.value)fd.append('category',cat.value);
  fd.append('auto_category',cat.value?'0':'1');

  try{
    var r=await fetch('/api/search',{method:'POST',body:fd});
    var j=await r.json();
    if(j.code!==0){
      var errIcon=j.sharpness!==undefined?'📷':'⚠️';
      var errColor=j.sharpness!==undefined?'#e67e22':'#c00';
      var errMsg=j.msg;
      if(j.sharpness!==undefined){
        var th=(j.sharpness_threshold!==undefined?j.sharpness_threshold:'-');
        errMsg='<b>图片清晰度不足，无法搜索</b><br><small style="color:#999">清晰度得分: '+j.sharpness.toFixed(1)+' | 最低要求: '+th+'<br>请上传更清晰的图片后重试</small>';
      }
      res.innerHTML='<div style="text-align:center;padding:40px;color:'+errColor+'">'+errIcon+' '+errMsg+'</div>';
      return;
    }
    var d=j.data;
    var bk=d.breakdown||{};
    bd.textContent='耗时 '+d.query_time_ms+'ms | 解码 '+(bk.decode_ms||0)+'ms + 预处理 '+(bk.sharpness_ms||0)+'ms + 推理 '+(bk.feature_extraction_ms||0)+'ms + 检索 '+(bk.search_rerank_ms||0)+'ms'+(d.cached?' (缓存命中)':'');
    // 品类识别结果
    if(d.ocr_raw_texts && d.ocr_raw_texts.length>0){
      var rawTxt=d.ocr_raw_texts.join(' | ');
      if(d.ocr_keywords && d.ocr_keywords.length>0){
        catInfo.textContent='📝 图中识别: '+rawTxt+' → 有效词: ['+d.ocr_keywords.join(', ')+'] → 搜索结果已加分';
      }else{
        catInfo.textContent='📝 图中识别: '+rawTxt+' → 未匹配到库中产品，已忽略';
      }
    }else if(d.predicted_category){
      catInfo.textContent='🔍 识别品类: '+d.predicted_category+' (置信度: '+(d.predict_confidence*100).toFixed(1)+'%) | 搜索范围: 该品类';
    }else if(d.filter_source==='manual'){
      catInfo.textContent='📌 手动限定品类: '+cat.value;
    }else{
      catInfo.textContent='⚠️ 品类不确定，已搜索全库';
    }

    if(!d.results||!d.results.length){
      var reason='';
      var topPct = d.top_score ? (d.top_score*100).toFixed(1) : '0';
      var thresholdPct = d.min_threshold ? (d.min_threshold*100).toFixed(0) : '65';
      if(topPct <= 0){
        reason = '视觉搜索未找到任何候选';
      }else if(parseFloat(topPct) < parseFloat(thresholdPct)){
        reason = '最高相似度 '+topPct+'%，未达到 '+thresholdPct+'% 门槛';
      }else if(d.consensus_applied){
        reason = '产品类型与库中已有品类不一致，已自动过滤';
      }else{
        reason = '视觉相似度过低或品类不匹配';
      }
      res.innerHTML='<div style="text-align:center;padding:40px;color:#999">'
        +'未找到匹配商品'
        +'<br><small style="color:#bbb">'+reason+'</small>'
        +'<br><small style="color:#ccc;font-size:11px">库中可能没有相同品类的商品</small>'
        +'</div>';
      return;
    }

    // 共识重排提示（只改顺序，结果数不变）
    if(d.rerank_applied && d.consensus_terms && d.consensus_terms.length){
      catInfo.textContent+=' | 🧭 已按产品共识重排: '+d.consensus_terms.slice(0,3).join('/');
    }
    // 共识过滤提示（会减少结果数）
    if(d.consensus_applied && d.consensus_word){
      catInfo.textContent+=' | 🎯 产品共识: "'+d.consensus_word+'" ('+d.results_before_consensus+'→'+d.results.length+'条)';
    }

    var h='<div class="grid">';
    d.results.forEach(function(r){
      var url=r.image_url||r.url||'';
      var score=r.fused_score||0;
      var pct=(score*100).toFixed(1);
      var catName=r.category||'';
      var pname=r.product_name||'';
      var barColor=score>0.7?'#4caf50':score>0.5?'#ff9800':'#f44336';
      h+='<div class="card">';
      h+='<a href="'+url+'" target="_blank"><img src="'+url+'" loading="lazy" onerror="this.parentElement.parentElement.style.display=\\'none\\'"></a>';
      h+='<div class="info">';
      if(r.text_boost && r.text_boost>0){
        h+='<div class="score">'+pct+'% <span style="font-size:10px;color:#0f3460">📝+'+(r.text_boost*100).toFixed(0)+'%</span></div>';
      }else{
        h+='<div class="score">'+pct+'%</div>';
      }
      h+='<div class="cat">'+catName+'</div>';
      var pnameCn=r.product_name_cn||'';
      if(pnameCn)h+='<div class="cat" style="font-size:12px;color:#333;font-weight:500">'+pnameCn+'</div>';
      if(pname)h+='<div class="cat" style="font-size:10px;color:#999">'+pname+'</div>';
      var pid=r.product_id||'';
      if(pid)h+='<div class="cat" style="font-size:10px;color:#bbb">ID: '+pid+'</div>';
      h+='<div class="bar"><div style="width:'+pct+'%;background:'+barColor+'"></div></div>';
      h+='</div></div>';
    });
    h+='</div>';
    res.innerHTML=h;
  }catch(e){
    res.innerHTML='<div style="text-align:center;padding:40px;color:#c00">网络错误: '+e.message+'</div>';
  }finally{
    sb.disabled=false;
    sb.textContent='搜索相似图片';
  }
}

sb.addEventListener('click', s);

fetch('/api/stats').then(function(r){return r.json()}).then(function(j){
  if(j.code===0){
    document.getElementById('stat-total').textContent=j.data.db_records;
    document.getElementById('stat-clip').textContent=j.data.clip_dim+'d';
    document.getElementById('stat-resnet').textContent=j.data.resnet_dim+'d';
    // 填充品类下拉
    var cats=j.data.by_category||[];
    cats.forEach(function(c){
      var o=document.createElement('option');
      o.value=c.category;o.textContent=c.category+' ('+c.count+')';
      cat.appendChild(o);
    });
  }
});
</script>
</body>
</html>"""


@app.route('/')
def index():
    _ensure_init()
    return render_template_string(
        _HTML,
        client_max_edge=CLIENT_MAX_EDGE,           # 前端压缩长边
        client_quality=CLIENT_JPEG_QUALITY,        # 前端压缩质量
        max_upload_mb=MAX_IMAGE_SIZE // 1024 // 1024,
    )


# ==================== 文字搜索页面 ====================

_TEXT_HTML = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8"><meta name="viewport" content="width=device-width,initial-scale=1.0">
<title>文字搜索 — 商品检索</title>
<style>
*{margin:0;padding:0;box-sizing:border-box}
body{font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif;background:#f0f2f5;color:#333}
.header{background:linear-gradient(135deg,#1a1a2e,#16213e,#0f3460);color:#fff;padding:24px;text-align:center}
.header h1{font-size:24px;margin-bottom:4px}
.header p{font-size:13px;opacity:.7}
.header a{color:#8ecae6;text-decoration:none}
.container{max-width:960px;margin:0 auto;padding:20px}
.sbox{display:flex;gap:8px;margin-bottom:12px}
.sbox input{flex:1;padding:12px 16px;border:1px solid #d0d5dd;border-radius:8px;font-size:15px;outline:none}
.sbox input:focus{border-color:#0f3460}
.sbox button{padding:0 26px;background:#0f3460;color:#fff;border:none;border-radius:8px;font-size:15px;cursor:pointer}
.sbox button:disabled{opacity:.4;cursor:not-allowed}
.sug{display:none;margin:-8px 0 12px;background:#fff;border:1px solid #d0d5dd;border-radius:8px;box-shadow:0 4px 12px rgba(0,0,0,.08);overflow:hidden}
.sug-item{display:flex;align-items:center;padding:8px 14px;font-size:14px;color:#333;cursor:pointer}
.sug-item:hover,.sug-item.on{background:#f0f4ff}
.sug-item .sug-text{flex:1;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.sug-item .sug-del{color:#bbb;font-size:16px;line-height:1;padding:0 2px 2px 10px;cursor:pointer}
.sug-item .sug-del:hover{color:#e94560}
.opts{display:flex;gap:12px;flex-wrap:wrap;margin-bottom:8px;align-items:center;font-size:13px;color:#666}
.opts select{padding:6px 10px;border:1px solid #d0d5dd;border-radius:8px;font-size:13px;background:#fff}
.opts input[type=number]{width:90px;padding:6px 10px;border:1px solid #d0d5dd;border-radius:8px;font-size:13px}
.cat-opts{display:none;margin:0 0 10px}
.cat-opts select{padding:8px 12px;border:1px solid #e94560;border-radius:8px;font-size:14px;background:#fff;color:#333;min-width:280px}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(180px,1fr));gap:10px;margin-top:14px}
.card{background:#fff;border-radius:10px;overflow:hidden;box-shadow:0 1px 4px rgba(0,0,0,.08);transition:transform .15s}
.card:hover{transform:translateY(-2px)}
.card img{width:100%;aspect-ratio:1;object-fit:cover;display:block;background:#f5f5f5}
.card .info{padding:10px}
.card .title-cn{font-size:13px;color:#333;font-weight:500;line-height:1.35;margin-bottom:2px}
.card .title-en{font-size:11px;color:#999;line-height:1.3}
.card .price{font-size:15px;font-weight:700;color:#e94560;margin-top:4px}
.card .cat{font-size:11px;color:#888;margin-top:3px}
.card .meta{font-size:10px;color:#bbb;margin-top:2px}
.empty{text-align:center;padding:40px;color:#999}
.spinner{width:36px;height:36px;border:3px solid #e0e0e0;border-top-color:#e94560;border-radius:50%;animation:spin .8s linear infinite;margin:0 auto 10px}
@keyframes spin{to{transform:rotate(360deg)}}
.info-line{text-align:center;font-size:12px;color:#888;margin:8px 0}
.pager{display:flex;justify-content:center;gap:10px;margin:16px 0;align-items:center}
.pager button{padding:8px 18px;border:1px solid #d0d5dd;background:#fff;border-radius:8px;cursor:pointer;font-size:13px}
.pager button:disabled{opacity:.35;cursor:not-allowed}
</style>
</head>
<body>
<div class="header"><h1>文字搜索商品</h1><p>关键词 + 语义混合检索 · <a href="/">← 以图搜图</a></p></div>
<div class="container">
<div class="sbox">
<input id="q" type="search" placeholder="输入搜索词，如：无人机 / drone / 椅子" autofocus>
<button id="sb">搜索</button>
</div>
<div class="sug" id="sug"></div>
<div class="opts">
<select id="sort">
<option value="">默认排序</option>
<option value="sales_desc">销量优先</option>
<option value="price_asc">价格从低到高</option>
<option value="price_desc">价格从高到低</option>
<option value="newest">最新上架</option>
</select>
<label>价格 <input id="pmin" type="number" placeholder="最低"> - <input id="pmax" type="number" placeholder="最高"></label>
<label><input id="stock" type="checkbox"> 仅看有库存</label>
</div>
<div class="cat-opts" id="catOpts"></div>
<div class="info-line" id="info"></div>
<div id="res"></div>
<div class="pager" id="pager"></div>
</div>
<script>
var qEl=document.getElementById('q'),sb=document.getElementById('sb');
var sortEl=document.getElementById('sort');
var pminEl=document.getElementById('pmin'),pmaxEl=document.getElementById('pmax');
var stockEl=document.getElementById('stock');
var res=document.getElementById('res'),info=document.getElementById('info');
var pager=document.getElementById('pager');
var catOpts=document.getElementById('catOpts');
var curPage=1,curTotal=0,curLimit=20;
var curCat=null;      // 跨品类下拉当前选中的大类 {field,value}；null=未选
var curCatOpts=[];    // 当前 query 的跨品类候选（选中后仍保留，用于切换/取消）

function esc(s){return String(s||'').replace(/[&<>"']/g,function(c){return {'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]})}

function money(v){var n=Number(v||0);return n>0 ? '¥'+n.toFixed(2) : ''}

// ====== 输入补全：历史词（localStorage，按选中次数加权）+ 实时补全词（/api/text_suggest）======
var sugEl=document.getElementById('sug');
var SUG_KEY='textSearchSuggestV1';
var hist={};        // term -> {count, last, hidden}
var sugList=[];     // 当前下拉里的候选词
var sugIdx=-1;      // 键盘高亮下标
var sugTimer=null,sugSeq=0;
try{hist=JSON.parse(localStorage.getItem(SUG_KEY)||'{}')||{};}catch(e){hist={};}
function saveHist(){try{localStorage.setItem(SUG_KEY,JSON.stringify(hist));}catch(e){}}
function recordSearch(term){
  var t=String(term||'').trim();
  if(!t)return;
  var e=hist[t]||{count:0,last:0,hidden:false};
  e.count=(e.count||0)+1;e.last=Date.now();e.hidden=false;
  hist[t]=e;saveHist();
}
function hideSug(){sugEl.style.display='none';sugEl.innerHTML='';sugList=[];sugIdx=-1;}
function renderSug(list){
  sugList=list;sugIdx=-1;
  if(!list.length){hideSug();return;}
  var h='';
  list.forEach(function(t,i){
    h+='<div class="sug-item" data-i="'+i+'"><span class="sug-text">'+esc(t)+'</span><span class="sug-del" title="以后不再提示">×</span></div>';
  });
  sugEl.innerHTML=h;sugEl.style.display='block';
}
function localHistoryMatches(q){
  var qc=q.toLowerCase(),arr=[];
  Object.keys(hist).forEach(function(t){
    var e=hist[t];
    if(!e||e.hidden)return;
    if(t.toLowerCase().indexOf(qc)<0)return;   // 包含匹配：输入的字在词的中间也算
    arr.push({t:t,count:e.count||0,last:e.last||0});
  });
  arr.sort(function(a,b){return (b.count-a.count)||(b.last-a.last)||(a.t.length-b.t.length);});
  return arr.map(function(x){return x.t;});
}
function fetchSuggest(q){
  var seq=++sugSeq;
  var local=localHistoryMatches(q);
  fetch('/api/text_suggest?q='+encodeURIComponent(q)+'&limit=10').then(function(r){return r.json();}).then(function(j){
    if(seq!==sugSeq)return;
    var remote=(j&&j.code===0&&j.data&&j.data.suggestions)||[];
    var merged=local.slice(0,10),seen={};
    merged.forEach(function(t){seen[t.toLowerCase()]=1;});
    for(var i=0;i<remote.length&&merged.length<10;i++){
      var t=String(remote[i]||''),k=t.toLowerCase();
      if(!k||seen[k])continue;
      var e=hist[t];
      if(e&&e.hidden)continue;   // 点过删除的词不再出现（除非手动重新输入）
      seen[k]=1;merged.push(t);
    }
    renderSug(merged);
  }).catch(function(){
    if(seq===sugSeq)renderSug(local.slice(0,10));
  });
}
function selectSuggestion(term){
  qEl.value=term;
  hideSug();
  recordSearch(term);
  curCat=null;curCatOpts=[];catOpts.innerHTML='';catOpts.style.display='none';
  doSearch(1);
}
function highlightSug(){
  var items=sugEl.querySelectorAll('.sug-item');
  for(var i=0;i<items.length;i++)items[i].classList.toggle('on',i===sugIdx);
}

function renderCatOpts(){
  if(!curCatOpts.length){catOpts.innerHTML='';catOpts.style.display='none';return;}
  var h='<select id="catSel"><option value="">检测到多个品类，请选择查看（当前：全部）</option>';
  curCatOpts.forEach(function(o,i){
    var sel=(curCat&&curCat.value===o.value)?' selected':'';
    h+='<option value="'+i+'"'+sel+'>'+esc(o.label)+'（'+o.count+' 条）</option>';
  });
  h+='</select>';
  catOpts.innerHTML=h;catOpts.style.display='block';
  document.getElementById('catSel').onchange=function(e){
    var v=e.target.value;
    curCat=v===''?null:{field:curCatOpts[Number(v)].field,value:curCatOpts[Number(v)].value};
    doSearch(1);
  };
}

function newSearch(){
  curCat=null;curCatOpts=[];catOpts.innerHTML='';catOpts.style.display='none';
  var q=qEl.value.trim();
  if(q)recordSearch(q);
  hideSug();
  doSearch(1);
}

async function doSearch(page){
  var q=qEl.value.trim();
  if(!q)return;
  curPage=page||1;
  sb.disabled=true;sb.textContent='搜索中...';
  res.innerHTML='<div class="empty"><div class="spinner"></div><div>搜索中...</div></div>';
  var p=new URLSearchParams();
  p.set('q',q);p.set('page',curPage);p.set('limit',20);
  if(sortEl.value)p.set('sort',sortEl.value);
  if(pminEl.value)p.set('price_min',pminEl.value);
  if(pmaxEl.value)p.set('price_max',pmaxEl.value);
  if(stockEl.checked)p.set('in_stock',1);
  if(curCat)p.set(curCat.field,curCat.value);
  try{
    var r=await fetch('/api/text_search?'+p.toString());
    var j=await r.json();
    if(j.code!==0){res.innerHTML='<div class="empty">'+esc(j.msg||'搜索失败')+'</div>';return;}
    var d=j.data||{};
    curTotal=d.total||0;curLimit=d.limit||20;
    if(d.category_options&&d.category_options.length){curCatOpts=d.category_options;}
    renderCatOpts();
    info.textContent='共 '+curTotal+' 条结果'+(curCat?' · 品类：'+curCat.value:'')+' · 模式 '+d.mode+(d.semantic_fallback?'（关键词无结果，已自动语义回退）':'')+' · 耗时 '+(d.processing_time_ms||0)+'ms';
    var list=d.results||[];
    if(!list.length){res.innerHTML='<div class="empty">没有找到相关商品</div>';pager.innerHTML='';return;}
    var h='<div class="grid">';
    list.forEach(function(r){
      var img=r.image||'';
      h+='<div class="card">';
      h+='<a href="'+esc(img)+'" target="_blank"><img src="'+esc(img)+'" loading="lazy" onerror="this.onerror=null;this.style.opacity=0"></a>';
      h+='<div class="info">';
      if(r.title_cn)h+='<div class="title-cn">'+esc(r.title_cn)+'</div>';
      if(r.title)h+='<div class="title-en">'+esc(r.title)+'</div>';
      var pr=money(r.price);
      if(pr)h+='<div class="price">'+pr+'</div>';
      if(r.category_name)h+='<div class="cat">'+esc(r.category_name)+'</div>';
      h+='<div class="meta">ID: '+r.id+(r.sales?' · 销量 '+r.sales:'')+(r.stock?' · 库存 '+r.stock:'')+'</div>';
      h+='</div></div>';
    });
    h+='</div>';
    res.innerHTML=h;
    renderPager();
  }catch(e){
    res.innerHTML='<div class="empty" style="color:#c00">网络错误: '+esc(e.message)+'</div>';
  }finally{
    sb.disabled=false;sb.textContent='搜索';
  }
}

function renderPager(){
  var pages=Math.max(1,Math.ceil(curTotal/curLimit));
  if(pages<=1){pager.innerHTML='';return;}
  pager.innerHTML='<button id="prev">上一页</button><span style="font-size:13px;color:#666">'
    +curPage+' / '+pages+'</span><button id="next">下一页</button>';
  var prev=document.getElementById('prev'),next=document.getElementById('next');
  prev.disabled=curPage<=1;next.disabled=curPage>=pages;
  prev.onclick=function(){doSearch(curPage-1)};
  next.onclick=function(){doSearch(curPage+1)};
}

sb.addEventListener('click',newSearch);
qEl.addEventListener('input',function(){
  var v=qEl.value.trim();
  if(!v){hideSug();return;}
  var e=hist[v];
  if(e&&e.hidden){e.hidden=false;saveHist();}   // 手动重新输入了被删除的词 → 恢复显示
  clearTimeout(sugTimer);
  sugTimer=setTimeout(function(){fetchSuggest(v);},150);
});
qEl.addEventListener('keydown',function(e){
  if(sugList.length){
    if(e.key==='ArrowDown'){e.preventDefault();sugIdx=(sugIdx+1)%sugList.length;highlightSug();return;}
    if(e.key==='ArrowUp'){e.preventDefault();sugIdx=(sugIdx-1+sugList.length)%sugList.length;highlightSug();return;}
    if(e.key==='Enter'&&sugIdx>=0&&sugList[sugIdx]){e.preventDefault();selectSuggestion(sugList[sugIdx]);return;}
  }
  if(e.key==='Escape'){hideSug();return;}
  if(e.key==='Enter')newSearch();
});
qEl.addEventListener('blur',function(){setTimeout(hideSug,150);});
sugEl.addEventListener('mousedown',function(e){
  var item=e.target.closest?e.target.closest('.sug-item'):null;
  if(!item)return;
  e.preventDefault();   // 保住输入框焦点，避免 blur 先触发
  var term=sugList[Number(item.getAttribute('data-i'))];
  if(!term)return;
  if(e.target.classList.contains('sug-del')){
    // 删除：这个词以后不再出现在补全下拉里（手动在输入框重新输入该词才恢复）
    var ent=hist[term]||{count:0,last:0,hidden:false};
    ent.hidden=true;hist[term]=ent;saveHist();
    fetchSuggest(qEl.value.trim());
    return;
  }
  selectSuggestion(term);
});

// 支持 /text?q=xxx 直接带参数打开
var initQ=new URLSearchParams(location.search).get('q');
if(initQ){qEl.value=initQ;doSearch(1);}
</script>
</body>
</html>"""


@app.route('/text')
def text_search_page():
    """文字搜索页面（调用 /api/text_search）"""
    return _TEXT_HTML



if __name__ == '__main__':
    import signal, atexit

    def _shutdown():
        try:
            e = get_engine()
            if e.dirty:          # 仅在有未落盘的写入时才写盘
                e.save()
                print("[Shutdown] 索引已保存")
        except:
            pass

    atexit.register(_shutdown)
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            signal.signal(sig, lambda s, f: (_shutdown(), exit(0)))
        except:
            pass

    print("=" * 55)
    print("  以图搜图 v2.0 — CLIP + ResNet50 双模型")
    print(f"  地址: http://0.0.0.0:5000")
    print("=" * 55)
    _ensure_init()
    app.run(host='0.0.0.0', port=5000, debug=False, threaded=True)
