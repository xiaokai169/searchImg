"""
全局配置 — 双模型方案：CLIP粗召回 + ResNet50精排
适用：4核服务器，1万图片，零外部依赖
"""
import os

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))

# ========== 数据存储 ==========
DATA_DIR = os.path.join(ROOT_DIR, 'data')
os.makedirs(DATA_DIR, exist_ok=True)

DATABASE_PATH = os.path.join(DATA_DIR, 'images.db')
FAISS_INDEX_PATH = os.path.join(DATA_DIR, 'faiss_clip_index.bin')
ID_MAP_PATH = os.path.join(DATA_DIR, 'id_map.json')
RESNET_FEATURES_PATH = os.path.join(DATA_DIR, 'resnet_features.npy')

# ========== 图片存储 ==========
UPLOAD_FOLDER = os.path.join(ROOT_DIR, 'uploads')
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

ALLOWED_EXTENSIONS = {'jpg', 'jpeg', 'png', 'webp', 'bmp', 'gif'}

# 上传字节上限 — 与 app.py 的 MAX_CONTENT_LENGTH 保持一致
# （此前本值是 5MB，而 MAX_CONTENT_LENGTH 和 API 文档都写 16MB，三方矛盾：
#   手机原图普遍 3-8MB，大量图片被直接拒收，用户感知为"传不上去"）
MAX_IMAGE_SIZE = 16 * 1024 * 1024

# 像素数上限 — 真正的解压炸弹防线
# 字节数挡不住高压缩比图片：2MB 的 20000x20000 PNG 解码后 RGB 需要 1.2GB。
# 在 Image.open() 之后、解码像素之前用文件头里的尺寸判定（读取尺寸不耗内存）
MAX_IMAGE_PIXELS = 50_000_000

# ========== 工作分辨率（性能与精度的核心开关） ==========
# 所有图片统一"只解码一次"并封顶到该长边，之后清晰度检测与双模型推理都复用
# 这一张工作图。等比缩放的复合仍是一次等比缩放，所以该中间步不会改变模型看到
# 的构图（中心裁切比例恒为 224/min(w,h)），只影响重采样质量。
#
# 为什么选 1024：库中索引向量基于 OBS 缩略图（长边 800，见 OBS_IMAGE_PROCESS）
# 计算，1024 与它同尺度域；实测库图原图长边分布为 800/1080/2048/4096 等，
# 封顶 1024 对现有索引 99.98% 是 no-op。
# ⚠️ MIN_SHARPNESS 的语义与本值绑定，改动本值必须重新标定清晰度阈值。
WORK_IMAGE_MAX_SIZE = 1024

# 前端 canvas 压缩参数（app.py 内联页面按此实现，保持前后端同源）
CLIENT_MAX_EDGE = 1024
CLIENT_JPEG_QUALITY = 0.9

# 图片清晰度最低要求（拉普拉斯方差）
# ⚠️ 语义：在【工作图】上计算（长边 = WORK_IMAGE_MAX_SIZE），不是原图！
# 拉普拉斯方差与分辨率强相关，旧注释里"白底产品图 100-500"是全分辨率的经验值，
# 在工作图上完全不适用（同一张真实产品图：2048² 上 45.3，1024 上 144.2）。
# 实测（1024 工作图）：清晰组 29~286，明确模糊组 1.3~12.8 —— 20 落在间隙内，
# 但对平坦白底产品图（29.2）只剩 1.46x 余量。误拒是用户可见的硬失败（直接 400），
# 误放只是召回质量下降，按危害不对称取低值。
MIN_SHARPNESS = 12.0

# 清晰度强制开关
# True  = 低于 MIN_SHARPNESS 直接拒绝搜索
# False = 影子模式：照常计算并把分数透出到响应/日志，但不拒绝
# 新阈值尚未经过真实用户 query 标定，先跑影子模式收集分布，标定后再改 True。
SHARPNESS_ENFORCE = False

# ========== 双模型配置 ==========
MODELS_DIR = os.path.join(ROOT_DIR, 'models')

# CLIP ViT-B/32 — 粗召回（语义级别）
CLIP_MODEL_PATH = os.path.join(MODELS_DIR, 'clip_vit_b32_visual.onnx')
CLIP_FEATURE_DIM = 512
CLIP_IMAGE_SIZE = 224

# ResNet50 — 细粒度精排（纹理/细节级别）
RESNET_MODEL_PATH = os.path.join(MODELS_DIR, 'resnet50_feature.onnx')
RESNET_FEATURE_DIM = 2048
RESNET_IMAGE_SIZE = 224

# ONNX 推理线程数（4核建议 CLIP用2, ResNet用1，留1核给系统）
CLIP_NUM_THREADS = 2
RESNET_NUM_THREADS = 1

# ========== 两阶段检索配置 ==========
# 粗召回候选数（CLIP从FAISS取回的候选）
COARSE_TOP_K = 200

# 精排后返回数
FINAL_TOP_K = 20

# 检索策略：CLIP只做粗召回，ResNet做最终排序
# CLIP 语义太宽泛（所有白底产品图都像），ResNet 纹理区分度更好
# 注意：这个判断成立的前提是【查询图与库图同为白底商品图】。手机实拍图
# 混入背景后该前提不成立，此时真正的瓶颈是下面的多尺度查询，而不是排序方式。
USE_CLIP_FOR_RANKING = False   # False = CLIP仅粗召回，ResNet单独排序

# ========== 多尺度查询（手机实拍检索的关键） ==========
# resize_keep_ratio 是"短边缩到 224 + 中心裁切"，它隐含假设【商品占满画面】
# —— 库中的 OBS 白底商品图正是如此。但手机实拍时商品在画面中的占比由拍摄
# 距离决定：实测占比 >=70% 时检索很鲁棒（旋转 25 度 / 暗光 0.7 / 模糊均命中
# TOP1），而占比 <=60% 时完全失效 —— 不是分数低，是根本排不进候选，
# 把 MIN_TOP_SCORE 从 0.70 一路降到 0.40 命中数依然是 0。
#
# 解法：对查询图按多档 zoom 做中心裁切，各档独立检索，取 top1 分数最高的档。
# zoom 语义 = 裁切后边长是原短边的 1/zoom，即 zoom 越大裁得越紧：
#   1.0 → 商品占满(等价改造前的行为)   1.4 → 商品约占 70%
#   2.0 → 商品约占 50%                  2.8 → 商品约占 35%
# 实测 9/9 场景（含 35%+布料背景、木桌偏右、暗光、旋转 20 度）全部第 1 名命中。
#
# ⚠️ 每档约 140ms 推理，档位越多越慢（4 档约 560ms）。
#    白底图搜白底图时 zoom=1.0 分数最高会被自动选中，行为与改造前一致，不退化。
SEARCH_ZOOMS = (1.0, 1.4, 2.0, 2.8)

# 早停：某档 top1 分数达到此值就不再尝试更紧的档位。
# 白底图自匹配通常第一档就是 1.0，可省下其余档位的耗时；
# 设为 0 或 None 表示关闭早停、始终跑满所有档位（最稳，但最慢）。
ZOOM_EARLY_STOP_SCORE = 0.95

# 分数融合权重（仅当 USE_CLIP_FOR_RANKING=True 时生效）
FUSION_ALPHA = 0.35

# 分数拉伸：把原始余弦相似度映射到更宽的范围
# stretched = (score - SCORE_STRETCH_MIN) / (1.0 - SCORE_STRETCH_MIN)
# 裁剪到 [0, 1]
SCORE_STRETCH_MIN = 0.45       # 低于此值的原始分 → 映射后接近0

# ResNet 精排阈值（原始余弦相似度，未拉伸）
MIN_RESNET_SCORE = 0.50        # ResNet原始分低于此值的直接过滤
MIN_RELATIVE_SCORE = 0.65       # 低于最高分65%的过滤

# 最低融合分数阈值 — 单个结果低于此值直接过滤
MIN_FUSED_SCORE = 0.30          # 拉伸分 <0.30（即显示<30%）→ 不返回

# 最高分门槛 — 第一名融合分低于此值 → 全库没有匹配
#
# 0.70 折合原始 ResNet 余弦 0.835，这个值是按【白底图搜白底图】定的：
# 库内商品图互相检索的原始分是 0.998~1.000，余量充足。
# 但手机实拍照片与白底库图存在巨大域差异（实测：办公室地毯/玻璃反光/随手拍
# 角度 vs 影棚白底），同一批真实照片的原始分只有 0.78~0.82，被 0.835 全数挡死
# ——表现为"手机拍的照片直接返回空"。而对照人工核对，这些低分结果的 top5
# 其实匹配得相当准（无人机照片 top5 全是无人机、医疗设备照片 top5 全是医疗设备）。
#
# 0.60 折合原始余弦 0.78，恰好放行这批真实照片。
# ⚠️ 代价：纯噪声图的最高档能到 0.6966（原始 0.833），降阈值后也会漏出结果。
#    无法用单一阈值区分二者，前端应如实展示相似度百分比供用户判断。
MIN_TOP_SCORE = 0.60

# 品类自动分类
CATEGORY_CLASSIFY_CONFIDENCE = 0.02

# 自动识别出的品类是否用于过滤候选集（默认关闭）
# 注意：ALLOWED_CATEGORIES 是 7 个中文品类，而库里实际是 90+ 个英文行业大类，
# 两者体系不一致；CLIP 对这类粗粒度品类误判率高，一旦用作过滤器会把本可命中的
# 结果整片排除。关闭后仍会返回 predicted_category，仅不参与候选集裁剪。
AUTO_CATEGORY_FILTER = False

# 产品名称锚定过滤（核心防线）
# 以第一名产品名为锚，其他结果须共享关键词
NAME_ANCHOR_MIN_MATCH = 1       # 基础：至少匹配1个关键词
NAME_ANCHOR_MIN_RESULTS = 2     # 至少2个结果才触发过滤

# 共识过滤的启用门控：第一名显示分低于此值时不启用
#
# 实测：手机实拍照片（跨域检索）的第一名分数只有 0.65~0.68，此时 top1 本身就可能
# 是错的（照片与白底库图域差异大）。拿一个可能错误的结果当"锚"，会把它与正确结果
# 不一致的词当成共识，反而砍掉正确答案 —— 实测把 20 条砍到 1~4 条，而出现的共识词
# 是 'office' / 'bedside' / 'tethered' 这类明显跑偏的词。
#
# 白底图搜白底图时第一名接近 1.0，锚是可靠的，共识过滤仍应正常生效。
NAME_ANCHOR_MIN_TOP_SCORE = 0.80

# ========== 共识重排（手机实拍的核心防线） ==========
# 现象：手机拍照搜索时结果里混入不同品类的商品。
#
# 实测（images/ 下 4 张手机实拍跑真实链路 top-100）：「正确品类稳定出现在 top-15 内，
# 且数量充足」—— 097e 无人机 27/61 张排在 1,2,3,5,7,8…，459b 无人机 12/92 张排在
# 4,6,10,13…，e18c 无人机 24/99 张排在 1,4,6,7…。所以瓶颈是【头部排序被跨域噪声
# 污染】（错误品类挤进前 3），不是召回不足，也不是库覆盖率。
#
# 上面两道防线对手机实拍都失效，且都不该简单打开：
#   品类过滤 —— AUTO_CATEGORY_FILTER 已关闭；而 category 字段本身不可靠，查库实测：
#              23 张无人机散在 4 个品类、105 张椅子散在 3 个品类，且
#              'Lighting & Electrical'(228) 与 'Lights & Lighting'(11) 是同义重复类目。
#              拿它过滤会把同一台无人机的不同白底图判成不同品类给砍掉。
#   共识过滤 —— NAME_ANCHOR_MIN_TOP_SCORE=0.80 的门控对手机实拍直接跳过；且它的基准是
#              top1 单条，而 459b 的 top1 是 'Office chair'（错），拿错锚当基准会砍光正确答案。
#
# 解法：用 top-K 结果集的【词频共识】重排。共识来自群体投票，对单个错误 top1 免疫 ——
# 459b 的 top20 里 'drone' 出现 11 次而 'chair' 只 1 次，投票能识别真品类。
# 信号优先用 keywords_en / keywords_cn（98.8% 覆盖的商品词表，此前在检索链路里只写不读），
# 再叠加 product_name 分词。
#
# ⚠️ 只重排、不过滤：结果集不会因为重排而变空。库中确实没有对应品类时，
#    仍会把"视觉上最像的"顶上来，由前端如实展示相似度百分比供用户判断。
CONSENSUS_RERANK_ENABLE = True

# 参与投票的候选条数。取 20：实测正确答案都在 top-15 内，20 能覆盖到且不至于
# 把长尾噪声也拉进投票稀释共识。
CONSENSUS_RERANK_TOP_N = 20

# λ（满共识覆盖时的最大加分）。
# 下限：459b 中正确的无人机 #4 原始 0.585，错误的 Office chair #1 是 0.648，
#       需要 λ > 0.063 才能翻盘。
# 上限：λ 太大会把分数顶到虚高 —— λ=0.35 时 top1 变成 1.000，前端显示"100% 相似度"，
#       误导用户以为完全一致。
#
# eval_rank.py 实测扫描（4 张手机实拍，指标 = top1 是否正确 / 前 5 条纯度）：
#   λ=0    3/4  13/20      λ=0.15  4/4  19/20  ← 取此值：达到最优的最小 λ
#   λ=0.10 4/4  18/20      λ=0.20  4/4  19/20
#                          λ=0.25  4/4  19/20
#                          λ=0.35  4/4  19/20  （无额外收益，仅分数虚高）
# 从 0.15 起纯度已饱和，再大只损失分数可信度，故取饱和点的最小值。
CONSENSUS_RERANK_WEIGHT = 0.15

# 共识词门槛：一个词至少覆盖 15% 的候选、且出现在 ≥2 条结果里，才算品类共识词。
# 两道门槛同时用：比例阈值随候选数自适应，绝对下限防止候选极少时单词垄断。
CONSENSUS_MIN_DF_RATIO = 0.15
CONSENSUS_MIN_DF = 2

# ========== 缓存 ==========
CACHE_SIZE = 200
CACHE_TTL = 300

# ========== 批量索引 ==========
BATCH_SIZE = 16  # 双模型推理更耗内存，减小批量
INDEX_PROGRESS_FILE = os.path.join(DATA_DIR, 'index_progress.json')

# ========== 品类 ==========
ALLOWED_CATEGORIES = ['包包', '鞋子', '衣服', '裤子', '裙子', '配饰', '其他']

# ========== 外部同步（Arab-Bee 产品数据源） ==========
# JWT Token 从环境变量读取，不硬编码在代码中
# 设置方式: export ARAB_BEE_TOKEN="your_jwt_token"
ARAB_BEE_API_URL = "https://biz.arab-bee.com/admin/product/list"
ARAB_BEE_TOKEN = os.environ.get("ARAB_BEE_TOKEN", "")
SYNC_PAGE_SIZE = 30
SYNC_MAX_PAGES = 4

# ========== 华为云 OBS 图片处理 ==========
# 拼接在图片 URL 后面，用于缩略图展示（不影响原图特征提取）
# m_lfit 是 limit-fit：**只缩不放**，原图长边小于目标值时会原样返回
# 注意参数是下划线语法 w_800 / q_85（华为云 OBS 规格），不是 w=800
OBS_IMAGE_PROCESS_TMPL = 'x-image-process=image/resize,m_lfit,w_{w}/quality,q_{q}/auto-orient,1'


def obs_image_url(url: str, w: int = 800, q: int = 85) -> str:
    """为 OBS 图片 URL 拼接缩放参数（按需选用 ? 或 & 分隔符）"""
    sep = '&' if '?' in url else '?'
    return f"{url}{sep}{OBS_IMAGE_PROCESS_TMPL.format(w=w, q=q)}"


# 兼容既有引用（sync_products.py 直接做字符串拼接）
OBS_IMAGE_PROCESS = '?' + OBS_IMAGE_PROCESS_TMPL.format(w=800, q=85)

# ========== Flask ==========
FLASK_HOST = '0.0.0.0'
FLASK_PORT = 5000
FLASK_DEBUG = False

# ========== 并发保护 ==========
MAX_CONCURRENT_REQUESTS = 10      # 最大并发请求数，超出返回 503
REQUEST_TIMEOUT = 30              # 单个请求最大处理时间（秒）

# ========== 文本搜索（第二档：关键词 + 向量混合检索） ==========
# 链路: 商城 MySQL 商品表 ──text_sync.py──▶ Meilisearch（文本索引 + userProvided 向量）
#       用户输入 query ──/api/text_search──▶ 查 Meilisearch 混合检索（关键词 + 向量）
#
# Meilisearch 独立部署（同服务器 127.0.0.1:7700），图搜服务只做 HTTP 调用。
MEILI_URL = os.environ.get("MEILI_URL", "http://127.0.0.1:7700")
MEILI_MASTER_KEY = os.environ.get("MEILI_MASTER_KEY", "")
MEILI_PRODUCTS_INDEX = os.environ.get("MEILI_PRODUCTS_INDEX", "products")

# 文本 embedding 模型（download_text_model.py 下载到 models/）
# 默认 multilingual-e5-small: 384维, 中英跨语言（中文 query 可匹配英文商品标题）, CPU 可跑
TEXT_EMBED_MODEL_PATH = os.path.join(MODELS_DIR, "text_embedding.onnx")
TEXT_EMBED_TOKENIZER_PATH = os.path.join(MODELS_DIR, "text_embedding_tokenizer.json")
TEXT_EMBED_DIM = 384
TEXT_EMBED_MAX_LEN = 128          # 商品标题截断长度
TEXT_EMBED_BATCH_SIZE = 32        # 同步时一批算多少条向量
TEXT_EMBED_NUM_THREADS = 1        # 留核给图搜/系统
# E5 系列模型要求的前缀（query 与文档用不同前缀，不能省）
TEXT_EMBED_QUERY_PREFIX = "query: "
TEXT_EMBED_PASSAGE_PREFIX = "passage: "

# 混合检索中向量语义的权重
# 默认 0 = 关闭语义补位（只走关键词）。实测 multilingual-e5-small(量化) 无法区分
# "同类型" 与 "语义相邻"，且错类型近邻分数反而更高：
#   婴儿车→赛车 0.9015 > 椅子→办公椅 0.8865；吸尘器→雾化吸入器 0.8845；
#   热水器→冷热水管 0.8895；空气净化器→雾化器 0.8839；充电宝→充电桩 0.8870。
# 即便加了类目锚，类目本身也不干净（婴儿车与呼吸机/监护仪同在"玩具及孕婴童"）。
# 需要语义补位时单次请求传 semantic_ratio=0.5/1，或改这里。
TEXT_SEARCH_SEMANTIC_RATIO = float(os.environ.get("TEXT_SEARCH_SEMANTIC_RATIO", "0"))

# 语义补充的余弦门槛（0~1）
# Meilisearch 的向量分支没有相似度阈值：关键词没命中的词会把全库"最近的邻居"
# 都当结果返回（搜"航拍"出"心电图机"）。这里对语义补位的候选做双门槛过滤：
#   1) 绝对门槛：sim >= TEXT_SEARCH_SEMANTIC_MIN_COS
#      multilingual-e5-small(量化) 对同领域无关商品普遍给 0.85~0.88（搜"手机"→
#      移动电源 0.8734、C 形臂 X 光机 0.8678），真正匹配约 0.89~0.90，
#      0.86 挡不住噪声，提到 0.88（宁可少不可错）。
#   2) 相对门槛：sim >= 本轮最高分 - TEXT_SEARCH_SEMANTIC_REL_MARGIN
#      分数分布被压缩时，只有接近本轮最高分（真实命中）的近邻才放行。
TEXT_SEARCH_SEMANTIC_MIN_COS = float(os.environ.get("TEXT_SEARCH_SEMANTIC_MIN_COS", "0.88"))
TEXT_SEARCH_SEMANTIC_REL_MARGIN = float(os.environ.get("TEXT_SEARCH_SEMANTIC_REL_MARGIN", "0.02"))

# 自动语义回退（页面/接口不用再让用户选"语义模式"）：
# 默认仍只走关键词（TEXT_SEARCH_SEMANTIC_RATIO=0）；未显式传 semantic_ratio 时，
# 若关键词 0 命中（total==0）→ 自动用语义补位重搜一次，避免用户拿到空结果。
# 显式传 semantic_ratio=0/0.5/1 的调用方仍按传入值执行（不走自动回退）。
# ⚠️ 语义补位质量有限：0 命中时可能给出相关但不同类的货（如 投影仪→桥架、硬盘→档案馆），
#    所以只在"关键词 0 命中"这个兜底场景自动触发，不参与正常排序。
TEXT_SEARCH_SEMANTIC_FALLBACK = True
TEXT_SEARCH_SEMANTIC_FALLBACK_RATIO = 0.5

# 品类共识过滤（解决"标题带关键词但实为无关品类"的关键词堆砌/跨类型）
# 做法：用首轮 top-N 结果按类目投票找"查询意图类目"，再带类目过滤重查。
# 商品类目已统一到商城 app_category 新分类树（category_path_cn 唯一路径 +
# top_category_cn 顶层大类），所以可以分两级投票：
#   1) 先按 category_path_cn（细类目，如「电子产品 / 手机」）投票，
#      占比 >= PATH_MIN_SHARE 才采用（精准，如「手机」只留 电子产品/手机）；
#   2) 路径不够集中时按 top_category_cn（顶层大类，如「家居家具」）兜底，
#      占比 >= MIN_SHARE 采用（如「椅子」散在 书房/办公、客厅家具 等多个子类时，
#      按大类过滤不会把同类商品切碎）。
# 单次请求可用接口参数 category_consensus=1/0 强制开/关（不用改配置重启）。
TEXT_SEARCH_CATEGORY_CONSENSUS = True
TEXT_SEARCH_CATEGORY_CONSENSUS_TOP_N = 10            # 用前多少条结果投票
TEXT_SEARCH_CATEGORY_CONSENSUS_MIN_SHARE = 0.5       # 顶层大类主导占比
TEXT_SEARCH_CATEGORY_CONSENSUS_PATH_MIN_SHARE = 0.6  # 细类目路径主导占比（更严，不够集中则退回大类）
# 投票兜底（相对多数）：没有任何大类过 MIN_SHARE 线时，若最大大类占比 >= 此值、条数 >= 3
# 且严格多于第二名，也采用它 —— 避免「药」这种边界情况因为排序微调就丢掉类目过滤
# （exactness 前置前 title-probe top10 是 医疗器械 5/10 踩线过，之后 4/10 = 0.4 就不过了；
#   加上兜底后 4/10 ≥ 0.35 且 4 > 机械设备 3 → 仍按 医疗器械与药品 过滤）。
TEXT_SEARCH_CATEGORY_CONSENSUS_FALLBACK_SHARE = 0.35

# 跨品类下拉（查询结果跨多个品类时，把候选顶层大类返回给前端让用户点选，选完按类目过滤重搜）：
# 对结果集按 top_category_cn 做 facet 统计，判歧义的条件：
#   - 命中数 >= MIN_COUNT 的顶层大类 >= 2 个；
#   - 且第二大类命中数 / 第一大类命中数 >= SECOND_RATIO（第二类太小就不打扰用户，如只差 1 条噪声）。
# 实测（生产数据）：插座 → 家居家具 13 / 装饰装修 8（歧义）；充电器 → 电子产品 7 / 电气设备与耗材 3（歧义）；
# 电源 → 电气设备与耗材 17 / 医疗器械与药品 7 / …（歧义）；手机 / 空调 / 椅子 → 单一类目（不弹）。
# 前端选中后传 category_path_cn / top_category_cn 过滤参数重搜（见 text_search.build_filter）。
TEXT_SEARCH_AMBIGUOUS_ENABLED = True
TEXT_SEARCH_AMBIGUOUS_MIN_COUNT = 2       # 候选大类至少有几条命中才进下拉
TEXT_SEARCH_AMBIGUOUS_SECOND_RATIO = 0.2  # 第二大类/第一大类 >= 此值才算歧义
TEXT_SEARCH_AMBIGUOUS_MAX_OPTIONS = 5     # 下拉最多给几个候选大类

# 类目名匹配的最小命中数：查询词能直接对上标准类目名（如 手机→电子产品/手机）时，
# 先在该类目下数一下有多少关键词命中，>= 这个数才采纳这个类型（防误匹配：
# 如「背包」会匹配到只有 2 件的 背包及电脑包，实际背包多在 运动户外箱包），
# 不够就回退到 top-N 结果投票。
TEXT_SEARCH_TAXONOMY_MIN_HITS = 3

# 关键词检索默认排序的规则重排（召回 top 池后在 Python 里按加权分重排）
# 目标：把「想看的」排前面——主商品不被配件/服务挤下去、销量高/标题短语命中更准的靠前。
# 权重项（合计 1.0）：
#   relevance       Meilisearch _rankingScore（文本相关度）
#   phrase          查询词连续出现在 title / title_cn（比散词命中更准）
#   category        查询词出现在类目路径/类目名
#   sales           销量 sales 取 log 归一
#   available       有价有货（price>0 且 stock>0）
#   not_accessory   标题含「保护壳/键盘式/触控笔/钢化膜/适用/换新服务」等配件/服务词的降权
#                   （查询本身在搜配件时不降权）
# 显式传 sort（sales_desc/price_asc…）时不重排，严格按 Meili sort 结果返回。
TEXT_SEARCH_RERANK_ENABLED = True
TEXT_SEARCH_RERANK_MIN_POOL = 200   # 默认排序下至少拉多少候选参与重排（上限 1000）
TEXT_SEARCH_RERANK_WEIGHTS = {
    "relevance": 0.50,
    "phrase": 0.15,
    "category": 0.10,
    # 销量权重 0：实测（5600 条商城数据）销量会盖过文字相关性 —— 同名同类的重复商品
    # 相关度完全相等时排序被销量主导（8 条「电视机」按 sales 95/90/59/50/48/29/9/5 排，
    # 「米家高速吹风机 Pro/H501」sales 57/56 被挤到 8/9 名，而相关度高的 5036/5037 本应在前）；
    # 0.03 这种小权重也照样按销量排序（相关度差只有 0.001 量级）。需要按销量看时用显式
    # sort=sales_desc。并列时由 text_search._rerank_hits 的 id 倒序规则定序（不依赖 Meili 入库序）。
    "sales": 0.0,
    "available": 0.05,
    "not_accessory": 0.10,
}

# 商城 MySQL（text_sync.py 用；连接信息走环境变量，不写死在代码里）
MALL_DB_HOST = os.environ.get("MALL_DB_HOST", "127.0.0.1")
MALL_DB_PORT = int(os.environ.get("MALL_DB_PORT", "3306"))
MALL_DB_USER = os.environ.get("MALL_DB_USER", "")
MALL_DB_PASSWORD = os.environ.get("MALL_DB_PASSWORD", "")
MALL_DB_NAME = os.environ.get("MALL_DB_NAME", "")

# 从商城 MySQL 读取商品的 SQL。
# 返回列别名必须是（带 * 的必须有，其余可缺省）:
#   id*, title*, title_cn, keywords, category_id, category_name,
#   price, stock, image, sales, created_at
# ⚠️ 下面只是默认假设（表 products / categories），请按你们实际表名/列名改，
#    或设置环境变量 MALL_PRODUCT_SQL 覆盖（不用改代码）
MALL_PRODUCT_SQL = os.environ.get("MALL_PRODUCT_SQL", """
    SELECT
        p.id          AS id,
        p.name        AS title,
        p.name_cn     AS title_cn,
        p.keywords    AS keywords,
        p.category_id AS category_id,
        c.name        AS category_name,
        p.price       AS price,
        p.stock       AS stock,
        p.cover_image AS image,
        p.sales       AS sales,
        p.created_at  AS created_at
    FROM products p
    LEFT JOIN categories c ON c.id = p.category_id
    WHERE p.status = 1
    ORDER BY p.id
""")
