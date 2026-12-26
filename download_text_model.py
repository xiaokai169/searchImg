"""
下载文本 embedding 模型（文本搜索第二档用）
- 模型: Xenova/multilingual-e5-small (ONNX 量化版, 384维, 中英跨语言)
- 输出: models/text_embedding.onnx + models/text_embedding_tokenizer.json

用法:
  python download_text_model.py          # 量化版（约 120MB，推荐）
  python download_text_model.py --fp32   # 全精度（约 470MB）

环境变量:
  TEXT_EMBED_REPO    默认 Xenova/multilingual-e5-small
  TEXT_EMBED_MIRROR  默认 https://hf-mirror.com（国内镜像，失败自动回退 huggingface.co）
"""
import os
import sys
import requests

from config import MODELS_DIR

REPO = os.environ.get("TEXT_EMBED_REPO", "Xenova/multilingual-e5-small")
MIRRORS = [
    os.environ.get("TEXT_EMBED_MIRROR", "https://hf-mirror.com"),
    "https://huggingface.co",
]

MODEL_OUT = os.path.join(MODELS_DIR, "text_embedding.onnx")
TOKENIZER_OUT = os.path.join(MODELS_DIR, "text_embedding_tokenizer.json")


def download_file(remote_path: str, dest: str) -> bool:
    """从镜像依次尝试下载；支持断点不存在时的整文件重下（.part 临时文件）"""
    if os.path.exists(dest) and os.path.getsize(dest) > 1024:
        print(f"  已存在，跳过: {dest}")
        return True

    tmp = dest + ".part"
    for base in MIRRORS:
        url = f"{base.rstrip('/')}/{REPO}/resolve/main/{remote_path}"
        try:
            print(f"  下载 {url}")
            with requests.get(url, stream=True, timeout=60, allow_redirects=True) as r:
                r.raise_for_status()
                total = int(r.headers.get("content-length") or 0)
                done = 0
                last_print = 0
                with open(tmp, "wb") as f:
                    for chunk in r.iter_content(chunk_size=1024 * 256):
                        if not chunk:
                            continue
                        f.write(chunk)
                        done += len(chunk)
                        if done - last_print >= 5 * 1024 * 1024 or (total and done == total):
                            last_print = done
                            if total:
                                print(f"    {done / total * 100:.0f}%")
                            else:
                                print(f"    {done / 1024 / 1024:.1f} MB")
            os.replace(tmp, dest)
            print(f"  [OK] {dest} ({os.path.getsize(dest) / 1024 / 1024:.1f} MB)")
            return True
        except Exception as e:
            print(f"  失败: {e}")
            if os.path.exists(tmp):
                try:
                    os.remove(tmp)
                except OSError:
                    pass
    return False


def verify() -> None:
    """下载后做一次自检：'无人机' 应明显更接近无人机文本/英文 drone 文本"""
    try:
        from text_embedder import get_text_embedder
    except Exception as e:
        print(f"[WARN] 无法加载验证（可能缺依赖 tokenizers？）: {e}")
        return

    emb = get_text_embedder()
    q = emb.embed_query("无人机")
    docs = ["专业航拍四旋翼无人机", "女士纯棉连衣裙", "Wireless Bluetooth Headphones", "Professional 4K drone"]
    scores = emb.embed_documents(docs) @ q
    print("\n  相似度检查（query: 无人机）:")
    for d, s in zip(docs, scores):
        print(f"    {s:.4f}  {d}")
    print("  期望: 无人机 / drone 两行明显高于连衣裙和耳机")
    if scores[0] < scores[1] or scores[3] < scores[2]:
        print("  [WARN] 排序不符合预期，请检查模型文件与文本前缀配置"
              "（TEXT_EMBED_QUERY_PREFIX / TEXT_EMBED_PASSAGE_PREFIX）")


if __name__ == "__main__":
    os.makedirs(MODELS_DIR, exist_ok=True)
    remote_onnx = "onnx/model.onnx" if "--fp32" in sys.argv else "onnx/model_quantized.onnx"

    print("=" * 55)
    print("  下载文本 embedding 模型 (multilingual-e5-small)")
    print("=" * 55)
    ok1 = download_file(remote_onnx, MODEL_OUT)
    ok2 = download_file("tokenizer.json", TOKENIZER_OUT)
    if not (ok1 and ok2):
        print("\n[ERROR] 下载失败。可手动从 HuggingFace 下载后放到 models/：")
        print(f"  https://huggingface.co/{REPO}/tree/main/onnx  →  text_embedding.onnx")
        print(f"  https://huggingface.co/{REPO}/resolve/main/tokenizer.json  →  text_embedding_tokenizer.json")
        sys.exit(1)
    verify()
    print("\n  模型就绪 OK")
