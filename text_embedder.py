"""
文本 embedding 提取器 — 文本搜索第二档（语义向量）用
模型: multilingual-e5-small (ONNX, 384维)，中英跨语言
      中文 query "无人机" 可以直接匹配英文标题 "4K Drone"

⚠️ E5 系列要求前缀: query 用 "query: "，文档用 "passage: "（config 可改）
输出: L2 归一化后的 float32 向量，可直接用内积=余弦相似度
"""
import threading
import numpy as np
import onnxruntime as ort

from config import (
    TEXT_EMBED_MODEL_PATH, TEXT_EMBED_TOKENIZER_PATH, TEXT_EMBED_DIM,
    TEXT_EMBED_MAX_LEN, TEXT_EMBED_NUM_THREADS,
    TEXT_EMBED_QUERY_PREFIX, TEXT_EMBED_PASSAGE_PREFIX,
)


def _create_session(model_path: str, num_threads: int) -> ort.InferenceSession:
    """创建 ONNX 推理会话（与 extractor.py 同样的 CPU 线程配置）"""
    opts = ort.SessionOptions()
    opts.inter_op_num_threads = num_threads
    opts.intra_op_num_threads = num_threads
    opts.enable_cpu_mem_arena = False
    return ort.InferenceSession(
        model_path, sess_options=opts, providers=['CPUExecutionProvider']
    )


class TextEmbedder:
    """文本向量提取器（线程安全单例）"""

    def __init__(self):
        from tokenizers import Tokenizer

        print(f"[TextEmbedder] 加载模型: {TEXT_EMBED_MODEL_PATH}")
        self.session = _create_session(TEXT_EMBED_MODEL_PATH, TEXT_EMBED_NUM_THREADS)
        self.input_names = [i.name for i in self.session.get_inputs()]
        self.output_name = self.session.get_outputs()[0].name

        self.tokenizer = Tokenizer.from_file(TEXT_EMBED_TOKENIZER_PATH)
        self.tokenizer.enable_truncation(max_length=TEXT_EMBED_MAX_LEN)
        pad_id = self.tokenizer.token_to_id("<pad>")
        if pad_id is None:
            pad_id = 0
        self.tokenizer.enable_padding(pad_id=pad_id, pad_token="<pad>")

        self._lock = threading.Lock()

        # 维度自检
        probe = self._run([TEXT_EMBED_QUERY_PREFIX + "测试"])
        dim = probe.shape[1]
        print(f"  embedding 维度: {dim}")
        if dim != TEXT_EMBED_DIM:
            raise ValueError(
                f"文本模型输出维度 {dim} 与配置 TEXT_EMBED_DIM={TEXT_EMBED_DIM} 不一致，"
                f"请检查模型文件或修改 config.py"
            )

    def _run(self, texts: list[str]) -> np.ndarray:
        """分词 → ONNX 推理 → mean pooling → L2 归一化"""
        encs = self.tokenizer.encode_batch(texts)
        input_ids = np.array([e.ids for e in encs], dtype=np.int64)
        attention_mask = np.array([e.attention_mask for e in encs], dtype=np.int64)

        feed = {}
        for name in self.input_names:
            if name == "input_ids":
                feed[name] = input_ids
            elif name == "attention_mask":
                feed[name] = attention_mask
            elif name == "token_type_ids":
                feed[name] = np.zeros_like(input_ids)

        with self._lock:
            out = self.session.run([self.output_name], feed)[0]

        if out.ndim == 3:                      # (batch, seq, hidden) → mean pooling
            mask = attention_mask[..., None].astype(np.float32)
            summed = (out.astype(np.float32) * mask).sum(axis=1)
            counts = np.clip(mask.sum(axis=1), 1e-9, None)
            pooled = summed / counts
        else:                                   # 已池化的 (batch, hidden)
            pooled = out.astype(np.float32)

        norms = np.linalg.norm(pooled, axis=1, keepdims=True) + 1e-8
        return pooled / norms

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        """商品文档向量 (N, D)，自动加 passage 前缀"""
        if not texts:
            return np.empty((0, TEXT_EMBED_DIM), dtype=np.float32)
        return self._run([TEXT_EMBED_PASSAGE_PREFIX + (t or "") for t in texts])

    def embed_query(self, text: str) -> np.ndarray:
        """查询向量 (D,)，自动加 query 前缀"""
        return self._run([TEXT_EMBED_QUERY_PREFIX + (text or "")])[0]


# 全局单例（懒加载，避免服务启动就占内存）
_embedder: TextEmbedder | None = None
_embedder_lock = threading.Lock()


def get_text_embedder() -> TextEmbedder:
    global _embedder
    if _embedder is None:
        with _embedder_lock:
            if _embedder is None:
                _embedder = TextEmbedder()
    return _embedder
