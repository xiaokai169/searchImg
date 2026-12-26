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
        # tokenizers 1.0 起 Tokenizer 只负责配置，编码要用 tokenizer.compile()
        # 返回的 CompiledTokenizer；0.x 直接在 Tokenizer 上 encode_batch。
        # 这里做兼容，两代 API 都能跑。
        self._encoder = (self.tokenizer.compile()
                         if hasattr(self.tokenizer, "compile") else self.tokenizer)

        # pad token id 优先从词表取（XLM-R 的 <pad>=1）；取不到用 0
        # （attention_mask 会把 pad 位屏蔽，pooling 与注意力都不受 pad id 影响）
        pad_id = 0
        try:
            for obj in (self._encoder, self.tokenizer):
                if hasattr(obj, "token_to_id"):
                    pid = obj.token_to_id("<pad>")
                    if pid is not None:
                        pad_id = int(pid)
                        break
        except Exception:
            pass
        self._pad_id = pad_id

        # 序列结束符 id（XLM-R 为 </s>=2）。手动截断时保留它，与 tokenizers
        # 自带的 truncation（截断后仍补 EOS）保持一致。
        self._eos_id = None
        for obj in (self.tokenizer, self._encoder):
            if not hasattr(obj, "token_to_id"):
                continue
            for tok in ("</s>", "<|endoftext|>", "<eos>"):
                try:
                    tid = obj.token_to_id(tok)
                except Exception:
                    tid = None
                if tid is not None:
                    self._eos_id = int(tid)
                    break
            if self._eos_id is not None:
                break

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

    def _encode(self, texts: list[str]) -> tuple[np.ndarray, np.ndarray]:
        """分词 → (input_ids, attention_mask)，自己做截断 + 右侧 padding。

        不依赖 enable_truncation / enable_padding（tokenizers 1.0 已删除），
        0.x 与 1.0 行为一致。
        """
        encs = self._encoder.encode_batch(texts)
        max_len = max(1, min(max(len(e.ids) for e in encs), TEXT_EMBED_MAX_LEN))

        n = len(encs)
        input_ids = np.full((n, max_len), self._pad_id, dtype=np.int64)
        attention_mask = np.zeros((n, max_len), dtype=np.int64)
        for i, e in enumerate(encs):
            full = list(e.ids)
            if len(full) > max_len:
                # 截断时保留末尾的 EOS（与 tokenizers 自带 truncation 一致）
                if self._eos_id is not None and full[-1] == self._eos_id:
                    ids = full[:max_len - 1] + [self._eos_id]
                else:
                    ids = full[:max_len]
            else:
                ids = full
            k = len(ids)
            input_ids[i, :k] = ids
            mask = getattr(e, "attention_mask", None)
            if mask is None:
                attention_mask[i, :k] = 1
            else:
                attention_mask[i, :k] = list(mask)[:max_len]
        return input_ids, attention_mask

    def _run(self, texts: list[str]) -> np.ndarray:
        """分词 → ONNX 推理 → mean pooling → L2 归一化"""
        input_ids, attention_mask = self._encode(texts)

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
