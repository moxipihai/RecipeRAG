from .config import ROOT
import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer
from langchain_core.embeddings import Embeddings

MODEL = ROOT / "models/bge-small-zh-v1.5"


class BGE(Embeddings):
    def __init__(self):
        self.t = Tokenizer.from_file(str(MODEL / "tokenizer.json"))
        self.t.enable_truncation(max_length=512)
        self.t.enable_padding()
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 4
        self.session = ort.InferenceSession(
            str(MODEL / "model_quantized.onnx"),
            opts,
            providers=["CPUExecutionProvider"],
        )

    def embed_documents(self, texts):
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        out = np.empty((len(order), 512), dtype="float32")
        for start in range(0, len(order), 16):
            ids = order[start : start + 16]
            batch = self.t.encode_batch([texts[i] for i in ids])
            inputs = {
                k: np.array([getattr(b, v) for b in batch], dtype=np.int64)
                for k, v in [
                    ("input_ids", "ids"),
                    ("attention_mask", "attention_mask"),
                    ("token_type_ids", "type_ids"),
                ]
            }
            x = self.session.run(None, inputs)[0][:, 0]
            out[ids] = x / np.linalg.norm(x, axis=1, keepdims=True)
        return out.tolist()

    def embed_query(self, text):
        return self.embed_documents(["为这个句子生成表示以用于检索相关文章：" + text])[
            0
        ]
