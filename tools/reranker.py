"""
智能搜索助手 — 重排序器 (Reranker)

优先复用进程内共享本地 BGE-M3 1024 维稠密语义向量重排（受 max_chunks 预算约束）；
当本地 BGE-M3 不可用时，降级为支持中文子串的字符级 n-gram TF-IDF（char_wb, 2~3）。
"""
from __future__ import annotations

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from utils.embeddings import encode_texts


def _dot(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def rerank_chunks(
    query: str,
    chunks: list[dict],
    top_k: int = 5,
    max_chunks: int = 30,
) -> list[dict]:
    """
    对网页切片进行语义相关性重排序。
    chunks: [{"url": "...", "text": "..."}]
    """
    if not chunks:
        return []

    bounded = list(chunks[:max(1, int(max_chunks))])
    texts = [str(c.get("text") or "") for c in bounded]

    # 1. 优先复用共享 BGE-M3 语义向量
    try:
        vecs = encode_texts([query] + texts, normalize=True)
        if vecs and len(vecs) == len(bounded) + 1:
            q_vec = vecs[0]
            for chunk, c_vec in zip(bounded, vecs[1:]):
                chunk["score"] = round(float(_dot(q_vec, c_vec)), 5)
            bounded.sort(key=lambda x: x["score"], reverse=True)
            return bounded[:top_k]
    except Exception as e:
        print(f"[Reranker] BGE-M3 打分失败，降级中文字符 n-gram TF-IDF: {e}")

    # 2. 降级：中文友好的 char_wb (2, 3) TF-IDF
    try:
        all_texts = [query] + texts
        vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 3))
        tfidf_matrix = vectorizer.fit_transform(all_texts)
        cosine_similarities = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:]).flatten()
        for i, chunk in enumerate(bounded):
            chunk["score"] = round(float(cosine_similarities[i]), 5)
        bounded.sort(key=lambda x: x["score"], reverse=True)
        return bounded[:top_k]
    except Exception as e:
        print(f"[Reranker] 打分失败: {e}，降级为不排序")
        return bounded[:top_k]
