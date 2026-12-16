"""
共享本地 Embedding 模型单例（BGE-M3 稠密向量化）

设计要点：
1. 进程内全局唯一实例，SemanticCache 与 RAG KnowledgeBase 复用同一份 BGE-M3 权重，
   避免双份加载导致内存翻倍（K8s 6Gi 限制下尤为关键）。
2. 自动解析多环境路径：
   - 环境变量 BGE_MODEL_PATH / EMBEDDING_MODEL_PATH
   - 本地项目目录 <PROJECT_ROOT>/models/bge-m3
   - 容器/K8s PVC 挂载路径 /app/models/bge-m3
3. 严格本地离线加载（local_files_only=True），缺失依赖或权重时安全返回 None，
   供调用方降级处理。
"""
from __future__ import annotations

import asyncio
import os
import threading
import weakref
from pathlib import Path
from typing import Optional

from config import PROJECT_ROOT

_lock = threading.Lock()
_embedder = None
_embedder_path: str = ""
_embedder_dim: int = 0
_embedder_failed: bool = False
_encode_semaphores: "weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, asyncio.Semaphore]" = weakref.WeakKeyDictionary()


def _get_encode_semaphore(max_concurrency: int = 2) -> asyncio.Semaphore:
    loop = asyncio.get_running_loop()
    sem = _encode_semaphores.get(loop)
    if sem is None:
        sem = asyncio.Semaphore(max(1, int(max_concurrency)))
        _encode_semaphores[loop] = sem
    return sem


def resolve_bge_m3_path(override: Optional[str] = None) -> Optional[Path]:
    """按优先级查找本地已下载的 BGE-M3 目录（需包含 config.json 或 modules.json）。"""
    candidates: list[Path] = []
    if override:
        candidates.append(Path(override))
    for env_key in ("BGE_MODEL_PATH", "EMBEDDING_MODEL_PATH"):
        val = os.getenv(env_key, "").strip()
        if val:
            candidates.append(Path(val))
    candidates.append(PROJECT_ROOT / "models" / "bge-m3")
    candidates.append(Path("/app/models/bge-m3"))

    for p in candidates:
        if p.exists() and p.is_dir() and ((p / "config.json").exists() or (p / "modules.json").exists()):
            return p
    return None


def get_shared_embedder(model_path: Optional[str] = None):
    """
    线程安全获取共享 BGE-M3 SentenceTransformer 单例。
    不可用时返回 None（不抛异常）。
    """
    global _embedder, _embedder_path, _embedder_dim, _embedder_failed
    if _embedder is not None:
        return _embedder
    if _embedder_failed and model_path is None:
        return None

    with _lock:
        if _embedder is not None:
            return _embedder
        if _embedder_failed and model_path is None:
            return None

        resolved = resolve_bge_m3_path(model_path)
        target = str(resolved) if resolved is not None else (model_path or os.getenv("EMBEDDING_MODEL", "").strip())
        if not target:
            _embedder_failed = True
            return None

        try:
            from sentence_transformers import SentenceTransformer

            print(f"[Embeddings] 正在加载共享本地模型: {target} ...", flush=True)
            model = SentenceTransformer(target, local_files_only=True)
            dim = int(model.get_sentence_embedding_dimension() or 1024)
            _embedder = model
            _embedder_path = target
            _embedder_dim = dim
            _embedder_failed = False
            print(f"[Embeddings] 共享本地模型加载完成 (dim={dim})", flush=True)
            return _embedder
        except Exception as exc:
            print(f"[Embeddings] 加载本地模型失败，将降级: {type(exc).__name__}: {exc}", flush=True)
            _embedder_failed = True
            return None


def encode_texts(texts: list[str], normalize: bool = True) -> Optional[list[list[float]]]:
    """批量生成稠密向量；共享模型不可用时返回 None。"""
    if not texts:
        return []
    model = get_shared_embedder()
    if model is None:
        return None
    vectors = model.encode(texts, normalize_embeddings=normalize, show_progress_bar=False)
    return vectors.tolist()


async def aencode_texts(
    texts: list[str],
    normalize: bool = True,
    max_concurrency: int = 2,
) -> Optional[list[list[float]]]:
    """
    异步非阻塞向量化封装：
    通过 asyncio.to_thread + 有界 Semaphore 将 BGE-M3 同步推理隔离出主事件循环，
    避免高并发下阻塞 FastAPI / SSE 心跳与健康检查。
    """
    if not texts:
        return []
    sem = _get_encode_semaphore(max_concurrency=max_concurrency)
    async with sem:
        return await asyncio.to_thread(encode_texts, texts, normalize)


def get_embedder_info() -> dict:
    """返回当前生效的向量化后端元信息。"""
    if _embedder is not None:
        return {
            "backend": "bge-m3",
            "model_path": _embedder_path,
            "dim": _embedder_dim or 1024,
        }
    resolved = resolve_bge_m3_path()
    return {
        "backend": "bge-m3-unloaded" if resolved else "hash",
        "model_path": str(resolved) if resolved else "",
        "dim": 1024 if resolved else 256,
    }


def reset_shared_embedder() -> None:
    """仅供测试重置状态使用。"""
    global _embedder, _embedder_path, _embedder_dim, _embedder_failed
    with _lock:
        _embedder = None
        _embedder_path = ""
        _embedder_dim = 0
        _embedder_failed = False
