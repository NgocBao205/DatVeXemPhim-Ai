import os
import re
import json
import math
import time
import hashlib
import asyncio
import urllib.request
import urllib.error
from collections import Counter
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DOCS_DIR = BASE_DIR / "docs"
CACHE_FILE = BASE_DIR / "vector_cache.json"

EMBED_MODEL_NAME = "gemini-embedding-001"
EMBED_COOLDOWN_SECONDS = 45.0


class CinemaRAGEngine:
    def __init__(self):
        self.chunks: list[dict] = []
        self.idf: dict[str, float] = {}
        self._embed_cooldown_until: float = 0.0
        self._ensure_docs_dir()

    def _ensure_docs_dir(self):
        DOCS_DIR.mkdir(parents=True, exist_ok=True)

    def _compute_docs_hash(self) -> str:
        """Tạo mã băm SHA-256 từ tên và nội dung tất cả file .md/.txt trong thư mục docs."""
        hasher = hashlib.sha256()
        files = sorted(
            [p for p in DOCS_DIR.glob("**/*") if p.is_file() and p.suffix.lower() in (".md", ".txt")]
        )
        for file_path in files:
            hasher.update(file_path.name.encode("utf-8"))
            hasher.update(file_path.read_bytes())
        return hasher.hexdigest()

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        """Tách từ đơn và cụm 2 từ tiếng Việt cho bộ dự phòng TF-IDF."""
        words = re.findall(r"\w+", text.lower())
        bigrams = [f"{words[i]}_{words[i + 1]}" for i in range(len(words) - 1)]
        return words + bigrams

    def _load_and_chunk_documents(self) -> list[dict]:
        """Đọc các file tài liệu và tách thành từng đoạn theo tiêu đề ##."""
        chunks = []
        files = sorted(
            [p for p in DOCS_DIR.glob("**/*") if p.is_file() and p.suffix.lower() in (".md", ".txt")]
        )
        for file_path in files:
            raw_text = file_path.read_text(encoding="utf-8").strip()
            if not raw_text:
                continue

            sections = re.split(r"(?=^##\s+)", raw_text, flags=re.MULTILINE)
            for idx, section in enumerate(sections):
                clean_sec = section.strip()
                if not clean_sec:
                    continue
                lines = clean_sec.splitlines()
                title = lines[0].lstrip("#").strip() if lines[0].startswith("#") else file_path.stem
                chunks.append({
                    "id": f"{file_path.stem}_{idx}",
                    "source": file_path.name,
                    "title": title,
                    "content": clean_sec,
                    "embedding": [],
                    "tfidf": {}
                })
        return chunks

    def _build_tfidf_vectors(self, chunks: list[dict]) -> None:
        """Tính trọng số TF-IDF nội bộ cho toàn bộ các đoạn tài liệu."""
        n_docs = len(chunks)
        if n_docs == 0:
            self.idf = {}
            return

        tokenized_docs = [self._tokenize(c["content"]) for c in chunks]
        doc_freq: Counter = Counter()
        for tokens in tokenized_docs:
            doc_freq.update(set(tokens))

        self.idf = {
            term: math.log((n_docs + 1) / (df + 1)) + 1.0
            for term, df in doc_freq.items()
        }

        for chunk, tokens in zip(chunks, tokenized_docs):
            if not tokens:
                chunk["tfidf"] = {}
                continue
            tf_counts = Counter(tokens)
            total_terms = len(tokens)
            chunk["tfidf"] = {
                term: (count / total_terms) * self.idf[term]
                for term, count in tf_counts.items()
            }

    def _vectorize_query_tfidf(self, query: str) -> dict[str, float]:
        """Chuyển câu hỏi thành vector TF-IDF dựa trên từ điển IDF hiện tại."""
        tokens = self._tokenize(query)
        if not tokens or not self.idf:
            return {}
        tf_counts = Counter(tokens)
        total_terms = len(tokens)
        return {
            term: (count / total_terms) * self.idf[term]
            for term, count in tf_counts.items()
            if term in self.idf
        }

    def _embed_text_sync(self, text: str, timeout: float = 5.0, ignore_cooldown: bool = False) -> list[float]:
        """Gọi Gemini Embedding API: gemini-embedding-001 để chuyển văn bản thành vector."""
        gemini_key = os.getenv("GEMINI_API_KEY")
        if not gemini_key:
            return []

        if not ignore_cooldown and time.time() < self._embed_cooldown_until:
            return []

        url = f"https://generativelanguage.googleapis.com/v1beta/models/{EMBED_MODEL_NAME}:embedContent?key={gemini_key}"
        payload = {
            "model": f"models/{EMBED_MODEL_NAME}",
            "content": {"parts": [{"text": text}]}
        }
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST"
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                if resp.status == 200:
                    data = json.loads(resp.read().decode("utf-8"))
                    values = data.get("embedding", {}).get("values", [])
                    if values:
                        return values
        except urllib.error.HTTPError as he:
            if he.code in (429, 403, 400):
                self._embed_cooldown_until = time.time() + EMBED_COOLDOWN_SECONDS
            print(f"[RAG] Gemini Embedding HTTP {he.code} -> chuyển sang TF-IDF trong {EMBED_COOLDOWN_SECONDS}s")
        except Exception as e:
            print(f"[RAG] Gemini Embedding warning ({EMBED_MODEL_NAME}): {repr(e)}")
        return []

    @staticmethod
    def _dense_cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
        """Tính Cosine Similarity cho vector dày - Gemini Embedding."""
        if not vec_a or not vec_b or len(vec_a) != len(vec_b):
            return 0.0
        dot = sum(a * b for a, b in zip(vec_a, vec_b))
        norm_a = math.sqrt(sum(a * a for a in vec_a))
        norm_b = math.sqrt(sum(b * b for b in vec_b))
        if norm_a == 0.0 or norm_b == 0.0:
            return 0.0
        return dot / (norm_a * norm_b)

    @staticmethod
    def _sparse_cosine_similarity(vec_a: dict[str, float], vec_b: dict[str, float]) -> float:
        """Tính Cosine Similarity cho vector thưa - TF-IDF."""
        if not vec_a or not vec_b:
            return 0.0
        common_terms = set(vec_a.keys()) & set(vec_b.keys())
        if not common_terms:
            return 0.0
        dot = sum(vec_a[t] * vec_b[t] for t in common_terms)
        norm_a = math.sqrt(sum(v * v for v in vec_a.values()))
        norm_b = math.sqrt(sum(v * v for v in vec_b.values()))
        if norm_a == 0.0 or norm_b == 0.0:
            return 0.0
        return dot / (norm_a * norm_b)

    def _save_cache(self, docs_hash: str) -> None:
        try:
            CACHE_FILE.write_text(
                json.dumps(
                    {"docs_hash": docs_hash, "idf": self.idf, "chunks": self.chunks},
                    ensure_ascii=False
                ),
                encoding="utf-8"
            )
        except Exception as e:
            print(f"[RAG] Không thể ghi file cache: {repr(e)}")

    def build_or_load_index(self, force_rebuild: bool = False) -> dict:
        """Nạp cả vector Gemini và TF-IDF từ cache, hoặc lập chỉ mục lại khi tài liệu thay đổi."""
        current_hash = self._compute_docs_hash()

        if not force_rebuild and CACHE_FILE.exists():
            try:
                cached = json.loads(CACHE_FILE.read_text(encoding="utf-8"))
                cached_chunks = cached.get("chunks", [])
                is_valid_format = (
                    isinstance(cached.get("idf"), dict)
                    and (not cached_chunks or "tfidf" in cached_chunks[0])
                )
                if cached.get("docs_hash") == current_hash and cached_chunks and is_valid_format:
                    self.chunks = cached_chunks
                    self.idf = cached["idf"]

                    # Bổ sung vector Gemini cho các đoạn còn thiếu nếu đã có GEMINI_API_KEY
                    backfilled = 0
                    if os.getenv("GEMINI_API_KEY"):
                        for chunk in self.chunks:
                            if not chunk.get("embedding"):
                                vec = self._embed_text_sync(chunk["content"], timeout=8.0, ignore_cooldown=True)
                                if vec:
                                    chunk["embedding"] = vec
                                    backfilled += 1
                        if backfilled > 0:
                            self._save_cache(current_hash)

                    gemini_ready = sum(1 for c in self.chunks if c.get("embedding"))
                    print(
                        f"[RAG] Đã nạp {len(self.chunks)} đoạn từ cache "
                        f"(Gemini: {gemini_ready}/{len(self.chunks)}, TF-IDF: sẵn sàng)"
                    )
                    return {
                        "status": "loaded_from_cache",
                        "total_chunks": len(self.chunks),
                        "gemini_embedded_chunks": gemini_ready
                    }
            except Exception as e:
                print(f"[RAG] Lỗi đọc cache, tiến hành lập chỉ mục lại: {repr(e)}")

        raw_chunks = self._load_and_chunk_documents()
        self._build_tfidf_vectors(raw_chunks)

        embedded_count = 0
        for chunk in raw_chunks:
            vec = self._embed_text_sync(chunk["content"], timeout=8.0, ignore_cooldown=True)
            if vec:
                chunk["embedding"] = vec
                embedded_count += 1

        self.chunks = raw_chunks
        self._save_cache(current_hash)

        print(
            f"[RAG] Đã lập chỉ mục {len(self.chunks)} đoạn tài liệu "
            f"(Gemini: {embedded_count}/{len(self.chunks)}, TF-IDF: {len(self.chunks)}/{len(self.chunks)})"
        )
        return {
            "status": "rebuilt",
            "total_chunks": len(self.chunks),
            "gemini_embedded_chunks": embedded_count,
            "tfidf_indexed_chunks": len(self.chunks)
        }

    def retrieve_sync(self, query: str, top_k: int = 3) -> str:
        """Truy xuất top_k đoạn tài liệu: ưu tiên Gemini Embedding, tự động dự phòng bằng TF-IDF."""
        if not self.chunks:
            return "Chưa có tài liệu nội bộ nào được nạp trong hệ thống."

        has_gemini_docs = any(bool(c.get("embedding")) for c in self.chunks)
        query_vec = self._embed_text_sync(query, timeout=5.0) if has_gemini_docs else []

        scored_chunks = []
        if query_vec:
            # Tầng chính: Gemini Embedding
            for chunk in self.chunks:
                if chunk.get("embedding"):
                    score = self._dense_cosine_similarity(query_vec, chunk["embedding"])
                else:
                    score = 0.0
                scored_chunks.append((score, chunk))
            min_threshold = 0.25
        else:
            # Tầng dự phòng: TF-IDF
            query_tfidf = self._vectorize_query_tfidf(query)
            for chunk in self.chunks:
                score = self._sparse_cosine_similarity(query_tfidf, chunk.get("tfidf", {}))
                scored_chunks.append((score, chunk))
            min_threshold = 0.05

        scored_chunks.sort(key=lambda x: x[0], reverse=True)

        selected = [c for s, c in scored_chunks[:top_k] if s > min_threshold]
        if not selected:
            selected = [c for _, c in scored_chunks[:2]]

        formatted_blocks = [
            f"[Nguồn: {c['source']} - {c['title']}]\n{c['content']}"
            for c in selected
        ]
        return "\n\n---\n\n".join(formatted_blocks)

    async def search(self, query: str, top_k: int = 3) -> str:
        return await asyncio.to_thread(self.retrieve_sync, query, top_k)


rag_engine = CinemaRAGEngine()