import os
import re
import json
import math
import hashlib
import asyncio
import urllib.request
import urllib.error
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DOCS_DIR = BASE_DIR / "docs"
CACHE_FILE = BASE_DIR / "vector_cache.json"


class CinemaRAGEngine:
    def __init__(self):
        self.chunks: list[dict] = []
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

    def _load_and_chunk_documents(self) -> list[dict]:
        """Đọc các file tài liệu và tách thành từng đoạn (chunk) theo tiêu đề ##."""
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
                    "embedding": []
                })
        return chunks

    def _embed_text_sync(self, text: str) -> list[float]:
        """Gọi Gemini Embedding API (gemini-embedding-001) để chuyển văn bản thành vector."""
        gemini_key = os.getenv("GEMINI_API_KEY")
        if not gemini_key:
            return []

        model_name = "gemini-embedding-001"
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:embedContent?key={gemini_key}"
        payload = {
            "model": f"models/{model_name}",
            "content": {"parts": [{"text": text}]}
        }
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST"
        )
        try:
            with urllib.request.urlopen(req, timeout=8.0) as resp:
                if resp.status == 200:
                    data = json.loads(resp.read().decode("utf-8"))
                    values = data.get("embedding", {}).get("values", [])
                    if values:
                        return values
        except Exception as e:
            print(f"[RAG] Embedding warning ({model_name}): {repr(e)}")
        return []

    @staticmethod
    def _cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
        if not vec_a or not vec_b or len(vec_a) != len(vec_b):
            return 0.0
        dot = sum(a * b for a, b in zip(vec_a, vec_b))
        norm_a = math.sqrt(sum(a * a for a in vec_a))
        norm_b = math.sqrt(sum(b * b for b in vec_b))
        if norm_a == 0.0 or norm_b == 0.0:
            return 0.0
        return dot / (norm_a * norm_b)

    @staticmethod
    def _keyword_score(query: str, text: str) -> float:
        """Tính điểm trùng khớp từ khóa dự phòng khi không có vector embedding."""
        q_tokens = set(re.findall(r"\w+", query.lower()))
        t_tokens = set(re.findall(r"\w+", text.lower()))
        if not q_tokens:
            return 0.0
        return len(q_tokens & t_tokens) / len(q_tokens)

    def build_or_load_index(self, force_rebuild: bool = False) -> dict:
        """Nạp vector từ cache hoặc tạo mới nếu tài liệu trong docs/ có thay đổi."""
        current_hash = self._compute_docs_hash()

        if not force_rebuild and CACHE_FILE.exists():
            try:
                cached = json.loads(CACHE_FILE.read_text(encoding="utf-8"))
                if cached.get("docs_hash") == current_hash and cached.get("chunks"):
                    self.chunks = cached["chunks"]
                    print(f"[RAG] Đã nạp {len(self.chunks)} đoạn tài liệu từ vector_cache.json")
                    return {"status": "loaded_from_cache", "total_chunks": len(self.chunks)}
            except Exception as e:
                print(f"[RAG] Lỗi đọc cache, tiến hành lập chỉ mục lại: {repr(e)}")

        raw_chunks = self._load_and_chunk_documents()
        embedded_count = 0
        for chunk in raw_chunks:
            vec = self._embed_text_sync(chunk["content"])
            if vec:
                chunk["embedding"] = vec
                embedded_count += 1

        self.chunks = raw_chunks
        try:
            CACHE_FILE.write_text(
                json.dumps({"docs_hash": current_hash, "chunks": self.chunks}, ensure_ascii=False),
                encoding="utf-8"
            )
        except Exception as e:
            print(f"[RAG] Không thể ghi file cache: {repr(e)}")

        print(f"[RAG] Đã lập chỉ mục {len(self.chunks)} đoạn tài liệu ({embedded_count} đoạn có vector)")
        return {
            "status": "rebuilt",
            "total_chunks": len(self.chunks),
            "embedded_chunks": embedded_count
        }

    def retrieve_sync(self, query: str, top_k: int = 3) -> str:
        """Truy xuất top_k đoạn tài liệu liên quan nhất với câu hỏi."""
        if not self.chunks:
            return "Chưa có tài liệu nội bộ nào được nạp trong hệ thống."

        query_vec = self._embed_text_sync(query)
        scored_chunks = []

        for chunk in self.chunks:
            if query_vec and chunk.get("embedding"):
                score = self._cosine_similarity(query_vec, chunk["embedding"])
            else:
                score = self._keyword_score(query, chunk["content"])
            scored_chunks.append((score, chunk))

        scored_chunks.sort(key=lambda x: x[0], reverse=True)

        selected = [c for s, c in scored_chunks[:top_k] if s > 0.15]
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