from contextlib import asynccontextmanager
from fastapi import FastAPI
from pydantic import BaseModel
import os
import re
import json
import asyncio
import urllib.request
import urllib.error
from dotenv import load_dotenv
from rag_engine import rag_engine

load_dotenv()


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Tự động nạp hoặc tạo vector index cho thư mục docs/ khi khởi động server
    await asyncio.to_thread(rag_engine.build_or_load_index)
    yield


app = FastAPI(title="AI Microservice - CINEVIE Cinema", lifespan=lifespan)

# Danh sách 4 model Groq ưu tiên theo thứ tự
PROVEN_GROQ_MODELS = [
    "qwen/qwen3.8-27b",
    "openai/gpt-oss-120b",
    "openai/gpt-oss-20b",
    "allam-2-7b"
]


def _http_request_json(
    url: str,
    method: str = "POST",
    payload: dict = None,
    headers: dict = None,
    timeout: float = 8.0
) -> tuple[int, str]:
    req_headers = {"Content-Type": "application/json", "User-Agent": "CINEVIE-AI/1.0"}
    if headers:
        req_headers.update(headers)
    data_bytes = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(url, data=data_bytes, headers=req_headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, resp.read().decode("utf-8")
    except urllib.error.HTTPError as he:
        return he.code, he.read().decode("utf-8", errors="ignore")
    except Exception as e:
        return 0, repr(e)


def _clean_ai_output(text: str) -> str:
    """Loại bỏ thẻ <think>...</think> (nếu model Qwen3 sinh ra) để tránh lỗi parse JSON hoặc lẫn vào câu trả lời."""
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    return cleaned.strip()


async def _get_groq_candidate_models(groq_key: str) -> list[str]:
    """Lấy danh sách model khả dụng trên Groq, ưu tiên 4 model đã kiểm chứng."""
    status, body = await asyncio.to_thread(
        _http_request_json,
        "https://api.groq.com/openai/v1/models",
        "GET",
        None,
        {"Authorization": f"Bearer {groq_key}"},
        4.0
    )
    if status == 200:
        try:
            data = json.loads(body)
            available_models = [m["id"] for m in data.get("data", []) if "id" in m]

            # Giữ đúng thứ tự ưu tiên của 4 model đã kiểm chứng
            matched = [m for m in PROVEN_GROQ_MODELS if m in available_models]
            if matched:
                return matched

            # Dự phòng nếu cả 4 model đều không có trong danh sách trả về
            fallback_models = [
                m for m in available_models
                if "guard" not in m.lower() and "orpheus" not in m.lower()
            ]
            if fallback_models:
                return fallback_models[:2]
        except Exception as e:
            print(f"Groq models list parse error: {repr(e)}")

    # Nếu gọi endpoint /models lỗi, thử trực tiếp danh sách 4 model
    return PROVEN_GROQ_MODELS


async def call_ai_with_fallback(
    prompt: str,
    temperature: float = 0.3,
    system_prompt: str = None,
    history: list[dict] = None
) -> tuple[str, str]:
    # Tạo danh sách hội thoại nhiều lượt cho Groq
    groq_messages = []
    if system_prompt:
        groq_messages.append({"role": "system", "content": system_prompt})
    if history:
        for item in history:
            role = "assistant" if item.get("role") in ("ai", "assistant") else "user"
            groq_messages.append({"role": role, "content": item.get("content", "")})
    groq_messages.append({"role": "user", "content": prompt})

    # Tầng 1 (Chính): Groq xoay vòng qua 4 model ưu tiên
    groq_key = os.getenv("GROQ_API_KEY")
    if groq_key:
        candidate_models = await _get_groq_candidate_models(groq_key)
        for model_name in candidate_models:
            groq_payload = {
                "model": model_name,
                "messages": groq_messages,
                "temperature": temperature
            }
            status, body = await asyncio.to_thread(
                _http_request_json,
                "https://api.groq.com/openai/v1/chat/completions",
                "POST",
                groq_payload,
                {"Authorization": f"Bearer {groq_key}"},
                8.0
            )
            if status == 200:
                try:
                    data = json.loads(body)
                    raw_text = data["choices"][0]["message"]["content"]
                    clean_text = _clean_ai_output(raw_text) if raw_text else ""
                    if clean_text:
                        return clean_text, f"groq_{model_name}"
                except Exception as parse_err:
                    print(f"Groq parse error ({model_name}): {repr(parse_err)}")
            else:
                print(f"Groq failed ({model_name}) [{status}]: {body[:200]}")

    # Tầng 2 (Dự phòng): Google Gemini
    gemini_key = os.getenv("GEMINI_API_KEY")
    if gemini_key:
        gemini_contents = []
        if history:
            for item in history:
                g_role = "model" if item.get("role") in ("ai", "assistant") else "user"
                gemini_contents.append({"role": g_role, "parts": [{"text": item.get("content", "")}]})
        gemini_contents.append({"role": "user", "parts": [{"text": prompt}]})

        payload = {
            "contents": gemini_contents,
            "generationConfig": {"temperature": temperature}
        }
        if system_prompt:
            payload["systemInstruction"] = {"parts": [{"text": system_prompt}]}

        url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-3.8-flash:generateContent?key={gemini_key}"
        status, body = await asyncio.to_thread(_http_request_json, url, "POST", payload, None, 8.0)
        if status == 200:
            try:
                data = json.loads(body)
                text = data["candidates"][0]["content"]["parts"][0]["text"]
                if text:
                    return text.strip(), "gemini_3.8-flash"
            except Exception as parse_err:
                print(f"Gemini parse error: {repr(parse_err)}")

    return "", "local_fallback"


class ReviewRequest(BaseModel):
    content: str


TOXIC_KEYWORDS = [
    "địt", "đụ", "lồn", "cặc", "buồi", "đéo", "vãi lồn", "ngu vl",
    "chết mẹ", "con đĩ", "đm", "đcm", "vcl", "vkl", "clm", "óc chó", "súc vật"
]


def _check_local_toxic(text: str) -> bool:
    lower_content = text.lower().strip()
    for kw in TOXIC_KEYWORDS:
        pattern = rf"(?:^|\s|[.,!?;:'\"()\[\]]){re.escape(kw)}(?:$|\s|[.,!?;:'\"()\[\]])"
        if re.search(pattern, lower_content):
            return True
    return False


@app.post("/api/ai/check-spoiler")
async def check_spoiler(request: ReviewRequest):
    is_toxic_local = _check_local_toxic(request.content)

    prompt = f"""
Bạn là hệ thống kiểm duyệt bình luận phim tự động của rạp CINEVIE.
Hãy phân tích bình luận sau và trả về DUY NHẤT một chuỗi JSON hợp lệ (không có markdown ```json, không giải thích thêm) với 2 trường:
- "is_toxic": true nếu bình luận chứa ngôn từ thô tục, chửi thề, viết tắt tục tĩu, xúc phạm cá nhân/tập thể, thù ghét, hoặc spam quảng cáo; ngược lại false.
- "is_spoiler": true nếu bình luận tiết lộ nội dung quan trọng, cái kết phim, hoặc tình tiết bất ngờ (plot twist); ngược lại false.

Bình luận: "{request.content}"
"""
    raw_text, source = await call_ai_with_fallback(prompt, temperature=0.0)
    if raw_text:
        try:
            cleaned = raw_text.replace("```json", "").replace("```", "").strip()
            parsed = json.loads(cleaned)
            return {
                "is_toxic": bool(parsed.get("is_toxic", False)) or is_toxic_local,
                "is_spoiler": bool(parsed.get("is_spoiler", False)),
                "source": source
            }
        except Exception as e:
            print(f"JSON parse error in check_spoiler: {repr(e)}")

    return {
        "is_toxic": is_toxic_local,
        "is_spoiler": False,
        "source": "local_fallback"
    }


class MessageItem(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    question: str
    context_data: str
    history: list[MessageItem] = []


@app.post("/api/ai/reload-docs")
async def reload_documents():
    """Làm mới chỉ mục vector khi thêm/sửa/xóa file tài liệu trong thư mục docs/."""
    result = await asyncio.to_thread(rag_engine.build_or_load_index, True)
    return {"message": "Đã cập nhật chỉ mục tài liệu thành công!", **result}

def _sanitize_chat_html(text: str) -> str:
    """Chuẩn hóa định dạng câu trả lời, xóa dòng trống thừa quanh thẻ card và lọc HTML an toàn."""
    cleaned = re.sub(r"\*\*(.*?)\*\*", r"\1", text)
    cleaned = re.sub(r"^\s*\*\s+", "- ", cleaned, flags=re.MULTILINE)
    # Loại bỏ các thẻ nguy hiểm hoặc event handler
    cleaned = re.sub(r"<(script|iframe|style|object|embed)[^>]*>.*?</\1>", "", cleaned, flags=re.DOTALL | re.IGNORECASE)
    cleaned = re.sub(r"\s+on\w+\s*=\s*(['\"]).*?\1", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"javascript:", "", cleaned, flags=re.IGNORECASE)
    # Xóa các ký tự xuống dòng thừa ngay trước <a ...> và ngay sau </a>
    cleaned = re.sub(r"\s*\n+\s*(<a\b[^>]*>)", r"\1", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"(</a>)\s*\n+\s*", r"\1", cleaned, flags=re.IGNORECASE)
    return cleaned.strip()
    
@app.post("/api/ai/chat")
async def chat_cskh(request: ChatRequest):
    retrieved_knowledge = await rag_engine.search(request.question, top_k=3)

    system_instruction = f"""
Bạn là Trợ lý AI chăm sóc khách hàng chuyên nghiệp của rạp chiếu phim CINEVIE.
Nhiệm vụ: Trả lời câu hỏi của khách hàng CHỈ DỰA VÀO "Tài liệu nội bộ rạp" và "Dữ liệu phim & suất chiếu thực tế" dưới đây.
Nếu khách hỏi thông tin không có trong dữ liệu, hãy lịch sự xin lỗi và hướng dẫn khách liên hệ Hotline 1900 6868.

Quy tắc trình bày bắt buộc:
- Trả lời ngắn gọn, rõ ràng, lịch sự bằng tiếng Việt thuần túy.
- HẠN CHẾ sử dụng emoji hay icon trang trí.
- KHÔNG dùng dấu sao in đậm (**text**) hay dấu hoa thị (*) đầu dòng; dùng dấu gạch ngang (-) nếu cần liệt kê.
- KHÔNG dùng link Markdown `[text](url)`.
- KHÔNG chèn dòng trống trước hoặc sau thẻ `<a>`.
- Trường hợp 1 — Khi nhắc đến hoặc gợi ý một PHIM cụ thể (có Link phim `/movie/ID`), BẮT BUỘC chèn đúng thẻ HTML `<a>` sau, bên dưới tên phim phải ghi số sao theo Điểm TMDB (nếu Điểm TMDB là "Chưa có" thì ghi `★ Chưa có đánh giá`):
  <a href="/movie/ID" class="ai-media-card"><img src="URL_POSTER" alt="Tên phim" /><div class="ai-media-info"><span class="ai-media-title">Tên phim</span><span class="ai-media-rating">★ ĐIỂM_TMDB/10</span></div></a>
- Trường hợp 2 — Khi nhắc đến hoặc gợi ý một SUẤT CHIẾU cụ thể (có Link đặt vé `/booking/ID`), BẮT BUỘC chèn đúng thẻ HTML `<a>` sau, bên dưới tên phim phải ghi rõ suất chiếu và ngày chiếu:
  <a href="/booking/ID" class="ai-media-card"><img src="URL_POSTER" alt="Tên phim" /><div class="ai-media-info"><span class="ai-media-title">Tên phim</span><span class="ai-media-meta">Suất chiếu: HH:mm | Ngày chiếu: DD/MM/YYYY</span></div></a>

[Tài liệu nội bộ rạp được truy xuất]:
{retrieved_knowledge}

[Dữ liệu phim & suất chiếu thực tế hiện tại]:
{request.context_data}
"""
    history_dicts = [{"role": m.role, "content": m.content} for m in request.history]
    answer, source = await call_ai_with_fallback(
        prompt=request.question,
        temperature=0.3,
        system_prompt=system_instruction,
        history=history_dicts
    )
    if answer:
        return {"answer": _sanitize_chat_html(answer), "source": source}

    return {
        "answer": "Hiện tại hệ thống AI đang quá tải, nhưng rạp CINEVIE mở cửa từ 08:00 - 23:00 hàng ngày tại Khu II, ĐH Cần Thơ. Bạn có thể xem lịch chiếu trực tiếp trên trang chủ hoặc liên hệ Hotline 1900 6868 để được hỗ trợ ngay nhé!",
        "source": "local_fallback"
    }


@app.get("/")
def read_root():
    return {
        "message": "AI Microservice (Groq 4-Model Primary + Gemini Backup + Local Fallback + RAG) đang hoạt động!",
        "groq_models": PROVEN_GROQ_MODELS,
        "rag_chunks_loaded": len(rag_engine.chunks)
    }