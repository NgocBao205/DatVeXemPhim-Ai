from contextlib import asynccontextmanager
from fastapi import FastAPI
from pydantic import BaseModel
import os
import re
import json
import time
import random
import asyncio
import urllib.request
import urllib.error
from dotenv import load_dotenv
from rag_engine import rag_engine

load_dotenv()


@asynccontextmanager
async def lifespan(app: FastAPI):
    await asyncio.to_thread(rag_engine.build_or_load_index)
    yield


app = FastAPI(title="AI Microservice - CINEVIE Cinema", lifespan=lifespan)

# Đường dẫn trang "Xem thêm" trên Frontend (khớp với router/index.js)
MOVIES_PAGE_URL = "/movies"
SHOWTIMES_PAGE_URL = "/showtimes"

# Giới hạn độ dài đầu vào & đầu ra (vì dùng mã rút gọn [[MOVIE:ID]] nên output rất nhẹ)
MAX_INPUT_CHARS = 500
MAX_OUTPUT_CARDS = 4
MAX_OUTPUT_CHARS = 1200

# Chỉ dùng 2 model ngữ cảnh lớn & output cao cho Chatbot
CHAT_GROQ_MODELS = [
    "openai/gpt-oss-120b",
    "openai/gpt-oss-20b"
]

# 4 model dùng cho kiểm duyệt bình luận ngắn
MODERATION_GROQ_MODELS = [
    "allam-2-7b",
    "qwen/qwen3.8-27b",
    "openai/gpt-oss-20b",
    "openai/gpt-oss-120b"
]

_groq_model_cooldowns: dict[str, float] = {}
MODEL_COOLDOWN_SECONDS = 45.0


def _get_random_groq_models(model_pool: list[str]) -> list[str]:
    now = time.time()
    available = [
        m for m in model_pool
        if _groq_model_cooldowns.get(m, 0.0) <= now
    ]
    pool = available if available else model_pool
    return random.sample(pool, len(pool))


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
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    return cleaned.strip()


async def call_ai_with_fallback(
    prompt: str,
    temperature: float = 0.3,
    system_prompt: str = None,
    history: list[dict] = None,
    model_pool: list[str] = None,
    max_tokens: int = 600
) -> tuple[str, str, bool]:
    """Trả về (nội_dung_trả_lời, nguồn_model, cờ_bị_cắt_do_quá_dài)."""
    groq_messages = []
    if system_prompt:
        groq_messages.append({"role": "system", "content": system_prompt})
    if history:
        for item in history:
            role = "assistant" if item.get("role") in ("ai", "assistant") else "user"
            groq_messages.append({"role": role, "content": item.get("content", "")})
    groq_messages.append({"role": "user", "content": prompt})

    hit_context_limit = False

    # Tầng 1 (Chính): Groq xoay vòng ngẫu nhiên
    groq_key = os.getenv("GROQ_API_KEY")
    if groq_key:
        target_pool = model_pool if model_pool else CHAT_GROQ_MODELS
        candidate_models = _get_random_groq_models(target_pool)
        for model_name in candidate_models:
            groq_payload = {
                "model": model_name,
                "messages": groq_messages,
                "temperature": temperature,
                "max_tokens": max_tokens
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
                    choice = data["choices"][0]
                    raw_text = choice["message"]["content"]
                    is_truncated = (choice.get("finish_reason") == "length")
                    clean_text = _clean_ai_output(raw_text) if raw_text else ""
                    if clean_text:
                        return clean_text, f"groq_{model_name}", is_truncated
                except Exception as parse_err:
                    print(f"Groq parse error ({model_name}): {repr(parse_err)}")
            else:
                if "context_length_exceeded" in body:
                    hit_context_limit = True
                if status in (429, 400):
                    _groq_model_cooldowns[model_name] = time.time() + MODEL_COOLDOWN_SECONDS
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
            "generationConfig": {
                "temperature": temperature,
                "maxOutputTokens": max_tokens
            }
        }
        if system_prompt:
            payload["systemInstruction"] = {"parts": [{"text": system_prompt}]}

        url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-3.8-flash:generateContent?key={gemini_key}"
        status, body = await asyncio.to_thread(_http_request_json, url, "POST", payload, None, 8.0)
        if status == 200:
            try:
                data = json.loads(body)
                candidate = data["candidates"][0]
                text = candidate["content"]["parts"][0]["text"]
                is_truncated = (candidate.get("finishReason") == "MAX_TOKENS")
                if text:
                    return text.strip(), "gemini_3.8-flash", is_truncated
            except Exception as parse_err:
                print(f"Gemini parse error: {repr(parse_err)}")

    if hit_context_limit:
        return (
            "Xin lỗi bạn, nội dung câu hỏi hoặc lịch sử trò chuyện hiện quá dài nên hệ thống chưa thể xử lý hết. Bạn vui lòng xóa bớt lịch sử chat hoặc đặt câu hỏi ngắn gọn hơn nhé!",
            "context_limit_fallback",
            False
        )

    return "", "local_fallback", False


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
    raw_text, source, _ = await call_ai_with_fallback(
        prompt=prompt,
        temperature=0.0,
        model_pool=MODERATION_GROQ_MODELS,
        max_tokens=150
    )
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
    result = await asyncio.to_thread(rag_engine.build_or_load_index, True)
    return {"message": "Đã cập nhật chỉ mục tài liệu thành công!", **result}


def _sanitize_chat_html(text: str) -> str:
    """Chuẩn hóa định dạng văn bản, xóa dấu '-' thừa trước mã thẻ và lọc HTML an toàn."""
    cleaned = re.sub(r"\*\*(.*?)\*\*", r"\1", text)
    cleaned = re.sub(r"^\s*\*\s+", "- ", cleaned, flags=re.MULTILINE)
    cleaned = re.sub(r"<(script|iframe|style|object|embed)[^>]*>.*?</\1>", "", cleaned, flags=re.DOTALL | re.IGNORECASE)
    cleaned = re.sub(r"\s+on\w+\s*=\s*(['\"]).*?\1", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"javascript:", "", cleaned, flags=re.IGNORECASE)

    # Xóa các dấu gạch ngang / ký tự đầu dòng đứng trơ trọi ngay trước mã [[MOVIE:ID]] hoặc [[SHOWTIME:ID]]
    cleaned = re.sub(
        r"(?:^|\n)\s*[-*•]\s*(?=\[\[\s*(?:MOVIE|SHOWTIME)\s*:)",
        "\n",
        cleaned,
        flags=re.IGNORECASE
    )
    return cleaned.strip()


def _enforce_output_limit(text: str, question: str, is_truncated: bool) -> str:
    """Cắt gọn câu trả lời nếu quá dài và tự động gắn nút <a> Xem thêm ở cuối danh sách."""
    tag_pattern = re.compile(r"\[\[\s*(?:MOVIE|SHOWTIME)\s*:\s*\d+\s*\]\]", flags=re.IGNORECASE)
    tags = list(tag_pattern.finditer(text))
    was_trimmed = is_truncated

    # 1. Nếu có nhiều hơn MAX_OUTPUT_CARDS mã thẻ -> giữ lại tối đa 4 thẻ đầu
    if len(tags) > MAX_OUTPUT_CARDS:
        text = text[:tags[MAX_OUTPUT_CARDS - 1].end()].strip()
        tags = list(tag_pattern.finditer(text))
        was_trimmed = True
    # 2. Nếu vượt MAX_OUTPUT_CHARS hoặc bị AI cắt ngang giữa chừng
    elif was_trimmed or len(text) > MAX_OUTPUT_CHARS:
        if len(text) > MAX_OUTPUT_CHARS:
            text = text[:MAX_OUTPUT_CHARS]

        # Xóa mã thẻ bị cắt dở ở cuối (nếu có)
        text = re.sub(r"\[\[[^\]]*$", "", text).strip()

        valid_tags = list(tag_pattern.finditer(text))
        if valid_tags:
            text = text[:valid_tags[-1].end()].strip()
            tags = valid_tags
        else:
            last_newline = text.rfind("\n")
            sentence_ends = [m.end() for m in re.finditer(r"[.!?](?:\s|$)", text)]
            last_sentence = sentence_ends[-1] if sentence_ends else -1
            cut_idx = max(last_newline, last_sentence)
            if cut_idx > len(text) // 2:
                text = text[:cut_idx].strip()

        was_trimmed = True

    # 3. Gắn nút <a> Xem thêm nếu nội dung bị cắt bớt HOẶC đang liệt kê từ 3 thẻ trở lên
    if (was_trimmed or len(tags) >= 3) and 'class="ai-view-more"' not in text:
        lower_q = question.lower()
        if any(kw in lower_q for kw in ("suất chiếu", "lịch chiếu", "đặt vé", "giờ chiếu")) or "SHOWTIME:" in text.upper():
            target_url = SHOWTIMES_PAGE_URL
            link_label = "Xem tất cả lịch chiếu →"
        else:
            target_url = MOVIES_PAGE_URL
            link_label = "Xem tất cả phim đang chiếu →"

        text = f'{text}<a href="{target_url}" class="ai-view-more">{link_label}</a>'

    return text


@app.post("/api/ai/chat")
async def chat_cskh(request: ChatRequest):
    if len(request.question.strip()) > MAX_INPUT_CHARS:
        return {
            "answer": f"Xin lỗi bạn, câu hỏi của bạn quá dài (vượt quá {MAX_INPUT_CHARS} ký tự) nên mình chưa thể xử lý hết. Bạn vui lòng rút gọn nội dung hoặc chia thành từng câu hỏi ngắn để CINEVIE hỗ trợ chính xác nhất nhé!",
            "source": "input_too_long"
        }

    retrieved_knowledge = await rag_engine.search(request.question, top_k=2)

    system_instruction = f"""
Bạn là Trợ lý AI chăm sóc khách hàng chuyên nghiệp của rạp chiếu phim CINEVIE.
Nhiệm vụ: Trả lời câu hỏi của khách hàng CHỈ DỰA VÀO "Tài liệu nội bộ rạp" và "Dữ liệu phim & suất chiếu thực tế" dưới đây.
Nếu khách hỏi thông tin không có trong dữ liệu, hãy lịch sự xin lỗi và hướng dẫn khách liên hệ Hotline 1900 6868.

Quy tắc trình bày bắt buộc:
- Trả lời ngắn gọn, rõ ràng, lịch sự bằng tiếng Việt thuần túy. Nếu danh sách phim hoặc suất chiếu có nhiều mục, chỉ liệt kê tối đa 4 mục tiêu biểu nhất.
- HẠN CHẾ sử dụng emoji hay icon trang trí.
- KHÔNG dùng link Markdown `[text](url)`, KHÔNG tự viết thẻ HTML `<a>` hay `<img>`.
- KHÔNG đặt dấu gạch ngang (-) trước mã `[[MOVIE:ID]]` hoặc `[[SHOWTIME:ID]]`. Chỉ dùng dấu gạch ngang (-) khi liệt kê nội quy/giá vé bằng chữ thuần túy.
- KHÔNG lặp lại tên phim, điểm số, suất chiếu hay ngày chiếu bằng chữ thường bên ngoài mã thẻ.
- Trường hợp 1 — Khi nhắc đến hoặc gợi ý một PHIM cụ thể (từ mục DANH SÁCH PHIM), BẮT BUỘC chèn đúng mã định danh: [[MOVIE:ID]] (thay ID bằng số ID của phim đó).
- Trường hợp 2 — Khi nhắc đến hoặc gợi ý một SUẤT CHIẾU cụ thể (từ mục LỊCH CHIẾU SẮP TỚI), BẮT BUỘC chèn đúng mã định danh: [[SHOWTIME:ID]] (thay ID bằng số ID của suất chiếu đó).

[Tài liệu nội bộ rạp được truy xuất]:
{retrieved_knowledge}

[Dữ liệu phim & suất chiếu thực tế hiện tại]:
{request.context_data}
"""
    history_dicts = [{"role": m.role, "content": m.content} for m in request.history]
    answer, source, is_truncated = await call_ai_with_fallback(
        prompt=request.question,
        temperature=0.3,
        system_prompt=system_instruction,
        history=history_dicts,
        model_pool=CHAT_GROQ_MODELS,
        max_tokens=600
    )
    if answer:
        sanitized = _sanitize_chat_html(answer)
        final_answer = _enforce_output_limit(sanitized, request.question, is_truncated)
        return {"answer": final_answer, "source": source}

    return {
        "answer": "Hiện tại hệ thống AI đang quá tải, nhưng rạp CINEVIE mở cửa từ 08:00 - 23:00 hàng ngày tại Khu II, ĐH Cần Thơ. Bạn có thể xem lịch chiếu trực tiếp trên trang chủ hoặc liên hệ Hotline 1900 6868 để được hỗ trợ ngay nhé!",
        "source": "local_fallback"
    }


@app.get("/")
def read_root():
    return {
        "message": "AI Microservice (Groq Random Load Balancing + Gemini Backup + Local Fallback + RAG) đang hoạt động!",
        "chat_groq_models": CHAT_GROQ_MODELS,
        "moderation_groq_models": MODERATION_GROQ_MODELS,
        "rag_chunks_loaded": len(rag_engine.chunks)
    }