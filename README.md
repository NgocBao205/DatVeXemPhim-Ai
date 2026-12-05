# 🎬 AI Microservice - Cinevie Cinema

Microservice trí tuệ nhân tạo phục vụ hệ thống rạp chiếu phim **Cinevie**. Dịch vụ được xây dựng bằng **FastAPI**, cung cấp các tính năng cốt lõi gồm: **Trợ lý ảo CSKH tích hợp RAG - Retrieval-Augmented Generation** và **Hệ thống kiểm duyệt bình luận tự động** với cơ chế cân bằng tải ngẫu nhiên và dự phòng đa tầng.

---

## ✨ Tính năng nổi bật

1. **Chatbot CSKH thông minh (RAG Engine):**
   - **Truy xuất tri thức lai (Hybrid Fallback Retrieval):** Ưu tiên sử dụng **Gemini Embedding (`gemini-embedding-001`)** để tìm kiếm ngữ nghĩa sâu trong kho tài liệu nội bộ (`docs/`), đồng thời tự động chuyển sang thuật toán **TF-IDF (kết hợp Unigram & Bigram tiếng Việt)** khi API gặp giới hạn hoặc mất kết nối.
   - **Tự động lưu trữ & cập nhật chỉ mục (`vector_cache.json`):** Tính toán mã băm SHA-256 cho thư mục `docs/` để tái sử dụng vector đã tính, giúp khởi động cực nhanh và hỗ trợ làm mới nóng qua API.
   - **Định dạng thẻ tương tác thông minh:** Tự động gắn mã định danh phim (`[[MOVIE:ID]]`), suất chiếu (`[[SHOWTIME:ID]]`), chuẩn hóa văn bản an toàn (chống XSS) và tự động cắt gọn kèm nút xem thêm khi phản hồi quá dài.

2. **Kiểm duyệt bình luận phim tự động (Content & Spoiler Moderation):**
   - Phát hiện **ngôn từ độc hại/thô tục/spam (`is_toxic`)** kết hợp giữa bộ lọc từ khóa nội bộ tốc độ cao và phân tích ngữ cảnh bằng LLM.
   - Phát hiện **tiết lộ nội dung phim (`is_spoiler`)** như cái kết hoặc tình tiết bất ngờ (plot twist).

3. **Cân bằng tải & Cơ chế Cooldown thông minh:**
   - Xoay vòng ngẫu nhiên (Random Load Balancing) qua danh sách các mô hình tốc độ cao trên **Groq** (`qwen/qwen3.8-27b`, `openai/gpt-oss-120b`, `openai/gpt-oss-20b`, `allam-2-7b`).
   - Tự động đưa model vào trạng thái nghỉ (`cooldown` 45 giây) nếu gặp lỗi giới hạn tần suất (`429`) hoặc lỗi yêu cầu (`400`), đảm bảo hệ thống luôn phản hồi ổn định với fallback nội bộ ở tầng cuối cùng.

---

## 📂 Cấu trúc thư mục

```text
├── docs/                                # Kho tri thức nội bộ của rạp CINEVIE (.md / .txt)
│   ├── 01_gioi_thieu_lien_he.md         # Địa chỉ, giờ mở cửa, hotline CSKH
│   ├── 02_gia_ve_phu_thu.md             # Giá vé cơ bản & phụ thu ghế VIP, ghế Đôi
│   ├── 03_diem_thuong_uu_dai.md         # Quy tắc tích/tiêu điểm CINEVIE Rewards & ưu đãi sinh nhật
│   ├── 04_quy_dinh_dat_ve_hoan_huy.md   # Quy trình giữ ghế (5 phút), thanh toán VietQR, đổi vé
│   ├── 05_quy_dinh_do_tuoi_phong_chieu.md # Phân loại độ tuổi (P, K, T13, T16, T18) & nội quy rạp
│   ├── 06_bap_nuoc_combo.md             # Bảng giá Combo bắp nước & quy định nhận hàng
│   └── 07_huong_dan_xu_ly_su_co.md      # Hướng dẫn đặt vé & xử lý lỗi chuyển khoản VietQR
├── main.py                              # Ứng dụng FastAPI chính, định nghĩa API & logic gọi LLM
├── rag_engine.py                        # Bộ máy RAG (Chunking, Gemini Embedding, TF-IDF, Cache)
├── requirements.txt                     # Danh sách thư viện Python phụ thuộc
├── .env.example                         # Mẫu cấu hình biến môi trường
├── .gitignore                           # Danh sách tệp bỏ qua khi commit Git
└── vector_cache.json                    # Tệp cache vector tự động sinh ra khi chạy lần đầu
```

---

## 🛠️ Yêu cầu hệ thống & Cài đặt

### 1. Yêu cầu môi trường

- Python **3.10** trở lên
- API Key từ **Groq** (bắt buộc để chạy LLM) và **Google AI Studio / Gemini** (khuyến nghị để tối ưu tìm kiếm ngữ nghĩa RAG).

### 2. Các bước cài đặt

```bash
# Bước 1: Clone repository (hoặc di chuyển vào thư mục dự án)
cd cinevie-ai-microservice

# Bước 2: Tạo và kích hoạt môi trường ảo (Virtual Environment)
python -m venv venv

# Trên Windows:
venv\Scripts\activate
# Trên macOS / Linux:
source venv/bin/activate

# Bước 3: Cài đặt các thư viện cần thiết
pip install -r requirements.txt
```

### 3. Cấu hình biến môi trường

Sao chép tệp `.env.example` thành `.env` và điền các khóa API của bạn:

```bash
cp .env.example .env
```

Nội dung tệp `.env`:

```env
GROQ_API_KEY=gsk_your_groq_api_key_here
GEMINI_API_KEY=AIzaSy_your_gemini_api_key_here
```

> **Lưu ý:** Nếu không cung cấp `GEMINI_API_KEY`, hệ thống RAG vẫn hoạt động bình thường nhờ cơ chế dự phòng bằng thuật toán **TF-IDF**.

---

## 🚀 Khởi chạy ứng dụng

Chạy server phát triển với **Uvicorn**:

```bash
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

Sau khi khởi động thành công, bạn có thể truy cập:

- **Kiểm tra trạng thái:** `http://localhost:8000/`
- **Tài liệu API tương tác (Swagger UI):** `http://localhost:8000/docs`

---

## 📡 Tài liệu API Endpoints

### 1. Kiểm tra trạng thái hệ thống

- **Endpoint:** `GET /`
- **Phản hồi mẫu:**

```json
{
  "message": "AI Microservice: Groq Random Load Balancing + Local Fallback + RAG đang hoạt động!",
  "chat_groq_models": [
    "qwen/qwen3.8-27b",
    "openai/gpt-oss-120b",
    "openai/gpt-oss-20b"
  ],
  "moderation_groq_models": [
    "allam-2-7b",
    "qwen/qwen3.8-27b",
    "openai/gpt-oss-20b",
    "openai/gpt-oss-120b"
  ],
  "rag_chunks_loaded": 13
}
```

### 2. Trò chuyện CSKH (AI Chatbot)

- **Endpoint:** `POST /api/ai/chat`
- **Mô tả:** Trả lời câu hỏi khách hàng dựa trên tài liệu nội bộ trong `docs/` và dữ liệu phim/suất chiếu thực tế do Backend truyền vào.
- **Request Body:**

```json
{
  "question": "Vé ghế VIP phụ thu bao nhiêu và tối nay có phim gì hay?",
  "context_data": "DANH SÁCH PHIM:\n- ID: 101 | Tên: Lật Mặt 8 | Thể loại: Gia đình\nLỊCH CHIẾU SẮP TỚI:\n- ID: 505 | Phim: Lật Mặt 8 | Giờ: 19:30",
  "history": [
    { "role": "user", "content": "Xin chào" },
    {
      "role": "assistant",
      "content": "Chào bạn, CINEVIE có thể giúp gì cho bạn?"
    }
  ]
}
```

- **Response:**

```json
{
  "answer": "Ghế VIP tại CINEVIE có phụ thu +15.000đ/ghế so với giá gốc.\nTối nay rạp đang có phim hấp dẫn dành cho bạn:\n[[MOVIE:101]]\nSuất chiếu gần nhất:\n[[SHOWTIME:505]]",
  "source": "groq_qwen/qwen3.8-27b"
}
```

### 3. Kiểm duyệt bình luận & Spoiler

- **Endpoint:** `POST /api/ai/check-spoiler`
- **Mô tả:** Phân tích bình luận của người dùng để phát hiện từ ngữ thô tục hoặc tiết lộ nội dung phim.
- **Request Body:**

```json
{
  "content": "Phim hay nhưng đoạn cuối nhân vật chính hy sinh hơi buồn."
}
```

- **Response:**

```json
{
  "is_toxic": false,
  "is_spoiler": true,
  "source": "groq_allam-2-7b"
}
```

### 4. Làm mới dữ liệu tài liệu RAG (Hot Reload)

- **Endpoint:** `POST /api/ai/reload-docs`
- **Mô tả:** Ép buộc hệ thống đọc lại toàn bộ tệp `.md`/`.txt` trong thư mục `docs/`, tính toán lại vector Embedding/TF-IDF và cập nhật `vector_cache.json` mà không cần khởi động lại server.
- **Response:**

```json
{
  "message": "Đã cập nhật chỉ mục tài liệu thành công!",
  "status": "rebuilt",
  "total_chunks": 13,
  "gemini_embedded_chunks": 13,
  "tfidf_indexed_chunks": 13
}
```

---

## 📝 Hướng dẫn cập nhật kiến thức cho Chatbot

1. Thêm mới hoặc chỉnh sửa các tệp định dạng `.md` hoặc `.txt` bên trong thư mục `docs/`.
2. Chia nhỏ các mục nội dung bằng tiêu đề cấp 2 (`## Tiêu đề mục`) để bộ tách đoạn (`_load_and_chunk_documents`) phân tách ngữ cảnh chính xác nhất.
3. Gọi API `POST /api/ai/reload-docs` (hoặc khởi động lại ứng dụng) để áp dụng ngay lập tức.
