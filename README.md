# Backend Heart Rate Monitoring & AI Chatbot System

> Hệ thống Backend được xây dựng bằng **FastAPI**, kết hợp với **MongoDB** để quản lý dữ liệu nhịp tim thời gian thực từ thiết bị ESP32 và cung cấp tính năng hỏi đáp thông tin sức khỏe qua AI đã được fine-tuned.

## 🚀 Tính năng chính

- **RESTful API for IoT**: Tiếp nhận dữ liệu nhịp tim từ ESP32 một cách ổn định và bảo mật.
- **Real-time Data Streaming**: Xử lý và truyền tải dữ liệu nhịp tim liên tục cho ứng dụng di động (Mobile App).
- **AI Chatbot (Fine-tuned)**: Tích hợp mô hình ngôn ngữ lớn đã được huấn luyện chuyên sâu để trả lời các câu hỏi về tình trạng sức khỏe dựa trên dữ liệu nhịp tim của người dùng.
- **NoSQL Database**: Sử dụng MongoDB để lưu trữ dữ liệu chuỗi thời gian (time-series) của nhịp tim một cách hiệu quả.
- **High Performance**: Tận dụng sức mạnh của FastAPI (Asynchronous) để xử lý hàng ngàn request cùng lúc.

## 🛠 Công nghệ sử dụng

- **Framework**: FastAPI (Python)
- **Database**: MongoDB (Motor driver cho async)
- **AI/ML**: OpenAI API / LangChain (hoặc mô hình tự host) với dữ liệu fine-tuned.
- **IoT Protocol**: HTTP/REST (cho ESP32)
- **Real-time**: WebSockets (để đẩy dữ liệu lên Mobile App)
- **Containerization**: Docker & Docker Compose

## 📋 Cấu trúc thư mục

```plaintext
├── app/
│   ├── api/           # Các routes chính (v1)
│   ├── core/          # Cấu hình hệ thống, bảo mật, config
│   ├── database/      # Kết nối MongoDB và Schema
│   ├── models/        # Định dạng dữ liệu (Pydantic models)
│   ├── services/      # Logic xử lý nhịp tim và tích hợp AI
│   └── main.py        # File chạy chính
├── data/              # Tài liệu hoặc tập dữ liệu dùng cho AI
├── docker-compose.yml
├── requirements.txt
└── README.md
```

## ⚙️ Cài đặt và Chạy thử

### 1. Yêu cầu hệ thống

- Python 3.11 (khuyến nghị; tránh dùng Python 3.14 vì một số dependency như pydantic-core có thể bị lỗi build)
- MongoDB Atlas hoặc MongoDB local
- ESP32 đã nạp code gửi dữ liệu nhịp tim

### 2. Cài đặt thư viện

```bash
pip install -r requirements.txt
```

### 2.1 Hướng dẫn chạy trên Ubuntu

```bash
sudo apt update
sudo apt install -y software-properties-common
sudo add-apt-repository -y ppa:deadsnakes/ppa
sudo apt update
sudo apt install -y python3.11 python3.11-venv python3.11-distutils python3-pip build-essential

cd /path/to/pulsecare-be
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Nếu chưa có MongoDB, có thể dùng Docker:

```bash
docker run -d --name pulsecare-mongo -p 27017:27017 mongo:7
```

Nếu gặp lỗi khi cài `pydantic-core` như:

```bash
error: the configured Python interpreter version (3.14) is newer than PyO3's maximum supported version (3.13)
```

thì hãy đổi sang Python 3.11/3.12 rồi tạo lại môi trường ảo:

```bash
rm -rf .venv
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 3. Cấu hình biến môi trường

Tạo file `.env` tại thư mục gốc với nội dung:

```env
MONGODB_URL=mongodb://localhost:27017
DATABASE_NAME=heart_rate_db
AI_MODEL_KEY=your_api_key_here
```

### 4. Khởi chạy Server

```bash
uvicorn app.main:app --reload
```

Truy cập Swagger UI tại: http://localhost:8000/docs

## 📡 Tài liệu API (Endpoint chính)

### Đối với ESP32

- **POST** `/api/v1/heart-rate/collect`: ESP32 gửi dữ liệu nhịp tim theo chu kỳ.
  - Body:
    ```json
    { "user_id": "string", "bpm": int, "timestamp": "iso-format" }
    ```

### Đối với Mobile App

- **GET** `/api/v1/heart-rate/history/{user_id}`: Lấy lịch sử nhịp tim.
- **WS** `/api/v1/ws/heart-rate/{user_id}`: Kết nối WebSocket để nhận dữ liệu nhịp tim "live".
- **WS** `/api/v1/health-measurements/ws/fourie`: Kết nối WebSocket để nhận dữ liệu FFT (Fourier spectrum) theo dạng streaming từ thiết bị 
  - Note: Có thể xem qua file PPG_realtime.html để xem cách thêm api vào mobile app
- **POST** `/api/v1/chatbot/ask`: Gửi câu hỏi cho AI về tình trạng sức khỏe.
  - Body:
    ```json
    { "question": "Tại sao nhịp tim của tôi cao vào lúc 2h sáng?" }
    ```

## 🤖 AI Chatbot

Chatbot được thiết kế để phân tích các chỉ số nhịp tim lịch sử của người dùng trong MongoDB. Sau đó, dữ liệu này được đưa vào mô hình AI đã fine-tuned để đưa ra các lời khuyên sức khỏe cá nhân hóa, giúp người dùng hiểu rõ hơn về tình trạng tim mạch của mình.

---

> **Lưu ý:** Dự án này phục vụ mục đích theo dõi sức khỏe cá nhân, không thay thế cho các thiết bị y tế chuyên dụng và chẩn đoán của bác sĩ.
