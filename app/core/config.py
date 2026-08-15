from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")

    mongodb_url: str = "mongodb://localhost:27017"
    database_name: str = "pulsecare"

    # Mongo client tuning (giảm network heartbeat / tránh tạo quá nhiều connection)
    mongo_app_name: str = "pulsecare-be"
    mongo_max_pool_size: int = 20
    # Để 0 để không giữ sẵn connection nền (giảm network traffic); tăng nếu cần latency thấp hơn
    mongo_min_pool_size: int = 0
    mongo_max_idle_time_ms: int = 60_000
    # Tăng heartbeat để giảm traffic nền (Atlas/replica set); đổi qua env nếu cần failover detect nhanh hơn
    mongo_heartbeat_frequency_ms: int = 120_000
    mongo_connect_timeout_ms: int = 10_000
    mongo_server_selection_timeout_ms: int = 10_000

    # Healthcheck tuning
    readyz_cache_seconds: int = 10

    jwt_secret: str = "change-me"
    jwt_algorithm: str = "HS256"
    access_token_expire_minutes: int = 60 * 24 * 7
    refresh_token_expire_minutes: int = 60 * 24 * 30

    # Chat AI: Groq sinh câu trả lời (đặt GROQ_API_KEY trong .env khi sẵn sàng)
    groq_api_key: str = ""
    groq_model: str = "meta-llama/llama-prompt-guard-2-86m"
    # Giới hạn độ dài câu trả lời (token); tăng nếu cần đủ 4 khía cạnh dài
    groq_reply_max_tokens: int = 400

    # RAG y khoa (MongoDB vector + embeddings; trùng notebook pulse-care.ipynb)
    rag_mongodb_url: str | None = None
    rag_mongodb_tls_allow_invalid: bool = False
    rag_database_name: str = "pulse_care_db"
    rag_collection_name: str = "medical_knowledge"
    rag_vector_index_name: str = "vector_index"
    embedding_model_name: str = "sentence-transformers/paraphrase-multilingual-mpnet-base-v2"
    cross_encoder_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    # auto: GPU nếu có; cpu / cuda: ép thiết bị (máy chỉ CPU → dùng cpu hoặc auto)
    rag_torch_device: Literal["auto", "cpu", "cuda"] = "cpu"
    rag_similarity_k: int = 16
    # Top sau rerank; nên >= số loại (4) để dễ có đủ Thông tin chung / Triệu chứng / Phòng ngừa / Điều trị
    rag_top_n: int = 8
    rag_history_turns: int = 3 
    # Số tin nhắn gần nhất cần tải để dựng history (0 = auto: max(8, 2*rag_history_turns+4))
    rag_chat_history_message_limit: int = 0
    # Cắt độ dài mỗi trường đưa vào prompt Groq (0 = tắt); giúp giữ TPM ~12k
    rag_prompt_max_chars_per_field: int = 512
    # Số phép đo nhịp tim đáng tin cậy gần nhất đưa vào prompt chatbot (0 = tắt)
    rag_user_measurement_limit: int = 5


settings = Settings()
