import os
from pydantic import BaseModel

class Settings(BaseModel):
    # Backend choice
    BACKEND: str = os.getenv("BACKEND", "hf")  # 'hf' or 'openai'

    # HF generation defaults
    HF_MODEL_NAME: str = os.getenv("HF_MODEL_NAME", "Qwen/Qwen2.5-7B-Instruct")
    HF_MAX_NEW_TOKENS: int = int(os.getenv("HF_MAX_NEW_TOKENS", "128"))
    HF_TEMPERATURE: float = float(os.getenv("HF_TEMPERATURE", "0.2"))
    HF_TOP_P: float = float(os.getenv("HF_TOP_P", "0.95"))

    # GPU / device controls
    USE_GPU: bool = os.getenv("USE_GPU", "1") != "0"
    DEVICE_MAP: str = os.getenv("DEVICE_MAP", "auto")  # 'auto' or 'cpu'
    TORCH_DTYPE: str = os.getenv("TORCH_DTYPE", "bfloat16")  # 'bfloat16'|'float16'|'float32'
    TRUST_REMOTE_CODE: bool = os.getenv("TRUST_REMOTE_CODE", "1") != "0"

    # Quantization toggles (optional)
    LOAD_IN_4BIT: bool = os.getenv("LOAD_IN_4BIT", "0") != "0"  # bitsandbytes 4-bit
    LOAD_GPTQ: bool = os.getenv("LOAD_GPTQ", "0") != "0"       # AutoGPTQ for GPTQ repos

    # OpenAI/OpenRouter (optional)
    OPENAI_BASE_URL: str = os.getenv("OPENAI_BASE_URL", "https://openrouter.ai/api/v1")
    OPENAI_API_KEY: str = os.getenv("OPENAI_API_KEY", "")
    OPENAI_MODEL: str = os.getenv("OPENAI_MODEL", "deepseek/deepseek-chat")
    OPENAI_MAX_TOKENS: int = int(os.getenv("OPENAI_MAX_TOKENS", "512"))
    OPENAI_TEMPERATURE: float = float(os.getenv("OPENAI_TEMPERATURE", "0.7"))

    # Simulation knobs
    MAX_TURNS: int = 8
    SETTLEMENT_GAP_PCT: float = 0.1
    STARTING_POS_PCT: float = 1.0
    DEFENSE_START_PCT: float = 0.0

    # Paths
    DATA_PATH: str = os.getenv("DATA_PATH", "data/sample_cases.jsonl")
    OUTPUT_DIR: str = os.getenv("OUTPUT_DIR", "outputs")

settings = Settings()
