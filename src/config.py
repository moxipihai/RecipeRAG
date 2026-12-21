import os
from pathlib import Path
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")
BASE = "https://api.deepseek.com"
MODEL = "deepseek-flash"


def local_key():
    return os.getenv("DEEPSEEK_API_KEY", "").strip()


def message(exc):
    return {401: "请检查密钥。", 402: "账户余额不足。", 429: "请稍后再试。"}.get(
        getattr(exc, "status_code", None), "请检查网络和模型名称。"
    )
