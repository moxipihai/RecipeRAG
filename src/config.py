import ctypes as c
import os
from pathlib import Path
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")
BASE = "https://api.deepseek.com"
MODEL = "deepseek-flash"


class Blob(c.Structure):
    _fields_ = [("length", c.c_uint32), ("data", c.c_void_p)]


def windows_key():
    if os.name != "nt" or not os.getenv("LOCALAPPDATA"):
        return ""
    path = Path(os.environ["LOCALAPPDATA"]) / "RecipeRAG" / "deepseek.dpapi"
    if not path.exists():
        return ""
    try:
        raw = bytes.fromhex(path.read_text("ascii").strip())
        buf = c.create_string_buffer(raw)
        src = Blob(len(raw), c.addressof(buf))
        dst = Blob()
        if not c.windll.crypt32.CryptUnprotectData(
            c.byref(src), None, None, None, None, 1, c.byref(dst)
        ):
            return ""
        try:
            return c.string_at(dst.data, dst.length).decode("utf-16-le").strip()
        finally:
            c.memset(dst.data, 0, dst.length)
            c.windll.kernel32.LocalFree(c.c_void_p(dst.data))
    except (OSError, ValueError):
        return ""


def local_key():
    return os.getenv("DEEPSEEK_API_KEY", "").strip() or windows_key()


def message(exc):
    return {401: "请检查密钥。", 402: "账户余额不足。", 429: "请稍后再试。"}.get(
        getattr(exc, "status_code", None), "请检查网络和模型名称。"
    )
