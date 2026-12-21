"""将明确的菜名别名映射为本地菜谱标题，保留其余检索条件。"""

import re
from functools import lru_cache

ALIASES = {
    "糖醋小排": "糖醋排骨",
    "糖醋仔排": "糖醋排骨",
    "糖醋肋排": "糖醋排骨",
    "糖醋猪小排": "糖醋排骨",
    "番茄炒蛋": "西红柿炒鸡蛋",
    "番茄炒鸡蛋": "西红柿炒鸡蛋",
    "西红柿炒蛋": "西红柿炒鸡蛋",
    "番茄炖牛腩": "西红柿牛腩",
    "番茄牛腩": "西红柿牛腩",
    "宫爆鸡丁": "宫保鸡丁",
    "凉拌青瓜": "凉拌黄瓜",
    "酸辣马铃薯丝": "酸辣土豆丝",
    "松花蛋瘦肉粥": "皮蛋瘦肉粥",
}


@lru_cache(maxsize=4)
def _matcher(titles):
    active = {k: v for k, v in ALIASES.items() if v in titles and k not in titles}
    patterns = [
        r"\s*".join(map(re.escape, k)) for k in sorted(active, key=len, reverse=True)
    ]
    return re.compile("|".join(patterns) or r"(?!)"), active


def normalize(data, text):
    pattern, active = _matcher(
        frozenset(d.metadata["dish_name"] for d in data.documents)
    )
    return pattern.sub(lambda m: active["".join(m.group().split())], text)
