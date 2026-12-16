import re
from types import MappingProxyType

TEENCODE_DICTIONARY_VERSION = "1"
TEENCODE_REPLACEMENTS = MappingProxyType(
    {
        "bây giờ": "bi h",
        "bình thường": "bth",
        "biết": "bít",
        "được": "đc",
        "không": "ko",
        "rồi": "rùi",
        "giảng viên": "gv",
        "sinh viên": "sv",
        "bài tập": "bt",
        "thời gian": "tg",
        "ví dụ": "vd",
        "với": "vs",
        "cũng": "cx",
        "nhiều": "nhìu",
        "trước": "trc",
        "hiểu": "hỉu",
        "luôn": "lun",
        "thích": "thik",
        "mình": "mk",
        "người": "ng",
        "nhưng": "nhg",
    }
)


# Từ viết tắt đa nghĩa chỉ được mở rộng khi có ngữ cảnh phù hợp.
_FORMS = {
    "ko": "không", "khum": "không", "hok": "không", "đc": "được",
    "dc": "được", "gv": "giảng viên", "sv": "sinh viên", "cx": "cũng",
    "rùi": "rồi", "bth": "bình thường", "thik": "thích", "hỉu": "hiểu",
    "hiu": "hiểu", "nhìu": "nhiều", "nhiu": "nhiều", "trc": "trước",
    "lun": "luôn", "nhg": "nhưng", "j": "gì", "bi h": "bây giờ",
    "bít": "biết", "mk": "mình", "vd": "ví dụ", "tg": "thời gian",
}
_FORM_PATTERN = re.compile(r"\b(?:" + "|".join(map(re.escape, _FORMS)) + r")\b", re.I)


def normalize_teencode(text: str) -> str:
    """Giữ nguyên dấu câu và các chữ viết tắt chưa rõ nghĩa."""
    text = _FORM_PATTERN.sub(lambda m: _FORMS[m.group().lower()], text)
    text = re.sub(r"\bk(?= (?:hiểu|hieu|tốt|tot|hay|được|thích)\b)", "không", text)
    text = re.sub(r"\b(làm|lam|giao|nộp|nop|nhiều|cho) bt\b", r"\1 bài tập", text)
    return re.sub(r"\b(so|hợp|hop|sát|sat) vs\b", r"\1 với", text)
