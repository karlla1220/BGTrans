"""언어 코드 → 프롬프트에 쓰는 언어 이름."""

LANGUAGE_MAPPING = {
    "en": "English",
    "cs": "Czech",
    "de": "German",
    "es": "Spanish",
    "fr": "French",
    "it": "Italian",
    "ja": "Japanese",
    "ko": "Korean",
    "pl": "Polish",
    "pt": "Portuguese",
    "ru": "Russian",
    "uk": "Ukrainian",
    "vi": "Vietnamese",
    "vn": "Vietnamese",  # ArkhamDB의 베트남어 코드
    "zh": "Traditional Chinese",  # ArkhamDB zh: 번체
    "zh-cn": "Simplified Chinese",
}


def get_language_name(code: str) -> str:
    """언어 이름. 모르는 코드면 멈춘다(프롬프트에 엉뚱한 언어 이름이 들어가지 않게)."""
    if code not in LANGUAGE_MAPPING:
        raise ValueError(f"Unsupported language code: {code}")
    return LANGUAGE_MAPPING[code]
