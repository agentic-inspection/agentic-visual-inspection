"""채팅 검수 문장 → 검수 동작 (키워드 규칙).

parse(text, predicted_defect) 반환 (action, label)
- action: "store"   → label(True=결함, False=정상)로 저장
          "skip"    → 저장 안 함
          "explain" → 저장하지 않고 판정 근거 설명
          "unknown" → 해석 불가 (되물음)
- label: action == "store"일 때만 의미 있음

우선순위: 저장 안 함 > 질문(설명) > 명시 라벨(정상/결함) > 동의/반대
예) "아니 정상이야" → 정상 저장, "왜 결함이야?" → 설명, "결함 아니야" → 정상 저장
"""
from __future__ import annotations

import re
from typing import Optional, Tuple

SKIP = ("저장하지", "저장 안", "저장안", "저장 하지", "패스", "스킵", "skip", "보류", "모르겠", "넘어가", "빼줘", "빼 줘")
QUESTION = ("왜", "어디", "설명", "이유", "근거", "어떻게", "뭐가", "무슨")
DEFECT = ("결함", "불량", "defect", "이상 있", "이상있", "흠", "깨졌", "찍혔", "긁혔")
NORMAL = ("정상", "양품", "normal", "문제없", "문제 없", "이상없", "이상 없", "멀쩡")
NEGATION = ("아니", "아냐", "아님", "않", "없")
AGREE = ("맞아", "맞음", "맞네", "맞다", "맞습니다", "맞아요", "정답", "그래", "ㅇㅇ", "yes", "correct", "오케이")
AGREE_EXACT = ("응", "네", "예", "ok", "o", "ㅇ", "웅", "넹", "넵")
DISAGREE = ("아니", "아냐", "틀려", "틀렸", "틀림", "오판", "잘못", "no", "wrong", "ㄴㄴ")


def _has(t: str, words) -> bool:
    return any(w in t for w in words)


def _label_mention(t: str) -> Optional[bool]:
    """문장 속 명시 라벨. '결함 아니'처럼 라벨 바로 뒤 부정이면 반대로."""
    for words, value in ((DEFECT, True), (NORMAL, False)):
        for w in words:
            i = t.find(w)
            if i < 0:
                continue
            tail = t[i + len(w): i + len(w) + 6]
            if w in ("이상 있", "이상있", "이상없", "이상 없", "문제없", "문제 없"):
                return value
            if _has(tail, ("아니", "아냐", "아님", "않")):
                return not value
            return value
    return None


def parse(text: str, predicted_defect: Optional[bool]) -> Tuple[str, Optional[bool]]:
    t = re.sub(r"\s+", " ", (text or "").strip().lower())
    if not t:
        return "unknown", None
    if _has(t, SKIP):
        return "skip", None
    if _has(t, QUESTION) or t.endswith("?"):
        return "explain", None
    label = _label_mention(t)
    if label is not None:
        return "store", label
    if predicted_defect is None:
        return "unknown", None
    words = re.sub(r"[^\w가-힣ㄱ-ㅎ ]", "", t).split()
    if _has(t, DISAGREE):
        return "store", not predicted_defect
    if _has(t, AGREE) or (words and words[0] in AGREE_EXACT):
        return "store", predicted_defect
    return "unknown", None
