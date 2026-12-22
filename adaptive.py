"""신규 라벨 해석·샘플 버퍼·적응학습. 학습 이벤트로 진행 상황을 전달합니다."""
from __future__ import annotations

import os
import sys
import json
import re
import shutil
import random
import subprocess
import fcntl
from typing import Optional, Dict, Any
from dataclasses import dataclass
from langchain_core.messages import HumanMessage
from config import (
    ADAPTIVE_BUFFER_DIR,
    ADAPTIVE_TEMP_DATASET_DIR,
    BASE_DIR,
    CATEGORYCLSPY,
    configure_module_paths,
    ensure_directories,
)
import rag
import vision

router_llm = rag.LazyResource(lambda: rag.make_llm("router"))


@dataclass
class TrainingEvent:
    kind: str
    message: str
    current: int = 0
    total: int = 0
    success: Optional[bool] = None


def validate_category(category):
    category = str(category).strip().lower()
    if not re.fullmatch(r"[a-z0-9_-]{1,100}", category):
        raise ValueError("카테고리는 영문 소문자·숫자·underscore·hyphen 1~100자로 지정하세요.")
    return category


def stream_training(new_category):
    """Execute one training job; keep all Streamlit rendering in the UI.

    The cross-process lock is held through model writes. If a consumer closes
    the iterator early, terminate its child before releasing the lock.
    """
    new_category = validate_category(new_category)
    configure_module_paths()
    ensure_directories()
    buffer_dir = get_adaptive_category_dir(new_category)
    lock_file = open(os.path.join(BASE_DIR, "adaptive_training.lock"), "a")
    process = None
    locked = False
    try:
        try:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            locked = True
        except BlockingIOError:
            yield TrainingEvent("completed", "다른 세션에서 적응학습이 이미 실행 중입니다.", success=False)
            return
        dataset_root = os.environ.get("DS_MVTEC_ROOT", "/opt/agentic-visual-inspection/data/DS-MVTec")
        try:
            from category_dataset import discover_classes
            is_ds_class = new_category in discover_classes(dataset_root)
        except Exception:
            is_ds_class = False
        if is_ds_class:
            save_dir = os.environ.get("DS_MVTEC_MODEL_DIR", os.path.join(BASE_DIR, "checkpoints", "dsmvtec_cls"))
            epochs = int(os.environ.get("DS_MVTEC_ADAPT_EPOCHS", "8"))
            device = os.environ.get("DS_MVTEC_TRAIN_DEVICE", "cuda:1")
            command = [sys.executable, "-u", os.environ.get("DS_MVTEC_TRAIN_SCRIPT", CATEGORYCLSPY),
                       "--dataset_path", dataset_root, "--save_dir", save_dir,
                       "--adaptive_add_category", new_category, "--buffer_dir", buffer_dir,
                       "--epochs", str(epochs), "--batch_size", os.environ.get("DS_MVTEC_ADAPT_BATCH_SIZE", "32"),
                       "--num_workers", os.environ.get("DS_MVTEC_ADAPT_WORKERS", "4"), "--device", device]
            yield TrainingEvent("started", f"DS-MVTec 적응학습: {new_category} · 장치: {device}", total=epochs)
            env = os.environ.copy()
            env["PYTHONUNBUFFERED"] = "1"
            process = subprocess.Popen(command, cwd=BASE_DIR, stdout=subprocess.PIPE,
                                       stderr=subprocess.STDOUT, text=True, bufsize=1, env=env)
            yield TrainingEvent("log", f"학습 프로세스 PID: {process.pid}")
            for raw_line in iter(process.stdout.readline, ""):
                line = raw_line.rstrip()
                if not line:
                    continue
                match = re.search(r"\[Epoch\s+(\d+)/(\d+)\]", line)
                if match:
                    current, total = map(int, match.groups())
                    yield TrainingEvent("progress", line, current=current, total=total)
                else:
                    yield TrainingEvent("log", line)
            return_code = process.wait()
            if return_code != 0:
                raise RuntimeError(f"DS-MVTec 학습 종료 코드 {return_code}")
            yield TrainingEvent("completed", f"적응학습 완료: {new_category}", current=epochs, total=epochs, success=True)
        else:
            vision.initialize_classifiers()
            if vision.predict_category_clip is None:
                raise RuntimeError("VISA clip_category 모듈을 불러올 수 없습니다.")
            from clip_category import get_classifier
            classifier = get_classifier()
            paths = [os.path.join(buffer_dir, name) for name in os.listdir(buffer_dir)
                     if os.path.splitext(name)[1].lower() in {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}]
            if not paths:
                raise RuntimeError("등록할 버퍼 이미지가 없습니다.")
            yield TrainingEvent("started", f"VISA CLIP prototype 등록: {new_category}")
            result = classifier.update_category(new_category, paths) if new_category in classifier.list_categories() else classifier.add_category(new_category, paths)
            yield TrainingEvent("completed", f"[VISA CLIP prototype] {new_category} 등록/갱신 완료 · {result['n_samples']}장", success=True)
    except Exception as exc:
        yield TrainingEvent("completed", f"[ERROR] {exc}", success=False)
    finally:
        if process is not None:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
            if process.stdout is not None:
                process.stdout.close()
        if locked:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)
        lock_file.close()


def decide_adaptive_registration(usertext: str) -> Dict[str, Any]:
    """Use the LLM to understand free-form new-class registration messages."""
    prompt = f"""당신은 적응학습 등록 의도 판별기입니다.
현재 시스템은 직전 이미지가 unknown임을 확인했고, 사용자의 다음 메시지를 해석해야 합니다.

판정 규칙:
- 사용자가 새 결함/카테고리의 이름을 정하거나 등록·학습하겠다는 의미면 is_registration=true
- 단순 재분류, 분석, 질문, 취소이면 is_registration=false
- category에는 사용자가 지정한 영문/숫자/underscore/hyphen 라벨만 정확히 추출
- 조사, 종결어미, 따옴표, 문장부호는 category에서 제거
- 이름이 명확하지 않으면 category=null

사용자 메시지: {usertext!r}

다음 JSON만 출력:
{{"is_registration": true 또는 false, "category": "라벨" 또는 null}}"""
    try:
        response = router_llm.invoke([HumanMessage(content=prompt)])
        raw = str(getattr(response, "content", "") or "").strip()
        match = re.search(r"\{.*?\}", raw, flags=re.DOTALL)
        parsed = json.loads(match.group(0) if match else raw)
        is_registration = bool(parsed.get("is_registration", False))
        category = parsed.get("category")
        if category is not None:
            category = str(category).strip().lower()
        if is_registration and category and re.fullmatch(r"[a-z0-9_-]{1,100}", category):
            return {"is_registration": True, "category": category, "error": None, "raw": raw}
        return {"is_registration": False, "category": None, "error": None, "raw": raw}
    except Exception as exc:
        return {"is_registration": False, "category": None, "error": str(exc), "raw": None}


def extract_new_category_from_text(text: str):
    text = (text or "").strip().lower()
    if not text:
        return None

    # 너무 긴 문장은 제외
    if len(text) > 100:
        return None

    # 카테고리명 후보 패턴
    cat_pat = r"([a-z0-9_-]+)"

    patterns = [
        rf"^신규\s*카테고리명\s*[:：]?\s*{cat_pat}$",
        rf"^새\s*카테고리\s*[:：]?\s*{cat_pat}$",
        rf"^{cat_pat}\s*카테고리로\s*(등록|학습|재학습)",
        rf"^{cat_pat}\s*으로\s*(등록|학습|재학습)",
        rf"^(등록|학습|재학습)\s*[:：]?\s*{cat_pat}$",
        rf"^카테고리\s*[:：]?\s*{cat_pat}$",
        rf"^{cat_pat}$",
    ]

    for pat in patterns:
        m = re.match(pat, text)
        if m:
            groups = [g for g in m.groups() if g and re.fullmatch(cat_pat, g)]
            if groups:
                return groups[0]

    # 문장 안 포함형
    m = re.search(
        rf"(?:카테고리명|카테고리|신규 카테고리|새 카테고리)\s*[:：]?\s*{cat_pat}",
        text,
    )
    if m:
        return m.group(1)

    m = re.search(
        rf"{cat_pat}\s*(?:카테고리로|으로)?\s*(?:등록해줘|등록|학습해줘|학습|재학습해줘|재학습)",
        text,
    )
    if m:
        return m.group(1)

    return None


def should_trigger_adaptive_training(text: str) -> Optional[str]:
    text = (text or "").strip().lower()
    if not text:
        return None

    # 적응학습 의도로 볼 키워드
    intent_keywords = [
        "등록", "학습", "재학습", "추가", "새 카테고리", "신규 카테고리", "카테고리명"
    ]

    cat = extract_new_category_from_text(text)

    # 1) 카테고리명 단독 입력
    if cat and text == cat:
        return cat

    # 2) 학습/등록 의도 + 카테고리명 추출 성공
    if cat and any(k in text for k in intent_keywords):
        return cat

    return None


def get_adaptive_category_dir(category: str) -> str:
    """
    신규 카테고리별 unknown 샘플을 누적 저장할 폴더 경로 반환
    예: adaptive_buffer/fryum
    """
    category = validate_category(category)
    return os.path.join(ADAPTIVE_BUFFER_DIR, category)


def save_unknown_sample_to_buffer(category: str, imagepath: str) -> tuple[bool, str]:
    """
    unknown으로 들어온 이미지를 카테고리별 버퍼 폴더에 저장한다.

    Returns:
        (saved, saved_path)
        - saved=True  : 이번에 새로 저장됨
        - saved=False : 이미 같은 파일명이 존재해서 저장 안 함
    """

    category = str(category).strip().lower()
    imagepath = str(imagepath).strip()

    if not category:
        raise ValueError("category가 비어 있습니다.")
    if not imagepath or not os.path.exists(imagepath):
        raise FileNotFoundError(f"이미지 경로가 유효하지 않습니다: {imagepath}")

    category_dir = get_adaptive_category_dir(category)
    os.makedirs(category_dir, exist_ok=True)

    filename = os.path.basename(imagepath)
    save_path = os.path.join(category_dir, filename)

    # 같은 파일명이 이미 있으면 중복 저장하지 않음
    if os.path.exists(save_path):
        return False, save_path

    shutil.copy2(imagepath, save_path)
    return True, save_path


def count_buffered_samples(category: str) -> int:
    """
    카테고리별 버퍼 폴더 안의 이미지 개수를 반환
    """
    category = str(category).strip().lower()
    category_dir = get_adaptive_category_dir(category)

    if not os.path.isdir(category_dir):
        return 0

    valid_ext = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".JPG", ".JPEG"}
    count = 0

    for name in os.listdir(category_dir):
        full_path = os.path.join(category_dir, name)
        ext = os.path.splitext(name)[1]
        if os.path.isfile(full_path) and ext in valid_ext:
            count += 1

    return count


def prepare_category_dataset_from_buffer(
    new_category: str,
    base_dataset_root: str = "/opt/agentic-visual-inspection/external/VisA_pytorch/1cls",
    temp_dataset_root: str = ADAPTIVE_TEMP_DATASET_DIR,
    train_ratio: float = 0.8,
):
    """
    기존 카테고리 + 신규 카테고리(new_category)를 포함하는
    category classifier용 임시 dataset 구조를 생성한다.

    최종 구조:
      temp_dataset_root/
        candle/train/good/...
        candle/test/good/...
        capsules/train/good/...
        ...
        new_category/train/good/...
        new_category/test/good/...

    신규 카테고리는 adaptive_buffer/{new_category}의 이미지를 사용한다.
    기존 카테고리는 base_dataset_root의 train/good, test/good를 복사한다.

    Returns:
        (dataset_root, categories)
    """
    new_category = str(new_category).strip().lower()

    if not new_category:
        raise ValueError("new_category가 비어 있습니다.")

    buffer_dir = get_adaptive_category_dir(new_category)
    if not os.path.isdir(buffer_dir):
        raise FileNotFoundError(f"버퍼 폴더가 없습니다: {buffer_dir}")

    valid_ext = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".JPG", ".JPEG"}

    # 1) 신규 카테고리 버퍼 이미지 수집
    new_images = []
    for name in sorted(os.listdir(buffer_dir)):
        full_path = os.path.join(buffer_dir, name)
        ext = os.path.splitext(name)[1]
        if os.path.isfile(full_path) and ext in valid_ext:
            new_images.append(full_path)

    if len(new_images) < 2:
        raise RuntimeError(
            f"{new_category} 카테고리 버퍼 이미지가 너무 적습니다. "
            f"(현재 {len(new_images)}장, 최소 2장 필요)"
        )

    # 2) temp dataset root 초기화
    #    매번 새로 만드는 게 디버깅이 편함
    if os.path.isdir(temp_dataset_root):
        shutil.rmtree(temp_dataset_root)
    os.makedirs(temp_dataset_root, exist_ok=True)

    # 3) 기존 카테고리 복사
    existing_categories = []
    for cat in sorted(os.listdir(base_dataset_root)):
        cat_dir = os.path.join(base_dataset_root, cat)
        if not os.path.isdir(cat_dir):
            continue
        if cat == new_category:
            continue

        train_good_src = os.path.join(cat_dir, "train", "good")
        test_good_src = os.path.join(cat_dir, "test", "good")

        # 최소한 train/test/good가 둘 다 있어야 기존 카테고리로 인정
        if not (os.path.isdir(train_good_src) and os.path.isdir(test_good_src)):
            continue

        existing_categories.append(cat)

        train_good_dst = os.path.join(temp_dataset_root, cat, "train", "good")
        test_good_dst = os.path.join(temp_dataset_root, cat, "test", "good")
        os.makedirs(train_good_dst, exist_ok=True)
        os.makedirs(test_good_dst, exist_ok=True)

        for name in sorted(os.listdir(train_good_src)):
            src = os.path.join(train_good_src, name)
            if os.path.isfile(src):
                shutil.copy2(src, os.path.join(train_good_dst, name))

        for name in sorted(os.listdir(test_good_src)):
            src = os.path.join(test_good_src, name)
            if os.path.isfile(src):
                shutil.copy2(src, os.path.join(test_good_dst, name))

    # 4) 신규 카테고리 train/test 분할
    random.shuffle(new_images)

    split_idx = max(1, int(len(new_images) * train_ratio))
    if split_idx >= len(new_images):
        split_idx = len(new_images) - 1  # test 최소 1장 보장

    train_imgs = new_images[:split_idx]
    test_imgs = new_images[split_idx:]

    new_train_dst = os.path.join(temp_dataset_root, new_category, "train", "good")
    new_test_dst = os.path.join(temp_dataset_root, new_category, "test", "good")
    os.makedirs(new_train_dst, exist_ok=True)
    os.makedirs(new_test_dst, exist_ok=True)

    for src in train_imgs:
        shutil.copy2(src, os.path.join(new_train_dst, os.path.basename(src)))

    for src in test_imgs:
        shutil.copy2(src, os.path.join(new_test_dst, os.path.basename(src)))

    categories = existing_categories[:]
    if new_category not in categories:
        categories.append(new_category)

    return temp_dataset_root, categories
