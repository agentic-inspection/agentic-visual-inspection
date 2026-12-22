"""
MVAD(멀티뷰 이상탐지) 추론 엔진. Real-IAD 결함 판정/영역 표시에 쓴다.

★ 반드시 도커 sdm_ollama 의 mvad env 에서 실행 ★
    /opt/agentic-visual-inspection/envs/mvad/bin/python mvad_engine.py --images C1.jpg ... C5.jpg [--vis_dir DIR]
에이전트(base env)는 이 파일을 서브프로세스로 호출하고, stdout 의 RESULT_JSON:: 줄을 읽는다.

MVAD 는 한 제품을 5개 각도(C1~C5)에서 찍은 이미지 5장을 한 묶음으로 받는다(model/mvad.py 의 f=5).
점수 계산은 MVAD 원본 평가 코드(trainer/mvad_trainer.py test)와 동일하다.
    뷰 점수   = 해당 뷰 anomaly map 의 최댓값
    제품 점수 = 5뷰 점수 중 최댓값  (원본 지표 *_sp_max 와 같은 정의)
모델 하나로 30종을 모두 판정한다(카테고리 입력 불필요). 카테고리는 임계값 선택에만 쓴다.
"""
import argparse
import json
import os
import sys

import numpy as np

MVAD_DIR = os.environ.get("MVAD_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "MVAD"))
MVAD_CKPT = os.environ.get("MVAD_CKPT", os.path.join(MVAD_DIR, "log", "mvad.pth"))
IMG_SIZE = 256
N_VIEWS = 5

_NET = None


def _load(device: str):
    """MVAD 모델을 한 번만 만든다. MVAD 코드는 최상위 패키지(configs/model/util) import 를 쓰므로 path 에 넣는다."""
    global _NET
    if _NET is not None:
        return _NET
    if MVAD_DIR not in sys.path:
        sys.path.insert(0, MVAD_DIR)
    # MVAD 의 configs/model 패키지는 import 시 cwd 기준 glob 으로 하위 모듈을 찾는다 -> 잠시 cwd 를 옮긴다
    prev_cwd = os.getcwd()
    os.chdir(MVAD_DIR)
    try:
        from configs.mvad.mvad_realiad import cfg as MVADCfg
        from model import get_model

        c = MVADCfg()
        c.model_t.kwargs["checkpoint_path"] = os.path.join(MVAD_DIR, "model", "pretrain", "resnet34-43635321.pth")
        c.model.kwargs["checkpoint_path"] = MVAD_CKPT   # 여분 키 28개는 학습 안 된 죽은 파라미터라 strict=False 로 무시
        net = get_model(c.model)
    finally:
        os.chdir(prev_cwd)
    net.to(device).eval()
    _NET = net
    return net


def _transform():
    from torchvision import transforms
    from timm.data.constants import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD
    # MVAD 설정(configs/mvad/mvad_realiad.py)의 test_transforms 와 동일
    return transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE), interpolation=transforms.InterpolationMode.BILINEAR),
        transforms.CenterCrop((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_DEFAULT_MEAN, std=IMAGENET_DEFAULT_STD),
    ])


def score_samples(samples, device: str = "cuda:0"):
    """samples: [[C1..C5 경로], ...] (제품 B개)
    반환: view_scores (B,5), anomaly_maps (B,5,256,256)"""
    import torch
    from PIL import Image
    net = _load(device)
    from util.metric import Evaluator

    for s in samples:
        assert len(s) == N_VIEWS, f"MVAD 는 5뷰가 필요합니다 (받은 수: {len(s)})"
    tf = _transform()
    imgs = torch.stack([tf(Image.open(p).convert("RGB")) for s in samples for p in s]).to(device)  # (B*5,3,H,W)
    with torch.inference_mode():
        feats_t, feats_s = net(imgs)
    amap, _ = Evaluator.cal_anomaly_map(feats_t, feats_s, [IMG_SIZE, IMG_SIZE], uni_am=False,
                                        amap_mode="add", gaussian_sigma=4)
    amap = amap.reshape(len(samples), N_VIEWS, IMG_SIZE, IMG_SIZE)
    return amap.max(axis=(2, 3)), amap


def save_visuals(paths, amaps, out_dir, stem):
    """뷰 5개의 원본 + 히트맵 오버레이를 가로로 이어 붙인 한 장을 만든다. 색 범위는 5뷰 공통."""
    import cv2
    os.makedirs(out_dir, exist_ok=True)
    lo, hi = float(amaps.min()), float(amaps.max())
    tiles_o, tiles_h = [], []
    for p, am in zip(paths, amaps):
        img = cv2.resize(cv2.imread(p), (IMG_SIZE, IMG_SIZE))
        norm = np.uint8(255 * (am - lo) / (hi - lo + 1e-8))
        heat = cv2.applyColorMap(norm, cv2.COLORMAP_JET)
        tiles_o.append(cv2.addWeighted(img, 0.55, heat, 0.45, 0))
        tiles_h.append(heat)
    overlay_path = os.path.join(out_dir, f"{stem}_mvad_overlay.png")
    heatmap_path = os.path.join(out_dir, f"{stem}_mvad_heatmap.png")
    cv2.imwrite(overlay_path, np.concatenate(tiles_o, axis=1))
    cv2.imwrite(heatmap_path, np.concatenate(tiles_h, axis=1))
    return overlay_path, heatmap_path, lo, hi


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", nargs=N_VIEWS, required=True, help="한 제품의 C1~C5 이미지 5장")
    ap.add_argument("--device", default=os.environ.get("MVAD_DEVICE", "cuda:0"))
    ap.add_argument("--vis_dir", default=None, help="지정하면 5뷰 오버레이/히트맵 이미지를 저장")
    args = ap.parse_args()
    try:
        view_scores, amaps = score_samples([args.images], args.device)
        out = {"status": "ok", "view_scores": [float(x) for x in view_scores[0]],
               "sample_score": float(view_scores[0].max()), "max_view": int(view_scores[0].argmax())}
        if args.vis_dir:
            stem = os.path.splitext(os.path.basename(args.images[0]))[0]
            ov, hm, lo, hi = save_visuals(args.images, amaps[0], args.vis_dir, stem)
            out.update(overlay_path=ov, heatmap_path=hm, map_min=lo, map_max=hi)
    except Exception as e:
        import traceback
        out = {"status": "error", "error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()[-800:]}
    print("RESULT_JSON::" + json.dumps(out, ensure_ascii=False))


if __name__ == "__main__":
    main()
