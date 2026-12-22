import torch
import torch.nn.functional as F
import open_clip
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt

# 1. 장치 설정 및 OpenCLIP 백본 로드
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"[*] 사용 중인 디바이스: {device}")

model, _, preprocess = open_clip.create_model_and_transforms('ViT-B-16', pretrained='openai')
tokenizer = open_clip.get_tokenizer('ViT-B-16')
model.to(device).eval()

object_name = "tile"

# 2. 텍스트 프롬프트 정의 (도메인 특화 묘사)
normal_prompts = [
    f"a photo of an undamaged {object_name} surface",
    f"a clean texture of {object_name}",
    f"a photo of a flawless normal {object_name}"
]

defect_dict = {
    "crack": [
        f"a black hairline crack split on {object_name}",
        f"a sharp fracture line on {object_name}"
    ],
    "oil": [
        f"a liquid translucent oil stain puddle on {object_name}",
        f"wet oily drop on {object_name}"
    ],
    "scratch": [
        f"fine surface scratch abrasion lines on {object_name}"
    ],
    "gray_stroke": [
        f"a wide painted brush stroke on {object_name}"
    ]
}

# 3. 텍스트 임베딩 매트릭스 사전 계산
with torch.no_grad():
    norm_tokens = tokenizer(normal_prompts).to(device)
    norm_feats = F.normalize(model.encode_text(norm_tokens), dim=-1)

    defect_feats = {}
    for cls_name, prompts in defect_dict.items():
        tokens = tokenizer(prompts).to(device)
        defect_feats[cls_name] = F.normalize(model.encode_text(tokens), dim=-1)

# 4. WinCLIP 슬라이딩 윈도우 추론 함수
def run_winclip_inspection(image_pil, window_sizes=[48, 64, 96], stride=16):
    orig_w, orig_h = image_pil.size
    anomaly_map = torch.zeros((orig_h, orig_w), device=device)
    count_map = torch.zeros((orig_h, orig_w), device=device)
    
    patch_defect_records = []

    with torch.no_grad():
        for w_size in window_sizes:
            for top in range(0, orig_h - w_size + 1, stride):
                for left in range(0, orig_w - w_size + 1, stride):
                    patch = image_pil.crop((left, top, left + w_size, top + w_size))
                    patch_tensor = preprocess(patch).unsqueeze(0).to(device)
                    patch_feat = F.normalize(model.encode_image(patch_tensor), dim=-1)

                    # 정상 프롬프트들과의 최고 유사도
                    sim_norm = (patch_feat @ norm_feats.T).max().item()

                    # 결함 클래스별 순수 마진 (결함 유사도 - 정상 유사도)
                    cls_margins = {}
                    for cls_name, d_mat in defect_feats.items():
                        sim_d = (patch_feat @ d_mat.T).max().item()
                        cls_margins[cls_name] = sim_d - sim_norm

                    # 해당 패치에서 가장 강하게 반응한 결함 클래스
                    best_c = max(cls_margins, key=cls_margins.get)
                    max_margin = cls_margins[best_c]

                    effective_score = max(0.0, max_margin)

                    anomaly_map[top:top+w_size, left:left+w_size] += effective_score
                    count_map[top:top+w_size, left:left+w_size] += 1.0

                    if effective_score > 0:
                        patch_defect_records.append((effective_score, best_c))

    count_map[count_map == 0] = 1.0
    final_map = (anomaly_map / count_map).cpu().numpy()
    
    # 상위 20개 의심 패치 투표 집계
    patch_defect_records.sort(key=lambda x: x[0], reverse=True)
    top_records = patch_defect_records[:20]
    
    vote_counts = {c: 0 for c in defect_dict.keys()}
    for score, c in top_records:
        vote_counts[c] += 1
        
    return final_map, vote_counts, len(patch_defect_records)

# 5. 추론 실행
img_path = "/opt/agentic-visual-inspection/data/DS-MVTec/tile/image/good/000.png"  # 테스트할 이미지 경로
image_pil = Image.open(img_path).convert("RGB")

print("[*] WinCLIP 추론 수행 중...")
anomaly_map, votes, total_defect_patches = run_winclip_inspection(image_pil)

# 6. [핵심] 2단계 정상(good) vs 결함(defect) 판정 로직
map_max = float(anomaly_map.max())
ANOMALY_THRESHOLD = 0.0006  # 정상/결함 구분 임계값

print("\n" + "=" * 45)
print(f" [검사 결과 요약]")
print(f" - 최대 이상 마진(Peak Margin): {map_max:.6f} (기준치: {ANOMALY_THRESHOLD})")
print(f" - 결함 반응 패치 수: {total_defect_patches}개")

# 1단계: 정상(Good) 판정
if map_max < ANOMALY_THRESHOLD or total_defect_patches < 5:
    final_decision = "GOOD (정상)"
    detected_class = "good"
    print("-" * 45)
    print(f" - [최종 판정]: {final_decision}")
    print("=" * 45)
else:
    # 2단계: 결함(Defect) 세부 분류
    final_decision = "DEFECT (결함)"
    detected_class = max(votes, key=votes.get)
    print("-" * 45)
    print(" - 상위 결함 의심 패치(Top-20) 투표 결과:")
    for c, count in votes.items():
        print(f"   * {c:12s}: {count}개 패치 지지")
    print("-" * 45)
    print(f" - [최종 판정]: {final_decision} | 세부 클래스: [{detected_class}]")
    print("=" * 45)

# 7. 히트맵 시각화 및 저장
map_min = anomaly_map.min()
norm_map = (anomaly_map - map_min) / (map_max - map_min + 1e-8)

plt.figure(figsize=(10, 5))
plt.subplot(1, 2, 1)
plt.title(f"Input: {object_name}")
plt.imshow(image_pil)
plt.axis("off")

plt.subplot(1, 2, 2)
plt.title(f"Decision: {detected_class}")
plt.imshow(norm_map, cmap="jet")
plt.colorbar(fraction=0.046, pad=0.04)
plt.axis("off")

plt.tight_layout()
plt.savefig("winclip_integrated_result.png")
print("[*] 'winclip_integrated_result.png'로 결과 시각화가 저장되었습니다.")