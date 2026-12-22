# 연구실 서버 없이 결함 분석 체험하기

Python 3.11 기준으로 저장소 루트에서 실행합니다.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-demo.txt
python -m streamlit run demo_app.py --server.address 127.0.0.1 --browser.gatherUsageStats false
```

Windows PowerShell에서는 활성화 명령으로 `.venv\Scripts\Activate.ps1`을 사용합니다.

## 1. Replay

1216 앱과 같은 툴바, Chat History, 채팅창, 오버레이 슬라이더와 에이전트 분석룸을 사용합니다. 분석룸에는 마지막 분석의 사례와 실행 방식이 표시됩니다. 새 대화를 시작하면 초기화됩니다.

### 캡슐 판정과 분할

기본 화면에서 **정상 / 결함 판정**을 누르고 채팅에 **결함 위치 보여줘**를 입력하세요. 채팅창 안에서 아래로 스크롤해 Overlay Alpha를 조절하세요. 첨부를 체험하려면 **샘플 이미지 다운로드**로 받은 006.png를 그대로 첨부하세요. 임의 이미지에 기존 결과를 적용하지 않습니다.

demo/assets/006*.png는 record_1.mp4의 006.JPG 화면을 잘라낸 자료입니다. 마스크는 영상 속 빨간 영역을 이진화해 복원했습니다. 압축 및 축소된 화면이므로 정량 평가에 사용할 수 없습니다.

### WinCLIP 검수

상단 **WinCLIP 검사 → 적응형 → WinCLIP 샘플 검사**를 선택하고 **결함이야**라고 입력하세요. 오른쪽 패널에서 2번만 체크하고 **선택한 영역으로 저장**을 누르면 기준과 메모리가 바뀐 기록을 볼 수 있습니다. Winclip_2.png에서 추출한 wc_sample.png와 Winclip_2~4.png의 검수 기록을 사용합니다. 메모리 갱신이나 재학습은 수행하지 않습니다. 일반 모드는 조회 전용입니다.

사이드바의 **실제 시연 자료**에서 영상과 스크린샷을 볼 수 있습니다. 실시간 이상탐지 메뉴에서는 녹화 영상을 재생합니다. 검수 활성화, 상세 설명, 자동 기억, PDF 기능은 연구 환경 전용입니다. 대화 기록은 현재 세션에서만 유지됩니다.

### 트러블슈팅

WinCLIP 검사를 **끔**으로 두고 사이드바에서 헤이즐넛 사례를 선택한 후 **원인 분석 재생**을 누르세요.

헤이즐넛 절상 사례를 선택하고 각 단계에서 근거 문서를 펼쳐 보세요. 예시 기준은 길이 10 px입니다. 12 px는 Critical, 6 px는 Minor이며 실측이 없으면 Unknown으로 판정을 보류합니다. 이 수치는 시연용이며 실제 검사 기준으로 사용할 수 없습니다.

포함된 세 사례는 합성 관찰값과 예시 문서에 미리 정한 모델 응답을 적용해 1216 분석 코드로 생성했습니다. 실제 비전 모델 또는 Gemini의 출력이나 성능을 나타내지 않습니다. Replay는 저장된 결과만 표시합니다. 터미널에서는 추가 설치 없이 확인할 수 있습니다.

```bash
python demo_runtime.py demo/cases/cut-unknown.json
```

## 2. Hybrid

WinCLIP 검사를 끄고 사이드바에서 Hybrid와 분석 사례를 선택하세요. 본인 Gemini 키를 입력하고 전송에 동의한 뒤 기본 질문으로 분석 실행을 누르거나 하단 채팅창에 질문을 보내세요. 동의한 상태에서는 질문을 보낼 때마다 API를 호출합니다. 선택한 사례의 제품, 결함 유형과 실측값은 고정됩니다. 질문은 최종 보고서 구성에 사용됩니다. 단계별 근거를 선택하고 검증하는 구조이므로 질문을 바꿔도 같은 결과가 나올 수 있습니다.

- 기본 검색은 CPU에서 `demo/knowledge.json`의 합성 문서 5건을 메타데이터로 필터링하고 인접한 두 글자 단위의 코사인 유사도로 비교합니다.
- `troubleshooting.run_troubleshooting`이 품질 판정, 원인 분석, 이력 검토, 조치 검증, 최종 종합을 수행합니다. 정상 경로에서 Gemini를 5회 호출하며 응답 검증 재시도로 늘어날 수 있습니다.
- 질문, 관찰값, 검색 문서, 중간 분석과 지시문이 Google로 전송됩니다. 이미지와 모델 가중치는 전송하지 않습니다. 공개 가능한 입력만 사용하세요. 모델 접근 권한과 요금, 호출 한도를 먼저 확인하세요.
- 환경 변수 `GEMINI_MODEL`로 모델 ID를 변경할 수 있습니다. 기본값은 `gemini-3.1-flash-lite`입니다. 로컬에서는 `GEMINI_API_KEY`도 지원합니다. 서버 키를 설정하면 접속자가 그 키로 실행할 수 있으므로 공개 배포 시 설정하지 마세요. 키를 저장소에 넣지 마세요.
- 실패 시 Replay를 직접 선택할 수 있습니다. 자동으로 저장된 결과를 반환하지 않습니다.

선택적으로 별도 환경에 `python -m pip install -r requirements-demo-chroma.txt`를 설치하고 `DEMO_CHROMA_DIR`을 검토한 DB **사본** 경로로 설정하면 기존 검색 경로를 사용합니다. 컬렉션은 `defect_knowledge_base_v2`이며 BAAI/bge-m3 임베딩과 기존 메타데이터 형식이 필요합니다. 최초 사용 시 모델 다운로드와 메모리가 필요합니다. 외부 전송 가능한 문서만 포함하세요.

## 3. 실제 사례 추가

1. `demo/cases/cut-12.json`을 저장소 밖에 복사해 `replay`와 `provider`를 제거합니다. 실제 단일 불량 관찰값을 옮기고 `origin`을 `recorded`로 설정합니다. `measurement`는 예를 들어 `길이 12 px`이며 모르면 빈 문자열을 사용합니다. 질문에 실측 필드를 따로 넣지 않습니다.
2. 선택적으로 `demo/assets/` 아래 공개 가능한 PNG 또는 JPEG를 두고 `image`, `mask`, `heatmap`에 해당 폴더 기준 상대 경로를 기록합니다. 파일명과 이미지 메타데이터도 확인합니다.
3. 해당 제품과 결함에 맞는 문서를 준비합니다. 아래 명령은 연구 환경에서 로컬 Ollama와 호환되는 langchain-ollama가 설치된 경우의 예입니다. `VISA_ORCH_MODEL`로 설치된 모델을 지정합니다. 실제 문서를 사용하려면 앞서 설명한 DB 사본도 지정합니다. Gemini 사용 시에는 키를 환경 변수로 설정하고 제공자를 gemini로 변경합니다.

```bash
python demo_runtime.py ../input.json --provider ollama --save ../review.json
```

4. 결과에는 검색 원문도 포함됩니다. 출처, 공개 권한, 개인정보와 내부 경로를 검토한 후에만 새 이름으로 `demo/cases/`에 넣습니다. 관찰값이나 질문을 수정하면 저장 결과도 다시 생성합니다.

두 모드는 저장된 불량 관찰값부터 시작합니다. 이미지 라우팅, 분류, 분할, 적응 학습은 실행하지 않습니다. 전체 시스템은 기존 연구 환경에서 `streamlit run stapp_1216.py`로 실행합니다.

## 검증

```bash
python -m unittest discover -s tests -v
```

데모 테스트는 Gemini 응답을 모의 처리합니다. 실제 API와 선택적 ChromaDB 연동은 별도 검증 대상입니다.
