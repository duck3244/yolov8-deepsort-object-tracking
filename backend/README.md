# Backend — YOLOv8 + DeepSORT 추적 API

YOLOv8 + DeepSORT 추적 파이프라인을 감싸서 작업(job) 기반 HTTP API로 노출하는
FastAPI 서비스. 프런트엔드가 비디오를 업로드하면 백엔드가 큐에 넣고, 격리된
워커 프로세스에서 추론을 실행한 뒤, 생성된 트랙(JSON)과 오버레이 비디오(MP4)를
내려줍니다.

## 기술 스택

- Python 3.8 이상
- FastAPI + Uvicorn (ASGI)
- 검출을 위한 Ultralytics YOLOv8
- 추적을 위한 DeepSORT (PyTorch)
- 입출력 및 드로잉에 OpenCV
- GPU VRAM 격리를 위해 작업마다 재활용되는 `ProcessPoolExecutor(max_workers=1)`
- 인메모리 작업 저장소 (재시작 시 상태가 사라지는 것은 의도된 설계)

## 빠른 시작

```bash
# 1. Python 의존성 설치
pip install -r requirements.txt

# 2. DeepSORT 가중치 다운로드
#    https://drive.google.com/drive/folders/1kna8eWGrSfzaR6DtNJ8_GchGgPMv3VC8
#    deep_sort_pytorch/ 에 압축 해제

# 3. API 서버 실행 (최초 실행 시 yolov8n.pt 자동 다운로드)
uvicorn api.main:app --reload --port 8000
```

인터랙티브 OpenAPI UI는 http://localhost:8000/docs 에서 확인할 수 있습니다.

## 디렉토리 구조

```
backend/
├── api/                       # FastAPI 레이어
│   ├── main.py                # 앱 팩토리, lifespan, 에러 핸들러
│   ├── jobs.py                # POST/GET/DELETE /api/jobs 엔드포인트
│   ├── schemas.py             # Pydantic 모델 (JobStatus, JobDetail, ...)
│   ├── job_store.py           # 스레드 세이프 인메모리 저장소
│   └── worker.py              # InferenceScheduler + 서브프로세스 추론
├── core/                      # 검출 및 추적 래퍼
│   └── tracker.py             # ObjectTracker, MultiClassTracker, BatchTracker
├── visualization/
│   └── visualizer.py          # AdvancedVisualizer, VideoWriter
├── analysis/
│   └── analytics.py           # 지표, 행동 분석, ROI, 리포트 생성
├── data/
│   └── exporter.py            # JSON / CSV / MOT / XML / SQLite / Pickle
├── utils/
│   └── helpers.py             # 설정, 로깅, 장치 관리, 검증
├── deep_sort_pytorch/         # vendored DeepSORT 구현체
├── configs/default.yaml       # tracker / deepsort / viz / export 기본값
├── tests/                     # pytest 스위트 (httpx ASGI 클라이언트)
├── main.py                    # CLI 엔트리포인트 (TrackingApplication)
├── demo.py                    # 최소 데모 스크립트
└── requirements.txt
```

## HTTP API

Base URL: `http://localhost:8000`. 모든 에러는
`{"error": {"code": "...", "message": "..."}}` 형식의 JSON으로 반환됩니다.

| 메서드   | 경로                       | 용도                                         |
| -------- | -------------------------- | -------------------------------------------- |
| `GET`    | `/api/health`              | 헬스 체크                                    |
| `POST`   | `/api/jobs`                | 비디오 업로드 → `{id, status}` 반환          |
| `GET`    | `/api/jobs`                | 전체 작업 목록 (완전한 `JobDetail` 객체)     |
| `GET`    | `/api/jobs/{id}`           | 단일 `JobDetail`                             |
| `GET`    | `/api/jobs/{id}/video`     | 업로드된 원본 비디오                         |
| `GET`    | `/api/jobs/{id}/tracks`    | 프레임별 추적 결과 (완료 후 JSON)            |
| `GET`    | `/api/jobs/{id}/result`    | 오버레이 비디오 (완료 후 MP4)                |
| `DELETE` | `/api/jobs/{id}`           | 작업 및 파일 제거 (실행 중인 작업은 거부)    |

허용되는 업로드 확장자: `.mp4`, `.avi`, `.mov`, `.mkv`, `.webm`. 파일명은
정규화(sanitize)되며, 작업 `id`는 요청마다 검증되는 UUIDv4입니다.

### 작업 생명주기

```
queued ──► running ──► done
                └────► error
```

모든 변경 시 `updated_at`이 갱신됩니다. `progress`는 `[0, 1]` 범위의
부동 소수점 값입니다.

## 추론 실행 방식

`api/worker.py`의 `InferenceScheduler`는 FIFO 큐를 유지하며, 단일 워커
`ProcessPoolExecutor`에 한 번에 **하나의** 작업만 디스패치합니다. 각 작업이
끝난 뒤 executor는 재활용되어 모든 작업이 새 프로세스에서 실행됩니다 — 이
방식은 `max_tasks_per_child`가 없는 Python 버전에서도 작업 간에 GPU VRAM이
완전히 해제됨을 보장합니다.

워커 프로세스는 `backend/` 로 chdir한 뒤, `main.py`의 CLI를 반영하는
`argparse.Namespace`를 구성하고 `TrackingApplication(...).run(...)` 을
호출합니다. 결과물은 `output/{job_id}/tracked.mp4` 와 `tracked.json`에 기록되며,
업로드 파일은 `uploads/{job_id}/source.<ext>` 에 저장됩니다.

## 독립 CLI 실행

파이프라인은 API 없이 `main.py`를 통해 직접 실행할 수도 있습니다.

```bash
# 웹캠
python main.py --source 0

# 결과 비디오 + 리포트와 함께 비디오 파일 처리
python main.py --source video.mp4 --save-video --generate-reports

# 튜닝
python main.py --source video.mp4 \
    --weights yolov8m.pt \
    --img-size 1280 \
    --conf-thres 0.4 \
    --iou-thres 0.5 \
    --viz-mode detailed
```

| 인자                 | 기본값          | 용도                                  |
| -------------------- | --------------- | ------------------------------------- |
| `--source`           | 필수            | 비디오 파일 경로 또는 카메라 인덱스   |
| `--weights`          | `yolov8n.pt`    | YOLOv8 체크포인트                     |
| `--device`           | `auto`          | `cpu`, `0`, `cuda:0`, …               |
| `--img-size`         | `640`           | 추론 입력 크기                        |
| `--conf-thres`       | `0.4`           | 검출 신뢰도 임계값                    |
| `--iou-thres`        | `0.5`           | NMS IoU 임계값                        |
| `--viz-mode`         | `standard`      | `standard` / `minimal` / `detailed`   |
| `--save-video`       | `False`         | 오버레이 MP4 저장                     |
| `--generate-reports` | `False`         | HTML/PDF 분석 리포트 생성             |
| `--config`           | `None`          | YAML 설정 파일 (`configs/` 참고)      |
| `--batch`            | `None`          | 다중 소스                             |

디스플레이가 열린 상태에서 사용 가능한 단축키: `q` 종료, `p` 통계 출력,
`s` 스크린샷, `m` 시각화 모드 순환, `r` ROI 토글, `Space` 일시정지.

## 설정

`configs/default.yaml`은 `ConfigManager`가 로드하며, CLI 인자로 오버라이드
됩니다. 다른 설정 파일을 쓰려면 `--config path/to/your.yaml`을 전달하세요.

## 테스트

```bash
pytest tests/
```

HTTP 표면(`httpx` ASGI 클라이언트 사용), helpers 모듈, 기본 YAML 스키마를
검증합니다.

## 트러블슈팅

- **`sklearn` 설치 에러** — 이미 수정됨. 의존성은 `scikit-learn`을 사용합니다.
- **CUDA 버전 불일치** — 맞는 인덱스 URL로 Torch를 재설치하세요. 예:
  `pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118`.
- **OpenCV 충돌** — 모든 변형을 먼저 제거한 뒤
  (`opencv-python`, `opencv-contrib-python`, `opencv-python-headless`),
  `opencv-python`만 재설치하세요.
- **`deep_sort_pytorch` import 에러** — `python fix_deepsort_import.py`를
  실행하거나, 가중치 아카이브를 `deep_sort_pytorch/`에 다시 압축 해제하세요.
