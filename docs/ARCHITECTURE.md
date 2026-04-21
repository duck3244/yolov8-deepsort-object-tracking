# 시스템 아키텍처

YOLOv8 + DeepSORT 객체 추적 플랫폼의 전체 아키텍처 문서입니다. 백엔드
(FastAPI + 추적 파이프라인)와 프런트엔드(React + Vite) 양쪽의 구성 요소, 요청
흐름, 동시성 모델, 저장 구조를 설명합니다.

---

## 1. 전체 구성

```
┌────────────────────────────────────────────────────────────────────────────┐
│                              Browser (Client)                              │
│  ┌──────────────────────────────────────────────────────────────────────┐  │
│  │                      frontend/ (React 18 + Vite)                     │  │
│  │                                                                      │  │
│  │   UploadCard ──► useCreateJob ──┐                                    │  │
│  │   JobList  ◄──► useJobs  (poll) │   TanStack Query (캐시/폴링)       │  │
│  │   JobDetail ──► useTracks ──────┘                                    │  │
│  │        │                                                             │  │
│  │        ▼                                                             │  │
│  │   TrackingViewer  ─►  <video> + <canvas> overlay                     │  │
│  │        │                                                             │  │
│  │        └── zustand stores: selection / theme / viewer                │  │
│  └──────────────────────────────────────────────────────────────────────┘  │
└────────────────────────────────────────────────────────────────────────────┘
                            │  HTTP (Vite 프록시: /api → :8000)
                            ▼
┌────────────────────────────────────────────────────────────────────────────┐
│                         backend/ (FastAPI, Uvicorn)                        │
│  ┌──────────────────────────────────────────────────────────────────────┐  │
│  │   api/main.py  ── lifespan · 전역 예외 핸들러 · 라우터 등록          │  │
│  │        │                                                             │  │
│  │        ▼                                                             │  │
│  │   api/jobs.py  ── /api/jobs 라우터 (업로드/조회/삭제/파일 서빙)      │  │
│  │        │                                                             │  │
│  │        ├──► api/job_store.py  ── 스레드 세이프 인메모리 JobStore     │  │
│  │        │                                                             │  │
│  │        └──► api/worker.py      ── InferenceScheduler (FIFO 큐)       │  │
│  │                      │                                               │  │
│  │                      ▼                                               │  │
│  │              ProcessPoolExecutor(max_workers=1, recycle-per-task)    │  │
│  │                      │                                               │  │
│  │                      ▼                                               │  │
│  │              _run_inference() ── 별도 프로세스에서 실행              │  │
│  │                      │                                               │  │
│  │                      ▼                                               │  │
│  │   main.py  ── TrackingApplication                                    │  │
│  │        ├── core/tracker.py       : ObjectTracker · MultiClassTracker │  │
│  │        ├── visualization/…       : AdvancedVisualizer · VideoWriter  │  │
│  │        ├── analysis/analytics.py : 지표 · 행동 · ROI · 리포트        │  │
│  │        ├── data/exporter.py      : JSON/CSV/MOT/XML/SQLite/Pickle    │  │
│  │        └── utils/helpers.py      : 설정 · 로깅 · 장치 · 검증         │  │
│  └──────────────────────────────────────────────────────────────────────┘  │
│                                                                            │
│   파일 시스템:                                                             │
│      uploads/{job_id}/source.<ext>                                         │
│      output/{job_id}/tracked.mp4                                           │
│      output/{job_id}/tracked.json                                          │
└────────────────────────────────────────────────────────────────────────────┘
                            │
                            ▼
              Ultralytics YOLOv8 · DeepSORT (PyTorch)
```

---

## 2. 레이어 설명

### 2.1 프런트엔드 (`frontend/`)

| 레이어          | 주요 파일                                      | 책임                                            |
| --------------- | ---------------------------------------------- | ----------------------------------------------- |
| **UI**          | `App.tsx`, `components/*.tsx`                  | 업로드 / 목록 / 상세 / 뷰어 구성                |
| **상태**        | `stores/selection.ts` · `theme.ts` · `viewer.ts` | 선택한 작업, 테마, 오버레이 옵션 (zustand)    |
| **데이터 접근** | `api/client.ts` · `queries.ts` · `tracks.ts`   | fetch 래퍼, React Query 훅, 프레임 인덱스       |
| **스키마**      | `api/schema.ts`                                | 백엔드 OpenAPI에서 생성된 타입                  |
| **스타일**      | `tailwind.config.js` · `index.css`             | Tailwind 3 + shadcn 스타일 프리미티브           |

핵심 훅:

- `useJobs()` — 활성 작업(`queued`/`running`)이 있을 때만 1.5초 간격 폴링
- `useCreateJob()` / `useDeleteJob()` — `jobs` 쿼리 캐시 무효화
- `useTracks(jobId)` — 완료된 작업의 트랙 JSON을 받아 `TracksIndex`로 구축
  (프레임 번호 → 박스 배열, O(1) 조회)

### 2.2 백엔드 API 레이어 (`backend/api/`)

| 파일              | 책임                                                           |
| ----------------- | -------------------------------------------------------------- |
| `main.py`         | FastAPI 앱 구성, lifespan으로 스케줄러 초기화/종료, 에러 envelope |
| `jobs.py`         | HTTP 라우터. 업로드 검증 → 저장 → 큐잉, 상태/파일 조회, 삭제   |
| `schemas.py`      | Pydantic 모델 (`JobStatus`, `JobDetail`, `ErrorResponse` 등)   |
| `job_store.py`    | 스레드 세이프 인메모리 저장소 (`JobStore`, `JobState`)         |
| `worker.py`       | FIFO `InferenceScheduler` + ProcessPoolExecutor 어댑터         |

### 2.3 추적 파이프라인 (`backend/{core,visualization,analysis,data,utils}/`)

| 모듈              | 핵심 클래스                                        | 역할                          |
| ----------------- | -------------------------------------------------- | ----------------------------- |
| `core/`           | `ObjectTracker`, `MultiClassTracker`, `BatchTracker`, `TrackingResult` | YOLOv8 검출 + DeepSORT 추적 |
| `visualization/`  | `TrackingVisualizer`, `AdvancedVisualizer`, `StatisticsOverlay`, `ROIVisualizer`, `VideoWriter` | 오버레이 렌더링 및 인코딩    |
| `analysis/`       | `TrackingMetrics`, `BehaviorAnalyzer`, `ROIAnalyzer`, `ReportGenerator` | 지표/행동/ROI/리포트 생성    |
| `data/`           | `BaseExporter`, `JSONExporter`, `CSVExporter`, `MOTExporter`, `XMLExporter`, `SQLiteExporter`, `PickleExporter`, `ExportManager` | 다중 포맷 내보내기            |
| `utils/`          | `ConfigManager`, `Logger`, `PerformanceMonitor`, `DeviceManager`, `VideoUtils`, `ValidationUtils`, `SystemUtils` | 설정/로깅/장치/유틸          |
| `main.py`         | `TrackingApplication`                              | CLI 및 서브프로세스 엔트리포인트 |

---

## 3. 작업(Job) 생명주기

```
  사용자 업로드
        │
        ▼
  POST /api/jobs
        │  (확장자 / 파일명 검증 → 디스크 저장 → JobStore.add → Scheduler.submit)
        ▼
  status = queued
        │
        ▼
  Scheduler._schedule_next_locked
        │  (큐에서 pop → status = running, progress = 0.0)
        ▼
  ProcessPoolExecutor.submit(_run_inference)
        │
        ├── 성공 ──► status = done, progress = 1.0
        └── 실패 ──► status = error, error = "ExceptionType: ..."
        │
        ▼
  executor 재활용 → 다음 큐 항목 dispatch
```

중요한 특성:

- **싱글 워커**: `ProcessPoolExecutor(max_workers=1)`이므로 한 번에 한 작업만
  추론합니다. 다중 추론에 따른 GPU 경합을 방지합니다.
- **프로세스 재활용**: 각 작업 후 executor를 shutdown하고 다시 생성합니다.
  Python 3.11 미만에서 `max_tasks_per_child`가 없어도 GPU VRAM이 온전히
  해제되도록 보장합니다.
- **즉시 running 전이**: executor 자체는 per-task start 신호가 없어, 큐에서
  pop되는 순간 부모 프로세스가 `running`으로 기록합니다.

---

## 4. 요청 흐름 — 업로드 → 재생

1. **업로드** — `UploadCard` → `useCreateJob` → `POST /api/jobs` (FormData).
   백엔드가 파일을 `uploads/{id}/source.<ext>`에 저장하고 큐에 추가 후
   `{id, status:"queued"}`를 반환합니다.
2. **폴링** — `useJobs`가 1.5초 간격으로 `GET /api/jobs`를 호출합니다. 응답에
   있는 각 `JobDetail`에는 `has_video`/`has_tracks`/`has_result` 플래그가
   포함됩니다.
3. **추론** — 스케줄러가 해당 작업을 pop하면 `status = running`이 되고,
   `_run_inference`가 별도 프로세스에서 `TrackingApplication`을 실행하여
   `tracked.mp4`와 `tracked.json`을 생성합니다.
4. **완료** — 스케줄러 콜백이 `status = done`, `progress = 1.0`으로 갱신합니다.
   다음 폴링 주기에서 프런트엔드가 이를 감지하고 폴링을 중단합니다.
5. **재생** — 사용자가 작업을 선택하면 `JobDetail`이
   `GET /api/jobs/{id}/video`로 원본 영상을 가져와 `<video>`에 싣고,
   `useTracks`로 트랙 JSON을 받아 `TracksIndex`를 구축합니다.
   `TrackingViewer`는 `requestVideoFrameCallback`에서 현재 프레임 번호를
   계산(`currentTime * fps`, `fps = maxFrame / duration`)하여
   `byFrame.get(frame)`으로 가져온 박스를 `<canvas>`에 그립니다.

---

## 5. 동시성 모델

| 계층                  | 동시성 방식                                                          |
| --------------------- | -------------------------------------------------------------------- |
| FastAPI 요청 처리     | Uvicorn의 기본 비동기 이벤트 루프. 파일 저장은 `copyfileobj` 청크 단위 |
| 인메모리 저장소       | `threading.Lock`으로 모든 read/write 보호                            |
| 추론 스케줄러         | `threading.Lock`으로 큐와 running 상태 일관성 유지                   |
| 추론 실행             | 단일 워커 자식 프로세스. 작업마다 새 프로세스 (VRAM 격리)            |
| 프런트엔드 데이터     | TanStack Query — 키 기반 캐시, 조건부 폴링, 뮤테이션 후 무효화       |

---

## 6. 저장 모델

- **인메모리 JobStore** — 프로세스 수명 동안만 유지. 재시작 시 목록이
  사라지는 것은 의도된 설계입니다 (휘발성 작업 대기열).
- **디스크 레이아웃**
  ```
  backend/
  ├── uploads/{job_id}/source.<ext>        원본 영상
  └── output/{job_id}/
      ├── tracked.mp4                       오버레이 영상
      └── tracked.json                      프레임별 트랙
  ```
  작업이 `DELETE` 될 때 두 디렉터리 모두 `shutil.rmtree`로 정리됩니다.
- **영속성이 필요한 경우** — `JobStore` 자리에 SQLite/Redis 어댑터를 끼워
  넣을 수 있도록 인터페이스가 좁게 유지되어 있습니다 (`add`, `get`, `list`,
  `remove`, `update_status`).

---

## 7. 설정

- `backend/configs/default.yaml` — `tracker / deepsort / visualization /
  export / performance / roi` 섹션. CLI 인자로 override 가능.
- `ConfigManager` (utils/helpers.py) — YAML 로딩, dot-path get/set, 직렬화.
- `deep_sort_pytorch/configs/deep_sort.yaml` — DeepSORT 내부 하이퍼파라미터.

---

## 8. 관측성

- FastAPI 측 로깅은 `logging.basicConfig(level=INFO)` 포맷을 사용합니다.
- 작업 제출/완료/실패는 모두 `api.worker`/`api.jobs` 로거에 기록됩니다.
- `PerformanceMonitor`는 CLI 실행 시 FPS, 메모리, GPU 사용량을 주기적으로
  출력합니다.

---

## 9. 확장 지점

| 요구사항                         | 건드릴 위치                                                    |
| -------------------------------- | ------------------------------------------------------------- |
| 새 내보내기 포맷                 | `backend/data/exporter.py`에 `BaseExporter` 서브클래스 추가   |
| 새 시각화 모드                   | `visualization/visualizer.py`의 `AdvancedVisualizer`         |
| 클래스별 추적 정책               | `MultiClassTracker(class_configs=...)`                        |
| 작업 영속화                      | `JobStore`를 DB 구현체로 교체                                 |
| 다중 워커 / 분산 추론            | `InferenceScheduler`를 Celery/Redis 큐로 대체                 |
| 인증/권한                        | FastAPI 의존성(`Depends(...)`)으로 `jobs.py` 라우트에 주입    |
| UI 오버레이 커스터마이징         | `frontend/src/components/tracking-viewer.tsx`                 |
