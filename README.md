# YOLOv8-DeepSORT 객체 추적 시스템

<div align="center">

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![FastAPI](https://img.shields.io/badge/FastAPI-0.110+-009688.svg)
![React](https://img.shields.io/badge/React-18-61DAFB.svg)
![TypeScript](https://img.shields.io/badge/TypeScript-5-3178C6.svg)
![YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics-orange.svg)
![License](https://img.shields.io/badge/License-AGPL--3.0-yellow.svg)

**YOLOv8 + DeepSORT 기반의 풀스택 비디오 객체 추적 플랫폼**

</div>

![데모 스크린샷](demo.png)

---

## 개요

이 프로젝트는 YOLOv8 검출과 DeepSORT 추적을 하나의 웹 애플리케이션으로 묶은
풀스택 시스템입니다. 사용자는 브라우저에서 비디오를 업로드하고, 백엔드는
이를 큐에 넣어 GPU에서 한 건씩 처리한 뒤, 결과 트랙과 오버레이 영상을
프런트엔드에 돌려줍니다. 추가로 CLI 단독 실행 모드와 배치/분석 파이프라인도
그대로 유지됩니다.

## 아키텍처

```
┌──────────────────────┐   업로드 / 상태 폴링   ┌─────────────────────────┐
│  frontend (React)    │  ────────────────────► │  backend (FastAPI)      │
│  Vite · TypeScript   │  ◄──────────────────── │  /api/jobs, /tracks     │
│  Canvas 오버레이     │   트랙 JSON / 결과 MP4 │                         │
└──────────────────────┘                        │  InferenceScheduler     │
                                                │  ProcessPoolExecutor(1) │
                                                │       │                 │
                                                │       ▼                 │
                                                │  YOLOv8 + DeepSORT      │
                                                │  (core / visualization) │
                                                └─────────────────────────┘
```

- **frontend/** — React 18 + Vite + TypeScript UI. 업로드, 작업 목록,
  `<video>` 위에 박스를 그리는 캔버스 뷰어. 자세한 내용은
  [`frontend/README.md`](frontend/README.md).
- **backend/** — FastAPI 기반 HTTP API와 추적 파이프라인(core, visualization,
  analysis, data). 자세한 내용은 [`backend/README.md`](backend/README.md).

## 빠른 시작

두 개의 터미널이 필요합니다.

### 1. 백엔드

```bash
cd backend
pip install -r requirements.txt

# DeepSORT 가중치 다운로드 후 deep_sort_pytorch/ 에 압축 해제
# https://drive.google.com/drive/folders/1kna8eWGrSfzaR6DtNJ8_GchGgPMv3VC8

uvicorn api.main:app --reload --port 8000
```

API 문서: http://localhost:8000/docs

### 2. 프런트엔드

```bash
cd frontend
npm install
npm run dev
```

브라우저에서 http://localhost:5173 을 엽니다. Vite가 `/api` 요청을
백엔드로 프록시하므로 별도의 CORS 설정은 필요 없습니다.

## 주요 기능

- **비디오 업로드 및 작업 관리** — `mp4`, `avi`, `mov`, `mkv`, `webm` 지원.
  작업은 큐잉되어 GPU VRAM을 격리한 상태로 하나씩 실행됩니다.
- **실시간 진행률** — 프런트엔드가 작업 상태를 폴링(진행 중일 때만 1.5초
  간격)하여 `queued / running / done / error`를 표시합니다.
- **캔버스 오버레이** — 원본 영상 위에 추적 박스, 라벨, 신뢰도를 그리며,
  `requestVideoFrameCallback`으로 프레임에 동기화됩니다.
- **결과 다운로드** — 트랙 JSON과 오버레이 MP4를 바로 내려받을 수 있습니다.
- **독립 CLI 모드** — API 없이도 `backend/main.py`로 배치/실시간 추적 가능.
- **분석/내보내기** — 행동 분석, ROI 분석, JSON/CSV/MOT/XML/SQLite/Pickle
  다중 포맷 내보내기 지원.

## 저장소 구조

```
yolov8-deepsort-object-tracking/
├── backend/              # FastAPI + YOLOv8 + DeepSORT 파이프라인
│   ├── api/              # HTTP 레이어 (jobs, worker, schemas)
│   ├── core/             # 검출 및 추적 래퍼
│   ├── visualization/    # 오버레이 / 비디오 writer
│   ├── analysis/         # 지표, 행동, ROI, 리포트
│   ├── data/             # 다중 포맷 exporter
│   ├── utils/            # 설정, 로깅, 장치 관리
│   ├── deep_sort_pytorch/
│   ├── configs/default.yaml
│   ├── tests/
│   ├── main.py           # CLI 엔트리포인트
│   ├── demo.py
│   └── requirements.txt
├── frontend/             # React + Vite + TypeScript UI
│   ├── src/
│   │   ├── api/          # fetch client, React Query 훅
│   │   ├── components/   # upload-card, job-list, tracking-viewer, ...
│   │   ├── stores/       # zustand (선택, 테마, 뷰어)
│   │   └── lib/
│   ├── package.json
│   └── vite.config.ts
├── demo.png
├── LICENSE
└── README.md
```

## 시스템 요구사항

- **Python** 3.8 이상 (백엔드)
- **Node** 18.20 이상 (프런트엔드)
- **GPU** CUDA 호환 (선택 — CPU로도 동작하지만 느립니다)
- **RAM** 최소 4GB, 8GB 권장

## 라이선스

AGPL-3.0. 자세한 내용은 [LICENSE](LICENSE)를 참고하세요.
