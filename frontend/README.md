# Frontend — YOLOv8 + DeepSORT 추적 UI

추적 백엔드를 위한 React + Vite + TypeScript UI. 비디오를 업로드하고, 작업 상태를
폴링하며, `requestVideoFrameCallback`으로 구동되는 `<canvas>`를 통해 원본
비디오 위에 추적 박스를 오버레이합니다.

## 기술 스택

- React 18 + Vite 5 (Node 18.20 이상)
- TypeScript strict 모드
- TailwindCSS 3 + shadcn 스타일 프리미티브
- TanStack Query v5 (폴링 + 캐시)
- Zustand (선택, 테마, 뷰어 설정 관리 — `theme`과 `viewer`는 `localStorage`에 저장)
- 백엔드 OpenAPI 스키마에서 `openapi-typescript`로 타입 자동 생성

## 빠른 시작

```bash
# 1. 백엔드 실행 (별도 터미널, 저장소 루트에서)
cd backend
uvicorn api.main:app --reload --port 8000

# 2. 프런트엔드 설치 및 실행 (이 디렉토리에서)
npm install
npm run dev
```

개발 서버는 http://localhost:5173 에서 실행되며, `/api` 경로를
`http://localhost:8000`으로 프록시합니다 (`vite.config.ts` 참고). 브라우저에서
해당 주소로 접속하면 됩니다 — CORS 설정은 필요 없습니다.

## 스크립트

| 명령어              | 용도                                         |
| ------------------- | -------------------------------------------- |
| `npm run dev`       | HMR이 활성화된 Vite 개발 서버                |
| `npm run build`     | 타입 체크(`tsc -b`) 후 프로덕션 번들 생성    |
| `npm run preview`   | 프로덕션 번들을 로컬에서 서빙                |
| `npm run lint`      | ESLint 실행                                  |
| `npm run gen:api`   | 백엔드에서 `src/api/schema.d.ts` 재생성      |

`gen:api`는 `http://localhost:8000/openapi.json`을 호출하므로, 타입을 재생성할
때는 백엔드가 실행 중이어야 합니다.

## 디렉토리 구조

```
src/
├── api/
│   ├── client.ts       # fetch 래퍼 + ApiError, URL 빌더
│   ├── queries.ts      # useJobs / useCreateJob / useDeleteJob
│   ├── tracks.ts       # useTracks + 프레임별 인덱스 빌더
│   └── schema.d.ts     # 생성된 OpenAPI 타입
├── components/
│   ├── upload-card.tsx
│   ├── job-list.tsx
│   ├── job-detail.tsx
│   ├── tracking-viewer.tsx   # <video> + 오버레이 <canvas>
│   ├── viewer-settings.tsx   # 박스/라벨 토글 + 신뢰도 슬라이더
│   ├── theme-toggle.tsx
│   ├── status-badge.tsx
│   └── ui/                   # button, card, progress 프리미티브
├── lib/
│   ├── coco.ts               # COCO-80 클래스 라벨
│   └── utils.ts              # cn()
├── stores/
│   ├── selection.ts          # 현재 열려있는 작업
│   ├── theme.ts              # 라이트/다크, 영속화
│   └── viewer.ts             # 오버레이 설정, 영속화
├── App.tsx
└── main.tsx
```

## 오버레이 동작 방식

백엔드가 생성한 결과 `.mp4`는 H.264 baseline으로 모든 브라우저에서 재생
가능하지만, fragmented-MP4 호환성 문제를 피하기 위해 **원본** 업로드 비디오
위에 박스를 렌더링합니다. 각 비디오 프레임이 그려질 때마다:

1. `requestVideoFrameCallback`이 발동합니다 (지원하지 않는 환경에서는
   `requestAnimationFrame`으로 대체).
2. `loadedmetadata` 시점에 계산한 `fps`(= `tracks.maxFrame / video.duration`)를
   이용해 `video.currentTime * fps`로 프레임 번호를 추정합니다.
3. `TracksIndex.byFrame.get(frame)`으로 해당 프레임의 박스를 O(1)에 가져옵니다.
4. 신뢰도 슬라이더 값보다 낮은 박스는 그리지 않고, 라벨 토글이 꺼져 있으면
   라벨을 생략하며, 박스 토글이 꺼져 있으면 캔버스 전체를 지웁니다.

## 폴링 전략

`useJobs`는 **`queued` 또는 `running` 상태의 작업이 하나라도 있을 때만**
1.5초마다 목록 엔드포인트를 폴링합니다. 모든 작업이 `done`/`error`가 되면
폴링이 멈추고, 변경(생성/삭제)으로 캐시가 무효화되기 전까지 재개되지
않습니다. 행 단위 폴링은 없습니다 — 목록 엔드포인트가 완전한 `JobDetail`
객체를 반환하므로 한 번의 쿼리로 모든 정보를 얻을 수 있습니다.
