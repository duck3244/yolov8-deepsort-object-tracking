# UML 다이어그램

YOLOv8 + DeepSORT 객체 추적 플랫폼의 주요 클래스 구조, 상태 머신, 시퀀스,
컴포넌트 관계를 Mermaid로 정리한 문서입니다. GitHub/IDE의 Mermaid 렌더러에서
바로 미리보기 가능합니다.

---

## 1. 백엔드 — 클래스 다이어그램 (API + 스케줄러)

```mermaid
classDiagram
    class JobStatus {
        <<enumeration>>
        queued
        running
        done
        error
    }

    class JobSummary {
        +str id
        +JobStatus status
        +str filename
        +datetime created_at
        +datetime updated_at
    }

    class JobDetail {
        +float progress
        +Optional~str~ error
        +bool has_video
        +bool has_tracks
        +bool has_result
    }

    class JobState {
        +str id
        +str filename
        +Path input_path
        +Path output_dir
        +JobStatus status
        +float progress
        +Optional~str~ error
        +datetime created_at
        +datetime updated_at
        +output_video_path() Path
        +output_tracks_path() Path
        +to_summary() JobSummary
        +to_detail() JobDetail
    }

    class JobStore {
        -Dict~str, JobState~ _jobs
        -Lock _lock
        +add(job)
        +get(id) Optional~JobState~
        +list() List~JobState~
        +remove(id) Optional~JobState~
        +update_status(id, status, progress, error)
    }

    class InferenceScheduler {
        -JobStore _store
        -Optional~ProcessPoolExecutor~ _executor
        -Deque _queue
        -Optional~str~ _running_job_id
        -Lock _lock
        +submit(job)
        +shutdown()
        -_ensure_executor()
        -_recycle_executor()
        -_schedule_next_locked()
        -_on_done(job_id, future)
    }

    class FastAPIApp {
        <<FastAPI>>
        +health()
        +create_job(file) CreateJobResponse
        +list_jobs() List~JobDetail~
        +get_job(id) JobDetail
        +get_job_video(id) FileResponse
        +get_job_tracks(id) FileResponse
        +get_job_result(id) FileResponse
        +delete_job(id) Response
    }

    JobSummary <|-- JobDetail
    JobStore "1" o--> "*" JobState : stores
    InferenceScheduler "1" --> "1" JobStore : updates
    FastAPIApp --> JobStore : depends
    FastAPIApp --> InferenceScheduler : depends
    JobState ..> JobDetail : to_detail()
    JobState ..> JobSummary : to_summary()
    JobState --> JobStatus
```

---

## 2. 백엔드 — 클래스 다이어그램 (추적 파이프라인)

```mermaid
classDiagram
    class TrackingApplication {
        +ConfigManager config
        +Logger logger
        +PerformanceMonitor performance_monitor
        +DeviceManager device_manager
        +ObjectTracker tracker
        +AdvancedVisualizer visualizer
        +analytics
        +ExportManager exporter
        +setup(args)
        +run(source, output_path, display, save_video)
    }

    class ObjectTracker {
        +YOLO model
        +DeepSort deepsort
        +str device
        +int img_size
        +float conf_thres
        +float iou_thres
        +detect(frame)
        +track(detections, frame)
        +detect_and_track(frame)
        +get_statistics()
        +reset_statistics()
    }

    class MultiClassTracker {
        +Dict class_configs
        +Dict class_trackers
        +detect_and_track(frame)
        -_init_class_trackers()
    }

    class BatchTracker {
        +Dict trackers
        +Dict results
        +add_source(source_id, path)
        +process_frame(source_id, frame)
    }

    class TrackingResult {
        +tracks
        +detections
        +frame_info
        +get_track_count()
        +get_detection_count()
        +to_dict()
    }

    class AdvancedVisualizer {
        +draw(frame, tracks, detections)
    }
    class TrackingVisualizer
    class StatisticsOverlay
    class ROIVisualizer
    class VideoWriter {
        +open(path)
        +write(frame)
        +close()
    }

    class BaseExporter {
        <<abstract>>
        +export(tracks_history)
    }
    class JSONExporter
    class CSVExporter
    class MOTExporter
    class XMLExporter
    class SQLiteExporter
    class PickleExporter
    class ExportManager {
        +Dict exporters
        +export_all(tracks_history, formats)
    }

    class TrackingMetrics
    class BehaviorAnalyzer
    class ROIAnalyzer
    class ReportGenerator

    class ConfigManager
    class Logger
    class PerformanceMonitor
    class DeviceManager
    class VideoUtils
    class ValidationUtils

    ObjectTracker <|-- MultiClassTracker
    BatchTracker "1" o--> "*" ObjectTracker
    TrackingApplication --> ObjectTracker
    TrackingApplication --> AdvancedVisualizer
    TrackingApplication --> ExportManager
    TrackingApplication --> ConfigManager
    TrackingApplication --> Logger
    TrackingApplication --> PerformanceMonitor
    TrackingApplication --> DeviceManager

    AdvancedVisualizer --> TrackingVisualizer
    AdvancedVisualizer --> StatisticsOverlay
    AdvancedVisualizer --> ROIVisualizer
    TrackingApplication ..> VideoWriter

    BaseExporter <|-- JSONExporter
    BaseExporter <|-- CSVExporter
    BaseExporter <|-- MOTExporter
    BaseExporter <|-- XMLExporter
    BaseExporter <|-- SQLiteExporter
    BaseExporter <|-- PickleExporter
    ExportManager "1" o--> "*" BaseExporter

    TrackingApplication ..> TrackingMetrics
    TrackingApplication ..> BehaviorAnalyzer
    TrackingApplication ..> ROIAnalyzer
    TrackingApplication ..> ReportGenerator

    ObjectTracker ..> TrackingResult : produces
```

---

## 3. 프런트엔드 — 컴포넌트 / 상태 다이어그램

```mermaid
classDiagram
    class App {
        +render()
    }
    class UploadCard
    class JobList
    class JobDetail
    class TrackingViewer {
        +canvasRef
        +videoRef
        -onFrame()
    }
    class ViewerSettings
    class StatusBadge
    class ThemeToggle

    class useSelection {
        <<zustand store>>
        +selectedJobId
        +setSelectedJobId()
    }
    class useTheme {
        <<zustand store · persisted>>
        +theme
        +setTheme()
    }
    class useViewer {
        <<zustand store · persisted>>
        +showBoxes
        +showLabels
        +minConfidence
    }

    class api {
        <<object>>
        +listJobs()
        +getJob(id)
        +createJob(file)
        +deleteJob(id)
        +videoUrl(id)
        +tracksUrl(id)
        +resultUrl(id)
    }
    class ApiError

    class useJobs {
        <<React Query hook>>
    }
    class useCreateJob {
        <<React Query mutation>>
    }
    class useDeleteJob {
        <<React Query mutation>>
    }
    class useTracks {
        <<React Query hook>>
    }

    class TracksIndex {
        +Map~number, FrameBox[]~ byFrame
        +int maxFrame
        +int minFrame
        +summary
        +metadata
    }
    class FrameBox {
        +int trackId
        +number[] bbox
        +int classId
        +number confidence
    }

    App --> UploadCard
    App --> JobList
    App --> JobDetail
    App --> ThemeToggle
    App --> useSelection

    JobList --> useJobs
    JobList --> useDeleteJob
    JobList --> StatusBadge
    UploadCard --> useCreateJob

    JobDetail --> useTracks
    JobDetail --> TrackingViewer
    JobDetail --> ViewerSettings
    TrackingViewer --> useViewer
    ViewerSettings --> useViewer
    ThemeToggle --> useTheme

    useJobs --> api
    useCreateJob --> api
    useDeleteJob --> api
    useTracks --> api
    api ..> ApiError : throws

    useTracks ..> TracksIndex : builds
    TracksIndex "1" o--> "*" FrameBox
```

---

## 4. 작업 상태 머신

```mermaid
stateDiagram-v2
    [*] --> queued : POST /api/jobs
    queued --> running : Scheduler dispatches
    running --> done : 추론 성공
    running --> error : 추론 예외
    done --> [*] : DELETE
    error --> [*] : DELETE
    queued --> [*] : DELETE
    note right of running
      ProcessPoolExecutor의 단일 워커.
      실행 중인 작업은 삭제 불가 (409).
    end note
```

---

## 5. 시퀀스 — 비디오 업로드부터 재생까지

```mermaid
sequenceDiagram
    autonumber
    participant U as 사용자(Browser)
    participant FE as Frontend (React)
    participant API as FastAPI
    participant S as InferenceScheduler
    participant W as Worker Process
    participant FS as 파일시스템

    U->>FE: 비디오 선택
    FE->>API: POST /api/jobs (multipart)
    API->>FS: uploads/{id}/source.mp4 저장
    API->>S: submit(JobState)
    S-->>API: {id, status:"queued"}
    API-->>FE: 201 Created

    loop 1.5s (활성 작업 있을 때만)
        FE->>API: GET /api/jobs
        API-->>FE: List~JobDetail~
    end

    S->>S: pop(queue), status=running
    S->>W: _run_inference(input, output)
    W->>W: TrackingApplication.run()
    W->>FS: output/{id}/tracked.mp4 + tracked.json
    W-->>S: Future 완료
    S->>S: status=done, progress=1.0, executor 재활용

    U->>FE: 작업 선택
    FE->>API: GET /api/jobs/{id}/video
    API->>FS: 원본 영상 스트리밍
    API-->>FE: video/mp4

    FE->>API: GET /api/jobs/{id}/tracks
    API->>FS: tracked.json 읽기
    API-->>FE: application/json

    FE->>FE: buildIndex(payload) → TracksIndex

    loop 비디오 재생 (requestVideoFrameCallback)
        FE->>FE: frame = currentTime * fps
        FE->>FE: boxes = byFrame.get(frame)
        FE->>FE: canvas에 박스/라벨 그리기
    end
```

---

## 6. 시퀀스 — 추론 내부

```mermaid
sequenceDiagram
    autonumber
    participant S as InferenceScheduler (메인 프로세스)
    participant E as ProcessPoolExecutor
    participant W as _run_inference (자식 프로세스)
    participant App as TrackingApplication
    participant OT as ObjectTracker
    participant Y as YOLOv8
    participant DS as DeepSort
    participant V as AdvancedVisualizer
    participant VW as VideoWriter
    participant EX as ExportManager

    S->>E: submit(_run_inference, args)
    E->>W: spawn/fork
    W->>App: TrackingApplication(None)
    App->>App: setup(args)
    App->>OT: ObjectTracker(weights, device)

    loop 각 비디오 프레임
        App->>OT: detect_and_track(frame)
        OT->>Y: detect(frame)
        Y-->>OT: detections
        OT->>DS: update(boxes, confs, classes, frame)
        DS-->>OT: tracks
        OT-->>App: (tracks, detections)
        App->>V: draw(frame, tracks, detections)
        V-->>App: annotated_frame
        App->>VW: write(annotated_frame)
    end

    App->>EX: export_all(history, ["json"])
    EX-->>App: 경로 딕셔너리
    W-->>E: 정상 리턴
    E-->>S: Future.done
    S->>S: _on_done() → status=done, executor 재활용
```

---

## 7. 배포 / 컴포넌트 다이어그램

```mermaid
flowchart LR
    subgraph Browser
        RC[React Client<br/>Vite 개발 서버 :5173]
    end

    subgraph Server[호스트]
        subgraph FastAPI[Uvicorn :8000]
            API[api/main.py<br/>jobs router]
            Store[(JobStore<br/>in-memory)]
            Sched[InferenceScheduler]
        end
        Worker["Worker Process<br/>(ProcessPoolExecutor)"]
        FS[(uploads/ · output/)]
    end

    subgraph Models[ML 런타임]
        YOLO[Ultralytics YOLOv8<br/>yolov8n.pt]
        DeepSort[DeepSORT PyTorch<br/>REID 체크포인트]
    end

    RC -- "/api/* (프록시)" --> API
    API --> Store
    API --> Sched
    Sched --> Worker
    Worker --> FS
    API --> FS
    Worker --> YOLO
    Worker --> DeepSort
```

---

## 8. 데이터 모델 — 트랙 JSON

```mermaid
classDiagram
    class TracksPayload {
        +Metadata metadata
        +Summary summary
        +Dict~str, List~TrackPoint~~ tracks
    }
    class Metadata {
        +int total_tracks
        +str source
        +str model
        +str export_time
        +any config
    }
    class Summary {
        +TrackStatistics track_statistics
        +DetectionStatistics detection_statistics
    }
    class TrackStatistics {
        +int count
        +float avg_length
        +int max_length
        +int min_length
    }
    class DetectionStatistics {
        +int total_detections
        +float avg_confidence
        +Dict~str, int~ class_distribution
    }
    class TrackPoint {
        +int frame_number
        +float frame_time
        +float[4] bbox
        +float[2] center
        +float area
        +float confidence
        +int class_id
    }

    TracksPayload --> Metadata
    TracksPayload --> Summary
    Summary --> TrackStatistics
    Summary --> DetectionStatistics
    TracksPayload "1" o--> "*" TrackPoint : tracks[id]
```
