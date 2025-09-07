# 🎯 YOLOv8-DeepSORT 객체 추적 시스템

<div align="center">

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics-orange.svg)
![DeepSORT](https://img.shields.io/badge/DeepSORT-추적-green.svg)
![OpenCV](https://img.shields.io/badge/OpenCV-4.5+-red.svg)
![License](https://img.shields.io/badge/License-AGPL--3.0-yellow.svg)

**YOLOv8 객체 감지와 DeepSORT 알고리즘을 결합한 실시간 다중 객체 추적 시스템**

[🚀 빠른 시작](#-빠른-시작) • [📖 문서](#-문서) • [🎨 기능](#-기능) • [💡 예제](#-예제) • [🤝 기여하기](#-기여하기)

</div>

---

## 🌟 개요

이 프로젝트는 최신 **YOLOv8** 객체 감지와 **DeepSORT** 추적 알고리즘을 결합한 포괄적인 실시간 다중 객체 추적 시스템을 제공합니다. 모듈식 아키텍처로 구축되어 고급 시각화, 분석 및 데이터 내보내기 기능을 연구 및 상용 환경에서 사용할 수 있습니다.

### ✨ 주요 특징

- 🔥 **최신 YOLOv8 모델** - YOLOv7 대비 향상된 정확도와 속도
- 🎯 **고급 DeepSORT** - ID 지속성을 가진 안정적인 다중 객체 추적
- 🎨 **5가지 시각화 모드** - 최소한에서 상세 분석 보기까지
- 📊 **포괄적인 분석** - 행동 분석, ROI 추적, 성능 지표
- 💾 **다중 형식 내보내기** - JSON, CSV, MOT, XML, SQLite, Pickle 지원
- ⚡ **실시간 처리** - GPU 가속을 통한 웹캠 및 비디오 파일 지원
- 🏗️ **모듈식 설계** - 특정 요구사항에 맞게 쉽게 확장 및 커스터마이징 가능


```bash
# 웹캠 추적
python main.py --source 0

# 비디오 파일 추적  
python main.py --source your_video.mp4

# 출력 비디오 및 리포트와 함께
python main.py --source your_video.mp4 --save-video --generate-reports
```

**완료! 🎉 이제 실시간으로 객체를 추적하고 있습니다.**

## 🛠️ 설치

### 시스템 요구사항

- **Python**: 3.7 이상
- **OS**: Windows, macOS, Linux
- **GPU**: CUDA 호환 GPU 권장 (선택사항)
- **메모리**: 최소 4GB RAM, 8GB 권장

```bash
# 1. Python 의존성 설치
pip install -r requirements.txt

# 2. DeepSORT 파일 다운로드
# 방문: https://drive.google.com/drive/folders/1kna8eWGrSfzaR6DtNJ8_GchGgPMv3VC8
# deep_sort_pytorch/ 폴더에 압축 해제

# 3. YOLOv8 가중치 다운로드 (첫 실행 시 자동)
python -c "from ultralytics import YOLO; YOLO('yolov8n.pt')"
```

## 🎨 기능

### 🎯 객체 감지 및 추적
- **YOLOv8 통합** - 모든 YOLOv8 모델 지원 (n, s, m, l, x)
- **DeepSORT 추적** - 재식별을 통한 강력한 다중 객체 추적
- **실시간 처리** - 라이브 비디오 스트림에 최적화
- **배치 처리** - 여러 비디오를 동시에 처리

### 🎨 고급 시각화
- **다중 모드**: 표준, 최소한, 상세, 히트맵, 궤적 전용
- **동적 궤적**: 페이드 효과가 있는 객체 이동 경로
- **ROI 시각화**: 관심 영역 정의 및 모니터링
- **실시간 통계**: FPS, 객체 수, 성능 지표
- **대화형 제어**: 모드 전환을 위한 키보드 단축키

### 📊 분석 및 인사이트
- **성능 지표**: 추적 길이, 지속 시간, 감지 정확도
- **행동 분석**: 속도, 방향 변화, 이동 패턴
- **상호작용 감지**: 객체 근접성 및 충돌 분석
- **ROI 분석**: 진입/퇴장 패턴, 체류 시간 분석
- **자동 리포트**: 시각화를 포함한 HTML, PDF 리포트

### 💾 데이터 내보내기 및 통합
- **다중 형식**: JSON, CSV, MOT Challenge, XML, SQLite, Pickle
- **MOT 호환성**: 추적 평가를 위한 표준 형식
- **메타데이터 지원**: 구성, 모델 정보, 타임스탬프
- **API 준비**: 외부 시스템과의 쉬운 통합

## 💡 예제

### 기본 사용법

```python
from core.tracker import ObjectTracker
from visualization.visualizer import AdvancedVisualizer

# 추적기 초기화
tracker = ObjectTracker(weights='yolov8n.pt', device='0')
visualizer = AdvancedVisualizer()

# 프레임 처리
tracks, detections = tracker.detect_and_track(frame)
result_frame = visualizer.draw(frame, tracks, detections)
```

### 고급 구성

```python
# 사용자 정의 설정으로 다중 클래스 추적
from core.tracker import MultiClassTracker

class_configs = {
    0: {'conf_thres': 0.5, 'max_age': 50},  # 사람
    2: {'conf_thres': 0.7, 'max_age': 30}   # 자동차
}

tracker = MultiClassTracker(
    class_configs=class_configs,
    weights='yolov8m.pt',
    device='cuda:0'
)
```

### ROI 분석

```python
from analysis.analytics import ROIAnalyzer

# 관심 영역 정의
roi_definitions = {
    "entrance": [(100, 100), (300, 100), (300, 200), (100, 200)],
    "exit": [(500, 300), (700, 300), (700, 400), (500, 400)]
}

roi_analyzer = ROIAnalyzer(roi_definitions)
roi_results = roi_analyzer.analyze_tracks_in_rois(tracks_history)
```

```python
from data.exporter import ExportManager

# 다중 형식으로 내보내기
exporter = ExportManager("output/tracking_data")
exported_files = exporter.export_all(
    tracks_history, 
    formats=['json', 'csv', 'mot']
)
```

```bash
# 빠른 처리
python main.py --source video.mp4 \
    --weights yolov8n.pt \
    --img-size 416 \
    --conf-thres 0.6 \
    --viz-mode minimal
```

<details>
<summary>🎯 정확도 최적화</summary>

```bash
# 높은 정확도
python main.py --source video.mp4 \
    --weights yolov8x.pt \
    --img-size 1280 \
    --conf-thres 0.3 \
    --viz-mode detailed
```

</details>

## 🎛️ 사용법

### 명령줄 인터페이스

```bash
# 기본 추적
python main.py --source SOURCE

# 고급 옵션
python main.py \
    --source video.mp4 \
    --weights yolov8m.pt \
    --img-size 1280 \
    --conf-thres 0.4 \
    --iou-thres 0.5 \
    --save-video \
    --output tracked_output.mp4 \
    --viz-mode detailed \
    --generate-reports

# 배치 처리
python main.py --batch video1.mp4 video2.mp4 --output-dir results/

# 구성 파일
python main.py --source video.mp4 --config configs/high_accuracy.yaml
```

### 사용 가능한 인수

<details>
<summary>📋 전체 인수 목록</summary>

| 인수 | 설명 | 기본값 |
|------|------|--------|
| `--source` | 비디오 소스 (파일/카메라) | 필수 |
| `--weights` | YOLOv8 모델 경로 | `yolov8n.pt` |
| `--device` | 컴퓨팅 장치 | `auto` |
| `--img-size` | 입력 이미지 크기 | `640` |
| `--conf-thres` | 신뢰도 임계값 | `0.4` |
| `--iou-thres` | IoU 임계값 | `0.5` |
| `--save-video` | 출력 비디오 저장 | `False` |
| `--output` | 출력 경로 | `output.mp4` |
| `--viz-mode` | 시각화 모드 | `standard` |
| `--generate-reports` | 분석 리포트 생성 | `False` |
| `--config` | 구성 파일 | `None` |
| `--batch` | 다중 소스 | `None` |

</details>

### 대화형 제어

디스플레이가 활성화된 상태로 실행할 때:

| 키 | 동작 |
|----|------|
| `q` | 애플리케이션 종료 |
| `p` | 성능 통계 출력 |
| `s` | 스크린샷 저장 |
| `m` | 시각화 모드 순환 |
| `r` | ROI 표시 토글 |
| `Space` | 일시정지/재개 |

## 🏗️ 프로젝트 구조

```
YOLOv8-DeepSORT-Object-Tracking/
├── 📁 core/                    # 핵심 추적 모듈
│   └── tracker.py             # 주요 추적 클래스
├── 📁 visualization/           # 시각화 구성 요소  
│   └── visualizer.py          # 고급 시각화
├── 📁 analysis/               # 분석 및 지표
│   └── analytics.py           # 행동 분석, 리포트
├── 📁 data/                   # 데이터 처리
│   └── exporter.py            # 다중 형식 내보내기
├── 📁 utils/                  # 유틸리티 및 헬퍼
│   └── helpers.py             # 구성, 로깅 등
├── 📁 configs/                # 구성 파일
├── 📁 examples/               # 사용 예제
├── 📁 tests/                  # 단위 테스트
├── main.py                    # 메인 애플리케이션
├── demo.py                    # 빠른 데모 스크립트
├── setup.py                   # 설치 스크립트
└── requirements.txt           # 의존성
```

### 구성 파일 사용

```bash
python main.py --source video.mp4 --config config.yaml
```

### 개발 설정

```bash
# 개발 의존성 설치
pip install -r requirements-dev.txt

# pre-commit 훅 설치
pre-commit install

# 테스트 실행
pytest tests/
```