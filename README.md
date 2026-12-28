# auto-cut-editor

오버워치 녹화본을 로컬에서 분석해 캡컷 1차 편집을 만들고, 검토 화면에서 컷·자막 판정을 저장하는 도구입니다.

## 실행

macOS, Python 3.10 이상, FFmpeg와 Xcode Command Line Tools가 필요합니다.

```bash
python3 main.py setup
python3 main.py analyze --video '/path/to/recording.mp4'
python3 -m unittest discover -s tests
```

검토 결과가 준비되면 `python3 main.py review --extra-results <결과 폴더>`로 로컬 검토 화면을 엽니다. 자동 컷과 자막 기능에는 각 기능에 필요한 로컬 분석 결과, 사용자 학습 자료, Whisper 모델 파일이 있어야 합니다. 작업 폴더의 `output/`과 `.build/`는 Git에서 제외합니다.

### 검토 판정으로 교체 기준 보정

```bash
python3 feedback_exchange.py calibrate --root output --output output/style-validation/1113-feedback-exchange
python3 feedback_exchange.py validate --root output --output output/style-validation/1113-feedback-exchange
```

`calibrate`는 1023·0915 검토 화면에서 저장한 판정만 읽어 추가 폭, 경계 연결 조건, 점수 차를 비교합니다. 각 판정에 대한 점수 계산은 다른 영상의 피드백으로 학습하고, 미판정 시간은 설정 선택 점수에 넣지 않습니다. `validate`는 그 설정으로 고정 길이 컷을 만든 다음 1113의 수동 편집과 비교합니다. `comparison.json`에 기존 누락의 단계별 원인과 실제 추가·제외 시각이 담깁니다.

### 기존 컷과 떨어진 독립 장면 후보

```bash
python3 independent_scenes.py calibrate --root output --output output/style-validation/1113-independent-scenes
python3 independent_scenes.py validate --root output --output output/style-validation/1113-independent-scenes
python3 independent_scenes.py validate --experimental --root output --output output/style-validation/1113-independent-scenes
```

독립 후보는 기존 컷 경계와 최소 2초 떨어진 미사용 경기 구간에서 찾습니다. 1023·0915의 저장 판정으로 후보 길이, 점수 배합, 교체 기준을 비교하고, 영상별 판정 일치도가 모두 유지되는 설정은 자동 교체에 적용할 수 있습니다. 그런 설정이 없으면 후보는 검토용으로 보존합니다. `--experimental`은 두 영상의 합산 판정 점수가 가장 높은 설정을 별도 컷으로 평가합니다. 1113의 수동 편집은 컷을 만든 뒤 비교할 때만 읽습니다.

`independent-model.json`에 후보 점수의 학습 가중치, 교차 평가 결과와 선택한 기준이 저장됩니다. `comparison.json`과 `experiment/comparison.json`에서 기존 누락의 후보 포함 분량, 실제 교체 시각, 캡컷과의 겹침을 확인할 수 있습니다.

### 추가 원본에서 교전처럼 보이는 미사용 장면 검토

`hard_negative_review.py`는 원본과 캡컷 초안, 원본 경기 분석을 읽습니다. 실제로 여러 번 컷을 남긴 승리·무승부 경기에서 첫 수동 컷부터 마지막 수동 컷 사이만 검색합니다. 캡컷에 쓰이지 않은 8~25초 범위 중 교전 움직임이나 거점 진행 신호가 있는 구간을 우선 검토에 올립니다. 검토 화면에서 저장한 판정이 학습 입력이 됩니다.

각 새 프로젝트의 `training-source.json`을 `independent_scenes.py calibrate --extra-training <파일>`로 넘길 수 있습니다. 여러 영상이면 이 인수를 반복합니다. 각 영상에 저장 판정이 있어야 하며, 영상 단위로 제외해 교체 기준을 비교합니다. 다른 출력 폴더에서 `validate`를 실행하면 학습과 분리한 1113에서 이전 37분 31초 컷과 비교할 수 있습니다.
