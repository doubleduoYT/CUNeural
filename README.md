# CUNeural

Casualties: Unknown용 화면 기반 강화학습 프로젝트입니다. Gymnasium 환경과 PyTorch/SB3 기반 MLP PPO, CNN PPO, CNN+LSTM RecurrentPPO 정책을 제공합니다. 실행에는 LLM API가 필요 없습니다.

[Windows 기본 훈련 5분 영상과 실제 PPO 체크포인트](https://github.com/doubleduoYT/CUNeural/actions/runs/47555751419/artifacts/15947129749)

## GitHub Actions에서 실행

스마트폰에서 GitHub 저장소의 **Actions → CUNeural training → Run workflow**를 엽니다.

| Mode | 실행 | 결과 |
| --- | --- | --- |
| `mock` | 별도 합성 환경에서 PPO 학습 및 랜덤 정책 비교 | 체크포인트, TensorBoard, HTML 대시보드, 평가 JSON |
| `calibrate` | 원본 ZIP을 받아 Wine/Xvfb에서 실행 | 초기 및 대기 후 화면, Xvfb 진단 로그 |
| `calibrate-windows` | Windows 호스트에서 실행 및 클릭 전후 화면 비교 | 캡처 두 장과 변경 픽셀 비율 |
| `vision-windows` | 같은 Vision 파이프라인을 Windows에서 실행 | 체크포인트, 재생 영상, 평가 |
| `vision` | 보정 프로필로 플레이 화면 진입 확인 후 PPO 학습 및 정책 재생 | 체크포인트, 재생 영상, 타임랩스, 인식한 이벤트 클립, 보고서 |

`steps`, `train_seconds`, `record_seconds`로 실행 범위를 지정합니다. 녹화 기본값은 300초입니다. PPO는 rollout 단위로 최적화하므로 실제 수집 스텝이 요청치보다 많을 수 있습니다. 실행 시간 상한은 환경 스텝 사이에 확인합니다. 학습이 완료된 같은 모델과 프로필의 `resume_run`을 제공하면 해당 Actions 실행의 `latest.zip`을 재개합니다. 체크포인트를 불러올 때 신뢰하는 실행만 선택하세요.

Windows의 `scenario=expedition`은 기본 훈련을 건너뛰고 새 탐사를 시작합니다. `resume_run`으로 기본 훈련 체크포인트가 있는 실행을 지정하면 해당 정책으로 탐사 한 번을 녹화합니다. `evaluation.json`에서 행동별 횟수, 오른쪽 입력 비율, 최장 연속 오른쪽 입력을 확인할 수 있습니다.

`scenario=exploration`은 좌우 이동과 좌우 점프가 대칭인 행동 공간으로 실제 탐사에서 PPO를 학습합니다. 화면의 안정된 지형 특징을 추적해 처음 방문한 카메라 구역에 보상을 주고, 이동 입력이 계속되지만 카메라가 수평으로 움직이지 않으면 비용을 적용합니다. 녹화 전 게임을 새로 실행합니다. 카메라 구역 수는 화면에서 추정한 값으로, 게임의 실제 이동 거리나 지도 좌표와 단위가 다릅니다. 이 모드에서 `resume_run`은 같은 탐색 프로필로 학습한 체크포인트에만 사용합니다.

**Settings → Secrets and variables → Actions**에서 설정합니다.

| Secret | 값 |
| --- | --- |
| `CU_GAME_URL` 또는 `GAME_DRIVE_ID` | 기존 Drive URL Secret을 재사용하거나 원본 ZIP의 Drive 파일 ID를 지정합니다. |
| `DRIVE_SERVICE_ACCOUNT_JSON` | 비공개 파일을 내려받을 때만 필요합니다. 해당 서비스 계정에 파일 읽기 권한을 부여합니다. |
| `GAME_SHA256` | 다른 빌드를 쓸 때 등록합니다. 기본 해시는 검증한 v1.0.1 ZIP의 값입니다. |
| `GAME_EXE`, `GAME_WINDOW` | 다른 빌드에서 실행 파일 경로나 창 제목이 달라질 때 등록합니다. |
| `PROFILE_DRIVE_ID`, `PROFILE_SHA256` | 다른 빌드나 보정 프로필을 사용할 때 지정합니다. 검증한 v1.0.1 ZIP의 `vision-windows`는 내장 기본 훈련 프로필을 사용할 수 있습니다. |

ZIP은 임시 작업 공간에 저장하고 해시 및 압축 항목 CRC를 확인한 후 풀립니다. 게임 및 보정 ZIP, 자격 증명, 원본 바이너리는 Artifacts 업로드 경로에서 제외됩니다.

## 보정 프로필

`configs/vision.example.json`을 `vision.json`으로 복사하고 해상도, 조작키, 템플릿을 확인합니다. 예제 조작키는 보정용 자리표시자입니다. 녹화에서 나온 캡처를 사용해 재현 가능한 고정 HUD 조각을 `playing`에, 사망 전용 UI 조각을 `death`에 지정합니다. 아래처럼 템플릿 이미지 필드와 검색 범위를 넣습니다.

```json
"playing": {"file":"templates/playing.png","region":[0,0,220,160],"threshold":0.92}
```

`region`은 캡처 내부의 `[left, top, width, height]`입니다. 템플릿 위치는 프로필과 같은 폴더를 기준으로 합니다. `reset_routes`에는 인식 이벤트와 해당 화면에서 실행할 키/마우스 순서를 추가합니다. 포인터 좌표는 각 축 0~1 범위이며 `click` 값은 `left`, `middle`, `right`입니다. 정책 행동은 `actions`에서 선택하며 각 행동에 여러 키를 지정할 수 있습니다. 템플릿과 설정을 ZIP 루트에 담아 보관합니다. `preflight`가 플레이를 확인하지 못하면 PPO는 시작되지 않습니다.

Vision의 관측은 회색 프레임 스택입니다. 선택적 `goal` 템플릿으로 목표 이벤트를 지정할 수 있습니다. 인벤토리와 의료 상태, 이동 거리, 레이어, 사망 원인은 구조화된 Vision 관측에서 아직 확보되지 않았습니다. 실게임에서는 외부 스텝 사이에도 시간과 월드가 진행되며, 플레이 상태에서 시간 제한에 도달하면 현재 월드가 이어집니다. Native Mode는 허가된 인터페이스가 확인될 때까지 보류합니다.

## 직접 실행
\n[Windows PC에서 장시간 탐사 학습](docs/windows-local.md)

Python 3.11 이상이 필요합니다. 아래 명령은 CPU 기준입니다.

```bash
bash scripts/install.sh
.venv/bin/python -m pytest -q
.venv/bin/python -m cuneural.cli train --config configs/mock.json --out runs/mock --model cnn --steps 4096
.venv/bin/python -m cuneural.cli evaluate --config configs/mock.json --out runs/mock --model cnn --checkpoint runs/mock/latest.zip --episodes 20
.venv/bin/python scripts/report.py runs/mock
.venv/bin/tensorboard --logdir runs/mock/tb
```

가속 PyTorch가 설치된 환경에서는 `--device cuda`를 지정할 수 있습니다. MLP와 CNN PPO는 `requirements-onnx.txt` 설치 후 `scripts/export_onnx.py`로 내보낼 수 있습니다. 내보내기 도구는 동일한 입력에서 ONNX Runtime과 PyTorch 정책 확률을 비교합니다.

[실행 검증 기록](docs/verification.md)
