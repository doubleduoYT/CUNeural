# Windows PC에서 장시간 탐사 학습

원본 C:U v1.0.1의 Windows x64 실행 파일과 Python 3.11 64비트가 필요합니다. 배포 ZIP을 전부 압축 해제한 다음 `Start-CUNeural.cmd`를 더블클릭하고 `CasualtiesUnknown.exe`를 선택하세요. 실행기가 필요한 Python 패키지를 설치하고 8시간 학습을 시작합니다. 다음 실행에서는 저장된 게임 경로와 체크포인트를 사용합니다.

실행 시간이나 경로를 직접 지정하려면 배포 폴더에서 PowerShell을 열고 아래 명령을 사용합니다. 게임 경로는 PC에 맞게 바꾸세요.

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\setup_windows.ps1
.\.venv\Scripts\python.exe -m scripts.train_local --game-exe "C:\Games\Casualties Unknown\CasualtiesUnknown.exe" --checkpoint .\starter\latest.zip --hours 8
```

기본값은 CPU, 8시간, 구간당 1,024스텝, 256스텝마다 덮어쓰는 체크포인트입니다. 배포 ZIP의 시작 모델은 실제 탐사에서 512스텝을 학습한 CNN PPO입니다. 각 구간은 게임을 새로 실행하고 튜토리얼을 건너뛴 탐사로 시작합니다. 화면 인식이 일정 시간 끊기면 현재까지 완료된 업데이트를 저장하고 다음 탐사를 시작합니다. 게임 프로세스가 오류로 종료되면 마지막 저장본에서 재시도합니다. 진행이 없는 시도가 두 번 이어지면 학습을 멈추고 원인을 콘솔에 남깁니다.

게임은 1024×768 기본 보정과 활성 게임 창을 사용합니다. 학습 중에는 게임 창을 활성 상태로 유지하고 화면 잠금이나 절전을 피하세요. 화면을 인식하지 못하면 게임을 기본 모니터에서 1024×768 전체화면으로 맞춰 주세요. 자동 입력이 필요한 모드이므로 같은 PC에서 동시에 다른 작업을 하기는 어렵습니다. 게임이 이미 열려 있으면 닫고 시작하세요.

Windows 계정에 C:U 데이터가 이미 있다면 별도 Windows 계정에서 학습할 수 있습니다. 더블클릭 실행에서 기존 계정의 백업을 허용하라는 창이 표시되면 내용을 확인하고 결정할 수 있습니다. 명령줄에서 기존 계정을 사용하려면 처음 실행에만 `--allow-existing-profile`을 추가하세요. 실행기가 해당 계정의 C:U LocalLow 폴더와 게임 설정 레지스트리를 출력 폴더에 백업한 뒤 같은 게임 프로필에서 새 탐사를 시작합니다. 기존 탐사 저장 상태는 게임의 새 탐사 처리에 따라 달라질 수 있습니다.

중단하려면 PowerShell에서 Ctrl+C를 누르세요. 출력 폴더의 마지막 체크포인트가 남습니다. 재개할 때는 같은 `--out` 폴더를 사용하고 첫 실행의 `--checkpoint`는 생략할 수 있습니다. `--hours`는 실행을 시작할 때마다 새로 적용됩니다. 짧게 확인할 때는 `--max-steps 64 --chunk-steps 64`를 붙일 수 있습니다. 스텝 옵션은 64의 배수입니다.

- `runs/local-exploration/latest.zip`와 `latest.json`은 재개에 필요한 모델과 보정 정보입니다.
- `training.jsonl`은 실시간 학습 로그이고, `sessions.jsonl`은 구간별 재개 및 저장 스텝, 소요 시간과 종료 사유를 기록합니다.
- `tb/`은 TensorBoard 로그입니다. `.\.venv\Scripts\tensorboard.exe --logdir runs/local-exploration/tb`로 볼 수 있습니다.

GitHub에서 소스만 내려받은 경우 기존 학습 아티팩트의 `latest.zip`와 `latest.json`을 같은 폴더에 추출하고, 해당 ZIP을 `--checkpoint`에 전달합니다. [Stage 1 실제 게임 체크포인트](https://github.com/doubleduoYT/CUNeural/actions/runs/47601499644/artifacts/15967512818)

게임 위치를 바꾸려면 `powershell -NoProfile -STA -ExecutionPolicy Bypass -File .\scripts\start_windows.ps1 -ChooseGame`을 실행하세요.

## 1,920스텝 모델로 별도 학습

기존 LongRun 패키지에는 Windows 실제 탐사 여섯 구간을 거쳐 저장된 `starter/1920/latest.zip`과 `latest.json`도 들어 있습니다. 기본 실행은 두 번의 탐사 평가에서 좌우 입력이 더 고르게 나온 512스텝 모델을 사용합니다. 1,920스텝 모델을 선택하려면 별도 출력 폴더로 실행하세요. `-ChooseGame`으로 게임을 선택합니다.

```powershell
powershell -NoProfile -STA -ExecutionPolicy Bypass -File .\scripts\start_windows.ps1 -ChooseGame -Checkpoint .\starter\1920\latest.zip -Out runs/local-exploration-1920
```

1,920스텝 실험을 재개할 때는 같은 `-Out runs/local-exploration-1920`을 사용합니다. [실제 장시간 학습과 모델 비교](verification.md)

## PPO 업데이트 폭을 줄인 실험 설정

`configs/ppo-conservative.json`에서 학습률과 목표 KL을 조절할 수 있습니다. 이 파일은 PPO 훈련에만 적용됩니다. 게임 보정 파일과 행동, 관측, 보상은 같은 프로필을 사용합니다. 아래 명령은 기본 학습과 별도 출력 폴더에서 시작합니다.

```powershell
powershell -NoProfile -STA -ExecutionPolicy Bypass -File .\scripts\start_windows.ps1 -ChooseGame -PpoOverrides .\configs\ppo-conservative.json -Out runs/local-exploration-conservative
```

같은 출력 폴더에서 재개하면 체크포인트에 저장된 PPO 설정을 사용합니다. `-PpoOverrides`를 다시 전달하면 해당 설정으로 덮어씁니다.


PPO 비교용 패키지에는 낮은 학습률로 1,920스텝까지 학습한 모델이 `starter/1920-conservative/latest.zip`에 있습니다. 아래 명령은 이 모델에서 재개합니다.

```powershell
powershell -NoProfile -STA -ExecutionPolicy Bypass -File .\scripts\start_windows.ps1 -ChooseGame -Checkpoint .\starter\1920-conservative\latest.zip -Out runs/local-exploration-conservative-1920
```

## 화면 효과가 카메라 이동을 가릴 때 보상을 보류하는 모델

보상 보정 패키지에는 기존 512스텝 모델과 `starter/red-guard/latest.zip` 모델이 들어 있습니다. 초기 Reward Guard ZIP은 896스텝을, 새 Guard Soak ZIP은 2,432스텝을 포함합니다. 보정 모델을 선택하려면 아래처럼 별도 출력 폴더로 실행합니다. 실행기는 체크포인트의 프로필을 확인해 붉은 화면에서 카메라 보상을 보류하는 설정을 자동으로 이어갑니다.

```powershell
powershell -NoProfile -STA -ExecutionPolicy Bypass -File .\scripts\start_windows.ps1 -ChooseGame -Checkpoint .\starter\red-guard\latest.zip -Out runs/local-exploration-red-guard
```

더블클릭 기본 실행은 512스텝 모델을 사용합니다. 두 모델은 서로 다른 출력 폴더를 사용해야 합니다. [보상 보정과 검증 기록](verification.md)
