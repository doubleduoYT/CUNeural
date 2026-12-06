# Windows PC에서 장시간 탐사 학습

원본 C:U v1.0.1의 Windows x64 실행 파일과 Python 3.11 64비트가 필요합니다. 배포 ZIP의 루트에서 PowerShell을 열고 아래 명령을 실행하세요. 게임 실행 파일 경로는 PC에 압축을 푼 위치에 맞춰 바꿉니다.

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\setup_windows.ps1
.\.venv\Scripts\python.exe -m scripts.train_local --game-exe "C:\Games\Casualties Unknown\CasualtiesUnknown.exe" --checkpoint .\starter\latest.zip --hours 8
```

기본값은 CPU, 8시간, 구간당 1,024스텝, 256스텝마다 덮어쓰는 체크포인트입니다. 배포 ZIP의 시작 모델은 실제 탐사에서 512스텝을 학습한 CNN PPO입니다. 각 구간은 게임을 새로 실행하고 튜토리얼을 건너뛴 탐사로 시작합니다. 화면 인식이 일정 시간 끊기면 현재까지 완료된 업데이트를 저장하고 다음 탐사를 시작합니다.

게임은 1024×768 기본 보정과 활성 게임 창을 사용합니다. 학습 중에는 게임 창을 활성 상태로 유지하고 화면 잠금이나 절전을 피하세요. 화면을 인식하지 못하면 게임을 기본 모니터에서 1024×768 전체화면으로 맞춰 주세요. 자동 입력이 필요한 모드이므로 같은 PC에서 동시에 다른 작업을 하기는 어렵습니다. 게임이 이미 열려 있으면 닫고 시작하세요.

Windows 계정에 C:U 데이터가 이미 있다면 별도 Windows 계정에서 학습할 수 있습니다. 기존 계정을 사용하려면 처음 실행에만 `--allow-existing-profile`을 추가하세요. 실행기가 해당 계정의 C:U LocalLow 폴더와 게임 설정 레지스트리를 출력 폴더에 백업한 뒤 같은 게임 프로필에서 새 탐사를 시작합니다. 기존 탐사 저장 상태는 게임의 새 탐사 처리에 따라 달라질 수 있습니다.

중단하려면 PowerShell에서 Ctrl+C를 누르세요. 출력 폴더의 마지막 체크포인트가 남습니다. 재개할 때는 같은 `--out` 폴더를 사용하고 첫 실행의 `--checkpoint`는 생략할 수 있습니다. `--hours`는 실행을 시작할 때마다 새로 적용됩니다. 짧게 확인할 때는 `--max-steps 64 --chunk-steps 64`를 붙일 수 있습니다. 스텝 옵션은 64의 배수입니다.

- `runs/local-exploration/latest.zip`와 `latest.json`은 재개에 필요한 모델과 보정 정보입니다.
- `training.jsonl`은 실시간 학습 로그이고, `sessions.jsonl`은 구간별 재개 및 저장 스텝 기록입니다.
- `tb/`은 TensorBoard 로그입니다. `..venvScripts	ensorboard.exe --logdir runs/local-exploration/tb`로 볼 수 있습니다.

GitHub에서 소스만 내려받은 경우 기존 학습 아티팩트의 `latest.zip`와 `latest.json`을 같은 폴더에 추출하고, 해당 ZIP을 `--checkpoint`에 전달합니다. [Stage 1 실제 게임 체크포인트](https://github.com/doubleduoYT/CUNeural/actions/runs/47601499644/artifacts/15967512818)
