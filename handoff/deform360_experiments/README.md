# Deform360 시뮬레이션 실험 인계 문서

이 문서만 읽고 같은 실험을 그대로 다시 돌릴 수 있게 쓴 것입니다. 모든 표의 숫자는 이 폴더의 스크립트를 2026-12-30에 다시 돌려 나온 결과 파일(`results/`)에서 자동으로 만들었습니다. 예외로, 10장(시도한 것들)의 숫자는 그때그때의 기록이라 조건이 서로 다를 수 있습니다.

## 0. 한 장 요약

**목표.** 사진 몇 장에서 물체의 재료 값(E, ν)을 예측하고, 미분 가능한 MPM으로 움직임을 앞으로 계산해 녹화와 비교하며 학습합니다(PhysGM + EMPM). 하나의 규칙으로 EMPM, Deform360, PhysAssets가 모두 돌아가야 합니다.

**이 문서의 실험.** 신경망은 쓰지 않습니다. 재료 값을 직접 넣고 **시뮬레이터만** 시험합니다. 첫 프레임의 물체 점과 그리퍼의 움직임을 주면, 시뮬레이터가 나머지 프레임의 물체 움직임을 계산하고, 녹화된 점과의 거리(mm)로 채점합니다.

**비교하는 두 방식.**

| 이름 | 뜻 | 켜는 법 |
|---|---|---|
| **TLMPM (`tlmpm`)** | 첫 프레임의 격자를 계속 쓰는 Total Lagrangian MPM | **기본값** |
| 이전 MPM (`previous`) | 매 순간 움직이는 격자를 쓰는 MLS-MPM | `mpm.config.total_lagrangian=false` |

**앞으로 쓸 것은 TLMPM입니다.** 사용자가 정한 것이니 되돌리자고 하지 마세요. 어떻게 계산하는지는 6A장에 있습니다.

**현재 결과** (뒤 절반 평균 오차, 낮을수록 좋음)

| | 이전 MPM | TLMPM |
|---|---|---|
| Deform360 21개 | 19.6 mm | 20.1 mm |
| EMPM 6개 | 25.7 mm | 24.4 mm |

21개만 보면 두 방식은 비슷하고, 물체별로 크게 좋아진 것과 나빠진 것이 섞여 있습니다. **무작위 100개에서는 TLMPM이 더 낫고 덜 터집니다**(9.3).

**바로 해 보기**

```bash
bash handoff/deform360_experiments/run.sh evaluate.py --set 006-fur/episode_3,078 --out try.json
```

`006-fur`의 `second_mm`이 10.7 근처, `078-fishing-line`이 5.6 근처면 환경이 맞게 된 것입니다.

---

### 처음부터 끝까지 하는 순서

이 순서대로 하면 이 문서의 모든 표가 다시 나옵니다. 서버와 데이터가 이미 있을 때의 시간이고, 매번 준비에 드는 30초쯤이 들어 있습니다.

| | 할 일 | 명령 | 걸리는 시간 |
|---|---|---|---|
| 1 | 브랜치 받기 | 1.2 | 1분 |
| 2 | `node.env` 만들기 | 2.1 | 사용자에게 주소와 키를 받음 |
| 3 | 환경 확인 (위의 "바로 해 보기") | 0장 | 1분 |
| 4 | 저장소 시험 | 3.6 | 5분 |
| 5 | Deform360 21개, 두 방식 | 3.1 | 각 3분 |
| 6 | 100개, 두 방식 | 3.2 | 각 5분 |
| 7 | EMPM 6개, 두 방식 | 3.3 | 각 2분 |
| 8 | 그림을 그려 눈으로 확인 | 3.5 | 6분 |
| 9 | 물성치 다시 고르기 (필요할 때만) | 3.4 | 21개 1시간, EMPM 20분 |
| 10 | 학습 (필요할 때만) | 3.8 | 200단계에 40분쯤 |

서버를 새로 만들어야 하면 2.3을, 영상을 새로 더하려면 4.6을 먼저 하세요.

---

## 1. 브랜치와 코드

### 1.1 어느 브랜치인가

| | 값 |
|---|---|
| 저장소 | `https://github.com/Team-Sprinkle/deformable-baselines` (공개) |
| **작업 브랜치** | **`codex/physgm-empm-4-1`** |
| 이 작업 직전의 커밋 | `371cd1a` "Fill objects without a second underside and without closing folds" |
| TLMPM을 기본으로 바꾼 커밋 | `35d5e33` |
| 기본 브랜치 | `main` (이 작업은 들어 있지 않음) |

### 1.2 받는 법

```bash
git clone https://github.com/Team-Sprinkle/deformable-baselines
cd deformable-baselines
git checkout codex/physgm-empm-4-1
```

`joint_training/reference_mpm.py` 가 있으면 이 문서의 코드가 들어 있는 것입니다. `371cd1a` 이전 버전에는 TLMPM도, 11.1의 버그 수정도 없습니다.

### 1.2.1 기본값이 바뀐 것 (2026-12-30)

이 문서의 실험 설정이 이제 브랜치의 기본값입니다. 따로 옵션을 주지 않으면 학습도 시뮬레이션도 이 설정으로 돕니다.

| 항목 | 예전 기본값 | **새 기본값** | 되돌리는 옵션 |
|---|---|---|---|
| 시뮬레이터 | 이전 MPM | **TLMPM** | `mpm.config.total_lagrangian=false` |
| 자기 접촉 | 없던 항목 | **켬** (TLMPM에서만) | `mpm.config.self_contact=false` |
| 처음 평형 계산 | 켬 | **끔** | `mpm.config.start_in_equilibrium=true` |
| Deform360 손 위치 | 데이터셋이 준 값 (약 1 cm 틀림) | **손가락 마커로 구한 값** | `datasets.deform360.scene.pads_from=recorded` |
| 손가락 사이 채우기 | 안 함 | **촉각이 느낀 곳을 채움** | `datasets.deform360.scene.touch_from=none` |
| 영상을 찾는 폴더 | 없음 | `deform360_index/files/processed`, `deform360_processed_1pct/processed` | `datasets.deform360.scene.video_roots=[...]` |
| 물성치를 직접 주는 학습 (`overfit5_known_materials`) | `measured` | **`measured_total_lagrangian`** (새로 고른 값) | `materials@mpm.known_materials=measured` |
| 묶음의 시간 간격 | 가장 단단한 물체가 모두의 간격을 정함 (버그) | **물체마다 자기 간격** | 되돌리는 옵션 없음 |

**이 때문에 예전 결과와 숫자가 달라집니다.** 예전 설정을 재현하려면 위 옵션을 모두 되돌리고 물성치도 `measured` 로 함께 바꿔야 합니다. 물성치는 방식마다 따로 맞춘 것이라 섞어 쓰면 안 됩니다. 이 폴더의 `evaluate.py` 는 `--solver` 로 두 방식을 명시하므로 기본값의 영향을 받지 않습니다.

**새 영상으로 학습하기 전에 할 일.** 학습은 데이터 폴더를 읽기 전용으로 엽니다. 그래서 마커와 촉각을 **미리 한 번 재 두어야** 합니다. 21개, 100개, `deform360_prepared_1pct` 는 이미 재 두었습니다.

```bash
bash handoff/deform360_experiments/run.sh measure.py --root /home/ubuntu/data/deformable-baselines/새폴더/processed --videos /home/ubuntu/data/deformable-baselines/원본폴더/processed
```

`tactile.mp4` 가 없는 영상은 경고만 내고 채우기 없이 돕니다. 마커가 절반 넘는 프레임에서 안 보이는 영상은 오류로 멈추니, 빼거나 `pads_from=recorded` 로 쓰세요.

### 1.3 변경된 파일

| 파일 | 내용 |
|---|---|
| `joint_training/reference_mpm.py` (새 파일) | TLMPM 풀이, 자기 접촉, 접촉 방식 `push` |
| `joint_training/scene_mpm.py` | 두 방식이 함께 쓰는 틀. **물체마다 자기 시간 간격을 쓰는 버그 수정** 포함 |
| `joint_training/empm_simulator.py` | 설정 항목 추가, 처음 평형 계산을 기본으로 끔 |
| `joint_training/particle_fill.py` | 손가락 사이를 채우는 `between_pads` |
| `joint_training/postprocess.py` | 촉각이 느낀 순간의 손 위치에서 채우기 |
| `joint_training/data/deform360_hands.py` (새 파일) | 마커로 손 위치 구하기, 촉각 읽기 |
| `joint_training/data/deform360_scene.py` | `pads_from`, `touch_from`, `video_roots` 설정 |
| `configs/joint_training/hydra/mpm/empm.yaml` | `total_lagrangian`, `self_contact`, `body_contact`, `body_friction` |
| `configs/joint_training/hydra/scene/deform360.yaml` | 위 장면 설정 |
| `configs/.../materials/measured_total_lagrangian.yaml` (새 파일) | **최신 TLMPM 물성치 27개.** `data/tlmpm_final*.json` 과 같은 값 |
| `configs/joint_training/hydra/overfit5_known_materials.yaml` | 위 물성치를 씀 |
| `scripts/joint_training/fit_scene_material.py` | `load(episode, **rig)` 가 장면 설정을 받음 |
| `tests/test_reference_mpm.py`, `tests/test_deform360_hands.py`, `tests/test_particle_fill.py`, `tests/test_hydra_wiring.py` | 시험 |

### 1.4 이 폴더의 파일

| 파일 | 하는 일 | 어디서 도는가 |
|---|---|---|
| `run.sh` | 코드를 서버로 보내고 Docker 안에서 스크립트 하나를 돌린 뒤 결과를 가져옴 | 내 컴퓨터 |
| `node.env` | 서버 주소와 키 경로 (**커밋 금지**) | 내 컴퓨터 |
| `common.py` | 영상 목록, 물성치, 시뮬레이션 한 번, 채점 | Docker |
| `evaluate.py` | 21개 또는 100개를 돌려 오차 기록 | Docker |
| `evaluate_empm.py` | EMPM 6개 | Docker |
| `choose_materials.py` | 앞 절반만 보고 물성치 고르기, 고른 값 재확인 | Docker |
| `visualize.py` | 사진 위에 그린 비교 페이지(HTML) | Docker |
| `download.py` | 원본 영상 받기, 100개 뽑기 재현 | 서버에서 직접 |
| `prepare.py` | 원본을 `rollout.npz` 로 바꾸기, 마커와 촉각 재기 | Docker |
| `check_truth.py` | 정답 점을 믿을 만한지 재고, 목록에 넣을 줄 만들기 | Docker |
| `measure.py` | 폴더 안 모든 영상의 마커와 촉각을 미리 재기 | Docker |
| `data/clips.json` | 121개 영상의 이름, 프레임, 초, 손 수, 사용 가능 여부 | |
| `data/tlmpm_final.json` | **최신 TLMPM 물성치 21개** | |
| `data/tlmpm_final_empm.json` | 최신 TLMPM 물성치 EMPM 6개 | |
| `data/tlmpm_before_refit.json` | 바로 전 물성치 21개 (비교용) | |
| `results/*.json` | 이 문서의 표를 만든 결과 | |
| `selection/` | 21개와 100개를 뽑은 코드와 목록 | 기록용 |
| `Dockerfile.physgm_empm` | 실험용 이미지 | 서버를 새로 만들 때 |

---

## 2. 컴퓨터와 환경

실험은 모두 AWS 서버의 Docker 안에서 돕니다. 내 컴퓨터에는 GPU 환경이 필요 없습니다.

| 항목 | 값 |
|---|---|
| GPU | NVIDIA A10G 1장, 23 GB, 드라이버 580.159.04 |
| CPU / 메모리 | 4코어 / 15 GB |
| 디스크 | 991 GB 중 약 400 GB 비어 있음 |
| Docker 이미지 | `deformable-physgm-empm:a10` (27.8 GB, 서버에 이미 있음) |
| 이미지 안 | Python 3.10.12, PyTorch 2.7.1+cu128, Warp 1.8.1, OpenCV 4.10.0, NumPy 1.26.4, SciPy 1.15.3 |
| 저장소 위치 | `/home/ubuntu/gitrepo/deformable-baselines` |
| 데이터 위치 | `/home/ubuntu/data/deformable-baselines` |

### 2.1 접속 설정

`node.env` 를 이 폴더에 만듭니다. 이미 있으면 그대로 쓰면 됩니다.

```bash
NODE=사용자@서버주소
KEY=$HOME/키파일.pem
REPO=/home/ubuntu/gitrepo/deformable-baselines
DATA=/home/ubuntu/data/deformable-baselines
```

주소와 키는 사용자에게 받으세요. **이 파일은 커밋하면 안 됩니다. 저장소가 공개입니다.**

### 2.2 run.sh 가 하는 일

1. 내 워크트리의 `joint_training`, `configs/joint_training`, `tests`, `scripts/joint_training` 을 서버 저장소에 `rsync` 로 덮어씁니다. 서버에서 지우는 것은 없습니다.
2. 이 폴더의 스크립트를 서버의 `outputs/deform360_experiments_scripts/` 로 보냅니다.
3. 네트워크를 끊은 Docker 컨테이너에서 스크립트를 돌립니다.
4. 결과를 서버의 `outputs/deform360_experiments/` 에서 이 폴더의 `results/` 로 가져옵니다.

실제로 도는 명령은 이런 모양입니다. 서버에서 직접 돌릴 때는 이것을 쓰면 됩니다.

```bash
cd /home/ubuntu/gitrepo/deformable-baselines
D=/home/ubuntu/data/deformable-baselines
docker run --rm --name my-run --gpus device=0 --network none \
  --user $(id -u):$(id -g) -e HOME=/tmp -e PYTHONDONTWRITEBYTECODE=1 \
  -e WARP_CACHE_PATH=/workspace/cache/warp \
  -e PYTHONPATH=/workspace/repo:/workspace/repo/Deform360 \
  -e DEFORMABLE_DATA_ROOT=$D \
  -v $PWD:/workspace/repo -v $D:$D \
  -v $PWD/outputs/physgm_training/cache:/workspace/cache \
  -w /workspace/repo/outputs/deform360_experiments_scripts \
  --entrypoint python3 deformable-physgm-empm:a10 \
  evaluate.py --set 21 --solver tlmpm --out tlmpm_21.json
```

서버의 저장소 폴더는 `run.sh` 가 파일을 덮어쓰는 **작업용 사본**입니다. 거기서 `git status` 를 보면 바뀐 파일이 많은 것이 정상이고, 거기서 커밋하거나 `git pull` 하지 마세요. 코드는 항상 내 컴퓨터의 저장소가 기준입니다.

- 처음 한 번은 Warp가 GPU 코드를 컴파일하느라 1분쯤 더 걸립니다. 그다음부터는 `cache/warp` 에 저장된 것을 씁니다.
- **한 번에 하나만 돌리세요.** 하나가 GPU 메모리를 21 GB까지 잡아서, 두 번째 것은 `CUDA out of memory` 로 멈춥니다. 먼저 서버에서 `docker ps` 와 `nvidia-smi` 로 비어 있는지 보세요. 메모리가 모자라면 `common.simulate` 가 한 번에 돌리는 수를 절반으로 줄여 다시 합니다.
- 서버는 여러 작업이 함께 씁니다. **자기가 띄운 컨테이너만 멈추세요.** 서버를 끄지 마세요.

### 2.3 서버를 새로 만들 때

지금 서버가 살아 있으면 건너뛰세요. 필요한 것은 NVIDIA GPU(메모리 22 GB 이상), 드라이버 570 이상, Docker, NVIDIA Container Toolkit, `rsync` 입니다.

**1) 저장소와 서브모듈.** `Deform360/` (손과 시각을 읽는 코드)과 `PhysGM/` (학습할 때만)이 서브모듈입니다.

```bash
mkdir -p ~/gitrepo && cd ~/gitrepo
git clone https://github.com/Team-Sprinkle/deformable-baselines
cd deformable-baselines && git checkout codex/physgm-empm-4-1
git submodule update --init Deform360 PhysGM empm
```

**2) Docker 이미지.** 두 단계입니다.

```bash
docker build -t deformable-physgm:a10 -f docker/physgm/Dockerfile.a10 docker/physgm
docker build -t deformable-physgm-empm:a10 -f handoff/deform360_experiments/Dockerfile.physgm_empm handoff/deform360_experiments
```

두 번째 파일은 서버에 있는 이미지의 기록을 보고 옮겨 적은 것입니다. 이 파일로 새로 만들어 보지는 않았습니다.

**3) Deform360 데이터, 한 번에 전부.** 쓸 수 있는 117개(21개 + 100개 중 96개)를 받고 준비합니다. 받는 양은 119 GB이고, 풀고 나면 약 32 GB가 남습니다. **받기 전에 사용자에게 크기를 말하고 허락을 받으세요.** 아래 세 `prepare.py` 명령은 이미 준비된 서버에서 돌려 보았고(모두 "is there already"), 119 GB를 처음부터 새로 받아 보지는 않았습니다.

먼저 새 서버에서 폴더를 만듭니다.

```bash
mkdir -p /home/ubuntu/data/deformable-baselines/deform360_index /home/ubuntu/gitrepo/deformable-baselines/outputs
```

내 컴퓨터에서 `run.sh` 를 아무거나 한 번 돌려 스크립트를 보냅니다(데이터가 없으니 오류로 끝나는 것이 정상). 그다음 **서버에서** 받습니다. 끊기면 같은 명령을 다시 돌리면 됩니다. 다 받은 것은 건너뜁니다.

```bash
cd /home/ubuntu/gitrepo/deformable-baselines/outputs/deform360_experiments_scripts && python3 download.py --root /home/ubuntu/data/deformable-baselines/deform360_index --clips $(python3 -c "import json;print(*[c['clip'] for c in json.load(open('data/clips.json')) if c['usable']])")
```

**내 컴퓨터에서** 묶음마다 준비합니다. 마커와 촉각까지 뽑습니다. 한 편에 1~5분이라 전부 2~10시간입니다. 끊기면 다시 돌리면 이어서 합니다.

```bash
bash handoff/deform360_experiments/run.sh prepare.py --clips $(python3 -c "import json;print(*[c['clip'] for c in json.load(open('handoff/deform360_experiments/data/clips.json')) if c['usable'] and c['prepared_in']=='selected9'])") --to /home/ubuntu/data/deformable-baselines/deform360_prepared_select/processed --measure
```

```bash
bash handoff/deform360_experiments/run.sh prepare.py --clips $(python3 -c "import json;print(*[c['clip'] for c in json.load(open('handoff/deform360_experiments/data/clips.json')) if c['usable'] and c['prepared_in']=='fresh12'])") --to outputs/deform360_fresh12/processed --measure
```

```bash
bash handoff/deform360_experiments/run.sh prepare.py --clips $(python3 -c "import json;print(*[c['clip'] for c in json.load(open('handoff/deform360_experiments/data/clips.json')) if c['usable'] and c['prepared_in']=='random100'])") --to outputs/deform360_random100/processed --measure
```

지금 서버에서는 받기 명령을 돌릴 필요가 없습니다. `selected9` 9개의 카메라 영상은 다른 폴더(`deform360_processed_1pct`)에 있어서, 돌리면 그 9개를 다시 받습니다.

**4) EMPM 데이터.** 두 가지 방법이 있습니다.

**방법 가. 지금 서버에서 복사 (권장).** 전처리가 끝난 파일이라 바로 쓸 수 있습니다. 전체는 45 GB인데, 채점에 필요한 것만 고르면 5.7 GB입니다. 이 5.7 GB만으로 6개를 돌려 9.2의 표와 같은 값(평균 24.41 mm)이 나오는 것을 확인했습니다. 내 컴퓨터에서:

```bash
source handoff/deform360_experiments/node.env && mkdir -p ~/empm_backup && rsync -a --info=progress2 -e "ssh -i $KEY" --exclude=single_poke_bluey_test --include='pcd/0.npz' --exclude='pcd/*' "$NODE:$DATA/empm/native-work.aKZSny/ours" ~/empm_backup/
```

새 서버에 넣을 때는 `node.env` 를 새 서버 주소로 바꾼 뒤:

```bash
source handoff/deform360_experiments/node.env && ssh -i "$KEY" "$NODE" "mkdir -p $DATA/empm/native-work.aKZSny" && rsync -a --info=progress2 -e "ssh -i $KEY" ~/empm_backup/ours "$NODE:$DATA/empm/native-work.aKZSny/"
```

빠지는 것은 `pcd/` 의 1번 프레임부터입니다. 첫 프레임이 아닌 곳에서 시작하는 학습을 하려면 `--include` 와 `--exclude='pcd/*'` 를 빼고 전부 복사하세요.

**방법 나. 원본을 받아 전처리부터.** 지금 서버가 없어졌을 때의 방법입니다. **이 문서를 쓰면서 다시 돌려 보지는 않았고**, 서버에 남은 기록을 옮긴 것입니다.

1. 원본 zip(6개와 `single_poke_bluey_test`, 합쳐 1.8 GB)은 EMPM 저장소 README가 안내하는 [Google Drive 폴더](https://drive.google.com/drive/folders/10EOVsKBWY9qg-HEMjGhjU9K7HFQ5Qpyi)에 있습니다. 서버의 `DATA/empm/download/raw_data/` 에 받아 둔 것이 있습니다. 그것이 이 폴더에서 온 것이라는 기록은 없고, 파일 이름이 EMPM의 영상 이름과 같습니다.
2. 압축을 풀어 `DATA/empm/native-work.aKZSny/ours/data/different_types/영상이름/` 에 둡니다. 전처리 전에는 `color/`, `depth/`, `calibrate.pkl`, `metadata.json` 만 있습니다.
3. 전처리는 EMPM의 `scripts/data_process/process_data.py` 입니다(Grounded-SAM-2로 물체와 손을 나누고, CoTracker로 추적). 전용 Docker 이미지 `deformable-empm:preprocess-complete-a10` 이 필요합니다. 이미지를 만든 Dockerfile 4개, 실행 스크립트, 모델 파일(`checkpoints/`, 1.5 GB)은 서버의 `native-work.aKZSny/` 에만 있습니다. **서버를 지우기 전에 함께 복사하세요.**

```bash
source handoff/deform360_experiments/node.env && mkdir -p ~/empm_backup/tools && rsync -a --info=progress2 -e "ssh -i $KEY" --include='/Preprocess*' --include='/preprocess*' --include='/run-preprocessing.sh' --include='/x-session.sh' --include='/checkpoints/***' --include='/source/***' --exclude='*' "$NODE:$DATA/empm/native-work.aKZSny/" ~/empm_backup/tools/
```

서버에서 이미지 만들기 (`native-work.aKZSny` 폴더에서, 순서대로):

```bash
for step in "preprocess-a10 Preprocess" "preprocess-sam2-a10 Preprocess.SAM2" "preprocess-ready-a10 Preprocess.Ready" "preprocess-complete-a10 Preprocess.Complete"; do set -- $step; docker build -t deformable-empm:$1 -f $2.Dockerfile . || break; done
```

영상 하나 전처리 (같은 폴더에서). 물체 종류는 `preprocess-영상이름.yaml` 의 `category` 에 있습니다. `double_compress_playdoh_test` 만 파일 이름이 `preprocess-first.yaml` 입니다. 모델 일부(CoTracker 등)는 처음에 인터넷에서 받습니다. 결과가 `final_data.pkl` 입니다.

```bash
bash run-preprocessing.sh $PWD $PWD/preprocess-double_tear_pita_test.yaml $PWD/gpu-prep-done-double_tear_pita_test
```

---

## 3. 명령 모음

모두 **내 컴퓨터의 저장소 최상위 폴더**에서 돌립니다. 결과 파일은 `handoff/deform360_experiments/results/` 에 생깁니다. 이 문서의 표를 만든 파일도 거기 있어서, 같은 이름으로 다시 돌리면 덮어씁니다(`git diff` 로 비교하고 `git checkout` 으로 되돌릴 수 있습니다). 이 문서의 표는 자동으로 바뀌지 않습니다.

### 3.1 21개 채점

```bash
bash handoff/deform360_experiments/run.sh evaluate.py --set 21 --solver tlmpm --materials tlmpm_final.json --out tlmpm_21.json
```

```bash
bash handoff/deform360_experiments/run.sh evaluate.py --set 21 --solver previous --materials measured.yaml --out previous_21.json
```

```bash
bash handoff/deform360_experiments/run.sh evaluate.py --set 21 --solver tlmpm --materials tlmpm_before_refit.json --out tlmpm_before_refit_21.json
```

### 3.2 100개 채점

100개에는 물체별 물성치가 없습니다. 모두 같은 값 하나(`shared`: E 0.015 MPa, ν 0.3, 밀도 500, 마찰 1, 모양 유지 1)로 돌립니다.

```bash
bash handoff/deform360_experiments/run.sh evaluate.py --set 100 --solver tlmpm --materials shared --out tlmpm_100.json
```

```bash
bash handoff/deform360_experiments/run.sh evaluate.py --set 100 --solver previous --materials shared --out previous_100.json
```

### 3.3 EMPM 6개 채점

```bash
bash handoff/deform360_experiments/run.sh evaluate_empm.py --solver tlmpm --out tlmpm_empm.json
```

```bash
bash handoff/deform360_experiments/run.sh evaluate_empm.py --solver previous --out previous_empm.json
```

### 3.4 물성치 고르기

한 영상:

```bash
bash handoff/deform360_experiments/run.sh choose_materials.py --set 001-rope/episode_4 --out rope.json
```

21개 전부 (한 시간쯤):

```bash
bash handoff/deform360_experiments/run.sh choose_materials.py --set 21 --out chosen_21.json
```

EMPM 6개 (20분쯤):

```bash
bash handoff/deform360_experiments/run.sh choose_materials.py --set empm --out chosen_empm.json
```

`choose_materials.py` 로 고른 결과를 채점에 쓰려면 `results/chosen_21.json` 에서 각 영상의 `material` 만 꺼내 `data/이름.json` 으로 저장하면 됩니다.

```bash
python3 -c "import json;d=json.load(open('handoff/deform360_experiments/results/chosen_21.json'));json.dump({k:v['material'] for k,v in d.items()},open('handoff/deform360_experiments/data/mine.json','w'),indent=1)"
```

그다음 `evaluate.py --materials mine.json` 으로 채점합니다. EMPM은 `data/tlmpm_final_empm.json` 을 바꿔 넣으면 됩니다. 출력에서 `"confirmed": true` 인지 꼭 보세요. `false` 면 다시 돌렸을 때 같은 값이 안 나온 것입니다.

### 3.5 그림

```bash
bash handoff/deform360_experiments/run.sh visualize.py --set 21 --out page_21.html
```

결과는 `results/page_21.html` 입니다. 브라우저에서 바로 열립니다. 왼쪽부터 사진, 녹화된 점(정답), 이전 MPM, TLMPM입니다. 21개면 약 20 MB입니다.

### 3.6 시험

`run.sh` 는 이 폴더의 스크립트만 돌립니다. 저장소의 시험은 **서버에 접속해서** 돌립니다(약 5분, 195개 통과가 정상). 그 전에 `run.sh` 를 아무거나 한 번 돌려야 지금 코드가 서버로 갑니다.

```bash
cd /home/ubuntu/gitrepo/deformable-baselines
docker run --rm --name my-tests --gpus device=0 --network none \
  --user $(id -u):$(id -g) -e HOME=/tmp -e PYTHONDONTWRITEBYTECODE=1 \
  -e PYTHONPATH=/workspace/repo:/workspace/repo/Deform360 \
  -e WARP_CACHE_PATH=/warp -v $PWD/outputs/physgm_training/cache/warp:/warp \
  -v $PWD:/workspace/repo:ro -w /workspace/repo --entrypoint python3 \
  deformable-physgm-empm:a10 -m pytest -q -p no:cacheprovider tests --ignore=tests/integration
```

`tests/integration` 은 이번 작업에서 돌리지 않았습니다.

### 3.7 결과 읽기

`evaluate.py` 는 영상마다 한 줄을 찍고, 끝에 평균을 찍습니다.

```text
{"clip": "006-fur/episode_3", ..., "still_mm": 110.16, "seconds": 16.0, "first_mm": 7.49, "second_mm": 10.73, "blew_up": false}
all: 21 runs, second half mean 20.14 median 17.37 mm, blew up 0
```

두 결과를 영상별로 비교하려면:

```bash
python3 -c "
import json
r=lambda n:{x['clip']:x for x in json.load(open('handoff/deform360_experiments/results/'+n))['rows'] if 'second_mm' in x}
a,b=r('previous_21.json'),r('tlmpm_21.json')
for k in sorted(a,key=lambda k:b[k]['second_mm']-a[k]['second_mm']): print(f\"{k:36s} {a[k]['second_mm']:6.1f} {b[k]['second_mm']:6.1f}\")"
```

`error` 가 들어 있는 줄은 그 영상을 못 돌린 것입니다. 100개에서는 `068-nylon-rope/episode_6` 과 `108-drying-mat-cloth/episode_0` 두 줄이 정상입니다(마커가 안 보임).

### 3.8 학습

학습은 **서버에 접속해서** 돌립니다. 그 전에 `run.sh` 를 한 번 돌려 지금 코드를 보내 두세요. 기본값이 TLMPM이라 따로 켤 것이 없습니다.

```bash
cd /home/ubuntu/gitrepo/deformable-baselines
CUBLAS_WORKSPACE_CONFIG=:4096:8 bash scripts/joint_training/run_hydra_train.sh config_name=overfit5_learned_material
```

- 물체 5개를 한 묶음으로, 앞 20프레임(0.67초)만 써서 E를 배웁니다. 200단계이고, 결과는 `outputs/overfit5_learned_material` 에 저장됩니다.
- `CUBLAS_WORKSPACE_CONFIG` 를 빼면 첫 단계에서 멈춥니다.
- 돌아가는지만 보려면 뒤에 `trainer.config.max_steps=3 trainer.config.output_dir=/workspace/repo/outputs/check` 를 붙입니다. 3분쯤 걸립니다.
- 새 기본값(TLMPM)으로 5개를 묶어 3단계를 돌려 확인했습니다. 손실이 0.327에서 0.270으로 줄고 E에 기울기가 전달됐습니다. **긴 학습은 TLMPM으로 아직 돌려 보지 않았습니다.**

### 3.9 자주 쓰는 옵션

| 옵션 | 뜻 |
|---|---|
| `--set 21` / `--set 100` | 묶음 전체 |
| `--set 001-rope,096-octopus/episode_8` | 이름의 앞부분으로 고르기. `001-rope` 는 100개 쪽의 같은 물체도 함께 고릅니다 |
| `--hands recorded` | 데이터셋이 준 손 위치를 그대로 씀 (약 1 cm 틀림, 채우기도 안 함) |
| `--repeat 5` | 같은 조건으로 여러 번. 결과가 흔들리는지 볼 때 |

---

## 4. Deform360 데이터

### 4.1 원본

| 항목 | 값 |
|---|---|
| 데이터셋 | Hugging Face `brownu/deform360_processed` |
| 고정한 버전 | `e92deaf7e437e7e51ad464706ae647f522a279d9` |
| 파일 수 | 21,396개 (`deform360_index/files.json` 에 목록) |
| 내용 | 사람이 손에 든 그리퍼 1개 또는 2개로 물체를 움직이는 녹화 |
| 카메라 | 최대 41대. 그중 13대는 투명한 탁자 아래에서 위를 봄. 이 실험의 영상은 32~36대가 남아 있음 |
| 카메라 영상 | 1280×720, 30 fps, `undistorted.mp4` (왜곡 보정됨) |
| 촉각 영상 | 1280×880, 30 fps, `tactile.mp4`. 아래쪽 160줄에 16×32 센서 4개가 색으로 그려져 있음 |
| 좌표 | 미터, y가 위쪽, 탁자 면은 y = -0.009 m |

**원본 한 편의 길이는 보통 230~650프레임(8~22초)** 이고, 그중 데이터셋이 표시한 `start_frame` 부터 `end_frame` 까지(실제로 물체를 다루는 부분)만 씁니다. 예를 들어 `124-tulle-fabric-cloth/episode_4` 는 원본이 651프레임(21.7초)이고 58번부터 272번까지 215프레임(7.1초)을 씁니다.

### 4.2 한 영상의 원본 파일

`deform360_index/files/processed/물체/episode_N/` 아래에 있습니다.

| 파일 | 쓰는 곳 |
|---|---|
| `metadata.json` | `start_frame`, `end_frame`, 카메라 내부 값 |
| `pcd_clean.tar` | 프레임마다 물체 점 (`pcd_clean/000123.npz` 의 `pts`). **정답이자 첫 프레임 입력** |
| `robot/robot.npy` | 그리퍼의 위치와 벌어진 정도. pickle이라 이 고정 버전만 믿고 읽음 |
| `metric_params_refined_undistorted.txt` | 카메라 위치와 내부 값 |
| `cameras.tar` | 카메라 영상 전부 (한 편에 0.4~3 GB). 풀고 나면 지움 |
| `aligned_timestamps.txt` | 프레임마다의 실제 시각 (`cameras.tar` 안에 있음) |
| `tactile.mp4` | 촉각 |

`pcd_clean` 의 점은 데이터셋이 만든 것이고, 같은 번호는 모든 프레임에서 같은 물체 위치를 뜻합니다. **완벽하지 않습니다.** 손에 가린 곳에는 점이 없고, 반투명한 튤처럼 넓은 구멍이 있는 것도 있습니다.

### 4.3 21개를 고른 방법

두 번에 나눠 뽑았습니다.

**첫 번째, 9개 (`selected9`).**
1. 전체 에피소드의 `metadata.json` 과 `robot.npy` 만 받아 그리퍼가 얼마나 움직이는지 계산했습니다 (`rows.json`).
2. 조건: 60프레임 이상, 그리퍼가 멈춰 있는 비율 5% 미만, 한 프레임에 30 mm 넘게 튀지 않음, 점 데이터 10 MB 이상.
3. 끈, 천, 덩어리 각각에서 한 손과 두 손으로 나눠, 가장 많이 움직이는 2개와 무작위 2개씩 뽑아 24개를 만들었습니다 (`selected24.json`, 물체는 겹치지 않음).
4. 24개의 점 데이터를 받아, 물체가 통째로 옮겨지기만 한 것이 아니라 실제로 변형됐는지와 그리퍼가 물체에 닿는지를 쟀습니다. 그 측정값을 보고 9개를 남겼습니다 (`passed9.json`). 이 마지막 단계는 **자동 규칙이 아니라 측정값을 보고 한 판단**이고, 정확한 기준값은 기록에 없습니다.

**두 번째, 12개 (`fresh12`).** 위에 쓰지 않은 물체 중에서 같은 조건(길이 60~260프레임)으로 끈, 천, 덩어리 × 한 손, 두 손에서 2개씩 무작위로 뽑았습니다(시드 `20261225`). **결과를 보기 전에 뽑은 것**이고, 나중에 바꾸지 않았습니다.

실제로 돌린 코드가 `selection/` 에 그대로 있습니다. `1_rank.py` 가 `rows.json` 을, `2_pick24.py` 가 24개를, `3_pick12.py` 가 12개를 만듭니다. 기록용이라 다시 돌릴 필요는 없습니다.

### 4.4 21개 목록

길이는 60~242프레임 (2.0~8.0초), 중앙값 151프레임 (5.0초) 입니다.

| 영상 (물체/에피소드) | 물체 | 준비 폴더 | 프레임 | 초 | 점 수 | 손 | 원본에서 시작 |
|---|---|---|---|---|---|---|---|
| `001-rope/episode_4` | 굵은 밧줄 | selected9 | 151 | 5.00 | 5299 | 1 | 151 |
| `002-rope-silk/episode_1` | 실크 끈 | selected9 | 140 | 4.63 | 6076 | 1 | 94 |
| `003-cable/episode_2` | 케이블 | fresh12 | 98 | 3.23 | 4979 | 1 | 70 |
| `006-fur/episode_3` | 털 | selected9 | 119 | 3.93 | 6294 | 1 | 82 |
| `009-yellow-cloth/episode_4` | 노란 천 | selected9 | 242 | 8.03 | 9655 | 1 | 102 |
| `041-wrap-paper-cloth/episode_5` | 포장지 | fresh12 | 155 | 5.13 | 9541 | 2 | 110 |
| `042-necktie-cloth/episode_4` | 넥타이 | selected9 | 147 | 4.86 | 9944 | 1 | 95 |
| `044-doll/episode_1` | 인형 | fresh12 | 169 | 5.60 | 9063 | 1 | 57 |
| `068-nylon-rope/episode_5` | 나일론 로프 | fresh12 | 160 | 5.30 | 5616 | 2 | 84 |
| `071-climbing-rope/episode_8` | 등산 로프 | selected9 | 115 | 3.80 | 8459 | 2 | 62 |
| `078-fishing-line/episode_1` | 낚싯줄 뭉치 | fresh12 | 68 | 2.23 | 4129 | 1 | 101 |
| `081-stripe-rope/episode_8` | 줄무늬 끈 | selected9 | 164 | 5.43 | 9979 | 2 | 91 |
| `096-octopus/episode_8` | 문어 인형 | fresh12 | 142 | 4.70 | 5432 | 2 | 67 |
| `097-pillow/episode_2` | 베개 | fresh12 | 60 | 1.96 | 9438 | 1 | 93 |
| `103-ice-pack-cloth/episode_9` | 아이스팩 | selected9 | 170 | 5.64 | 5138 | 2 | 52 |
| `124-tulle-fabric-cloth/episode_4` | 튤 | fresh12 | 215 | 7.13 | 7108 | 1 | 58 |
| `140-rubber-glove-cloth/episode_6` | 고무 장갑 | fresh12 | 157 | 5.20 | 9934 | 2 | 93 |
| `163-bear/episode_5` | 곰 인형 | selected9 | 197 | 6.53 | 9946 | 2 | 94 |
| `166-glove-green-cloth/episode_2` | 초록 장갑 | fresh12 | 107 | 3.53 | 4335 | 1 | 93 |
| `170-spider/episode_7` | 거미 인형 | fresh12 | 171 | 5.66 | 9925 | 2 | 100 |
| `181-belt/episode_9` | 벨트 | fresh12 | 143 | 4.73 | 9952 | 2 | 88 |

"원본에서 시작"은 원본 영상에서 0번으로 잡은 프레임 번호입니다. 사진과 맞출 때 `원본 프레임 = 시작 + t` 입니다.

### 4.5 100개를 고른 방법

앞에서 한 번이라도 쓴 영상(`selected24`, `fresh12`, `deform360_prepared_1pct`)을 뺀 나머지 전부에서 **시드 100으로 무작위로 100개**를 뽑았습니다. 물체 종류나 난이도로 거르지 않았습니다. 목적은 21개에서 고친 것이 다른 물체에서도 통하는지 보는 것입니다.

```python
random.seed(100)
picked = sorted(random.sample(free, 100))   # free: 쓰지 않은 에피소드를 이름순으로
```

같은 100개가 나오는지 서버에서 이렇게 확인할 수 있습니다(확인했고, 일치합니다).

```bash
python3 download.py --root /home/ubuntu/data/deformable-baselines/deform360_index --pick-100
```

- 길이: 2~352프레임 (0.0~11.7초), 중앙값 124프레임 (4.1초)
- 쓸 수 있는 것: **96개**. 못 쓰는 것: `043-dog/episode_7`, `049-ball/episode_2`, `117-bubble-wrap-cloth/episode_3`, `164-sheep/episode_8`. 점 데이터가 없거나 1프레임뿐입니다.
- 손가락 마커가 절반 넘는 프레임에서 안 보여 새 손 위치를 못 구한 것: `068-nylon-rope/episode_6`, `108-drying-mat-cloth/episode_0`
- 촉각 영상이 데이터셋에 없는 것: `172-napkin-case-cloth/episode_5`, `172-napkin-case-cloth/episode_6`, `173-poster-paper-cloth/episode_2`
- **정답을 믿을 만한 것: 74개.** 첫째, 정답 점의 70% 넘게가 사진의 물체 윤곽 안에 들어가고, 둘째, 그리퍼가 한 번이라도 물체 점에 20 mm 안으로 다가가는 것입니다. 나머지는 정답 자체가 어긋나 있어 점수로 쓰면 안 됩니다. `clips.json` 의 `good_truth` 입니다.

목록과 결과는 부록 A에 있습니다.

### 4.6 데이터를 새로 만들기

서버에는 이미 다 있습니다. 다른 영상을 더하거나 서버를 새로 만들 때만 필요합니다.

예로 `170-spider/episode_2` 를 새 묶음 `mine` 으로 더하는 순서입니다.

**1단계, 받기.** 서버에 접속해서 돌립니다. 한 편에 0.4~3 GB를 받아 필요한 것만 풀고 묶음 파일은 지웁니다.

```bash
cd /home/ubuntu/gitrepo/deformable-baselines/outputs/deform360_experiments_scripts
python3 download.py --root /home/ubuntu/data/deformable-baselines/deform360_index --clips 170-spider/episode_2
```

받을 수 있는 영상의 이름은 `deform360_index/files.json` 에 있습니다. 많이 받을 때는 사이트가 요청 수를 제한해서, 스크립트가 기다렸다 다시 시도합니다. 큰 다운로드는 **먼저 사용자에게 파일, 크기, 출처를 말하고 허락을 받으세요.**

**2단계, 준비.** 내 컴퓨터에서 돌립니다. 쓰는 구간만 잘라 저장하고, 마커와 촉각을 잽니다(한 편에 1~5분).

```bash
bash handoff/deform360_experiments/run.sh prepare.py --clips 170-spider/episode_2 --to outputs/deform360_new/processed --measure
```

마커 4개 중 그 손의 두 개가 0.5 넘게 보여야 합니다.

**3단계, 정답이 믿을 만한지 보기.** 점이 사진의 물체와 겹치는지 재고, 목록에 넣을 한 줄을 찍어 줍니다.

```bash
bash handoff/deform360_experiments/run.sh check_truth.py --clips 170-spider/episode_2 --prepared-in new --set mine
```

**4단계, 목록에 넣기.** 찍힌 `{"clip": ...}` 줄을 `data/clips.json` 의 목록 안에 붙입니다.

**5단계, 돌리기.**

```bash
bash handoff/deform360_experiments/run.sh evaluate.py --set mine --materials shared --out mine.json
```

이미 있는 영상으로 2단계를 다시 해 보니 점과 로봇 데이터가 원래 것과 완전히 같았고, 3단계의 판정도 기존과 같았습니다. 2026-12-30에 저장소를 새로 받아 `170-spider/episode_2` 로 2~5단계를 그대로 따라 했고, 부록 A와 같은 84.9 mm가 나왔습니다(1단계는 이미 받은 영상이라 건너뜀). 이 영상은 가만히 둔 것(10.4 mm)보다 훨씬 나쁜 실패 사례이고, 원인은 보지 않았습니다.

### 4.7 준비된 영상의 구조

```text
물체/episode_N/
  rollout.npz              object_points (T, N, 3) 미터, object_visibilities (T, N), object_motions_valid (T, N)
  robot/robot.npz          T_worlds, openings, actions, bimanual: 데이터셋이 준 손 위치
  robot/finger_markers.npz corners (T, 14, 4, 3): 마커 모서리의 3차원 위치. 처음 쓸 때 만들어 저장
  robot/touch.npz          pressed (T, 손, 2): 패드마다 눌린 칸 수. 처음 쓸 때 만들어 저장
  cam/aligned_timestamps.txt  실제 시각
  metadata.json            source_start_frame 등
```

| 이름 | 폴더 | 개수 |
|---|---|---|
| `selected9` | `DATA/deform360_prepared_select/processed` | 9 |
| `fresh12` | `REPO/outputs/deform360_fresh12/processed` | 12 |
| `random100` | `REPO/outputs/deform360_random100/processed` | 100 중 97 |

`selected9` 는 저장소의 `scripts/data/prepare_deform360_processed.py` 와 같은 코드로, 나머지는 `prepare.py` 와 같은 코드로 만들었습니다.

### 4.8 손 위치를 다시 구하는 방법

**데이터셋이 준 손 위치는 약 1 cm 틀립니다.** 영상과 프레임마다 다르게 틀려서 상수로 고칠 수 없습니다. 그래서 손가락에 붙은 네모 마커로 다시 구합니다(`deform360_hands.py`).

1. 모든 카메라 영상의 모든 프레임에서 ArUco `DICT_4X4_50` 마커를 찾습니다. 작은 마커라 영상을 두 배로 키워서 봅니다.
2. 3대 이상의 카메라에서 4픽셀 안으로 맞는 것만 모아 모서리의 3차원 위치를 구합니다.
3. 두 손가락에 붙은 마커(0번과 1번, 또는 8번과 9번)로 손의 방향과 벌어진 정도를 정합니다.
4. 패드 중심은 두 마커의 가운데에서 손가락 방향으로 67 mm, 옆으로 -19 mm입니다. 두 마커 거리에서 38.5 mm를 뺀 것이 패드 사이 간격입니다. 이 세 값은 그리퍼의 치수로, 9개 영상의 사진에서 재었고 모든 영상에 같은 값을 씁니다.

한 편에 1~5분 걸리고, 결과는 저장되어 다음부터는 바로 읽습니다.

### 4.9 촉각과 채우기

- 촉각은 **눌렸는지 아닌지만** 씁니다. 처음 상태와 0.12 넘게 달라진 칸의 수를 셉니다. 힘의 크기로 바꿀 수는 없습니다.
- 패드 한쪽이라도 처음 느낀 순간의 손 위치를 봅니다. 그때 패드 사이에 물체 점이 거의 없으면(10개 미만), 12 mm 안에 있는 물체를 패드 사이 8 mm 깊이까지 이어서 채웁니다. 센서가 패드 안쪽 면에 있으니, 느꼈다면 물체는 그 사이에 있습니다.
- **촉각은 학습과 시험의 라벨입니다. 예측할 때 입력으로 쓰면 안 됩니다.** 새 물체에는 촉각이 없습니다.

---

## 5. EMPM 데이터

사람의 두 손으로 물체를 다루는 6개입니다. 카메라 3대(640×480, 30 fps, 깊이 포함)입니다. 위치는 `DATA/empm/native-work.aKZSny/ours/data/different_types/` 이고, EMPM의 전처리(분할, 추적, 점 만들기)를 거친 결과인 `final_data.pkl` 을 읽습니다. 이 전처리는 이번 작업에서 다시 돌리지 않았습니다. 데이터를 복사하거나 새로 만드는 법은 2.3의 4)에 있습니다.

- 좌표는 z가 위쪽입니다. 장면을 만드는 코드가 중력 방향을 넣어 주므로 시뮬레이터는 구분하지 않습니다.
- 마커도 촉각도 없습니다. 새 손 위치와 손가락 사이 채우기는 적용되지 않습니다.
- 첫 프레임에 카메라에 안 보이는 손끝은 사람이 표시했습니다(`configs/.../scene/empm.yaml` 의 `hidden_hand`). 학습 라벨이고 입력이 아닙니다.
- 이 방식의 "앞 절반 / 뒤 절반"은 EMPM 논문의 공식 채점(70% / 30%)과 다릅니다. 논문과 비교할 때는 이 숫자를 쓰지 마세요.

---

## 6. 시뮬레이션 설정

### 6.1 몇 초를 시뮬레이션하는가

**녹화된 구간 전체를 처음부터 끝까지 한 번에** 계산합니다. 2초짜리 영상은 2초, 8초짜리는 8초입니다. 중간에 정답으로 되돌리지 않습니다.

- 출력은 녹화와 같은 프레임입니다(약 30 fps).
- 프레임 사이의 시간은 1/30초로 가정하지 않고 `aligned_timestamps.txt` 의 실제 시각을 씁니다.
- 한 프레임은 다시 수십~천 번 넘게 잘게 나눠 계산합니다. 간격은 `0.45 × 격자 칸 / 재료 속 음속` 이고, 재료가 단단할수록 잘아집니다. 예: 초록 장갑 52번, 밧줄 106번, 벨트 124번, 케이블 1,384번.
- 물성치를 고를 때만 앞 절반을 돌립니다.

### 6.2 고정된 설정

| 항목 | 값 | 비고 |
|---|---|---|
| 격자 칸 | 10 mm | 5 mm는 늘어나는 반죽을 찢고, 15 mm는 얇은 천을 손에서 놓침 |
| 입자 간격 | 2.5 mm | 입자를 줄이지 않기로 정함 |
| 시간 계수 (cfl) | **0.45** | **0.3으로 바꾸자고 하지 말 것** |
| 재료 | fixed corotated 탄성 + von Mises 항복 | 항복은 EMPM 반죽만 |
| 중력 | 9.8 m/s² | |
| 바닥 | y = -0.009 m, Coulomb 마찰 | |
| 손과의 접촉 | `follow` | 닿은 입자 주변의 격자점은 손과 같은 속도로 움직임 |
| 닿았다고 보는 거리 | 이전 MPM 0.5 mm, TLMPM은 입자 반지름(1.25 mm) | |
| 자기 접촉 | TLMPM에서 켬 | 이전 MPM은 격자가 저절로 막음 |
| 처음 평형 계산 | **끔** | 얇은 물체에서 답이 정해지지 않아 결과를 흔듦 |
| 손 위치 | `markers` | |
| 촉각 | `tactile` | 채우기에만 씀 |
| 정밀도 | float32 | GPU 합산 순서 때문에 끝자리가 매번 다름 |

### 6.3 입력과 출력

| 입력 | 어디서 |
|---|---|
| 첫 프레임의 물체 점 | `rollout.npz` 의 0번 프레임. 깊이 잡음을 3 mm 수준에서 줄임 |
| 안쪽과 가려진 부분 | `particle_fill.py` 가 규칙으로 채움 |
| 그리퍼의 전체 움직임 | 마커로 구한 위치 |
| 물성치 | E, ν, 밀도, 바닥 마찰, 모양 유지 |

출력은 처음에 준 점들의 매 프레임 위치입니다. 정답과 번호가 같아서 바로 비교합니다.

### 6.4 속도

TLMPM으로 한 영상씩 돌렸을 때 영상 1초당 중앙값 0.8초, 가장 느린 셋은 `170-spider/episode_7` 5초, `068-nylon-rope/episode_5` 7초, `003-cable/episode_2` 9초 입니다. 첫 영상에는 준비 시간이 섞여 있습니다. 단단한 물체가 느립니다. 강화학습에 쓰려는 목표는 5초를 약 0.1초에 계산하는 것이라 아직 많이 부족합니다.

---

## 6A. TLMPM 자세히

이 장은 TLMPM을 고치거나 원인을 찾아야 하는 사람을 위한 것입니다. 코드는 `joint_training/reference_mpm.py` 이고, 틀은 `scene_mpm.py` 의 것을 물려받습니다(`ReferenceRollout` 이 `_Rollout` 을 상속).

### 6A.1 왜 바꿨는가

MPM은 물체를 **입자**로 나타내고, 매 순간 입자의 속도를 **격자**에 모아 힘을 계산한 뒤 다시 입자로 돌려줍니다. 입자끼리 직접 연결된 정보는 없습니다. 같은 격자점을 함께 쓰는 입자끼리만 서로를 느낍니다.

| | 이전 MPM (updated Lagrangian) | TLMPM (total Lagrangian) |
|---|---|---|
| 입자가 쓰는 격자점 | **지금** 있는 자리 주변의 27개 | **첫 프레임**에 있던 자리 주변의 27개, 끝까지 고정 |
| 많이 늘어나면 | 입자 사이가 격자 두 칸 넘게 벌어져 **저절로 끊어짐** (수치 파괴) | 계속 이어짐 |
| 떨어져 있던 두 부분이 만나면 | 같은 격자점을 써서 **한 덩어리로 붙음** | 서로 모르고 지나감. 자기 접촉을 따로 넣어야 함 |
| 진짜로 찢어지는 물체 | 찢어짐 | **찢어질 수 없음** |

이 실험에서 바꾼 이유는 그물과 천이 손에 당겨져 끊어졌기 때문입니다. `091-net-cloth` 는 60 mm에서 17~26 mm로 줄었습니다. 원본 EMPM으로 돌려도 같은 영상들이 끊어지거나 터졌으니, 우리 코드의 실수가 아니라 방식의 한계였습니다.

### 6A.2 한 번의 계산 순서

입자 하나가 가진 값은 지금 위치 `x`, 속도 `v`, 속도 변화 `C`, 변형 `F`, 그리고 `natural`(힘이 없는 모양과 첫 프레임 모양의 관계)입니다. `X` 는 첫 프레임의 위치입니다.

| 순서 | 하는 일 | 함수 |
|---|---|---|
| 1 | 손에 닿은 입자를 찾아, 그 입자의 격자점에 표시 | `mark_touched_places` |
| 2 | 자기 자신과 만난 입자끼리 밀어냄 | `find_meeting`, `push_apart` |
| 3 | 입자의 무게, 운동량, **지금 위치**를 `X` 주변의 격자점에 모음 | `particles_to_places` (빠른 판 `teams_to_places`) |
| 4 | 격자점마다 새 속도 계산: 중력, 손, 바닥 | `update_places` |
| 5 | 격자점의 속도를 입자로 되돌림 | `gather_velocity` |
| 6 | 입자를 옮기고 변형을 갱신, 항복 처리 | `move_with_reference` |
| 7 | 묶음에서 먼저 끝난 물체는 기다림 | `wait_when_done` (`scene_mpm.py`) |

### 6A.3 식

입자에서 격자로 모을 때, 격자점까지의 거리 `d` 와 가중치 `w` 는 **첫 프레임의 위치 X** 로 계산합니다(2차 B-스플라인).

```text
힘(공칭 응력)     P = [ 2μ (F − R) + λ (J − 1) cof(F) ] · naturalᵀ
                  R: F의 회전,  J = det F,  cof(F) = J F⁻ᵀ
격자 운동량       m_i v_i = Σ w m [ v + ( C − (4 dt / (dx² ρ)) P ) d ]
격자 무게         m_i     = Σ w m
격자점의 지금 자리 x_i     = Σ w m [ x + F natural⁻¹ d ] / m_i
입자 속도         v = Σ w v_i,      C = (4/dx²) Σ w v_i dᵀ
위치              x ← x + dt v
변형              F ← F + dt C · natural
```

- `λ(J−1)cof(F)` 꼴이라 입자가 뒤집혀도(J < 0) 역행렬이 필요 없어 계산이 깨지지 않습니다.
- `F` 를 곱하지 않고 **더해서** 갱신합니다. 그래서 이전 MPM과 달리 **입자가 뒤집힐 수 있습니다.** 손 두 개가 세게 누르는 곳에서 실제로 생기고, 많아지면 터지는 원인이 됩니다. `det F ≤ 0` 인 입자 수를 세는 것이 가장 좋은 진단입니다.
- 이전 MPM과 처음 한 번의 계산은 같습니다(`test_it_starts_like_the_usual_solver`).

### 6A.4 격자점의 "지금 자리"

TLMPM의 격자는 첫 프레임에 묶여 있어서, 격자점 자체에는 "지금 어디 있는지"가 없습니다. 그런데 손과 바닥은 **지금** 자리에서 부딪혀야 합니다. 그래서 각 격자점을 쓰는 입자들의 지금 위치를 무게로 평균해 격자점의 지금 자리로 삼습니다(위 식의 `x_i`). 바닥과 손의 판정은 모두 이 자리에서 합니다.

### 6A.5 손과의 접촉 (`body_contact: follow`)

1. 입자의 **겉면**이 손가락에 닿으면(중심이 반지름 1.25 mm 안) 그 입자가 쓰는 격자점 27개를 표시합니다.
2. 표시된 격자점은 손가락과 **똑같은 속도**로 움직입니다. 물체가 항복하는 재료(반죽)일 때만 재료가 버티는 만큼으로 줄어듭니다(`pulled`).

힘이나 마찰을 계산하지 않습니다. **그래서 손 안에서 미끄러지지 않고, 닿은 순간의 각도 그대로 붙습니다.** 줄무늬 끈이 납작하게 눕지 못하는 이유입니다. 대신 입자 한두 개만 닿아도 3 cm쯤을 붙잡아 잘 놓치지 않습니다. 힘으로 잡게 바꾸는 시도는 모두 실패했습니다(10.2).

`body_contact: push` 는 입자를 하나씩 밀어내고 스프링 마찰로 잡는 다른 방식입니다. 손가락 위치가 몇 mm만 틀려도 얇은 것을 놓쳐서 쓰지 않습니다.

### 6A.6 자기 접촉 (`self_contact`, 기본 켬)

BladeMaster 논문(arXiv 2609.27342)의 식 10, 11, 13을 따릅니다.

- 입자를 반지름 1.25 mm쯤의 공으로 보고, 겹치면 밀어내고 마찰로 늦춥니다.
- 첫 프레임에서 격자 두 칸(20 mm) 안에 있던 입자끼리는 원래 이어진 이웃으로 보고 제외합니다. **그래서 처음부터 20 mm 안에 겹쳐 놓인 천은 서로 밀지 않고 한 덩어리로 움직입니다.**
- 32번의 계산마다 만날 만한 짝을 다시 찾습니다.
- 어디서 붙기 시작했는지 기억하지 않아서, 오래 눌려 있으면 천천히 미끄러집니다.
- `total_lagrangian` 이 꺼져 있으면 아무 일도 하지 않습니다.

### 6A.7 항복과 구부러진 물체 (`natural`)

`natural` 은 첫 프레임의 모양에서 힘이 없는 모양으로 가는 변형입니다.

- **구부러진 채로 시작하는 물체:** `rest_shape.py` 가 끈은 곧고 천은 평평하다고 보고 처음 변형을 구합니다. "모양 유지" 값이 1이면 이 변형을 없애 첫 모양을 원래 모양으로 삼고, 0이면 곧은 모양을 원래 모양으로 삼습니다.
- **반죽:** 항복하면 `natural` 이 바뀌어 새 모양이 원래 모양이 됩니다.

### 6A.8 시간 간격

`dt = 0.45 × dx / √((λ + 2μ) / ρ)` 이고, 물체마다 그 물체에서 가장 단단한 입자로 정합니다. TLMPM은 격자가 고정되어 있어 이 조건이 변형과 상관없이 일정합니다.

### 6A.9 미분

E, ν, 첫 위치에 대한 기울기를 모두 냅니다. 32번의 계산을 한 조각으로 다시 돌리며 거꾸로 갑니다(`_taped`, `differentiate`). 첫 프레임의 위치 `X` 가 격자점까지 정하므로, 첫 위치에 대한 기울기에는 그 몫도 더해집니다.

기울기가 맞는지는 작은 차이로 잰 값과 비교하는 시험이 있습니다: 탄성, 항복, 첫 위치, 자기 접촉, `push` 접촉.

### 6A.10 설정

`configs/joint_training/hydra/mpm/empm.yaml` 의 `config` 아래에 있습니다.

| 항목 | 기본값 | 뜻 |
|---|---|---|
| `total_lagrangian` | **`true`** | 끄면 이전 MPM |
| `self_contact` | `true` | TLMPM에서만 의미가 있음 |
| `body_contact` | `follow` | `push` 는 TLMPM에서만 됨 |
| `body_friction` | `1.0` | `push` 에서만 씀 |

새 기본값으로 학습이 도는 것은 확인했습니다(3.8).

파이썬에서 바로 쓰는 법:

```python
from joint_training.empm_simulator import EMPMSimulatorConfig
simulator = EMPMSimulatorConfig(max_frames=T).build().eval()     # 기본이 TLMPM
points = simulator(material, batch)["object_points_m"]     # (B, T, N, 3), 미터
```

`material` 과 `batch` 의 모양은 `common.py` 의 `simulate` 에 그대로 있습니다.

### 6A.11 잘하는 것과 못하는 것

| 잘하는 것 | 못하는 것 |
|---|---|
| 당겨도 끊어지지 않음 (그물, 고무 장갑, 털) | 찢어지는 물체 |
| 형태가 오래 유지됨 (케이블) | 손 안에서 미끄러지는 것 |
| 늘어난 뒤에도 계산이 안정적 | 처음에 20 mm 안에 겹친 천이 서로 떨어지는 것 |
| | 두 손이 세게 누르는 곳 (입자가 뒤집힘) |

지금 이전 MPM보다 나쁜 영상(밧줄, 넥타이, 튤, 곰)이 있는 이유는 다 밝혀지지 않았습니다. 같은 물성치를 써도 TLMPM은 끌려온 밧줄이 끝에서 곧게 펴지고, 이전 MPM은 실제처럼 휜 채로 남습니다.

### 6A.12 문제가 생겼을 때 보는 순서

1. `det F ≤ 0` 인 입자가 있는가, 어디에 있는가 (대부분 손가락 옆)
2. 손가락마다 닿은 입자가 몇 개인가. 0개면 못 잡은 것
3. 첫 프레임에 손가락 사이에 물체 점이 있는가. 없으면 채워졌는가
4. 사진 위에 손과 점을 그려 위치가 맞는가
5. 혼자 두 번 돌려도 같은가. 묶어도 같은가
6. 그다음에 물성치

### 6A.13 참고한 논문

- BladeMaster (arXiv 2609.27342): 자기 접촉과 `push` 접촉
- A-ULMPM: 격자를 가끔만 갱신하는 절충. 넣지 않음
- 원본 EMPM: 재료 식, 반죽의 항복. 다른 점은 `joint_training/CHANGES_FROM_EMPM.md`

---

## 7. 물성치

### 7.1 값의 뜻

| 값 | 뜻 |
|---|---|
| E | 단단하기 (MPa). 0.001~40 사이로 제한 |
| ν | 눌렀을 때 옆으로 퍼지는 정도. 결과에 거의 영향이 없어 잘 정해지지 않음 |
| 밀도 | 무게를 잰 것이 아니라 재료의 일반적인 값 |
| 바닥 마찰 | 물체와 탁자 사이 |
| 모양 유지 | 0이면 곧은 모양이 원래 모양, 1이면 첫 프레임의 구부러진 모양이 원래 모양 |

**탄성체의 움직임은 E와 밀도의 비율로만 정해집니다.** 밀도만 바꾸면 E를 바꾼 것과 같습니다. 그래서 여기의 E는 재료의 진짜 E가 아닙니다. 얇은 천은 실제보다 두껍고 무겁게 채워지는 문제도 있습니다(튤이 1 m²당 약 400 g).

### 7.2 고르는 방법

**앞 절반의 오차만 보고 고르고, 점수는 뒤 절반으로 냅니다.** 뒤 절반을 보고 고르면 안 됩니다.

1. E/밀도 3, 10, 25, 50, 100, 300, 1000, 3000 (케이블과 나일론 로프는 10000, 30000도) × 마찰 0.1, 0.3, 1 × 모양 유지 0, 1. ν는 0.3
2. 가장 좋은 것 주변에서 E × 0.55, 1, 1.8 과 ν 0.01, 0.15, 0.3, 0.4, 0.45
3. 다시 가장 좋은 것에서 마찰 0.1, 0.3, 0.5, 1, 2 와 모양 유지 0, 0.5, 1
4. 고른 것을 **혼자, 끝까지 다시 돌려서** 앞 절반 오차가 같게 나와야 인정합니다. 다르면 다음 후보로 넘어갑니다.

한 영상에 후보가 77개(케이블과 나일론 로프는 89개)입니다.

EMPM은 1번이 다릅니다. 반죽 두 개는 E/밀도 15, 50, 150 × ν 0.3, 0.45 × 항복 150, 500, 2000 Pa × 점성 3천, 1만, 6만 Pa·s 이고(마찰 1, 모양 유지 1), 3번을 건너뜁니다. 나머지 넷은 마찰을 0.3과 1만 봅니다.

**고른 값을 학습에도 쓰려면** `configs/joint_training/hydra/materials/measured_total_lagrangian.yaml` 에도 같은 값을 적어야 합니다. `data/*.json` 은 이 폴더의 스크립트만 읽습니다. `tests/test_hydra_wiring.py` 가 이 파일의 값을 확인하니 함께 고치세요.

**이 방법의 약점.** 앞 절반에서 비슷한 후보가 여럿이고, 그 후보들이 뒤 절반에서 크게 갈립니다. 밧줄은 앞 절반 7.4 mm인 후보가 뒤 절반 26 mm이고, 앞 절반 9.3 mm인 후보가 뒤 절반 14 mm입니다.

**다시 골라 보면.** `choose_materials.py --set empm` 을 새로 돌리니 6개 중 5개는 7.4와 같은 값이 나왔고, `double_hand_rope_test` 만 다른 값(E 0.08, ν 0.45, 마찰 0.3, 모양 유지 0, 뒤 절반 33.5 mm, 7.4의 값은 32.7 mm)이 나왔습니다. 이유는 확인하지 않았습니다. 7.4의 값은 바꾸지 않았습니다.

### 7.3 최신 TLMPM 물성치 (`data/tlmpm_final.json`)

| 영상 | E (MPa) | ν | 밀도 (kg/m³) | E/밀도 (m²/s²) | 바닥 마찰 | 모양 유지 |
|---|---|---|---|---|---|---|
| `001-rope/episode_4` | 0.1155 | 0.3 | 700 | 165 | 1 | 1 |
| `002-rope-silk/episode_1` | 0.001 | 0.45 | 500 | 2 | 2 | 0 |
| `003-cable/episode_2` | 40 | 0.45 | 1500 | 26667 | 0.1 | 1 |
| `006-fur/episode_3` | 0.027 | 0.01 | 150 | 180 | 2 | 1 |
| `009-yellow-cloth/episode_4` | 0.0075 | 0.01 | 300 | 25 | 0.3 | 1 |
| `041-wrap-paper-cloth/episode_5` | 3.78 | 0.01 | 700 | 5400 | 2 | 1 |
| `042-necktie-cloth/episode_4` | 0.0012 | 0.45 | 400 | 3 | 2 | 1 |
| `044-doll/episode_1` | 0.00375 | 0.45 | 150 | 25 | 2 | 0.5 |
| `068-nylon-rope/episode_5` | 27 | 0.01 | 900 | 30000 | 2 | 1 |
| `071-climbing-rope/episode_8` | 0.27 | 0.15 | 900 | 300 | 0.5 | 0.5 |
| `078-fishing-line/episode_1` | 0.0033 | 0.45 | 1100 | 3 | 2 | 0 |
| `081-stripe-rope/episode_8` | 0.007 | 0.15 | 700 | 10 | 0.1 | 0 |
| `096-octopus/episode_8` | 0.2475 | 0.15 | 150 | 1650 | 0.5 | 1 |
| `097-pillow/episode_2` | 0.003 | 0.45 | 60 | 50 | 2 | 1 |
| `103-ice-pack-cloth/episode_9` | 0.004 | 0.15 | 400 | 10 | 0.1 | 1 |
| `124-tulle-fabric-cloth/episode_4` | 0.03 | 0.01 | 100 | 300 | 0.5 | 0 |
| `140-rubber-glove-cloth/episode_6` | 0.095 | 0.4 | 950 | 100 | 2 | 1 |
| `163-bear/episode_5` | 0.009 | 0.01 | 100 | 90 | 0.5 | 1 |
| `166-glove-green-cloth/episode_2` | 0.015 | 0.45 | 300 | 50 | 2 | 1 |
| `170-spider/episode_7` | 0.45 | 0.45 | 150 | 3000 | 2 | 0.5 |
| `181-belt/episode_9` | 0.495 | 0.01 | 900 | 550 | 0.1 | 1 |

### 7.4 EMPM (`data/tlmpm_final_empm.json`)

| 영상 | E (MPa) | ν | 밀도 | E/밀도 | 바닥 마찰 | 모양 유지 | 항복 (Pa) | 점성 (Pa·s) |
|---|---|---|---|---|---|---|---|---|
| `double_compress_playdoh_test` | 0.0195 | 0.15 | 1300 | 15 | 1 | 1 | 2000.0 | 3000 |
| `double_stretch_dough_test` | 0.165 | 0.3 | 1100 | 150 | 1 | 1 | 150.0 | 3000 |
| `double_hand_rope_test` | 0.12 | 0.3 | 800 | 150 | 0.1 | 0.5 | - | - |
| `double_lift_sloth_test` | 0.005 | 0.45 | 100 | 50 | 2 | 0 | - | - |
| `double_lift_cloth_test` | 0.01 | 0.01 | 200 | 50 | 0.3 | 0 | - | - |
| `double_tear_pita_test` | 0.006875 | 0.01 | 500 | 14 | 1 | 0 | - | - |

이전 MPM의 물성치는 `configs/joint_training/hydra/materials/measured.yaml` 입니다. **옛 손 위치에서 고른 값**이라, 새 손 위치에서의 비교가 이전 MPM에 완전히 공평하지는 않습니다.

---

## 8. 채점

| 이름 | 뜻 |
|---|---|
| `first_mm` | 1번 프레임부터 절반까지, 모든 점의 평균 거리 (mm) |
| **`second_mm`** | **절반부터 끝까지, 모든 점의 평균 거리 (mm). 이 문서의 모든 비교에 쓰는 값** |
| `still_mm` | 물체가 첫 프레임에서 움직이지 않았다고 했을 때의 뒤 절반 오차. 이것과 같으면 못 잡은 것 |
| `blew_up` | 어떤 점이든 한 프레임에 150 mm 넘게 움직이거나 값이 깨짐 |

**숫자만 믿지 마세요.** 거미는 몸통이 커서 평균이 좋지만 왼쪽 다리가 완전히 틀립니다. 반드시 `visualize.py` 로 그림을 함께 보세요.

두 번 돌린 결과는 대부분 0.1 mm 안에서 같습니다. **문어만 예외로 약 1.6 mm 흔들립니다.**

---

## 9. 결과

### 9.1 Deform360 21개

| 영상 | 물체 | 정지 | 이전 MPM | TLMPM 고르기 전 | TLMPM 최종 | 최종 − 이전 |
|---|---|---|---|---|---|---|
| `140-rubber-glove-cloth/episode_6` | 고무 장갑 | 19.7 | 15.3 | 6.7 | 6.7 | -8.6 |
| `006-fur/episode_3` | 털 | 110.2 | 17.9 | 10.2 | 10.7 | -7.1 |
| `003-cable/episode_2` | 케이블 | 71.3 | 23.8 | 17.1 | 17.4 | -6.4 |
| `170-spider/episode_7` | 거미 인형 | 21.9 | 22.9 | 14.4 | 16.6 | -6.3 |
| `009-yellow-cloth/episode_4` | 노란 천 | 114.1 | 38.6 | 32.8 | 32.8 | -5.8 |
| `096-octopus/episode_8` | 문어 인형 | 29.8 | 19.4 | 16.6 | 14.9 | -4.5 |
| `044-doll/episode_1` | 인형 | 9.4 | 8.0 | 7.8 | 7.3 | -0.8 |
| `097-pillow/episode_2` | 베개 | 22.1 | 14.6 | 14.0 | 14.2 | -0.4 |
| `078-fishing-line/episode_1` | 낚싯줄 뭉치 | 6.7 | 5.7 | 6.0 | 5.6 | -0.1 |
| `181-belt/episode_9` | 벨트 | 68.0 | 21.2 | 24.4 | 21.8 | +0.6 |
| `041-wrap-paper-cloth/episode_5` | 포장지 | 98.4 | 27.1 | 28.0 | 28.0 | +0.9 |
| `068-nylon-rope/episode_5` | 나일론 로프 | 68.7 | 13.3 | 13.9 | 14.2 | +0.9 |
| `166-glove-green-cloth/episode_2` | 초록 장갑 | 15.2 | 11.6 | 12.0 | 12.7 | +1.1 |
| `071-climbing-rope/episode_8` | 등산 로프 | 77.8 | 8.2 | 9.8 | 9.3 | +1.2 |
| `103-ice-pack-cloth/episode_9` | 아이스팩 | 40.8 | 19.6 | 21.9 | 20.8 | +1.2 |
| `002-rope-silk/episode_1` | 실크 끈 | 35.8 | 23.4 | 26.0 | 26.0 | +2.5 |
| `163-bear/episode_5` | 곰 인형 | 23.4 | 25.6 | 28.2 | 28.3 | +2.7 |
| `081-stripe-rope/episode_8` | 줄무늬 끈 | 60.4 | 17.7 | 20.5 | 20.7 | +3.1 |
| `042-necktie-cloth/episode_4` | 넥타이 | 37.9 | 15.2 | 22.8 | 21.5 | +6.4 |
| `124-tulle-fabric-cloth/episode_4` | 튤 | 88.1 | 52.0 | 57.5 | 66.7 | +14.8 |
| `001-rope/episode_4` | 굵은 밧줄 | 121.9 | 11.1 | 26.1 | 26.7 | +15.6 |
| **평균** |  | 54.4 | **19.62** | **19.84** | **20.14** | +0.52 |
| **중앙값** |  |  | 17.85 | 17.10 | 17.37 |  |

1 mm 넘게 좋아진 것 6개, 나빠진 것 9개, 나머지 6개는 1 mm 안입니다. 터진 영상은 없습니다. "TLMPM 고르기 전"은 `tlmpm_before_refit.json` 으로 돌린 것입니다.

### 9.2 EMPM 6개

| 영상 | 프레임 | 초 | 점 수 | 이전 MPM | TLMPM |
|---|---|---|---|---|---|
| `double_compress_playdoh_test` | 165 | 5.5 | 1509 | 10.2 | 7.3 |
| `double_stretch_dough_test` | 155 | 5.2 | 1488 | 34.7 | 37.3 |
| `double_hand_rope_test` | 200 | 6.7 | 1353 | 33.5 | 32.7 |
| `double_lift_sloth_test` | 62 | 2.1 | 4782 | 22.1 | 23.8 |
| `double_lift_cloth_test` | 200 | 6.7 | 6175 | 39.1 | 32.4 |
| `double_tear_pita_test` | 165 | 5.5 | 1270 | 14.4 | 12.9 |
| **평균** |  |  |  | **25.66** | **24.41** |

### 9.3 100개 요약

| 묶음 | 개수 | 이전 MPM 평균 / 중앙값 | TLMPM 평균 / 중앙값 | 이전 터짐 | TLMPM 터짐 | TLMPM이 1 mm 넘게 좋음 | 나쁨 |
|---|---|---|---|---|---|---|---|
| 비교 가능한 전부 | 94 | 69.8 / 21.5 | 52.1 / 20.4 | 5 | 1 | 45 | 20 |
| 정답을 믿을 만한 것 | 74 | 48.9 / 20.5 | 29.9 / 19.5 | 4 | 1 | 34 | 16 |
| 그중 둘 다 안 터진 것 | 70 | 25.8 / 19.0 | 24.4 / 19.1 | 0 | 0 | 31 | 15 |

터진 영상. TLMPM: `088-snake/episode_6`. 이전 MPM: `088-snake/episode_6`, `091-net-cloth/episode_8`, `092-squirrel/episode_9`, `109-pouch-cloth/episode_3`, `183-shower-cap-transparent-cloth/episode_7`.

100개는 물성치가 모두 같으므로 **절대 점수보다 두 방식의 차이와 터지는지를 보는 용도**입니다. 평균은 터진 영상에 크게 끌려가니 중앙값을 함께 보세요.

### 9.4 영상별로 알려진 문제

| 영상 | 보이는 문제 | 아는 원인 |
|---|---|---|
| `001-rope` | 끝이 휘어 처짐 | 물성치를 잘못 고름(모양 유지 1). 손가락 끝을 가로지르는 밧줄 끝부분이 데이터에 없음 |
| `124-tulle` | 실제는 접혀 들리는데 텐트처럼 늘어짐 | 못 찾음. 첫 프레임 점의 47%가 비어 있음. E, 밀도, 두께, 격자, 무는 깊이는 아님 |
| `170-spider` | 왼쪽 다리 아래쪽이 손에서 떨어져 옆 다리에 끌려다님 | 손이 가린 자리의 다리가 가늘게 채워짐 |
| `081-stripe-rope` | 손 옆에서 안쪽으로 꺾임 | 납작한 띠가 비스듬히 닿은 각도 그대로 붙음. 실제는 미끄러져 납작하게 물림 |
| `042-necktie` | 손 근처가 어긋남 | 데이터에 손 뒤쪽 꼬리가 없고, 손 근처 정답 점도 꼬리를 따라 미끄러짐 |
| `163-bear` | 가만히 둔 것보다 나쁨 | 못 찾음 |
| `096-octopus` | 돌릴 때마다 조금 다름 | 손가락 하나가 입자 1~10개로 잡고 있음. 다리 두께 8 mm, 패드 간격 11 mm |

---

## 10. 시도한 것들과 결론

**같은 것을 다시 하지 않도록** 적습니다.

### 10.1 남긴 것

| 한 일 | 효과 |
|---|---|
| TLMPM | `091-net-cloth` 처럼 당기면 끊어지던 것이 이어짐 (60 → 17~26 mm) |
| 마커로 손 위치 | 약 1 cm 틀리던 것을 고침 |
| 촉각이 한쪽이라도 느끼면 채우기 | 전혀 못 잡던 초록 장갑, 낚싯줄, 포장지 한쪽 손이 잡힘 |
| 자기 접촉 기본 켬 | 곰 인형 27.7 → 25.8 |
| 닿는 거리를 입자 반지름으로 | 문어 21.5 → 15.2, 털 15.6 → 10.2 |
| **물체마다 자기 시간 간격** | 아래 11.1의 버그 수정 |
| 처음 평형 계산 끔 | 같은 영상이 매번 다르게 나오던 것이 없어짐 |

### 10.2 버린 것

| 시도 | 결과 |
|---|---|
| 접촉 `push` (입자를 하나씩 밀어냄, BladeMaster 방식) | 얇은 것을 놓침. 코드에는 선택지로 남아 있음 |
| 스프링 접촉, 미는 힘 한계 | 효과 없음. 삭제 |
| 표면 잡기, 오므리는 속도 빼기 | 문어만 고치고 규칙이 복잡해짐. 삭제 |
| 옆으로 끄는 힘을 80 kPa로 제한 | 문어는 막고 EMPM 피타를 터뜨림. 삭제 |
| 같은 한계를 재료의 전단 탄성률로 | 노란 천, 피타, 그물이 미끄러짐. 삭제 |
| 손 움직임 다듬기 (가우시안 2프레임) | 나일론 로프만 좋아짐 |
| Coulomb 마찰로 잡기 | 시험한 7개 모두 놓침. 삭제 |
| 닿은 비율만큼만 따라가기 | 시험한 5개 모두 나빠지고 4개는 놓침. 삭제 |
| 평형 계산을 끝까지 풀기 | 튤 49초, 거미 90초. 튤은 그래도 매번 다름 |

**힘에 기대는 접촉은 계속 실패했습니다.** 우리가 아는 것은 손가락의 위치뿐이고 누르는 힘은 모르기 때문입니다.

### 10.3 튤에서 확인한 것

| 바꾼 것 | 뒤 절반 오차 |
|---|---|
| 지금까지 가장 좋은 물성치 (E/밀도 25, 마찰 0.3) | 50.9 |
| 밀도 100 → 20, E/밀도 25~50,000 | 50.9보다 좋아지지 않음 |
| 점을 한 면으로 모으기 | 이미 0.2 mm 안이라 바뀔 것이 없음 |
| 격자 5 mm | 59.6 (E/밀도 300) |
| 무는 깊이 4배 | 52.9 |
| 구멍을 매끈한 면으로 메우기 | **48.2** (E/밀도 100, 마찰 1). 임시 코드이고 저장소에 없음 |

---

## 11. 꼭 알아야 할 함정

### 11.1 여러 물체를 묶으면 결과가 달라지던 버그 (고침)

예전에는 묶음에서 **가장 단단한 물체가 모두의 시간 간격을 정했습니다.** 같은 물체도 무엇과 묶이느냐에 따라 넥타이는 20 mm까지 달랐고, 노란 천은 E에 대한 기울기의 부호가 반대로 나왔습니다. **이전 MPM에도 있던 버그이고, 그 전에 한 묶음 학습과 물성치 고르기는 모두 영향을 받았습니다.**

지금은 물체마다 자기 간격을 쓰고 먼저 끝난 물체가 기다립니다. 21개 모두 묶은 결과가 혼자 돌린 것과 같습니다(입자 평균 차이 최대 0.04 mm). `tests/test_reference_mpm.py` 의 `test_a_scene_moves_the_same_whatever_it_is_batched_with` 가 이것을 지킵니다.

**`371cd1a` 에는 이 수정이 없습니다.** 이 버전으로 묶어서 돌린 결과는 믿지 마세요.

### 11.2 결과는 시간 간격에 민감합니다

혼자 돌려도 한 프레임을 더 잘게 나누면 결과가 바뀝니다. 앞 24프레임에서 가장 많이 다른 입자 기준으로 넥타이 27 mm, 실크 끈 15 mm까지 달라졌습니다. 격자와 입자가 속도를 주고받을 때마다 조금씩 느려지기 때문입니다. **아직 고치지 않은 한계입니다.**

### 11.3 고른 물성치는 반드시 다시 돌려 확인하세요

한 번은 27개를 한 프로그램에서 이어 고르다가 케이블의 "모양 유지 0"에 1의 결과가 적혔습니다. 기록은 17.3 mm인데 실제로는 61.2 mm였습니다. **원인은 끝내 찾지 못했습니다.** 그 뒤로는 영상마다 새로 계산하고, 고른 값을 한 번 더 돌려 확인합니다. `choose_materials.py` 는 확인을 자동으로 하지만 여러 영상을 한 프로그램에서 이어 돌립니다. 걱정되면 영상마다 따로 부르세요.

### 11.4 그 밖에

- `measured.yaml` 은 이전 MPM과 옛 손 위치에 맞춘 것, `measured_total_lagrangian.yaml` 은 TLMPM과 새 손 위치에 맞춘 것입니다.
- 두 방식의 물성치를 서로 바꿔 쓰지 마세요. 이전 MPM은 격자가 저절로 무르게 만드는 효과가 있어 맞는 E가 다릅니다.
- 21개 중 일부만 끝났을 때의 평균을 전체 평균과 비교하지 마세요. 어려운 영상이 먼저 끝나 나빠 보입니다.
- Warp 1.8.1의 `wp.HashGrid` 를 쓴 뒤에는 다음 실행이 메모리 오류로 죽을 수 있습니다. 그래서 자기 접촉은 직접 만든 표를 씁니다.

---

## 12. 남은 일

1. **물성치를 고르는 방법.** 앞 절반에서 비슷한 후보 중 하나를 운으로 고르고 있습니다. 밧줄이 대표적입니다.
2. **넓은 구멍 메우기.** 지금 채우기는 큰 구멍에 네모 조각을 흩어 놓습니다. 튤과 포장지에서 보입니다. 이어진 면으로 메우는 것이 다음 제안이었고, 아직 승인받지 않았습니다.
3. **손이 가린 자리의 굵기.** 거미 다리처럼 점이 조금이라도 있으면 채우지 않아 가늘어집니다.
4. **마커 없는 영상과 예측할 때의 손.** 지금은 마커와 촉각에 기댑니다.
5. **폭발.** 최종 코드에서 터진 영상은 9.3에 있습니다. 앞서 시험할 때 샤워캡(`183-shower-cap`)은 자기 접촉을 켰을 때만 8번 중 3번 터졌으니, 한 번 안 터졌다고 풀린 것은 아닙니다.
6. **학습 다시 하기.** 11.1의 버그를 고치기 전에 한 묶음 학습은 다시 해야 합니다.
7. **속도.** 6.4 참고.

---

## 13. 사용자가 정한 규칙

이 프로젝트를 이어받는 사람과 에이전트가 지켜야 합니다.

1. **일반성이 먼저입니다.** 특정 영상이나 물체, 상황에만 맞는 규칙을 넣지 않습니다. 숫자가 나빠지더라도 하나의 물리 규칙을 씁니다.
2. **결과가 바뀌는 변경은 먼저 물어봅니다.** 버그를 고칠 때도 무엇이 바뀌는지 말합니다.
3. **입자 수를 줄이지 않습니다.** 시간 계수는 0.45입니다.
4. **TLMPM을 씁니다.** 상수를 바꿔 가며 맞추지 말고 원인을 고칩니다.
5. **추측은 추측이라고 말하고, 숫자를 맞추기 전에 입력이 맞는지 사진으로 확인합니다.**
6. 촉각, 마커, 손으로 표시한 손끝은 라벨입니다. 예측의 입력이 아닙니다.
7. 시키지 않은 실험을 하지 않습니다. 끝난 일은 `codex/physgm-empm-4-1` 에 푸시하되, 시킬 때만 합니다.
8. 원본 `empm/` 과 `Deform360/` 폴더는 고치지 않습니다.
9. 저장소가 공개이니 서버 주소, 키 경로, 이메일, 집 폴더 경로를 커밋하지 않습니다.
10. 새 설정은 껐을 때 이전과 똑같아야 합니다.

---

## 부록 A. 100개 목록과 결과

오차는 뒤 절반(mm)이고, 물성치는 모두 같습니다(`shared`). "정지"는 물체가 전혀 안 움직였다고 했을 때의 오차입니다.

| 영상 | 프레임 | 초 | 손 | 정지 | 이전 MPM | TLMPM | 비고 |
|---|---|---|---|---|---|---|---|
| `002-rope-silk/episode_3` | 142 | 4.70 | 1 | 48.4 | 21.0 | 21.3 |  |
| `006-fur/episode_7` | 75 | 2.46 | 2 | 77.1 | 6.2 | 5.7 |  |
| `011-green-cloth/episode_4` | 332 | 11.03 | 1 | 156.1 | 41.0 | 39.4 |  |
| `012-hat-cloth/episode_3` | 314 | 10.43 | 1 | 70.0 | 23.9 | 25.9 |  |
| `013-glove-cloth/episode_5` | 220 | 7.30 | 1 | 68.3 | 25.1 | 19.7 |  |
| `014-glove-vinyl-cloth/episode_2` | 158 | 5.23 | 1 | 23.4 | 15.4 | 20.3 |  |
| `018-trashbag-cloth/episode_3` | 132 | 4.36 | 1 | 72.1 | 68.2 | 28.9 |  |
| `022-handkerchief/episode_8` | 113 | 3.73 | 2 | 67.2 | 27.9 | 20.6 |  |
| `024-glass-cleaner-cloth/episode_7` | 114 | 3.76 | 2 | 14.2 | 13.1 | 11.2 |  |
| `027-umbrella-bag-cloth/episode_0` | 139 | 4.60 | 1 | 26.3 | 9.6 | 12.5 |  |
| `027-umbrella-bag-cloth/episode_6` | 88 | 2.90 | 2 | 19.9 | 9.1 | 10.7 |  |
| `028-ziplog-cloth/episode_1` | 156 | 5.17 | 1 | 22.0 | 22.8 | 22.3 |  |
| `030-foam-flat-cloth/episode_1` | 116 | 3.83 | 1 | 16.8 | 19.0 | 20.0 |  |
| `031-cotton-cloth/episode_1` | 82 | 2.70 | 1 | 14.3 | 365.7 | 389.8 | 정답 의심 |
| `031-cotton-cloth/episode_4` | 123 | 4.06 | 1 | 16.5 | 582.4 | 485.0 | 정답 의심 |
| `031-cotton-cloth/episode_5` | 93 | 3.07 | 2 | 8.6 | 402.6 | 399.9 | 정답 의심 |
| `034-plastic-bag-cloth/episode_3` | 131 | 4.33 | 1 | 28.7 | 20.9 | 22.3 |  |
| `034-plastic-bag-cloth/episode_8` | 108 | 3.57 | 2 | 45.3 | 216.3 | 208.1 |  |
| `035-wipe-cloth/episode_8` | 104 | 3.44 | 2 | 19.7 | 20.4 | 14.0 |  |
| `037-mop-cloth/episode_3` | 137 | 4.54 | 1 | 99.7 | 37.2 | 34.6 |  |
| `038-black-bag-cloth/episode_2` | 118 | 3.90 | 1 | 9.3 | 15.7 | 15.7 |  |
| `038-mat-cloth/episode_2` | 157 | 5.20 | 1 | 13.5 | 24.6 | 23.4 |  |
| `040-paper-cloth/episode_1` | 155 | 5.13 | 1 | 17.4 | 19.1 | 23.3 |  |
| `040-paper-cloth/episode_9` | 352 | 11.70 | 2 | 51.6 | 43.9 | 52.0 |  |
| `043-dog/episode_5` | 188 | 6.23 | 2 | 43.6 | 33.2 | 34.4 |  |
| `043-dog/episode_7` | - | - | - | - | - | - | 못 씀 |
| `045-cat/episode_1` | 91 | 3.00 | 1 | 23.9 | 15.3 | 9.1 |  |
| `049-ball/episode_2` | 1 | - | 1 | - | - | - | 못 씀 |
| `050-boxing/episode_9` | 66 | 2.17 | 2 | 6.5 | 8.0 | 8.6 |  |
| `051-cube/episode_5` | 2 | 0.04 | 2 | 0.1 | 0.4 | 0.4 | 정답 의심 |
| `053-squeezer/episode_1` | 85 | 2.80 | 1 | 12.4 | 12.5 | 12.5 |  |
| `055-lettuce-cloth/episode_0` | 192 | 6.37 | 1 | 41.1 | 29.6 | 30.9 |  |
| `055-lettuce-cloth/episode_3` | 98 | 3.23 | 1 | 75.3 | 57.5 | 13.4 |  |
| `057-kitchen-sponge/episode_7` | 78 | 2.57 | 2 | 40.4 | 23.4 | 22.4 | 정답 의심 |
| `060-bread-cloth/episode_2` | 93 | 3.06 | 1 | 57.3 | 6.9 | 6.5 |  |
| `063-flower/episode_1` | 193 | 6.40 | 1 | 25.3 | 18.1 | 30.1 |  |
| `065-pita-bread-cloth/episode_2` | 111 | 3.66 | 1 | 121.9 | 26.8 | 24.1 |  |
| `068-nylon-rope/episode_6` | 119 | 3.93 | 2 | - | - | - | 새 손 위치 없음 |
| `079-chain-metal/episode_4` | 157 | 5.20 | 1 | 87.8 | 11.0 | 14.3 | 정답 의심 |
| `080-wool/episode_2` | 122 | 4.03 | 1 | 120.3 | 17.3 | 20.4 |  |
| `081-stripe-rope/episode_4` | 116 | 3.83 | 1 | 55.8 | 48.7 | 48.1 |  |
| `082-curtain-cloth/episode_2` | 234 | 7.77 | 1 | 47.1 | 40.1 | 36.3 |  |
| `082-curtain-cloth/episode_8` | 220 | 7.30 | 2 | 50.1 | 36.1 | 34.6 |  |
| `086-cotton-scarf-cloth/episode_0` | 192 | 6.37 | 1 | 37.1 | 21.4 | 19.6 |  |
| `087-plastic-bag-blue-cloth/episode_4` | 190 | 6.30 | 1 | 90.0 | 90.0 | 90.0 | 정답 의심 |
| `088-snake/episode_6` | 300 | 9.96 | 2 | 66.3 | 383.5 | 397.7 | **TLMPM 터짐**, **이전 MPM 터짐** |
| `091-net-cloth/episode_8` | 188 | 6.23 | 2 | 34.6 | 673.6 | 17.1 | **이전 MPM 터짐** |
| `092-squirrel/episode_9` | 197 | 6.53 | 2 | 20.1 | 160.8 | 12.4 | 정답 의심, **이전 MPM 터짐** |
| `093-squeezable-fruit/episode_5` | 130 | 4.30 | 2 | 40.7 | 7.7 | 8.4 |  |
| `094-ring/episode_7` | 68 | 2.23 | 2 | 58.7 | 3.7 | 3.7 |  |
| `095-watermelon/episode_0` | 165 | 5.46 | 1 | 47.5 | 15.8 | 16.2 |  |
| `096-octopus/episode_4` | 87 | 2.87 | 1 | 31.2 | 21.5 | 19.4 |  |
| `102-stress-ball/episode_5` | 69 | 2.27 | 2 | 11.4 | 4.4 | 4.6 |  |
| `102-stress-ball/episode_7` | 78 | 2.57 | 2 | 83.1 | 5.8 | 6.1 |  |
| `103-ice-pack-cloth/episode_3` | 108 | 3.56 | 1 | 110.1 | 43.7 | 43.0 |  |
| `106-baking-mat/episode_3` | 323 | 10.73 | 1 | 94.7 | 44.5 | 31.1 |  |
| `107-mitt-cloth/episode_8` | 75 | 2.47 | 2 | 28.1 | 17.7 | 15.3 |  |
| `108-drying-mat-cloth/episode_0` | 218 | 7.23 | 1 | - | - | - | 새 손 위치 없음, 정답 의심 |
| `109-pouch-cloth/episode_0` | 188 | 6.23 | 1 | 37.0 | 25.9 | 24.4 |  |
| `109-pouch-cloth/episode_3` | 332 | 11.03 | 1 | 87.1 | 551.5 | 63.0 | **이전 MPM 터짐** |
| `114-finger-wrap-cloth/episode_9` | 338 | 11.23 | 2 | 2.1 | 161.1 | 121.2 | 정답 의심 |
| `117-bubble-wrap-cloth/episode_3` | - | - | - | - | - | - | 못 씀 |
| `120-bread-plush/episode_1` | 112 | 3.70 | 1 | 29.5 | 14.0 | 12.9 |  |
| `121-croissant-plush/episode_4` | 169 | 5.60 | 1 | 43.9 | 15.4 | 14.4 |  |
| `124-tulle-fabric-cloth/episode_8` | 112 | 3.70 | 2 | 67.5 | 36.4 | 34.7 |  |
| `125-rabbit/episode_8` | 186 | 6.16 | 2 | 35.2 | 23.0 | 40.7 |  |
| `128-stress-cube/episode_5` | 73 | 2.40 | 2 | 23.4 | 7.2 | 8.3 |  |
| `131-animal-toy/episode_1` | 65 | 2.13 | 1 | 19.7 | 62.5 | 54.9 | 정답 의심 |
| `131-animal-toy/episode_7` | 221 | 7.33 | 2 | 15.1 | 117.1 | 120.9 | 정답 의심 |
| `135-makeup-sponge/episode_9` | 195 | 6.46 | 2 | 28.2 | 6.7 | 6.8 |  |
| `140-rubber-glove-cloth/episode_5` | 151 | 5.00 | 2 | 30.3 | 15.2 | 15.9 | 정답 의심 |
| `142-shoe-sole-cloth/episode_3` | 113 | 3.73 | 1 | 99.8 | 14.8 | 9.0 |  |
| `145-rubber-toy/episode_6` | 124 | 4.10 | 2 | 11.4 | 93.9 | 91.1 | 정답 의심 |
| `147-baking-mold/episode_4` | 122 | 4.04 | 1 | 46.7 | 14.0 | 13.7 |  |
| `149-sticker-paper-cloth/episode_6` | 75 | 2.46 | 2 | 21.2 | 302.8 | 301.1 | 정답 의심 |
| `150-shredded-packing-paper-cloth/episode_6` | 155 | 5.13 | 2 | 20.5 | 13.4 | 12.2 |  |
| `151-parchment-paper-cloth/episode_1` | 134 | 4.43 | 1 | 31.8 | 18.9 | 18.9 |  |
| `153-cake/episode_7` | 63 | 2.07 | 2 | 10.3 | 10.3 | 10.4 |  |
| `153-cake/episode_8` | 63 | 2.07 | 2 | 8.3 | 8.6 | 8.9 |  |
| `156-mesh-produce-bag-cloth/episode_8` | 159 | 5.27 | 2 | 68.2 | 37.5 | 36.1 |  |
| `157-sack-cloth/episode_0` | 170 | 5.63 | 1 | 21.6 | 21.5 | 18.3 |  |
| `157-sack-cloth/episode_6` | 171 | 5.66 | 2 | 37.3 | 22.6 | 21.0 |  |
| `159-purse/episode_6` | 110 | 3.63 | 2 | 71.1 | 10.9 | 9.7 |  |
| `161-tube/episode_1` | 176 | 5.84 | 1 | 31.3 | 252.4 | 267.4 | 정답 의심 |
| `164-sheep/episode_8` | - | - | - | - | - | - | 못 씀 |
| `166-glove-green-cloth/episode_5` | 107 | 3.53 | 2 | 9.4 | 7.5 | 6.7 |  |
| `170-spider/episode_2` | 86 | 2.83 | 1 | 10.4 | 86.1 | 84.9 |  |
| `170-spider/episode_6` | 140 | 4.63 | 2 | 11.2 | 83.8 | 93.2 |  |
| `172-napkin-case-cloth/episode_5` | 121 | 4.00 | 2 | 16.5 | 130.2 | 128.2 | 촉각 없음, 정답 의심 |
| `172-napkin-case-cloth/episode_6` | 91 | 3.00 | 2 | 4.3 | 123.0 | 119.3 | 촉각 없음, 정답 의심 |
| `173-poster-paper-cloth/episode_2` | 163 | 5.40 | 1 | 105.0 | 18.0 | 14.0 | 촉각 없음 |
| `176-candy-packet-cloth/episode_3` | 134 | 4.43 | 1 | 108.0 | 20.6 | 16.4 |  |
| `177-bottle-cover/episode_4` | 100 | 3.30 | 1 | 17.5 | 13.5 | 12.6 | 정답 의심 |
| `183-shower-cap-transparent-cloth/episode_7` | 119 | 3.94 | 2 | 52.2 | 203.2 | 28.7 | **이전 MPM 터짐** |
| `184-foam-roller-thick-cloth/episode_6` | 77 | 2.54 | 2 | 16.9 | 9.2 | 9.0 |  |
| `185-cheese/episode_7` | 103 | 3.40 | 2 | 17.1 | 10.1 | 10.7 | 정답 의심 |
| `185-cheese/episode_9` | 152 | 5.03 | 2 | 41.2 | 28.5 | 26.7 | 정답 의심 |
| `187-white-bear/episode_1` | 124 | 4.10 | 1 | 24.4 | 26.5 | 40.8 |  |
| `187-white-bear/episode_8` | 98 | 3.23 | 2 | 9.7 | 13.4 | 10.3 |  |
| `188-foam-roll-small/episode_1` | 48 | 1.56 | 1 | 10.9 | 4.2 | 4.4 |  |

## 부록 B. 이전 기록

- `joint_training/CHANGES_FROM_EMPM.md`: 원본 EMPM과 무엇이 다른지, 왜 다른지.
- `joint_training/README.md`: 학습 코드의 구조와 PhysGM을 켜는 법.
