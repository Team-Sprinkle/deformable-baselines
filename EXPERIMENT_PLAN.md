# Deformable Manipulation Experiment Plan

## 1. 목표

첫 번째 목표는 AWS A10G 노드에서 PhysGM의 공개 체크포인트 추론과 제한된 MPM 시뮬레이션을 재현하는 것이다.

## 2. 현재 기준 환경

- 노드: AWS `training-g5` (`g5.xlarge`)
- GPU: NVIDIA A10G 24GB
- 저장소: `~/gitrepo/deformable-baselines`
- 기준 커밋: `8972b3d` (`Add PhysGM reproduction harness`)
- PhysGM submodule: `7722175`
- 컨테이너: `deformable-physgm:cu128`
- GPU 인덱스: 단일 GPU 노드이므로 `PHYSGM_GPU=0`

실험 시작 전에 실제 커밋, GPU 드라이버, Docker 버전과 체크포인트 SHA-256을 결과 기록에 남긴다.

## 3. Dataset

- PhysGM checkpoint pretrained on [PhysAssets](https://huggingface.co/datasets/yaya234/PhysAssets)
  - full PhysGM dataset: 50,000+ 3D assets
  - publicly released subset: 20,000+ objects, 72 GB compressed
  - source 3D assets with rendered multi-view images, camera parameters, annotated physical properties, and synthetic physics simulation videos
- EMPM released experiment dataset
  - 7 released ZIP sequences, approximately 1.79 GB compressed in total
  - multi-view RGB-D videos with camera intrinsics and calibration
  - the released ZIPs contain raw RGB-D and calibration, not ready-made trajectory targets
  - EMPM preprocessing must derive object/controller masks, MPM control-input velocities, reconstructed 3D point clouds and tracked 3D trajectories
- [Deform360](https://huggingface.co/datasets/brownu/deform360) real-world visuotactile dataset
  - current public Hugging Face snapshot: approximately 215.9 GB (201.1 GiB) hosted storage
  - 198 deformable objects across 13 categories
  - 1,980 robotic interaction sequences
  - 41 synchronized 720p RGB cameras with 360-degree coverage
  - approximately 23.3 million frames and 215.7 cumulative multi-view hours
  - bimanual tactile grippers with four 16×32 tactile sensor streams
  - paper totals describe the full collection; the public snapshot may be released in stages
  - the raw snapshot requires the released alignment and annotation stages before trajectory/control-point supervision is available

## 4. 범위

### 4.1 PhysGM + EMPM

- PhysGM 구조 유지
  - PhysGM Transformer
  - 3DGS·물성 예측
  - image/rendering loss
- image rendering loss와 trajectory loss를 함께 사용
- 두 loss를 결합했을 때 geometry·물성·dynamics 성능 평가

```mermaid
flowchart LR
    I["Posed RGB image(s)<br/>+ camera parameters"] --> T["PhysGM Transformer"]
    T --> G["Predicted 3DGS geometry"]
    T --> P["Predicted physics<br/>E · ν · material"]

    G --> M["Differentiable MPM rollout"]
    P --> M
    U["Control input u_0:T-1<br/>derived from reconstruction"] --> M

    M --> XH["Predicted 3D point trajectory"]
    XT["Observed tracked<br/>3D point trajectory"] --> LT["Trajectory loss L_traj"]
    XH --> LT

    M --> D["Dynamic 3DGS sequence"]
    D --> R["Gaussian rendering"]
    R --> LI["Image rendering loss L_img"]
    GT["GT RGB-D / views"] --> LI

    LT --> L["Combined loss<br/>L_total = λ_traj L_traj + λ_img L_img"]
    LI --> L
    L -. "training signal" .-> T
```

이 그래프는 PhysGM의 feed-forward geometry·물성 예측에 EMPM의 differentiable trajectory supervision을 결합하는 실험 아키텍처다.

#### 4.1.1 Step-by-step implementation plan

1. **기존 codebase의 I/O를 연결한다.**
   - PhysGM의 Gaussian·`E`·`ν` output과 EMPM의 point trajectory·controller input 형식을 확인한다.
   - 두 submodule은 수정하지 않고 adapter와 joint trainer를 밖에 둔다.
   - `geometry_backend: physgm | splatt3r` 설정으로 geometry backbone과 Gaussian head를 교체할 수 있게 한다.

2. **좌표계와 particle input을 맞춘다.**
   - PhysGM Gaussian means와 EMPM tracked/controller points를 같은 metric coordinate로 변환한다.
   - PhysGM의 `E`, `ν`, material과 EMPM의 고정 `rho`, volume, yield stress로 MPM을 초기화한다.

3. **PhysGM output으로 EMPM rollout을 실행한다.**
   - 먼저 gradient 없이 rollout이 끝까지 동작하는지 확인한다.
   - predicted point trajectory와 observed tracked trajectory를 비교한다.

4. **두 loss를 결합한다.**
   - `L_img`: MPM 이후 deformed 3DGS를 렌더링한 RGB MSE, LPIPS, opacity loss. 기존 static PhysGM rendering loss와 구분한다.
   - `L_traj`: EMPM의 Chamfer + tracked-point loss.
   - `L_total = L_img + λ_traj L_traj`로 physics head부터 학습하고, 필요할 때만 Gaussian head와 Transformer를 unfreeze한다.

5. **작은 실험부터 평가한다.**
   - 한 sequence overfit과 finite-gradient test를 먼저 통과한다.
   - 이후 held-out trajectory, PSNR·SSIM·LPIPS, peak memory와 GPU-hours를 PhysGM baseline과 비교한다.

#### 4.1.2 Implementation gates

- Gate 1: geometry와 controller가 같은 metric coordinate에 정렬되고 rollout이 완료된다.
- Gate 2: trajectory loss가 physics head까지 finite gradient를 전달하고 한 sequence에서 감소한다.
- Gate 3: held-out trajectory 또는 rendering metric이 PhysGM baseline보다 개선된다.

### 4.2 Splatt3R + PhysGM + EMPM

![Proposed physics-head training architecture](assets/experiment_plan/4_2_architecture.png)

- PhysGM Transformer를 Splatt3R로 교체
- Splatt3R가 image에서 3DGS geometry 생성
- EMPM의 simulation 및 trajectory loss로 물성·trajectory 최적화

#### 4.2.1 Step-by-step implementation plan

전체 구현은 PhysGM codebase와 architecture를 main scaffold로 사용한다. PhysGM의 training loop, physics-output interface와 rendering/loss 구조는 유지하고, geometry reconstruction branch와 trajectory supervision만 교체·확장한다.

1. **PhysGM geometry branch를 Splatt3R로 교체한다.**
   - PhysGM Transformer 대신 pretrained Splatt3R backbone과 point-cloud/Gaussian head를 연결한다.
   - multi-view images와 camera parameters에서 point cloud와 Gaussian geometry를 생성한다.
   - Splatt3R geometry branch는 freeze한다.

2. **Physics head를 추가한다.**
   - shared backbone feature에서 material class, `log E`, `ν`의 mean과 variance를 예측한다.
   - 첫 실험에서는 physics head만 새로 학습한다.

3. **MPM particle을 구성한다.**
   - point-cloud output을 segmentation하고 multi-view geometry를 merge한다.
   - 필요한 interior particle을 채우고 예측된 `E`, `ν`, material을 particle에 할당한다.

4. **EMPM rollout과 loss를 연결한다.**
   - Deform360 gripper motion을 MPM boundary condition으로 사용한다.
   - trajectory loss는 Deform360 tracked points, rendering loss는 MSE + LPIPS로 계산한다.
   - 두 loss의 gradient는 frozen backbone이 아니라 physics head만 update한다.

5. **작은 sequence부터 평가한다.**
   - 한 sequence overfit으로 loss와 gradient 연결을 확인한다.
   - 이후 held-out interaction에서 trajectory error, rendering metric, peak memory와 GPU-hours를 측정한다.

#### 4.2.2 Implementation gates

- Gate 1: reconstruction output으로 MPM particle과 Gaussian rendering이 생성된다.
- Gate 2: trajectory/rendering loss가 physics head에 finite gradient를 전달한다.
- Gate 3: held-out interaction에서 고정 물성 baseline보다 trajectory error가 감소한다.

### 4.3 Physics Rollout Improvement

이 실험 축은 PhysGM과 결합하기 전에 **EMPM codebase에서 바로 시작할 수 있다**. EMPM은 interaction trajectory에서 `E`, `ν`를 estimate한 뒤 MPM forward simulation을 수행한다. 현재 실험의 average displacement error는 약 **8mm**이며, estimated `E`, `ν`도 ground-truth label과 큰 차이가 관측된다.

핵심 목표는 material estimation만 개선하는 것이 아니라, EMPM의 physics transition `(state, action, material) → next state`를 훨씬 더 정확하게 만드는 것이다. MPM을 출발점으로 사용하되, MPM의 accuracy ceiling이 확인되면 다른 physics/dynamics module로 교체할 수 있다.

1. **EMPM baseline의 오차를 분해한다.**
   - estimated `E`, `ν`와 ground-truth `E`, `ν`를 각각 넣어 동일 rollout을 실행한다.
   - parameter-estimation error와 forward-simulation error를 분리한다.

2. **Trajectory와 image rendering을 함께 supervise한다.**
   - trajectory loss: Chamfer + tracked-point displacement error.
   - rendering loss: differentiable Gaussian rendering의 MSE + LPIPS.
   - `L_total = λ_traj L_traj + λ_img L_img`로 학습하되 핵심 평가는 physics rollout accuracy로 둔다.

3. **현재 MPM의 simplification을 점검한다.**
   - global homogeneous `E`, `ν` 가정과 spatially varying material의 부재.
   - 고정된 density, particle volume, yield stress와 constitutive material model.
   - grid resolution, simulation timestep과 numerical damping.
   - 단순화된 gripper collider, boundary condition, contact와 friction.
   - initial geometry, surface/interior particle construction과 observation-to-particle correspondence.

4. **Physics rollout module을 개선하거나 교체한다.**
   - 먼저 MPM의 material, contact, boundary와 discretization을 개선한다.
   - MPM만으로 정확도가 충분하지 않으면 FEM, XPBD, learned residual 또는 hybrid physics module을 동일 interface 아래 비교한다.
   - 어떤 solver를 쓰더라도 동일 initial state, gripper action과 loss로 비교한다.

5. **동일한 held-out interaction에서 평가한다.**
   - average displacement error, Chamfer distance와 rendering metric.
   - `log E`, `ν` error와 parameter stability.
   - peak memory, rollout time과 GPU-hours.

첫 목표는 현재 **8mm average displacement error보다 일관되게 낮은 held-out error**를 달성하는 것이다. 최종 기여는 특정 MPM parameter tuning이 아니라 deformable-object physics rollout step 자체의 정확도 개선이다.

### 4.4 PhysGM Training and Compute Optimization

PhysGM의 **32×A100 training cost**를 줄이면서 geometry, rendering과 physics prediction 성능을 유지하는 것이 목표다.

- **Profile:** module별 time·memory를 측정해 MPM forward simulation이 실제 bottleneck인지 확인한다.
- **Optimize:** MPM rollout caching·batching과 particle/grid 설정을 개선하고, staged freezing, mixed precision과 checkpointing을 적용한다.
- **Evaluate:** PSNR·LPIPS·geometry·물성 성능과 GPU 수·peak memory·GPU-hours의 trade-off를 32×A100 기준과 비교한다.

공통 제외:

- PhysAssets 전체 학습
- 논문 수준의 전체 데이터셋 평가
- 장시간 hyperparameter search
- `outputs/` 결과의 Git 커밋

## 5. 사전 준비

1. 저장소와 submodule 상태를 확인한다.

   ```bash
   cd ~/gitrepo/deformable-baselines
   git status --short --branch
   git submodule status PhysGM
   ```

2. 공개 체크포인트를 다음 위치에 둔다.

   ```text
   PhysGM/checkpoints/checkpoint.pt
   ```

3. 체크포인트의 크기와 SHA-256을 기록한다.

   ```bash
   sha256sum PhysGM/checkpoints/checkpoint.pt
   ```

4. Docker image를 빌드한다.

   ```bash
   docker build -t deformable-physgm:cu128 \
     -f docker/physgm/Dockerfile docker/physgm
   ```

## 6. 실험 단계

### E0 — 환경 smoke check

목적: 컨테이너에서 A10G, CUDA와 PyTorch가 정상적으로 보이는지 확인한다.

통과 조건:

- 컨테이너가 A10G를 인식한다.
- CUDA initialization 오류가 없다.
- 저장소와 체크포인트가 읽힌다.

### E1 — PhysGM 공개 예제 추론

```bash
PHYSGM_GPU=0 bash scripts/physgm/run_example.sh
```

수집 항목:

- 종료 코드와 wall-clock time
- 최대 GPU memory 사용량
- 예측 Gaussian 개수
- 예측 물성치 `E`, `ν`, material class
- 생성된 render 및 PLY 파일
- warning, NaN, CUDA OOM 여부

통과 조건:

- 프로세스가 정상 종료한다.
- 결과가 `outputs/physgm/results/cake/`에 생성된다.
- 출력 tensor와 물성치에 NaN 또는 Inf가 없다.

### E2 — 제한된 MPM simulation

```bash
PHYSGM_GPU=0 bash scripts/physgm/run_smoke_simulation.sh
```

기준 설정:

- 최대 50,000 Gaussians
- 50 frames
- `frame_dt=0.04`
- particle filling 비활성화

수집 항목:

- simulation 및 rendering 시간
- 최대 GPU memory 사용량
- 생성 frame 수
- 중간 상태의 NaN, Inf 및 경계 이탈 여부
- 결과 영상의 시간적 연속성과 육안상 artifact

통과 조건:

- 50 frames가 모두 생성된다.
- 시뮬레이션이 CUDA OOM 없이 종료한다.
- 결과가 정지 영상의 반복이 아니며 deformation이 시간적으로 연속적이다.
