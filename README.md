# 목적
---
세 가지 양자 오류 정정 코드를 세 가지 하드웨어 플랫폼에서 돌리고, 여러 디코더의 logical error rate를 같은 지표로 비교하는 파이프라인이다.
- 공식 지표는 head-LER이다. 디코더의 logical head가 낸 logical Z flip 예측과 실제 flip이 다른 비율이고, 시뮬레이션과 실기기 양쪽에서 계산한다.
- ECR(시뮬레이션 전용)과 parity_LER은 진단용으로만 함께 기록한다.
- 디코더 구성은 ML 디코더 9종(`cnn`, `gcn`, `gcnii`, `gat`, `appnp`, `appnp_kcs`, `gnn`, `graph_transformer`, `graph_mamba`), MWPM 기준선, 하이브리드 2종(MWPM+ML, ML+MWPM), NVIDIA pre-decoder(Accurate, Fast, surface 한정)다. `config.json` 스윕은 8종을 학습하고 `appnp_kcs`는 요청할 때만 돌린다.
- 이 저장소는 Heavy-hex_Surface_Code 저장소를 바탕으로 KCS 저장소의 벤치마크 구조를 옮겨 온 것이다. 아래 "현재 구현 상태"가 지금 실제로 동작하는 범위다.
- KCS 저장소의 기존 결과(QCE26)는 18큐빗 heavy-hex 회로와 ECR 지표 기준이다. 이 저장소는 37큐빗 heavy-hex 회로와 head-LER 기준이라 두 결과를 직접 비교하지 않는다.
# ibm_yonsei의 중간 측정 문제
---
ibm_yonsei는 on-prem IBM Nighthawk이고 인스턴스는 `Yonsei_2026_2nd_semester`다. 2026-11-18부터 2026-11-20까지 `diag/mcm_probe.py`로 이 장비를 측정했고, 표면 코드 d=3 잡이 쓰는 17개 큐빗 74 ~ 116에 프로브를 돌렸다(잡 `dbuk34tarooc73fk3ue0`, `dc0033eq4uuc73a1rc30`, 프로브당 4000 shots). 결과는 아래와 같다.
- 단일 측정 자체는 정상이다. readout 오류는 캘리브레이션 값대로 약 0.02다.
- 상태 1인 큐빗을 중간에서 측정하면 측정마다 1 population이 약 9%씩 사라진다. 같은 큐빗을 5회 연속 측정했을 때 1을 읽은 비율이 0.979, 0.896, 0.803, 0.726, 0.662였다. 캘리브레이션으로 만든 노이즈 모델은 매회 약 0.98을 예측한다. 큐빗 간 편차도 크다(마지막 측정에서 1을 읽은 비율이 qubit 84에서 0.43, qubit 103에서 0.86).
- 측정 직후의 X 게이트는 약 20% 확률로 틀리고 기대값은 약 2%다. 측정 직후의 CX도 열화된다.
- 중첩 상태인 큐빗의 이웃을 측정하면 그 큐빗의 위상이 대부분 사라진다. 결맞음 인자가 기대값 약 0.96이 아니라 약 0.20이다.
- 측정 뒤에 0.5 ~ 4 us의 idle 지연을 넣어도 도움이 되지 않는다. X 오류는 0.20 그대로이고 이웃의 위상 손실은 더 커져 결맞음 인자가 0.20에서 0.07로 떨어진다. 측정을 같은 길이(1.78 us)의 idle로 바꾸면 정상 결과가 나오므로 원인은 측정 연산 자체다. 동적 디커플링(XX4)도 효과가 없었다.
- heavyhex와 surface의 하드웨어 회로는 cycle 사이에 reset 없이 ancilla를 재사용하고 데이터 큐빗이 매 cycle 이웃 ancilla의 측정을 겪으므로 이 문제를 그대로 받는다. 그래서 2026-11-18 잡에서는 첫 중간 측정 이후 detector가 무작위가 됐고 LER이 약 0.5였다. 그 잡들의 결과는 무효다.
- 장비 상태는 2026-11-20 이후 바뀌었을 수 있으므로 실제 잡을 내기 전에 반드시 다시 확인한다.
heavyhex나 surface 실제 잡을 내기 전에 아래 절차로 배치된 큐빗을 검사하고, `m5`, `mxm`, `spectator`, `cx_after` 테스트가 무노이즈 기대값에 가까운지 확인한다.
```bash
# 1) 표면 코드 d=3 배치를 dry-run으로 만들고 그 배치를 프로브에 넘긴다 (keys.json 필요)
python hardware/run_hw.py submit --backend ibm_yonsei --code surface --distance 3 --dry-run
#    -> hardware/runs/ibm_yonsei_<타임스탬프>_dryrun/job.json, coupling.json
# 2) 프로브 회로를 무노이즈 Aer로 먼저 검증한다
python diag/mcm_probe.py selftest --layout-json hardware/runs/<run>/job.json
# 3) 같은 배치에 프로브 잡을 제출한다 (실제 QPU 잡)
python diag/mcm_probe.py submit --backend ibm_yonsei --layout-json hardware/runs/<run>/job.json --shots 4000 --out hardware/runs/<probe run>
# 4) delay 계열은 measurement를 같은 길이의 idle로 바꾼 대조군까지 돌린다. 별도 폴더에 낸다
python diag/mcm_probe.py submit --backend ibm_yonsei --layout-json hardware/runs/<run>/job.json --shots 4000 --suite delay --dd-variants none --out hardware/runs/<probe run delay>
# 5) 결과를 분석한다
python diag/mcm_probe.py analyze --out hardware/runs/<probe run>
python diag/mcm_probe.py analyze --out hardware/runs/<probe run delay>
```
- `selftest`는 프로브를 무노이즈 Aer에서 재생해 모든 테스트가 1.0인지 본다. 실패한 unit 행이 있으면 0이 아닌 종료 코드를 낸다.
- `submit`은 `--out` 디렉터리에 `probe.json`과 `circuits.qpy`를 쓴다. `probe.json`이 이미 있으면 덮어쓰지 않고 멈춘다.
- `analyze`는 `summary.csv`를 쓰고, `--simulate noiseless`를 주면 `summary_noiseless.csv`를 쓴다.
- delay 계열의 기본 지연 목록은 `--delays-us 0,0.5,1,2,4`다.
# 처음 받는 사람을 위한 순서
---
1. 환경을 만든다. 명령은 아래 "환경" 절에 있고 환경 이름은 `KCS2`다.
2. `keys.example.json`을 `keys.json`으로 복사하고 값을 채운다. IBM은 `ibm_API`와 `ibm_instance`, IonQ는 `IonQ_API`다. `keys.json`은 git에 올라가지 않는다.
3. 규약 게이트를 돌려 전부 ALL PASS인지 확인한다. 아래 "실행 순서"의 게이트 명령 세 줄이다.
4. QPU 없이 스모크로 전체 경로를 확인한다. 데이터셋은 `--smoke`, 학습은 `--smoke`, 하드웨어는 `--dry-run`을 쓴다. 파이프라인 전체는 `SMOKE=1 sbatch pipeline.sbatch`로 돌리고, 이때 QPU 제출은 dry-run이다.
5. 실제 실행으로 넘어간다. `sbatch pipeline.sbatch`와 `LOOPS=N sbatch pipeline.sbatch`는 3단계에서 **실제 QPU 잡을 제출한다**. 기본 설정에서 heavyhex와 surface가 `ibm_yonsei`로 제출되므로, 먼저 위 "ibm_yonsei의 중간 측정 문제" 절의 프로브 절차를 끝낸다.
- 학습만 하고 싶으면 파이프라인을 돌리지 말고 `train.py`를 조합별로 직접 실행한다. 예를 들어 `CUDA_VISIBLE_DEVICES=0 python train.py --code color --distance 3 --mwpm`이다.
# 코드와 플랫폼
---
| 코드 | `--code` | `--distance` | 플랫폼 | 기본 백엔드 |
|---|---|---|---|---|
| heavy-hex surface code | `heavyhex` | 33, 35, 53 | IBM Nighthawk | `ibm_yonsei` |
| rotated surface code | `surface` | 3, 5 | IBM Nighthawk | `ibm_yonsei` |
| color code | `color` | 3, 5 | IonQ Forte-1 | `ionq_forte1` |
- 기본 백엔드는 `config.json`의 `pipeline.backends`다. 2026-11-18부터 heavyhex와 surface 모두 `ibm_yonsei`(Nighthawk, 12x10 정사각 격자)이고, heavy-hex 패치는 정사각 격자의 부분 그래프로 배치된다. Heron(`ibm_boston` 등)은 `--backend`로 고를 수 있다.
- `keys.json`의 `ibm_instance`에 없는 백엔드는 같은 계정의 다른 인스턴스에서 찾는다. ibm_yonsei는 on-prem 인스턴스에 있다.
- heavyhex의 distance는 (dx, dz)를 두 자리 수로 적는다. 33은 (3,3), 35는 (3,5), 53은 (5,3)이고, 3은 33의 줄임으로 받는다.
- heavyhex (3,5)와 (5,3)는 보류 상태이고 데이터셋, 학습, 게이트, 제출 경로가 없다. `config.json`은 35와 53을 계속 나열하고 파이프라인은 skip 줄을 출력한다. 현황은 `docs/heavyhex_general_status.md`에 있다.
- 파일 이름의 distance 태그는 `dataset_generation.distance_tag` 하나가 정한다. heavyhex (3,3)은 `d3`, (3,5)는 `d35`, (5,3)은 `d53`이고 surface와 color는 `d3`, `d5`다.
# 현재 구현 상태
---
| 항목 | 상태 |
|---|---|
| heavyhex (3,3) 회로, 데이터셋, 게이트, 하드웨어 경로 | 동작 |
| surface d=3, d=5 회로, 데이터셋, 게이트, 하드웨어 경로 | 동작 |
| heavyhex (3,5), (5,3) | 보류, 코드 정의와 하드웨어 회로 생성기만 있음 |
| color d=3, d=5 회로, 데이터셋, 게이트 | 동작 |
| color 하드웨어 경로 (IonQ provider) | dry-run까지 확인, 실제 제출은 IonQ 키 필요 |
| color 기준선 (`MinWeightDecoder`, d=3, d=5) | 동작 |
| Aer 캘리브레이션 실행 (heavyhex (3,3), surface d=3) | 동작 |
| 결과 집계, Spearman 분석, 그림 | 동작 |
| MWPM 기준선 (heavyhex (3,3), surface d=3, d=5) | 동작 |
| 모델 9종 레지스트리 (`appnp`, `appnp_kcs` 포함) | 동작, 스윕은 8종 |
| 하이브리드 2종 (heavyhex (3,3), surface d=3, d=5, color d=3, d=5) | 동작 |
| NVIDIA pre-decoder (Accurate, Fast, surface d=3, d=5) | 동작, 체크포인트는 따로 받아야 함 |
| 중간 측정 프로브 (`diag/mcm_probe.py`) | 동작 |
- 미구현인 (코드, distance)를 지정하면 파일을 만들기 전에 `NotImplementedError`로 멈춘다. 구현된 조합 목록은 `dataset_generation.IMPLEMENTED`다.
- `pipeline.sbatch`는 `config.json`의 `pipeline.distances`에 적힌 조합 중 구현된 것만 돌고 나머지는 건너뛴다고 출력한다.
- color 기준선은 최종 data Z syndrome의 정확한 최소 무게 조회인 `baseline/mwpm_color.py`의 `MinWeightDecoder`다. syndrome history는 쓰지 않는다. KCS 방식의 `RestrictionDecoder`는 참고용으로만 남아 있고 파이프라인 기준선으로 쓰지 않는다.
- NVIDIA 분석은 `NVIDIA(Accurate)`와 `NVIDIA(Fast)` 행을 따로 내고 `analysis/plot.py`가 둘 다 그린다. 체크포인트는 `config.json`의 `checkpoint_accurate`와 `checkpoint_fast`가 가리킨다.
- 하이브리드 평가의 기본 배치 크기는 2048이다(`decoders/hybrid.py`). 11 GB GPU에서 GraphTransformer surface d=5가 CUDA OOM을 내 8192에서 내렸다.
# 디렉터리 구조
---
- `circuits/heavyhex/` heavy-hex 회로 정의, 37큐빗 하드웨어 회로, coupling map 조회, DD
- `circuits/rotatedSurface/` rotated surface code 회로(홀수 distance 공용)와 하드웨어 임베딩
- `circuits/color/` triangular color code 정의와 하드웨어 회로
- `circuits/placement.py` 캘리브레이션을 반영한 자동 배치
- `dataset_generation/` Stim 회로 생성기, 데이터셋 생성(`make_dataset.py`), QPU 캘리브레이션 평균 프로파일(`make_qpu_avg_profile.py`), 설정 읽기와 코드·distance 축 정의(`__init__.py`)
- `model/` 모델 레지스트리(`__init__.py`), 모델 파일, 공용 손실과 그래프 기반 클래스(`common.py`), detector 그래프(`graph.py`), 데이터 로더(`data.py`)
- `decoders/` 하이브리드 디코더(`hybrid.py`), NVIDIA pre-decoder 래퍼(`nvidia_predecoder.py`)
- `diag/` 중간 측정 프로브(`mcm_probe.py`)
- `docs/` NVIDIA 저장소 API 정리(`nvidia_api_notes.md`), heavyhex 일반 경로 현황(`heavyhex_general_status.md`)
- `baseline/mwpm.py` PyMatching 기반 MWPM 기준선, `baseline/mwpm_color.py` color code용 최소 무게 디코더
- `evaluation/metrics.py` LER, ECR, parity_LER
- `hardware/run_hw.py` QPU 제출, 수거, 분석. `hardware/providers/`가 백엔드별 실행 경로(IBM, IonQ, Aer 캘리브레이션)를 맡는다
- `analysis/` 결과 집계(`gather_results.py`), 시뮬레이션과 하드웨어의 순위 상관(`spearman.py`), 그림(`plot.py`)
- `verification/` 규약 게이트 스크립트
- `tests/` pytest 테스트
- `train.py` 학습 진입점
- `pipeline.sbatch`, `train.sbatch` Slurm 스크립트
- `config.json` 설정 파일
- `environment.yml` 의존성
# 환경
---
의존성은 `environment.yml` 하나로 관리하고 환경 이름은 `KCS2`다.
```bash
mamba env create -f environment.yml -p ~/.conda/envs/KCS2
conda activate KCS2
# GraphMamba 커널 (사전 빌드 휠 두 줄, environment.yml 머리말과 동일)
pip install --no-deps https://github.com/Dao-AILab/causal-conv1d/releases/download/v1.7.0/causal_conv1d-1.7.0+cu12torch2.9cxx11abiTRUE-cp312-cp312-linux_x86_64.whl
pip install --no-deps https://github.com/state-spaces/mamba/releases/download/v2.3.2.post1/mamba_ssm-2.3.2.post1+cu12torch2.9cxx11abiTRUE-cp312-cp312-linux_x86_64.whl
python -c "import torch, mamba_ssm, causal_conv1d; print(torch.__version__, torch.cuda.is_available())"
```
- 서버의 mamba는 `-n 이름`으로 만들면 root 소유 경로에 쓰려다 실패하므로 `-p`로 만든다.
- 휠 두 줄은 `--no-deps`가 필요해 `environment.yml`에 넣지 않았다. 빠뜨리면 `mamba_ssm`이 없다.
- 휠은 Python 3.12, torch 2.9, CUDA 12, linux x86_64 조합 전용이다.
# 실행 순서
---
게이트, 데이터셋, 학습, 하드웨어 순서다. 모든 명령은 저장소 루트에서 실행한다.
```bash
# 0) 규약 게이트. ALL PASS를 확인한 뒤에만 데이터셋을 만든다
python verification/verify_equivalence.py          # heavyhex
python verification/verify_rotatedSurface.py       # surface (d=3, d=5)
python verification/verify_color.py                # color (d=3, d=5)
# 1) 데이터셋 (--code 기본 heavyhex, --distance 기본 3)
python dataset_generation/make_dataset.py --smoke
python dataset_generation/make_dataset.py --code surface
# 2) 학습
python train.py --model cnn --smoke
python train.py --code surface --model gnn
# 3) MWPM 기준선만 따로
python baseline/mwpm.py -n realistic/dp0.001_mf0.01_rf0.01_gd0.008 -p 0.005
# 4) 하드웨어 (keys.json 필요). 백엔드 이름 접두사가 실행 경로를 고른다
python hardware/run_hw.py submit --backend ibm_yonsei --code heavyhex --dry-run
python hardware/run_hw.py submit --backend ionq_forte1 --code color --dry-run
python hardware/run_hw.py all --backend aer_ibm_pittsburgh --code heavyhex   # 로컬 Aer, QPU 제출 없음
python hardware/run_hw.py collect
python hardware/run_hw.py analyze --job-id <ID>
# 5) 결과 집계와 분석
python analysis/gather_results.py     # results/gathered.csv
python analysis/spearman.py           # results/spearman.csv
python analysis/plot.py               # results/figures/
# 테스트
PYTHONDONTWRITEBYTECODE=1 python3 -m pytest -q -p no:cacheprovider tests/
```
- `submit`에 `--dry-run`을 붙이면 제출 직전까지만 수행한다. 빼면 실제 QPU 잡이 제출된다. dry-run도 배치와 coupling map을 위해 `keys.json`을 읽는다.
- 백엔드 이름이 `ibm_`로 시작하면 IBM QPU(heavyhex, surface), `ionq_`로 시작하면 IonQ(color, `ionq_forte1`과 클라우드 시뮬레이터 `ionq_sim_forte1`), `aer_ibm_<이름>`이면 그 IBM 장비의 현재 캘리브레이션으로 로컬 Aer 시뮬레이션을 한다.
- Aer 캘리브레이션 실행은 heavyhex (3,3)과 surface d=3만 받는다. surface는 열 완화까지 포함한 노이즈 모델을 쓰고, heavyhex는 37큐빗이라 stabilizer 방식으로 돌리며 열 완화를 뺀다(`job.json`의 `noise`에 기록).
- color의 하드웨어 회로는 d=3이 check마다 새 ancilla(3 cycle 25큐빗), d=5가 ancilla 2개 재사용(21큐빗, 중간 측정과 reset 필요)이다.
- `analyze`는 raw LER, MWPM, 그리고 `checkpoint/`에서 코드와 distance가 맞는 모든 체크포인트를 한 표로 낸다. NVIDIA 행은 체크포인트 파일이 있을 때만 나온다.
# 파이프라인 동작
---
- `pipeline.sbatch`는 6단계다. [1/6] 규약 게이트, [2/6] 완료된 pending QPU 잡 수거, [3/6] QPU 제출, [4/6] QPU 캘리브레이션 평균 프로파일(IBM 코드만), [5/6] 데이터셋, [6/6] 학습이다.
- 3단계는 `keys.json`에 그 백엔드의 키가 있는 (코드, distance)마다 **실제 QPU 잡을 1개씩 제출한다**. 기본 설정에서 heavyhex와 surface가 `ibm_yonsei`로 제출된다. 파이프라인을 다시 돌릴 때마다 3단계가 다시 실제 잡을 낸다.
- `set -eo pipefail`이라 한 단계가 실패하면 파이프라인 전체가 멈춘다. QPU 제출 실패는 경고만 남기고 다음 단계로 간다.
- `LOOPS=1`이 기본이다. 한 번 실행에서 제출한 잡은 다음 실행의 2단계에서 수거하거나 `python hardware/run_hw.py collect`로 직접 수거한다. `collect`는 ERROR나 CANCELLED 잡을 버리고 사유를 `hardware/collect_failed.log`에 남긴다.
- `train.py`는 config마다 `checkpoint/<...>.resume.pt`에서 이어서 학습한다. 이미 early stopping으로 끝난 config는 학습을 건너뛰고 summary만 다시 만든다. `--continue-stopped`는 그런 config를 더 학습하고 `--fresh`는 처음부터 다시 시작한다.
- 2026-11-18 ibm_yonsei 캘리브레이션에서는 유효한 surface d=5 배치가 없어 surface d=5를 제출하지 않았다. 배치 유효성 기준은 `circuits/placement.py`의 `MAX_READOUT` 0.2, `MAX_ERR1Q` 0.05, `MAX_ERR2Q` 0.15와 T1/T2 하한이다.
- `qpu/...` 노이즈 프로파일은 4단계에서 `dataset_generation/make_qpu_avg_profile.py`가 `config.json`에 자동 등록한다. 이름은 로컬 `hardware/runs/` 폴더에 묶여 있고 그 폴더는 git에 없다.
- 학습만 하고 QPU를 제출하지 않으려면 파이프라인 대신 `train.py`를 직접 조합별로 실행한다. 예를 들어 `CUDA_VISIBLE_DEVICES=<gpu> python train.py --code color --distance 3 --mwpm`이다.
# config.json
---
- `noise_profiles`는 노이즈 프로파일 레지스트리다. 4-파라미터 프로파일(`realistic/dp..._mf..._rf..._gd...`)은 직접 편집하고, `qpu/...` 항목은 `make_qpu_avg_profile.py`가 이 섹션만 갱신한다.
- `train`, `dataset`, 최상위 `cycles`는 학습 하이퍼파라미터와 데이터셋 샘플 수의 기본값이다. `cycles`는 양쪽이 함께 쓴다.
- `sweep`은 스윕 정의다. `runs`의 각 항목이 (모델, 노이즈, p, 하이퍼파라미터 덮어쓰기) 한 벌이고, 섹션이 있으면 `make_dataset.py`와 `train.py`가 자동으로 따른다. `--config none`으로 끈다. 기본 `runs`는 8종을 학습한다.
- `pipeline`은 파이프라인 고정 설정이다. `conda_env`, `codes`, `distances`(코드별 distance 목록), `backends`(코드별 백엔드), `qpu_pubs`, `profile_runs`, `shots`, `train_args`가 있다.
- `nvidia`는 NVIDIA pre-decoder 체크포인트 경로다. `checkpoint_accurate`와 `checkpoint_fast` 두 항목이 있고 저장소 루트 기준이다. 파일이 없으면 분석에서 그 행만 빠진다. 받는 방법은 `docs/nvidia_api_notes.md`에 있다.
- 우선순위는 `config.json` 기본값, CLI 인자, 스윕 run 항목 순으로 뒤가 이긴다. 예외로 `train.py`의 `-n`은 스윕의 `noise`보다 우선한다(파이프라인이 QPU 캘리브레이션 프로파일로 스윕 모델을 학습할 때 쓴다).
- 스윕의 학습 노이즈는 확정 결정 15의 세 프로파일(`dp0.001_mf0.01_rf0.01_gd0.008`, `dp0.005_mf0.02_rf0.02_gd0.015`, `dp0.01_mf0.05_rf0.05_gd0.01`)이다.
# 결과 위치
---
- 데이터셋 `dataset/<code>/<노이즈태그>/{train,test}_<dtag>_c<cycles>_p<p>_X.npz`
- 학습 로그 `results/train/{MODEL}_<code>_<dtag>_c<cycles>_p<p>_<노이즈태그>.csv`
- 학습 요약 `results/train/summary/{MODEL}_<code>_<dtag>_c<cycles>_p<p>_<노이즈태그>.csv`
- 요약 CSV의 열은 `decoder`, `ler`, `model`, `code`, `distance`, `cycles`, `noise_profile`, `p`, `error_type`, `n_shots`, `best_epoch`, `total_epochs`, `gpu_peak_alloc_mib`, `gpu_peak_reserved_mib`다. 각 행은 그 모델의 best head-LER, raw, MWPM, 하이브리드 2종 중 하나다.
- `gpu_peak_alloc_mib`와 `gpu_peak_reserved_mib`는 그 config의 CUDA peak 메모리(MiB)이고, 이어서 학습한 경우 이전 세션까지 포함한 최댓값이다. CPU 실행이거나 이 열이 생기기 전에 학습한 config는 값이 비거나 요약 단계의 값만 담긴다.
- 체크포인트 `checkpoint/{MODEL}_<code>_<dtag>_c<cycles>_p<p>_<노이즈태그>.pt`(검증 head-LER이 가장 낮을 때만 갱신)
- QPU 런 `hardware/runs/<backend>_<타임스탬프>/`. dry-run이면 폴더 이름에 `_dryrun`이 붙는다. `job.json`, `coupling.json`, `properties.json`, `circuit.qpy`가 들어 있고 `analyze`가 측정 비트를 `raw.npz`로 쓴다.
- QPU LER 리포트 `results/hardware/<backend>_<코드>_<타임스탬프>.csv`. `ler_std_over_pubs`는 PUB 간 LER 편차다.
- 집계 `results/gathered.csv`, 순위 상관 `results/spearman.csv`, 그림과 그 수치 `results/figures/`
- 위 경로는 전부 `.gitignore` 대상이다.
# 알려진 한계
---
- IonQ(color 코드 하드웨어, `ionq_forte1`)는 `--dry-run`까지만 확인했다. 실제 제출과 수거는 IonQ 키가 없어서 해 보지 않았다. Forte-1이 d=5 회로의 중간 측정과 reset을 받아들이는지 모른다. IonQ QPU는 잡당 최대 10000 shots다.
- heavyhex (3,5)와 (5,3)은 보류다. `docs/heavyhex_general_status.md`에 현황이 있다. `config.json`은 35와 53을 계속 나열하고 파이프라인은 skip 줄을 출력한다.
- color 회로는 KCS 구조를 따라 flag 큐빗이 없다. Stim이 찾은 회로 수준 distance가 d=3에서 2, d=5에서 3이라 코드 distance보다 낮다.
- NVIDIA pre-decoder와 MWPM 조합은 이 저장소의 노이즈 모델에서 MWPM 단독보다 조금 나쁘다. NVIDIA 자체 회로에서는 더 좋다. 값은 `docs/nvidia_api_notes.md`에 있다.
- Aer 캘리브레이션 실행에서 heavyhex (3,3)은 stabilizer 방식이라 열 완화가 빠진다.
- APPNP는 레지스트리에 두 변형이 있다. `appnp`(기본, 스윕 포함)는 전파 뒤에 노드별 Linear와 ReLU를 붙인 비선형 readout이다. `appnp_kcs`는 KCS 구조를 유지해 logit이 detector 비트(노드당 0/1 비트 하나)의 affine 함수이므로 parity를 표현하지 못한다. `--model appnp_kcs`나 스윕 항목 `{"model": "appnp_kcs"}`로 고른다. 2026-11-23 이전 `APPNP_` 체크포인트는 옛 구조라 새 `appnp`에 로드되지 않는다. surface d=3, p=0.005, 학습 300000 shots, 최대 15 epoch의 짧은 확인에서 두 변형 모두 raw LER 0.144에 머물렀고 CNN은 0.034, MWPM은 0.037이었다. readout 변경만으로는 그 조건에서 APPNP가 학습되지 않았다.
- 2026-11-23 이전의 Aer 캘리브레이션 실행(`aer_ibm_<device>`)은 PUB가 독립이 아니었다. PUB k에 시드 `seed + k`를 줬는데 Aer는 shot마다 `seed_simulator + shot 번호`로 시드를 정하므로, PUB k가 PUB 0을 k shot만큼 민 것과 같았다. 2026-11-23에 `hardware/providers/aer_calibrated.py`의 `sample_pubs`가 pubs x shots를 한 시뮬레이션으로 돌려 순서대로 나누도록 고쳤다. 고치기 전 `aer_*` 실행의 `ler_std_over_pubs`는 의미가 없다. 실제 QPU 결과는 영향이 없다.
# 고정 규약
---
Stim 회로와 QPU 회로는 check-value 수준에서 비트 단위로 일치해야 하고, 게이트 스크립트가 이를 검사한다.
- Stim은 ancilla를 측정 후 리셋으로 처리하고, IBM QPU는 리셋 없는 ancilla의 raw 비트를 `check_values()`의 XOR chain으로 복원한다. color(IonQ)는 ancilla가 매번 0에서 시작해 raw 비트가 곧 check 값이다.
- detector는 Z-check가 cycle 0부터, X-check가 cycle 1부터(cycle 간 XOR)이고 마지막에 final-data 기반 Z detector가 붙는다. observable은 logical Z다.
- 데이터셋 텐서는 `(2*cycles, H, W)`이고 채널은 cycle마다 Z 평면, X 평면 순서다. 모델 입력에는 final-Z detector 채널 하나가 붙어 `2*cycles + 1` 채널이 된다. CNN, 그래프 모델, MWPM이 같은 detector 정보를 본다.
- per-qubit 라벨은 final-data의 측정 flip(`stim.FlipSimulator`)이다. X-check 측정 때문에 final data의 개별 비트는 무작위이고 parity만 결정론적이기 때문이다. logical 라벨은 그 flip의 logical Z parity이며 실제 측정 비트의 parity와 같다.
- 모델 인터페이스는 `forward(x) -> (qubit_logits, logical_logits)`, 모듈 수준 `compute_loss(...) -> (total, loss_logical, loss_qubit)`, 모듈 수준 `prepare_features(features, final_bits, code, distance)`다.
# keys.json
---
QPU 접근 정보는 저장소 루트의 `keys.json`에서만 읽는다. `keys.example.json`을 복사해 채운다. `keys.json`은 `.gitignore` 대상이다.
- IBM은 `ibm_API`와 `ibm_instance`(CRN), IonQ는 `IonQ_API`다.
- 파이프라인은 코드마다 그 백엔드의 키가 있는지 보고, 없으면 그 코드의 QPU 제출만 건너뛴다. IonQ는 dry-run이면 키 없이도 회로와 큐빗 수를 확인한다.
# Slurm
---
```bash
sbatch train.sbatch                 # 학습만
sbatch pipeline.sbatch              # 게이트, QPU 수거, QPU 제출, 프로파일, 데이터셋, 학습 1회
LOOPS=5 sbatch pipeline.sbatch      # 5회 반복 (루프 끝에 자기 재제출)
SMOKE=1 sbatch pipeline.sbatch      # 리허설 (스모크 데이터셋과 학습, QPU는 dry-run)
```
- `sbatch pipeline.sbatch`는 3단계에서 실제 QPU 잡을 제출한다. LOOPS를 늘리면 매 루프의 3단계에서 다시 제출한다.
- 두 스크립트는 파티션을 지정하지 않아 서버의 기본 파티션에서 돈다.
- `sbatch`로 제출하면 GPU 번호는 Slurm이 정한다. 특정 GPU에서 돌리려면 Slurm 없이 `CUDA_VISIBLE_DEVICES=2 bash pipeline.sbatch`처럼 직접 실행한다. `LOOPS`와 `SMOKE`는 같은 방식으로 쓴다.
- 환경 이름은 `config.json`의 `pipeline.conda_env`(기본 `KCS2`)에서 읽고, `train.sbatch`는 `CONDA_ENV=이름`으로 덮어쓸 수 있다.
# 테스트
---
```bash
PYTHONDONTWRITEBYTECODE=1 python3 -m pytest -q -p no:cacheprovider tests/
```
- `tests/`는 회로 규약, 데이터셋, 모델 레지스트리, 하이브리드, NVIDIA 래퍼, provider, 배치, 분석을 다룬다.
- NVIDIA 래퍼 테스트는 `Ising-decoding/` 외부 클론이 없거나 체크포인트가 없으면 건너뛰어진다.
