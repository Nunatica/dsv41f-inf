# 프리필 후보 및 WMMA 경로 시험 — 2026-11-24~25

최종 코드의 WMMA worklist 경로는 같은 모델·긴 입력에서 반복 요청 중앙값 **359.63→404.02 tok/s(+12.35%)**였다. Native 프리필 지연은 **49.507→44.067초**다. 먼저 시험한 세 후보에서는 속도 이득이 없었다. 최종 제품 코드에는 이득이 확인된 WMMA 경로만 남겼고, 이후 사용자 요청에 따라 기본 활성화했다.

```bash
DSV4F_MTP=0 GGML_HIP_PREFILL_WMMA_OPT=1 ./run-server-fit.sh
python3 scripts/benchmark.py --prompt-file PROMPT_TEST.md --tokens 1 --runs 3 --warmup-tokens 0 --output logs/prefill-wmma-check.json
```

`GGML_HIP_PREFILL_WMMA_OPT`는 시험 당시 기본값 `0`이었고, 이후 사용자 요청으로 런처와 backend 모두 기본값을 `1`로 변경했다. `0`을 지정하면 이전 경로를 선택한다. 기존 pinned weights 기본값 `1`을 사용했다.

## 조건과 집계

- Ryzen 9 9900X / RX 7900 XTX(gfx1100), 약 188 GiB RAM.
- `run-server-fit.sh`의 `DeepSeek-V4.1-Flash-1017-Pruned.gguf`: payload 170.58 GiB, Q3_K/Q2_0 experts, 40 layers, top-k=6, D=5120, FF=2304. MTP=0.
- `PROMPT_TEST.md` 전체, native prompt 17,804토큰. SHA256 `46ea3e967d86ee8b1c51c770cbe2704aefedd2b0ef56c4c08a253ad6bb7861c0`.
- context/KV resident=65536, Q8_0 KV, batch/ubatch=9216, CPU threads=12, expert-cache ceiling=14336 MiB(Q3 12288/Q2 2048), headroom/guard=256/256 MiB. 큰 ubatch 시험만 batch/ubatch=12288.
- Temperature=0, seed=42, thinking off, `cache_prompt=false`, 모든 요청에서 `cache_n=0`. 출력은 1토큰으로 프리필에 집중했다. 디코딩 속도와 폭넓은 모델 품질을 평가한 시험은 아니다.
- 각 새 서버에서 긴 요청 3회. 첫 요청은 별도로 기록하고 반복 요청 두 번의 중앙값을 비교했다. 서버의 Engram/런타임 상태와 OS 캐시는 첫 요청과 반복 요청 사이에 달라질 수 있다. 특히 WMMA 대조군의 첫 요청 272.91 tok/s를 반복 요청과 섞어 개선률을 과장하지 않았다.
- 실제 모델 성능은 profiler와 내부 profile 옵션을 끄고 순차 측정했다. GPU 테스트나 컴파일을 동시에 실행하지 않았다. 실행 중 약 200ms 간격의 메모리 샘플 및 종료 전 상태에서 VmSwap=0이었다.

## 세 후보의 실제 모델 결과

기준 값은 앞뒤 두 대조군의 반복 요청 네 개를 합친 중앙값 364.04 tok/s다.

| 경로 | 첫 요청 tok/s | 반복 요청 2회 tok/s | 반복 중앙값 | 기준 대비 | GPU compute workspace |
| --- | ---: | --- | ---: | ---: | ---: |
| 기준 A | 359.05 | 364.59, 363.98 | 364.29 | +0.07% | 12986.84 MiB |
| Attention 2-query / 32-KV | 214.36 | 215.60, 216.07 | 215.84 | -40.71% | 12986.84 MiB |
| Pinned host ring | 309.89 | 314.15, 313.89 | 314.02 | -13.74% | 12986.84 MiB |
| Expert row tile 2048 | 356.39 | 361.23, 360.91 | 361.07 | -0.82% | 9806.46 MiB |
| 기준 A 재측정 | 359.00 | 364.09, 363.99 | 364.04 | +0.00% | 12986.84 MiB |
| Row tile 2048 + ubatch 12288 | 339.54 | 340.40, 340.06 | 340.23 | -6.54% | 12862.49 MiB |


- **Attention 타일 변경**: 기존 WMMA `<4,16>` 대신 `<2,16>`/`<2,32>`를 시험했다. 작은 query tile은 단독 시험에서 느렸고, `<2,32>`의 실제 모델 결과도 약 40.7% 악화됐다. 선택 KV 전용 attention op 전체를 새로 구현한 시험은 아니므로 이 결과로 그 설계의 가능성까지 배제하지 않는다.
- **Pinned host ring**: 두 개의 상한 있는 pinned buffer에 다음 expert group을 worker가 pack하고, H2D 완료와 GPU 소비 완료를 별도 event로 보호했다. 이미 pinned된 resident weights에 CPU 복사를 추가하는 방식은 현재 기준보다 약 13.7% 느렸다.
- **행 타일 재사용**: gate/up/Q8/임시 결과를 최대 2048행 단위로 재사용했다. 원래 expert 합산 순서를 유지하도록 최종 down 버퍼는 보존했다. Q2 scratch는 2811.84→1517.30 MiB, 전체 GPU compute workspace는 12986.84→9806.46 MiB로 줄었다. 같은 batch의 속도는 약 0.8% 낮았고, 확보한 공간으로 ubatch 12288을 실행해도 약 6.5% 낮았다. 총 VRAM은 expert cache가 남은 공간을 사용하므로 workspace 감소량과 같게 줄어드는 것은 아니다.

세 경로는 정확성 검사를 통과했다. 고정 입력의 Q3_K/Q2_0/PTQ 출력은 기준과 bit-exact였다(PTQ staging은 기존 fallback). 64행 타일의 편향 routing, 빈 expert, zero-weight route, 여러 staging group, cache와 graph 재실행도 검사했다. Cache→decode 검사는 근사 tail-skip 영향을 배제하려고 `DSV4F_TAIL_SKIP=0`으로 실행했다. 이 실험용 구현은 정리하고 패치로 보관했다.

## WMMA 경로의 추가 최적화

엔진은 원래 attention에 FP16/FP32 WMMA, expert MMQ에 INT8 WMMA를 사용한다. 이번 변경은 WMMA를 새로 켜는 것이 아니라 **기존 WMMA 커널의 중복 mask 검사를 줄인 것**이다.

기존 V-split kernel은 각 GQA head tile에서 KV 범위를 다시 훑었다. 새 GPU 준비 커널은 query tile과 split-K partition마다 살아 있는 KV tile의 오름차순 목록을 한 번 만들고 head tile들이 공유하게 한다. 정확히 negative infinity인 값만 가려진 것으로 취급한다. 각 partition의 기존 KV 순서, QK reduction, online softmax, sink 및 FP32 누적은 유지한다. Worklist는 매 실행마다 GPU에서 다시 만들어 바뀐 mask와 graph replay를 처리한다.

추가로 네 wave의 softmax를 한 번만 계산해 공유하는 변형과 두 방법의 조합도 시험했다. 단독 시험에서 mask worklist만 사용하는 경로가 가장 빨라 나머지 변형은 보관용 패치에만 남겼다.

| WMMA 변형 | 단독 시험 기하평균 속도비 |
| --- | ---: |
| 기존 | 1.000× |
| KV tile 검사 공유 | 1.060× |
| Softmax 한 번 계산 | 0.992× |
| 두 방법 조합 | 1.049× |

단독 형상은 D=512, query=128, heads=64, KV=16384/32768, sparse 및 masked suffix 패턴이다. 각 프로세스 warmup 5회 뒤 20회, `0→1→2→3→3→2→1→0` 순서로 비교했다. 세 형상의 모든 출력이 기준과 bit-exact였고 독립 double oracle 검사도 통과했다. 단독 약 6%를 실제 모델의 개선률로 대신 사용하지 않았다.

컴파일 metadata에서 기준/선택 커널은 VGPR 182/179, private segment 0 B였다. 이 수치는 실제 occupancy나 전체 VRAM traffic의 측정값이 아니다.

## 실제 모델의 WMMA 비교

실험 바이너리에서 `기준→개선→개선→기준`, 서버당 긴 요청 3회로 검사했다.

| 실행 순서 | WMMA 경로 | 첫 요청 tok/s | 반복 2회 tok/s | 반복 중앙값 |
| --- | --- | ---: | --- | ---: |
| 01-control | 기준 | 272.91 | 365.18, 364.35 | 364.77 |
| 02-wmma | 공유 KV worklist | 402.34 | 409.03, 407.94 | 408.49 |
| 03-wmma-repeat | 공유 KV worklist | 397.84 | 404.47, 404.06 | 404.27 |
| 04-control-recheck | 기준 | 354.33 | 359.42, 359.28 | 359.35 |


반복 요청을 합친 중앙값은 **361.89→406.21 tok/s(+12.25%)**였다. 앞뒤 대조군의 변동은 -1.48%였다. 두 개선 서버 모두 인접한 대조군보다 빨랐다. 표본이 작고 한 모델·입력이므로 통계적 보장이나 모든 context의 개선을 주장하지 않는다.

이득 없는 코드를 정리한 뒤 커널의 컴파일 명령 배치가 달라져, 최종 바이너리도 새 서버 두 개에서 각 3회 다시 측정했다.

| 최종 바이너리 | 첫 요청 tok/s | 반복 요청 2회 tok/s | 반복 중앙값 |
| --- | ---: | --- | ---: |
| 기준 | 355.22 | 359.92, 359.34 | 359.63 |
| WMMA worklist | 397.51 | 404.16, 403.88 | 404.02 |

최종 결과는 반복 중앙값 **+12.35%**, 지연 약 **10.99% 감소**였다. 최종 GPU 회귀 검사 10/10, 런처 unit test 6/6, shell/Python 문법 및 옵션 0/1/잘못된 값 검사를 통과했다. 최종 바이너리의 세 attention 형상도 전체 출력 bit-exact를 재확인했다. 최종 서버와 GPU probe는 종료했다.

## 구현과 재현 자료

- [Worklist 생성과 할당](vendor/llama.cpp/ggml/src/ggml-cuda/fattn-common.cuh), [WMMA loop](vendor/llama.cpp/ggml/src/ggml-cuda/fattn-hip-vsplit.cuh), [적용 조건](vendor/llama.cpp/ggml/src/ggml-cuda/fattn-hip-prefill.cuh).
- 기존 RDNA3 D512 V-split 조건 안에서만 선택한다: shared F16 K/V, sparse bound, 단일 sequence와 기존 alignment/shape checks. 다른 dispatch는 그대로 사용한다. CUDA/NVIDIA 실행은 검증하지 않았다.
- 최초 세 후보 원본: `logs/prefill-three-candidates-20261124/`의 `reports.json`, `analysis-final.json`, `experimental.patch`와 각 case의 `state-snapshot.json`.
- WMMA 원본: `logs/prefill-wmma-20261125/`의 `components.json`, `analysis-final.json`, `experimental.patch`, `oracle-details.log`.
- 최종 바이너리 원본: 같은 디렉터리의 `final-models/`, `final-regression.log`, `final-output-check.json`, `final-artifact-sha256.json`. Native 측정 중 바이너리 해시가 바뀌지 않았음을 검사했다.
- 실험 패치는 기준 commit `4654c9bb79902a2bcd57f78ad0de48278745a0d3`에 대한 보관용 diff다. 제거한 실험 옵션은 현재 제품 옵션이 아니다. 사용자가 지정한 `DSV4F_PINNED_WEIGHTS=1` 기본값은 유지했다.

## Engram 프리필 세 후보 — 2026-11-25

세 후보를 독립 옵션으로 구현하고 시험했다. 시험 당시 모두 기본값은 `0`이었다.
이후 사용자 요청으로 버퍼 재사용의 런처·backend 기본값을 `1`로 변경했다.
FP8 전송과 묶음 I/O의 기본값은 `0`이다. 버퍼 재사용은 `0`으로 끌 수 있다.
FP8 전송을 명시적으로 켜면 FP32 버퍼 재사용보다 우선 적용한다. 기존
`DSV4F_PINNED_WEIGHTS=1`, `GGML_HIP_PREFILL_WMMA_OPT=1`, Engram overlap/prefetch
기본값은 유지한다. 모델은 `run-server-fit.sh`의 Pruned GGUF, 입력은 전체
`PROMPT_TEST.md`(17,804 tokens), MTP=0, `cache_prompt=false`, 출력 1 token이다.
각 새 서버에서 3회 요청하고 요청 2·3의 중앙값을 비교했다. 짧은 검증 입력은
AGENTS.md의 삼국지 문장으로 16 tokens를 생성했다. Native 측정에는 행별
프로파일링을 켜지 않았고 배치 단위 read/wait 타이머만 사용했다.

| 옵션 | 구현 |
| --- | --- |
| `DSV4F_ENGRAM_DIRECT_OUTPUT=1` | FP32 pinned 버퍼에 직접 변환한다. 최종 구현은 두 batch 크기의 버퍼를 LRU로 유지해 graph 재생성 후에도 재사용한다. 같은 크기의 다음 배치는 별도 벡터를 사용해 현재 GPU 소비와의 충돌을 피한다. |
| `DSV4F_ENGRAM_BUFFERED_IO=1` | Resident/buffered 모드에서도 최대 64행 단위로 읽기를 모아 같은 페이지 안의 요청 구간을 병합하고 중복 행을 재사용한다. 양수 RAM 예산의 기존 O_DIRECT 경로는 유지한다. |
| `DSV4F_ENGRAM_GPU_FP8=1` | 원본 FP8+scale과 CPU 변환 결과 조회표를 전송한다. GPU는 FP32 비트를 조회·복사한다. 반올림·FTZ/DAZ·특수값의 출력 비트를 유지하며 추가 FP32 반올림은 없다. |

### Native 결과와 대조군 변동

최초 버퍼 후보는 현재·다음 배치 사이에 pinned 버퍼를 공유했지만 graph가
소멸하면 버퍼도 해제했다. 첫 비교 후, 반복 요청 사이에도 두 크기의 버퍼를
유지하도록 보완하고 추가 비교했다. 두 revision의 source와 binary hash를 따로
보관했다. HIP 커널 바이너리는 두 revision 사이에 동일했다.

| 최초 비교 | 요청 1 tok/s | 요청 2·3 중앙값 tok/s |
| --- | ---: | ---: |
| 대조군 | 398.70 | 404.42 |
| 버퍼 직접 출력, 초기 구현 | 397.41 | 405.53 |
| 묶음 buffered I/O | 397.33 | 404.11 |
| FP8 전송 | 402.69 | 410.04 |
| 대조군 재측정 | 402.22 | 408.77 |

첫 비교의 대조군도 **+1.08%** 빨라졌다. FP8 후보의 최초 수치만 앞 대조군과
비교해 +1.4% 개선이라고 해석하지 않는다.

| 최종 구현 추가 비교 | 요청 1 tok/s | 요청 2·3 중앙값 tok/s |
| --- | ---: | ---: |
| pinned 버퍼 유지·직접 출력 | 403.06 | 410.53 |
| FP8 전송 재측정 | 402.77 | 409.32 |
| 최종 대조군 | 401.76 | 408.34 |

앞뒤 대조군 408.77·408.34의 평균 408.56 tok/s 대비 관측 차이는 버퍼 후보
**+0.48%**, FP8 후보 **+0.19%**였다. 이 구간의 대조군 변동은 -0.11%다.
한 모델·입력과 적은 표본이며 전체 시험 중 대조군의 1% 수준 변동도 관찰되어,
작은 전체 속도 차이를 확정적인 개선으로 보지 않는다. 묶음 읽기의 전체
프리필 개선도 확인하지 못했다. 현재 입력에서는 모든 후보의 Engram 준비 대기
합계가 약 1~2µs여서 기존 overlap이 준비 비용을 거의 숨긴다.

버퍼 후보의 실제 긴 요청에서 pinned 할당은 요청별 **4, 0, 0회**였다.
프리필 중 관측 최대 RSS는 대조군 **168.40 GiB**, 버퍼 후보 **167.59 GiB**,
FP8 후보 **167.20 GiB**였다. RSS/VRAM은 200ms 간격으로 표본화했다.

### 실제 입력 전체 출력과 단독 비용

실제 긴 입력에서 두 Engram 테이블·두 배치의 모든 FP32 출력 비트를 CPU
기준과 비교했다. 모든 후보의 전체 출력과 네 checksum이 일치했다.
조회표를 포함한 전송량은 요청당 **834.56→216.16 MiB**였다. 조회표는
테이블·배치당 256 KiB이며, 이 입력에서는 총 1 MiB다.

아래 단독 측정은 앞쪽 모델 연산 없이 Engram graph만 실행하므로 읽기 대기를
그대로 노출한다. **행별 프로파일링은 끄고** GPU 출력 검증을 타이밍 밖에서
수행했다. 준비된 pinned 행을 다시 전송하는 측정은 reader를 재시작하지 않아
H2D와 선택적인 GPU unpack 비용을 따로 드러낸다.

| 후보 | 파일 페이지 캐시 제거 후 1회 ms | 캐시 유지 2회 평균 ms | 준비된 행의 전송·복원 중앙값 ms |
| --- | ---: | ---: | ---: |
| 대조군 전/후 | 1990.37 / 1969.65 | 454.87 / 463.04 | 31.06 / 31.06 |
| 직접 출력 | 1718.13 | 247.16 | 31.03 |
| 묶음 I/O | 1841.77 | 449.78 | 31.04 |
| FP8 전송 | 1629.12 | 201.72 | 11.03 |

단독 비용 감소를 전체 프리필의 같은 비율 개선으로 해석하지 않는다. 특히
FP8 전송·복원 절약은 약 **20ms**로, 43~44초인 전체 프리필의 작은 부분이다.
별도의 행별 계측 자료는 accounting 용도로만 보관했다. 행별 타이머는 경로마다
오버헤드가 달라 위 성능 비교에는 사용하지 않았다.

캐시 제거는 원본 Engram 파일의 tensor 범위에만 `POSIX_FADV_DONTNEED`를
적용했다. 파일은 FUSE/NTFS에 있고 장치 읽기 증가는 거의 없었다. 따라서
파일 페이지 캐시 제거 시험이며 실제 SSD까지 차가운 조건을 검증한 것은 아니다.
전역 OS 캐시는 비우지 않았다.

### 검증과 보관 자료

- 최종 CTest **13/13**: Engram CPU/GPU, 기존 O_DIRECT, 새 세 옵션, attention,
  indexer 회귀 검사를 통과했다. FP8/scale, 반올림, graph 반복, 취소, cache
  충돌, 같은 크기·다른 크기·변경되는 마지막 batch와 graph 해제 후 재사용을 검사했다.
- 실제 긴 입력의 전체 Engram GPU 출력 bit-exact 및 짧은 모델 출력 검증을 통과했다.
- 옵션별 unset/0/1/invalid 검사 **12/12**, resident launcher unit **6/6**,
  profile parser unit **1/1**, shell/Python 문법 및 `git diff --check`를 통과했다.
- 모든 시험 서버는 종료했다. 시험 후 기본값 변경은 위의 현재 설정을 따른다.
- 원본: `logs/engram-three-candidates-20261125/analysis.json`, `native/`,
  `native-reuse/`, `unprofiled-components.json`, `final-ctest.log`.
- `components.json`은 행별 계측을 켠 진단 자료다. 성능 수치는
  `unprofiled-components.json`을 사용한다. 초기·최종 실험 source patch와
  tar snapshot, source/binary hash도 같은 디렉터리에 보관했다.
