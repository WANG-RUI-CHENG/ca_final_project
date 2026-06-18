# Communication Channel Equalizer Acceleration

## 1. 專案目標

演算法選擇 **communication channel equalizer**，實作對象為 **complex FIR channel equalizer**。  
目標是用同一個通訊等化器問題，比較不同平行化方式對效能的影響：

| Part | 架構 | 實作重點 |
|---|---|---|
| P1 | RISC-V scalar baseline | 純 scalar complex FIR equalizer |
| P2 | RISC-V RVV vector reduction | 用 RVV 一次處理同一個 output 的多個 taps，再做 vector reduction |
| P3 | RISC-V RVV SIMD-like parallelization | 用 RVV lanes 同時計算多個 output symbols，不使用 reduction |
| P4 | CUDA SIMT baseline | 每個 CUDA thread 計算一個 output symbol |
| P5 | CUDA optimized version | 將 FIR coefficients 放入 constant memory，加速所有 threads 共用係數的讀取 |

complex FIR equalizer 的主要運算是大量重複的 complex multiply-accumulate，因此適合用 RISC-V vector extension 和 CUDA GPU 做平行化。

---

## 2. 實際資料夾結構

此壓縮檔解開後的結構是：

```text
ca_final_project-main/
├── README.md
└── ca_final_project/
    ├── P1/
    │   ├── main.cpp
    │   ├── Makefile
    │   └── m5out/
    │       └── stats.txt
    │
    ├── P2/
    │   ├── main.cpp
    │   ├── Makefile
    │   └── m5out/
    │       └── stats.txt
    │
    ├── P3/
    │   ├── main.cpp
    │   ├── Makefile
    │   └── m5out/
    │       └── stats.txt
    │
    ├── P4/
    │   ├── main.cu
    │   ├── Makefile
    │   ├── main.ptx
    │   ├── run_p4.txt
    │   ├── ptxas_p4.txt
    │   ├── ptx_ops_p4.txt
    │   └── ncu_p4.txt
    │
    └── P5/
        ├── main.cu
        ├── Makefile
        ├── main.ptx
        ├── run_p5.txt
        ├── ptxas_p5.txt
        ├── ptx_ops_p5.txt
        └── ncu_p5.txt
```

注意：`P1` 到 `P5` 位於 `ca_final_project/` 子資料夾內。  
因此如果在 `ca_final_project-main/` 這一層掛載到 Docker 的 `/workspace`，執行路徑應該是：

```bash
cd /workspace/ca_final_project/P1
cd /workspace/ca_final_project/P2
cd /workspace/ca_final_project/P3
cd /workspace/ca_final_project/P4
cd /workspace/ca_final_project/P5
```

若先進入內層 `ca_final_project/` 再掛載：

```bash
cd ca_final_project-main/ca_final_project
docker run ... -v $(pwd):/workspace ...
```

則 container 內可以直接使用：

```bash
cd /workspace/P1
cd /workspace/P2
cd /workspace/P3
cd /workspace/P4
cd /workspace/P5
```

---

## 3. 演算法原理

### 3.1 QPSK 輸入

輸入 symbols 使用 QPSK：

```text
x[n] ∈ {±1/√2 ± j/√2}
```

每個 symbol 都有 real part 和 imaginary part。

---

### 3.2 通道模型

通道使用 two-tap complex channel：

```text
r[n] = x[n] + a · x[n-1] + noise
```

其中：

```text
a = 0.450 + 0.250j
```

目前接收 sample `r[n]` 受到目前 symbol `x[n]` 和前一個 symbol `x[n-1]` 影響，因此會產生 ISI，也就是 inter-symbol interference。

---

### 3.3 FIR equalizer

使用 FIR equalizer 近似通道反向響應：

```text
w[l] = (-a)^l,  l = 0, 1, ..., L_EQ-1
```

程式中將係數反轉成 `wr[j]`，讓等化器可以寫成：

```text
y[i] = Σ wr[j] · r[i+j]
       j=0 to L_EQ-1
```

complex MAC 拆成 real / imaginary：

```text
acc_re += wr_re[j] · rx_re[i+j] - wr_im[j] · rx_im[i+j]
acc_im += wr_re[j] · rx_im[i+j] + wr_im[j] · rx_re[i+j]
```

最後用 `y[i]` 和 `x[i + L_EQ - 1]` 比較，計算：

```text
MSE
QPSK symbol errors
checksum
```

---

## 4. 環境與參數

### 4.1 RISC-V / gem5

P1、P2、P3 使用 gem5 RISC-V 模擬環境。

```text
N_SYM  = 16384
L_EQ   = 32
Nout   = 16353
REPEAT = 20
```

P1 到 P3 使用相同資料長度，方便比較 scalar、RVV reduction、RVV SIMD-like 三種 RISC-V 實作。

---

### 4.2 CUDA

P4、P5 使用 NVIDIA CUDA。

```text
GPU    = NVIDIA GeForce RTX 2060
CUDA   = 12.x
ARCH   = sm_75
N_SYM  = 1048576
L_EQ   = 32
Nout   = 1048545
REPEAT = 200
```

CUDA 版本使用較大的 `N_SYM`，讓 GPU kernel timing 更穩定。  
因此 P1/P2/P3 和 P4/P5 不直接用絕對時間互相比較，只在同一平台內比較加速效果。

---

## 5. 如何執行

以下指令假設目前在 zip 解開後的根目錄 `ca_final_project-main/`，並將整個根目錄掛載到 Docker 的 `/workspace`。  
因此各 part 的路徑是 `/workspace/ca_final_project/Px`。

---

### 5.1 P1 / P2 / P3：gem5 RISC-V

進入 gem5 container：

```bash
docker start -ai ca-fp-gem5
```

執行 P1：

```bash
cd /workspace/ca_final_project/P1
make clean
make
```

執行 P2：

```bash
cd /workspace/ca_final_project/P2
make clean
make
```

執行 P3：

```bash
cd /workspace/ca_final_project/P3
make clean
make
```

擷取 gem5 統計資料：

```bash
grep -E "simSeconds|simInsts|numCycles|cpi|CPI|overallMissRate|overallMisses" m5out/stats.txt
```

檢查 RVV 指令：

```bash
grep -E "numVecInsts|VectorUnitStrideLoad|VectorUnitStrideStore|VectorFloatArith|VectorFloatReduce|VectorConfig" m5out/stats.txt
```

---

### 5.2 P4 / P5：CUDA

進入 CUDA container：

```bash
docker start -ai ca-fp-cuda
```

執行 P4：

```bash
cd /workspace/ca_final_project/P4
make clean
make
./main
```

執行 P5：

```bash
cd /workspace/ca_final_project/P5
make clean
make
./main
```

產生 PTXAS 資訊：

```bash
make ptxas 2>&1 | tee ptxas_p5.txt
```

產生 PTX：

```bash
make ptx
```

檢查 PTX 指令：

```bash
grep -n "ld.const\|ld.global\|st.global\|fma\|mul\|add" main.ptx | head -n 100
```

Nsight Compute profiling：

```bash
ncu --set basic --launch-count 1 ./main 2>&1 | tee ncu_p5.txt
```

---

# 6. P1：RISC-V Scalar Baseline

## 6.1 方法

P1 使用純 scalar C++ 實作 complex FIR equalizer。  
每一個 output symbol `y[i]` 都由 CPU 用雙層迴圈計算：

```cpp
for (int i = 0; i < Nout; i++) {
    acc_re = 0;
    acc_im = 0;

    for (int j = 0; j < L_EQ; j++) {
        acc_re += wr_re[j] * rx_re[i+j] - wr_im[j] * rx_im[i+j];
        acc_im += wr_re[j] * rx_im[i+j] + wr_im[j] * rx_re[i+j];
    }

    y_re[i] = acc_re;
    y_im[i] = acc_im;
}
```

每個 tap 都用 scalar floating-point multiply / add 完成。  
P1 作為後續 P2、P3 的 baseline。

---

## 6.2 結果

```text
MSE = 9.025195e-05
QPSK symbol errors = 0 / 16353
checksum = -0.154443
```

gem5 統計：

| Metric | P1 Scalar |
|---|---:|
| simSeconds | 0.322103 |
| simInsts | 162,861,629 |
| numCycles | 644,205,634 |
| CPI | 3.955537 |
| D-cache miss rate | 0.004552 |
| I-cache miss rate | 0.000003 |
| numVecInsts | 0 |

---

## 6.3 分析

P1 功能正確，但所有 taps 都用 scalar 方式逐一計算，instruction count 很高。  
`numVecInsts = 0`，表示完全沒有使用 RVV vector instruction。  
因此 P1 適合作為 scalar baseline，用來衡量後續 vector 化的改善幅度。

---

# 7. P2：RVV Vector Reduction

## 7.1 方法

P2 將 inner tap loop vector 化。  
一個 vector 一次處理同一個 output symbol 的 8 個 taps：

```text
lane 0 -> tap j
lane 1 -> tap j+1
...
lane 7 -> tap j+7
```

每次載入：

```text
rx_re[i+j : i+j+7]
rx_im[i+j : i+j+7]
wr_re[j : j+7]
wr_im[j : j+7]
```

接著做 vector complex multiply：

```text
real_part = wr_re * rx_re - wr_im * rx_im
imag_part = wr_re * rx_im + wr_im * rx_re
```

最後用 RVV reduction 把 8 個 lanes 加總成 scalar partial sum：

```text
vfredusum.vs
```

P2 的概念是：

```text
一個 output y[i] 仍然由一個 scalar 迴圈負責
但 inner product 的 taps 用 RVV 向量化
```

---

## 7.2 RVV 指令確認

P2 的 gem5 statistics：

| RVV Statistic | Count |
|---|---:|
| numVecInsts | 20,931,840 |
| VectorUnitStrideLoad | 5,232,960 |
| VectorFloatArith | 7,849,440 |
| VectorFloatReduce | 2,616,480 |
| VectorConfig | 1,308,240 |

其中 `VectorFloatReduce > 0` 是 P2 的關鍵證據，表示 reduction instruction 有確實執行。

---

## 7.3 結果

```text
MSE = 9.025195e-05
QPSK symbol errors = 0 / 16353
checksum = -0.154443
```

| Metric | P1 Scalar | P2 RVV Reduction | Improvement |
|---|---:|---:|---:|
| simSeconds | 0.322103 | 0.080353 | 4.01× faster |
| simInsts | 162,861,629 | 46,102,633 | 3.53× fewer |
| numCycles | 644,205,634 | 160,705,748 | 4.01× fewer |
| CPI | 3.955537 | 3.486 | lower |
| D-cache miss rate | 0.004552 | 0.011068 | higher |

---

## 7.4 分析

P2 符合預期。  
因為每次處理 8 個 taps，inner loop 的 scalar 指令數大幅下降，因此 `simInsts` 從 162.86M 降到 46.10M，cycles 也約降為原本的四分之一。

D-cache miss rate 上升不代表效能變差。  
P2 的 instruction count 大幅下降，但資料讀取仍需要讀取 input samples 和 coefficients，因此 miss rate 的分母變小後比例可能上升。實際上 `simSeconds` 和 `numCycles` 都明顯下降，代表效能改善有效。

---

# 8. P3：RVV SIMD-like Parallelization

## 8.1 方法

P3 使用另一種 RVV mapping。  
P2 是讓 vector lanes 對應同一個 output 的不同 taps；P3 則讓 vector lanes 對應不同 output symbols：

```text
lane 0 -> y[i]
lane 1 -> y[i+1]
lane 2 -> y[i+2]
...
lane 7 -> y[i+7]
```

對每個 tap `j`，載入 8 個連續 received samples：

```text
rx[i+j], rx[i+1+j], ..., rx[i+7+j]
```

同一個 coefficient `wr[j]` 乘到所有 lanes：

```text
acc_vec += rx_vec * wr[j]
```

所有 taps 做完後，直接將 vector accumulator 存回 memory：

```text
y[i : i+7] = acc_vec
```

P3 不需要 vector reduction，因為每個 lane 本身就是一個完整 output symbol。

---

## 8.2 RVV 指令確認

P3 的 gem5 statistics：

| RVV Statistic | Count |
|---|---:|
| numVecInsts | 13,286,030 |
| VectorUnitStrideLoad | 2,616,320 |
| VectorUnitStrideStore | 81,790 |
| VectorFloatArith | 10,465,280 |
| VectorFloatReduce | 0 |
| VectorConfig | 40,880 |

`VectorFloatReduce = 0` 是 P3 的關鍵。  
這表示 P3 確實是 SIMD-like parallelization，而不是 reduction-based implementation。

---

## 8.3 結果

```text
MSE = 9.025195e-05
QPSK symbol errors = 0 / 16353
checksum = -0.154444
```

checksum 和 P1/P2 最後一位不同，是浮點運算順序不同造成的微小誤差，功能結果一致。

| Metric | P1 Scalar | P2 RVV Reduction | P3 SIMD-like RVV |
|---|---:|---:|---:|
| simSeconds | 0.322103 | 0.080353 | 0.057428 |
| simInsts | 162,861,629 | 46,102,633 | 25,547,151 |
| numCycles | 644,205,634 | 160,705,748 | 114,856,690 |
| CPI | 3.955537 | 3.486 | 4.50 |
| D-cache miss rate | 0.004552 | 0.011068 | 0.024600 |
| numVecInsts | 0 | 20,931,840 | 13,286,030 |
| VectorFloatReduce | 0 | 2,616,480 | 0 |

Speedup：

```text
P2 vs P1 = 0.322103 / 0.080353 ≈ 4.01×
P3 vs P1 = 0.322103 / 0.057428 ≈ 5.61×
P3 vs P2 = 0.080353 / 0.057428 ≈ 1.40×
```

---

## 8.4 分析

P3 符合預期，而且比 P2 更快。  
主要原因是 P3 每次 vector operation 直接產生 8 個 output symbols，不需要 `vfredusum.vs` 的 reduction overhead。

P3 的 CPI 比 P2 高，但整體時間更短。  
CPI 是 cycles / instructions，P3 的 instruction count 降得更多，每個 vector instruction 承擔的工作量較大，因此 CPI 可能上升。比較效能時應以 `simSeconds`、`numCycles`、`simInsts` 一起看；P3 在這三個指標上都優於 P2。

---

# 9. P4：CUDA SIMT Baseline

## 9.1 方法

P4 將 equalizer 移到 NVIDIA GPU 上執行。  
CUDA kernel 使用 SIMT mapping：

```cpp
int i = blockIdx.x * blockDim.x + threadIdx.x;
```

每個 CUDA thread 負責一個 output symbol：

```text
thread i -> y[i]
```

kernel 中每個 thread 執行完整 32-tap complex FIR：

```cpp
for (int j = 0; j < L_EQ; j++) {
    acc_re += wr_re[j] * rx_re[i+j] - wr_im[j] * rx_im[i+j];
    acc_im += wr_re[j] * rx_im[i+j] + wr_im[j] * rx_re[i+j];
}
```

P4 的 coefficients `wr_re` 和 `wr_im` 放在 global memory。  
所有 threads 都會重複從 global memory 讀取同一組 32 complex coefficients。

---

## 9.2 正確性

```text
MSE = 9.071629e-05
QPSK symbol errors = 0 / 1048545
checksum = -0.423314
```

MSE 和 P1/P2/P3 數值不完全相同，是因為 CUDA 使用較大的 `N_SYM = 1048576`，noise samples 數量不同。  
重點是 MSE 仍約為 `9e-05`，且 symbol error 為 0。

---

## 9.3 Block size sweep

| Threads per block | Average kernel time | Throughput |
|---:|---:|---:|
| 64 | 0.346071 ms | 3.029859 Goutputs/s |
| 128 | 0.341453 ms | 3.070835 Goutputs/s |
| 256 | 0.329636 ms | 3.180916 Goutputs/s |
| 512 | 0.259128 ms | 4.046431 Goutputs/s |

P4 最佳設定：

```text
512 threads/block
Average kernel time = 0.259128 ms
Throughput = 4.046431 Goutputs/s
```

---

## 9.4 PTXAS / PTX / NCU 分析

PTXAS：

```text
Used 32 registers
0 bytes stack frame
0 bytes spill stores
0 bytes spill loads
408 bytes cmem[0]
```

這代表 P4 沒有 register spilling。

PTX 中可看到：

```text
ld.global.nc.f32
mul.f32
add.f32
fma.rn.f32
st.global.f32
```

說明 kernel 確實包含 global memory load、floating-point multiply/add/FMA、global memory store。

Nsight Compute 摘要：

```text
Block size = 512
Grid size = 2048
Registers per thread = 32
Threads = 1048576
Theoretical occupancy = 100%
Achieved occupancy ≈ 92%
Achieved active warps per SM ≈ 29.5
Compute throughput ≈ 88%
Memory throughput ≈ 88%
DRAM throughput ≈ 14%
```

---

## 9.5 分析

P4 的設計符合 CUDA SIMT 模型。  
一個 thread 算一個 output symbol，資料切分直覺且平行度高。Block size 從 64 增加到 512 時，kernel time 大致下降，代表較大的 block size 在這個版本中有較好的 scheduling 效果。

P4 的主要瓶頸是所有 threads 重複讀取相同 coefficients。  
`wr_re[j]` 和 `wr_im[j]` 對所有 threads 完全相同，但 P4 仍從 global memory 讀取，因此 P5 針對這點做 memory optimization。

---

# 10. P5：CUDA Constant Memory Optimization

## 10.1 方法

P5 保留 P4 的 SIMT mapping：

```text
one CUDA thread -> one output symbol y[i]
```

差異在於 coefficients 改放在 constant memory：

```cpp
__constant__ float c_wr_re[L_EQ];
__constant__ float c_wr_im[L_EQ];
```

host 端使用：

```cpp
cudaMemcpyToSymbol(c_wr_re, wr_re, sizeof(float) * L_EQ);
cudaMemcpyToSymbol(c_wr_im, wr_im, sizeof(float) * L_EQ);
```

kernel 中改讀：

```cpp
float cr = c_wr_re[j];
float ci = c_wr_im[j];
```

選擇 constant memory 的原因：

```text
所有 CUDA threads 都使用同一組 32-tap FIR coefficients
同一個 warp 內的 threads 在同一個 j 會讀相同 coefficient
constant memory 可以對這種 broadcast access 提供更有效的 cache / broadcast 行為
```

另外，P5 使用：

```cpp
#pragma unroll
```

讓 32-tap loop 更容易被 compiler 展開，減少 loop control overhead。

---

## 10.2 正確性

```text
MSE = 9.071629e-05
QPSK symbol errors = 0 / 1048545
checksum = -0.423314
```

結果和 P4 一致，代表 constant memory optimization 沒有改變數值正確性。

---

## 10.3 效能

| Threads per block | Average kernel time | Throughput |
|---:|---:|---:|
| 64 | 0.208885 ms | 5.019713 Goutputs/s |
| 128 | 0.202840 ms | 5.169333 Goutputs/s |
| 256 | 0.194186 ms | 5.399696 Goutputs/s |
| 512 | 0.161907 ms | 6.476229 Goutputs/s |

P5 最佳設定：

```text
512 threads/block
Average kernel time = 0.161907 ms
Throughput = 6.476229 Goutputs/s
```

---

## 10.4 PTXAS / PTX / NCU 分析

PTXAS：

```text
Used 64 registers
0 bytes stack frame
0 bytes spill stores
0 bytes spill loads
256 bytes cmem[3]
388 bytes cmem[0]
```

其中：

```text
256 bytes cmem[3]
```

剛好對應 coefficients：

```text
wr_re[32] + wr_im[32]
= 64 float values
= 64 × 4 bytes
= 256 bytes
```

PTX 中可看到：

```text
ld.const.f32
[c_wr_re]
[c_wr_im]
```

這證明 coefficients 確實從 constant memory 讀取。

Nsight Compute 摘要：

```text
Theoretical occupancy = 100%
Achieved occupancy ≈ 90.51%
Achieved active warps per SM ≈ 28.96
```

P5 的 register 數從 P4 的 32 registers/thread 增加到 64 registers/thread，主要和 loop unroll 與更多暫存變數有關。雖然 occupancy 比 P4 略低，但 kernel time 仍明顯下降，代表 constant memory 對 coefficient access 的改善大於 register 增加帶來的成本。

---

## 10.5 P4 vs P5

| Version | Coefficient memory | Best block size | Best kernel time | Throughput |
|---|---|---:|---:|---:|
| P4 | Global memory | 512 | 0.259128 ms | 4.046431 Goutputs/s |
| P5 | Constant memory | 512 | 0.161907 ms | 6.476229 Goutputs/s |

Speedup：

```text
P5 vs P4 = 0.259128 / 0.161907 ≈ 1.60×
```

Throughput improvement：

```text
6.476229 / 4.046431 ≈ 1.60×
```

P5 符合預期。  
因為 equalizer coefficients 很小且被所有 threads 重複使用，constant memory 很適合這種 read-only broadcast access pattern。實測也顯示 kernel time 從 0.259128 ms 降到 0.161907 ms。

---

# 11. 整體效能整理

## 11.1 RISC-V P1/P2/P3

| Version | Method | simSeconds | simInsts | numCycles | Speedup vs P1 |
|---|---|---:|---:|---:|---:|
| P1 | Scalar baseline | 0.322103 | 162,861,629 | 644,205,634 | 1.00× |
| P2 | RVV vector reduction | 0.080353 | 46,102,633 | 160,705,748 | 4.01× |
| P3 | RVV SIMD-like | 0.057428 | 25,547,151 | 114,856,690 | 5.61× |

觀察：

```text
P2 透過 vector reduction 加速 inner product。
P3 透過 lanes 對應不同 outputs，省掉 reduction overhead。
P3 是 RISC-V 三個版本中最快。
```

---

## 11.2 CUDA P4/P5

| Version | Method | Best kernel time | Throughput | Speedup |
|---|---|---:|---:|---:|
| P4 | CUDA SIMT, global coefficients | 0.259128 ms | 4.046431 Goutputs/s | 1.00× |
| P5 | CUDA SIMT, constant coefficients | 0.161907 ms | 6.476229 Goutputs/s | 1.60× |

觀察：

```text
P4 透過 GPU threads 平行化 outputs。
P5 進一步將共用 coefficients 放入 constant memory。
P5 是 CUDA 版本中最快。
```

---

# 12. 是否符合預期

## P1

符合預期。  
Scalar baseline 正確但速度最慢，因為每個 output 的 32 taps 都由 scalar 指令逐一計算。

## P2

符合預期。  
RVV vector reduction 大幅降低 inner loop instruction count，速度約提升 4.01 倍。  
`VectorFloatReduce` 明確大於 0，表示 reduction-based vectorization 正常運作。

## P3

符合預期。  
SIMD-like mapping 讓 vector lanes 同時計算不同 outputs，不需要 reduction。  
`VectorFloatReduce = 0` 且效能比 P2 更好，表示設計方向正確。

## P4

符合預期。  
CUDA SIMT 將 output symbols 分配給大量 GPU threads，block size sweep 顯示 512 threads/block 最佳。  
PTXAS 無 spilling，Nsight Compute 顯示 achieved occupancy 約 92%，GPU 利用率高。

## P5

符合預期。  
所有 threads 共用同一組 FIR coefficients，放入 constant memory 後可減少 global memory coefficient load 的成本。  
PTX 出現 `ld.const.f32`，ptxas 顯示 256 bytes constant memory，效能比 P4 提升約 1.60 倍。

---

# 13. 結論

Complex FIR channel equalizer 具有大量重複 complex MAC 運算，適合用 vector 和 GPU 架構加速。

RISC-V 端：

```text
P1 scalar baseline → P2 RVV reduction → P3 SIMD-like RVV
```

效能逐步提升，其中 P3 最快，達到約 5.61 倍加速。

CUDA 端：

```text
P4 global-memory SIMT → P5 constant-memory optimized SIMT
```

P5 利用 coefficients 的共用特性，將 32 complex FIR coefficients 放入 constant memory，最佳 kernel time 從 0.259128 ms 降到 0.161907 ms，提升約 1.60 倍。

整體結果顯示：

```text
1. Vectorization 可以有效降低 RISC-V scalar implementation 的 instruction count。
2. SIMD-like output parallelization 比 reduction-based tap parallelization 更適合這個 FIR equalizer。
3. CUDA SIMT 適合大量 output symbols 的平行計算。
4. 針對資料重用特性選擇 memory hierarchy，可以進一步改善 CUDA kernel performance。
```
