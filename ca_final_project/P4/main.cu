#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cuda_runtime.h>

#ifndef N_SYM
#define N_SYM 1048576
#endif

#ifndef L_EQ
#define L_EQ 32
#endif

#ifndef REPEAT
#define REPEAT 200
#endif

#define CHECK_CUDA(call)                                                     \
    do {                                                                     \
        cudaError_t err = (call);                                             \
        if (err != cudaSuccess) {                                             \
            std::printf("CUDA error at %s:%d: %s\n",                         \
                        __FILE__, __LINE__, cudaGetErrorString(err));         \
            std::exit(1);                                                     \
        }                                                                    \
    } while (0)

static unsigned int rng_state = 1u;

static inline unsigned int lcg_rand_u32() {
    rng_state = 1664525u * rng_state + 1013904223u;
    return rng_state;
}

static inline float rand_uniform_pm1() {
    unsigned int x = lcg_rand_u32();
    float u = (float)(x & 0x00FFFFFFu) / (float)0x01000000u;
    return 2.0f * u - 1.0f;
}

static inline void cmul(
    float ar, float ai,
    float br, float bi,
    float *cr, float *ci
) {
    *cr = ar * br - ai * bi;
    *ci = ar * bi + ai * br;
}

void generate_qpsk(float *x_re, float *x_im, int N) {
    const float s = 0.70710678118f;

    for (int n = 0; n < N; n++) {
        unsigned int b = lcg_rand_u32();

        x_re[n] = (b & 1u) ? s : -s;
        x_im[n] = (b & 2u) ? s : -s;
    }
}

void generate_two_tap_channel(
    const float *x_re,
    const float *x_im,
    float *rx_re,
    float *rx_im,
    int N,
    float a_re,
    float a_im,
    float noise_amp
) {
    for (int n = 0; n < N; n++) {
        float isi_re = 0.0f;
        float isi_im = 0.0f;

        if (n > 0) {
            cmul(
                a_re, a_im,
                x_re[n - 1], x_im[n - 1],
                &isi_re, &isi_im
            );
        }

        float noise_re = noise_amp * rand_uniform_pm1();
        float noise_im = noise_amp * rand_uniform_pm1();

        rx_re[n] = x_re[n] + isi_re + noise_re;
        rx_im[n] = x_im[n] + isi_im + noise_im;
    }
}

void generate_inverse_equalizer(
    float *w_re,
    float *w_im,
    int L,
    float a_re,
    float a_im
) {
    float p_re = 1.0f;
    float p_im = 0.0f;

    float neg_a_re = -a_re;
    float neg_a_im = -a_im;

    for (int l = 0; l < L; l++) {
        w_re[l] = p_re;
        w_im[l] = p_im;

        float next_re, next_im;

        cmul(
            p_re, p_im,
            neg_a_re, neg_a_im,
            &next_re, &next_im
        );

        p_re = next_re;
        p_im = next_im;
    }
}

void reverse_coeff(
    const float *w_re,
    const float *w_im,
    float *wr_re,
    float *wr_im,
    int L
) {
    for (int j = 0; j < L; j++) {
        wr_re[j] = w_re[L - 1 - j];
        wr_im[j] = w_im[L - 1 - j];
    }
}

/*
    Part 4 CUDA SIMT kernel.

    One CUDA thread computes one output symbol:

        thread i -> y[i]

    Equalizer:
        y[i] = sum_j w[j] * r[i+j]

    Complex MAC:
        real += wr_re[j] * rx_re[i+j] - wr_im[j] * rx_im[i+j]
        imag += wr_re[j] * rx_im[i+j] + wr_im[j] * rx_re[i+j]
*/

__global__ void complex_equalizer_cuda_kernel(
    const float *__restrict__ rx_re,
    const float *__restrict__ rx_im,
    const float *__restrict__ wr_re,
    const float *__restrict__ wr_im,
    float *__restrict__ y_re,
    float *__restrict__ y_im,
    int Nout,
    int L
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i < Nout) {
        float acc_re = 0.0f;
        float acc_im = 0.0f;

        for (int j = 0; j < L; j++) {
            float rr = rx_re[i + j];
            float ri = rx_im[i + j];

            float cr = wr_re[j];
            float ci = wr_im[j];

            acc_re += cr * rr - ci * ri;
            acc_im += cr * ri + ci * rr;
        }

        y_re[i] = acc_re;
        y_im[i] = acc_im;
    }
}

float compute_mse(
    const float *x_re,
    const float *x_im,
    const float *y_re,
    const float *y_im,
    int Nout,
    int delay
) {
    double err = 0.0;

    for (int i = 0; i < Nout; i++) {
        float er = y_re[i] - x_re[i + delay];
        float ei = y_im[i] - x_im[i + delay];

        err += (double)er * er + (double)ei * ei;
    }

    return (float)(err / (double)Nout);
}

int compute_qpsk_symbol_errors(
    const float *x_re,
    const float *x_im,
    const float *y_re,
    const float *y_im,
    int Nout,
    int delay
) {
    int errors = 0;

    for (int i = 0; i < Nout; i++) {
        int xr = (x_re[i + delay] >= 0.0f);
        int xi = (x_im[i + delay] >= 0.0f);

        int yr = (y_re[i] >= 0.0f);
        int yi = (y_im[i] >= 0.0f);

        if (xr != yr || xi != yi) {
            errors++;
        }
    }

    return errors;
}

float checksum_output(
    const float *y_re,
    const float *y_im,
    int Nout
) {
    volatile float sum = 0.0f;

    for (int i = 0; i < Nout; i += 97) {
        sum += 0.25f * y_re[i] + 0.125f * y_im[i];
    }

    return sum;
}

float run_kernel_timed(
    const float *d_rx_re,
    const float *d_rx_im,
    const float *d_wr_re,
    const float *d_wr_im,
    float *d_y_re,
    float *d_y_im,
    int Nout,
    int L,
    int threads_per_block
) {
    dim3 block(threads_per_block);
    dim3 grid((Nout + block.x - 1) / block.x);

    cudaEvent_t start, stop;
    CHECK_CUDA(cudaEventCreate(&start));
    CHECK_CUDA(cudaEventCreate(&stop));

    /*
        Warm-up run.
    */
    complex_equalizer_cuda_kernel<<<grid, block>>>(
        d_rx_re, d_rx_im,
        d_wr_re, d_wr_im,
        d_y_re, d_y_im,
        Nout, L
    );
    CHECK_CUDA(cudaGetLastError());
    CHECK_CUDA(cudaDeviceSynchronize());

    CHECK_CUDA(cudaEventRecord(start));

    for (int rep = 0; rep < REPEAT; rep++) {
        complex_equalizer_cuda_kernel<<<grid, block>>>(
            d_rx_re, d_rx_im,
            d_wr_re, d_wr_im,
            d_y_re, d_y_im,
            Nout, L
        );
    }

    CHECK_CUDA(cudaEventRecord(stop));
    CHECK_CUDA(cudaEventSynchronize(stop));

    float elapsed_ms = 0.0f;
    CHECK_CUDA(cudaEventElapsedTime(&elapsed_ms, start, stop));

    CHECK_CUDA(cudaEventDestroy(start));
    CHECK_CUDA(cudaEventDestroy(stop));

    return elapsed_ms / (float)REPEAT;
}

int main() {
    const int N = N_SYM;
    const int L = L_EQ;
    const int Nout = N - L + 1;
    const int delay = L - 1;

    if (Nout <= 0) {
        std::printf("Invalid parameters: N_SYM must be >= L_EQ\n");
        return 1;
    }

    std::printf("Complex FIR Channel Equalizer - Part 4 CUDA SIMT Implementation\n");
    std::printf("N_SYM=%d, L_EQ=%d, Nout=%d, REPEAT=%d\n",
                N, L, Nout, REPEAT);
    std::printf("Mapping: one CUDA thread computes one output symbol y[i]\n");

    float *x_re  = (float*)std::malloc(sizeof(float) * N);
    float *x_im  = (float*)std::malloc(sizeof(float) * N);

    float *rx_re = (float*)std::malloc(sizeof(float) * N);
    float *rx_im = (float*)std::malloc(sizeof(float) * N);

    float *w_re  = (float*)std::malloc(sizeof(float) * L);
    float *w_im  = (float*)std::malloc(sizeof(float) * L);

    float *wr_re = (float*)std::malloc(sizeof(float) * L);
    float *wr_im = (float*)std::malloc(sizeof(float) * L);

    float *y_re  = (float*)std::malloc(sizeof(float) * Nout);
    float *y_im  = (float*)std::malloc(sizeof(float) * Nout);

    if (!x_re || !x_im || !rx_re || !rx_im ||
        !w_re || !w_im || !wr_re || !wr_im ||
        !y_re || !y_im) {
        std::printf("Host memory allocation failed\n");
        return 1;
    }

    const float a_re = 0.45f;
    const float a_im = 0.25f;
    const float noise_amp = 0.01f;

    generate_qpsk(x_re, x_im, N);

    generate_two_tap_channel(
        x_re, x_im,
        rx_re, rx_im,
        N,
        a_re, a_im,
        noise_amp
    );

    generate_inverse_equalizer(
        w_re, w_im,
        L,
        a_re, a_im
    );

    reverse_coeff(
        w_re, w_im,
        wr_re, wr_im,
        L
    );

    float *d_rx_re = nullptr;
    float *d_rx_im = nullptr;
    float *d_wr_re = nullptr;
    float *d_wr_im = nullptr;
    float *d_y_re  = nullptr;
    float *d_y_im  = nullptr;

    CHECK_CUDA(cudaMalloc((void**)&d_rx_re, sizeof(float) * N));
    CHECK_CUDA(cudaMalloc((void**)&d_rx_im, sizeof(float) * N));

    CHECK_CUDA(cudaMalloc((void**)&d_wr_re, sizeof(float) * L));
    CHECK_CUDA(cudaMalloc((void**)&d_wr_im, sizeof(float) * L));

    CHECK_CUDA(cudaMalloc((void**)&d_y_re, sizeof(float) * Nout));
    CHECK_CUDA(cudaMalloc((void**)&d_y_im, sizeof(float) * Nout));

    CHECK_CUDA(cudaMemcpy(d_rx_re, rx_re, sizeof(float) * N, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_rx_im, rx_im, sizeof(float) * N, cudaMemcpyHostToDevice));

    CHECK_CUDA(cudaMemcpy(d_wr_re, wr_re, sizeof(float) * L, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_wr_im, wr_im, sizeof(float) * L, cudaMemcpyHostToDevice));

    int block_sizes[] = {64, 128, 256, 512};
    const int num_block_sizes = sizeof(block_sizes) / sizeof(block_sizes[0]);

    for (int b = 0; b < num_block_sizes; b++) {
        int tpb = block_sizes[b];

        float avg_ms = run_kernel_timed(
            d_rx_re, d_rx_im,
            d_wr_re, d_wr_im,
            d_y_re, d_y_im,
            Nout, L,
            tpb
        );

        CHECK_CUDA(cudaMemcpy(y_re, d_y_re, sizeof(float) * Nout, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(y_im, d_y_im, sizeof(float) * Nout, cudaMemcpyDeviceToHost));

        float mse = compute_mse(
            x_re, x_im,
            y_re, y_im,
            Nout,
            delay
        );

        int sym_err = compute_qpsk_symbol_errors(
            x_re, x_im,
            y_re, y_im,
            Nout,
            delay
        );

        float chk = checksum_output(y_re, y_im, Nout);

        double outputs_per_second = ((double)Nout) / ((double)avg_ms * 1.0e-3);
        double goutputs_per_second = outputs_per_second / 1.0e9;

        std::printf("\nThreads per block = %d\n", tpb);
        std::printf("Average kernel time = %.6f ms\n", avg_ms);
        std::printf("Throughput = %.6f Goutputs/s\n", goutputs_per_second);
        std::printf("MSE=%e\n", mse);
        std::printf("QPSK symbol errors=%d / %d\n", sym_err, Nout);
        std::printf("checksum=%f\n", chk);
    }

    CHECK_CUDA(cudaFree(d_rx_re));
    CHECK_CUDA(cudaFree(d_rx_im));
    CHECK_CUDA(cudaFree(d_wr_re));
    CHECK_CUDA(cudaFree(d_wr_im));
    CHECK_CUDA(cudaFree(d_y_re));
    CHECK_CUDA(cudaFree(d_y_im));

    std::free(x_re);
    std::free(x_im);

    std::free(rx_re);
    std::free(rx_im);

    std::free(w_re);
    std::free(w_im);

    std::free(wr_re);
    std::free(wr_im);

    std::free(y_re);
    std::free(y_im);

    return 0;
}
