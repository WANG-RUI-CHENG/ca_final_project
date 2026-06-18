#include <cstdio>
#include <cstdlib>
#include <cmath>

#ifndef N_SYM
#define N_SYM 16384
#endif

#ifndef L_EQ
#define L_EQ 32
#endif

#ifndef REPEAT
#define REPEAT 20
#endif

#define RVV_LANES 8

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
    /*
        Channel:
            r[n] = x[n] + a*x[n-1]

        FIR inverse approximation:
            c[l] = (-a)^l
    */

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
    Part 3 SIMD-like RVV parallelization.

    Difference from Part 2:
        Part 2:
            One vector computes multiple taps of one output y[i],
            then uses vector reduction.

        Part 3:
            One vector computes multiple outputs:
                y[i], y[i+1], ..., y[i+7]
            Each lane is one output symbol.
            No vector reduction is used.

    Equalizer formula:
        y[i] = sum_j w[j] * r[i+j]

    Complex MAC:
        real += wr_re[j] * rx_re[i+j] - wr_im[j] * rx_im[i+j]
        imag += wr_re[j] * rx_im[i+j] + wr_im[j] * rx_re[i+j]
*/

__attribute__((noinline))
void complex_equalizer_rvv_simdlike(
    const float *rx_re,
    const float *rx_im,
    const float *wr_re,
    const float *wr_im,
    float *y_re,
    float *y_im,
    int Nout,
    int L
) {
    int i = 0;

    /*
        Vectorized part:
        Process 8 output symbols at a time.
    */
    for (; i <= Nout - RVV_LANES; i += RVV_LANES) {
        const float *rr_base = rx_re + i;
        const float *ri_base = rx_im + i;

        float *yr_base = y_re + i;
        float *yi_base = y_im + i;

        asm volatile(
            /*
                VL = 8, SEW = 32-bit float, LMUL = 1.
                v20 accumulates real outputs.
                v21 accumulates imaginary outputs.
            */
            "li t0, 8\n\t"
            "vsetvli zero, t0, e32, m1, ta, ma\n\t"

            /*
                Initialize vector accumulators to zero.
                Bit pattern 0 is also floating-point +0.0.
            */
            "vmv.v.i v20, 0\n\t"
            "vmv.v.i v21, 0\n\t"

            /*
                t1 = wr_re pointer
                t2 = wr_im pointer
                t3 = rx_re base pointer
                t4 = rx_im base pointer
                t5 = tap loop counter
            */
            "mv t1, %[wr_re]\n\t"
            "mv t2, %[wr_im]\n\t"
            "mv t3, %[rr]\n\t"
            "mv t4, %[ri]\n\t"
            "mv t5, %[L]\n\t"

            "1:\n\t"

            /*
                For each tap j, load 8 adjacent samples:

                    lane 0: rx[i+j]
                    lane 1: rx[i+1+j]
                    ...
                    lane 7: rx[i+7+j]

                Therefore, lanes correspond to different output symbols.
            */
            "vle32.v v1, (t3)\n\t"
            "vle32.v v2, (t4)\n\t"

            /*
                Load scalar complex coefficient:
                    ft0 = wr_re[j]
                    ft1 = wr_im[j]
            */
            "flw ft0, 0(t1)\n\t"
            "flw ft1, 0(t2)\n\t"

            /*
                Real part:
                    acc_re += wr_re[j] * rx_re - wr_im[j] * rx_im
            */
            "vfmul.vf v3, v1, ft0\n\t"
            "vfmul.vf v4, v2, ft1\n\t"
            "vfsub.vv v5, v3, v4\n\t"
            "vfadd.vv v20, v20, v5\n\t"

            /*
                Imaginary part:
                    acc_im += wr_re[j] * rx_im + wr_im[j] * rx_re
            */
            "vfmul.vf v6, v2, ft0\n\t"
            "vfmul.vf v7, v1, ft1\n\t"
            "vfadd.vv v8, v6, v7\n\t"
            "vfadd.vv v21, v21, v8\n\t"

            /*
                Move to next tap.
                rx pointer advances by one float because next tap uses:
                    rx[i+j+1 : i+j+8]
            */
            "addi t3, t3, 4\n\t"
            "addi t4, t4, 4\n\t"
            "addi t1, t1, 4\n\t"
            "addi t2, t2, 4\n\t"
            "addi t5, t5, -1\n\t"
            "bnez t5, 1b\n\t"

            /*
                Store 8 output symbols.
                No reduction is performed.
            */
            "vse32.v v20, (%[yr])\n\t"
            "vse32.v v21, (%[yi])\n\t"

            :
            : [rr] "r"(rr_base),
              [ri] "r"(ri_base),
              [wr_re] "r"(wr_re),
              [wr_im] "r"(wr_im),
              [yr] "r"(yr_base),
              [yi] "r"(yi_base),
              [L] "r"(L)
            : "t0", "t1", "t2", "t3", "t4", "t5",
              "ft0", "ft1", "memory"
        );
    }

    /*
        Scalar tail:
        If Nout is not a multiple of 8, compute the remaining outputs.
        For N_SYM=16384 and L_EQ=32:
            Nout = 16353
        so one output remains after vectorized processing.
    */
    for (; i < Nout; i++) {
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

    for (int i = 0; i < Nout; i += 17) {
        sum += 0.25f * y_re[i] + 0.125f * y_im[i];
    }

    return sum;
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

    if (L <= 0) {
        std::printf("Invalid parameters: L_EQ must be positive\n");
        return 1;
    }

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
        std::printf("Memory allocation failed\n");
        return 1;
    }

    /*
        Complex two-tap channel:
            r[n] = x[n] + a*x[n-1] + noise
    */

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

    /*
        Reverse coefficients so that the equalizer kernel uses:
            y[i] = sum_j wr[j] * rx[i+j]

        Then y[i] is compared with:
            x[i + L - 1]
    */
    reverse_coeff(
        w_re, w_im,
        wr_re, wr_im,
        L
    );

    /*
        Repeat equalization kernel to make gem5 statistics more stable.
        Keep the same REPEAT as Part 1 and Part 2.
    */

    for (int rep = 0; rep < REPEAT; rep++) {
        complex_equalizer_rvv_simdlike(
            rx_re, rx_im,
            wr_re, wr_im,
            y_re, y_im,
            Nout,
            L
        );
    }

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

    std::printf("Complex FIR Channel Equalizer - Part 3 SIMD-like RVV Parallelization\n");
    std::printf("N_SYM=%d, L_EQ=%d, Nout=%d, REPEAT=%d\n",
                N, L, Nout, REPEAT);

    std::printf("Channel: r[n] = x[n] + (%.3f%+.3fj) x[n-1] + noise\n",
                a_re, a_im);

    std::printf("RVV lanes=%d outputs computed in parallel\n", RVV_LANES);
    std::printf("MSE=%e\n", mse);
    std::printf("QPSK symbol errors=%d / %d\n", sym_err, Nout);
    std::printf("checksum=%f\n", chk);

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
