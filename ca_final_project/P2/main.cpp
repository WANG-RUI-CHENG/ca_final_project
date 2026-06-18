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

#define RVV_CHUNK 8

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
    Part 2 RVV reduction kernel.

    For each output y[i]:

        y_re[i] = sum_j wr_re[j]*rx_re[i+j] - wr_im[j]*rx_im[i+j]
        y_im[i] = sum_j wr_re[j]*rx_im[i+j] + wr_im[j]*rx_re[i+j]

    RVV does 8 taps at a time:
        v1 = rx_re[i+j : i+j+7]
        v2 = rx_im[i+j : i+j+7]
        v3 = wr_re[j : j+7]
        v4 = wr_im[j : j+7]

    Then:
        real vector = v3*v1 - v4*v2
        imag vector = v3*v2 + v4*v1

    Finally:
        vfredusum.vs reduces 8 lanes into one scalar.
*/

__attribute__((noinline))
void complex_equalizer_rvv_reduction(
    const float *rx_re,
    const float *rx_im,
    const float *wr_re,
    const float *wr_im,
    float *y_re,
    float *y_im,
    int Nout,
    int L
) {
    for (int i = 0; i < Nout; i++) {
        float acc_re = 0.0f;
        float acc_im = 0.0f;

        for (int j = 0; j < L; j += RVV_CHUNK) {
            float part_re = 0.0f;
            float part_im = 0.0f;

            const float *rr_ptr = rx_re + i + j;
            const float *ri_ptr = rx_im + i + j;
            const float *cr_ptr = wr_re + j;
            const float *ci_ptr = wr_im + j;

            asm volatile(
                /*
                    VL = 8, SEW = 32-bit float, LMUL = 1.
                    In this gem5 setup, VLEN = 256 bits,
                    so 8 float32 values fit in one vector register.
                */
                "li t0, 8\n\t"
                "vsetvli zero, t0, e32, m1, ta, ma\n\t"

                /*
                    Load 8 complex samples and 8 complex coefficients.
                    v1 = rr
                    v2 = ri
                    v3 = cr
                    v4 = ci
                */
                "vle32.v v1, (%[rr])\n\t"
                "vle32.v v2, (%[ri])\n\t"
                "vle32.v v3, (%[cr])\n\t"
                "vle32.v v4, (%[ci])\n\t"

                /*
                    real = cr*rr - ci*ri
                */
                "vfmul.vv v5, v3, v1\n\t"
                "vfmul.vv v6, v4, v2\n\t"
                "vfsub.vv v7, v5, v6\n\t"

                /*
                    reduction sum for real part
                */
                "vmv.v.i v0, 0\n\t"
                "vfredusum.vs v8, v7, v0\n\t"
                "vfmv.f.s ft0, v8\n\t"
                "fsw ft0, 0(%[out_re])\n\t"

                /*
                    imag = cr*ri + ci*rr
                */
                "vfmul.vv v9,  v3, v2\n\t"
                "vfmul.vv v10, v4, v1\n\t"
                "vfadd.vv v11, v9, v10\n\t"

                /*
                    reduction sum for imaginary part
                */
                "vfredusum.vs v12, v11, v0\n\t"
                "vfmv.f.s ft1, v12\n\t"
                "fsw ft1, 0(%[out_im])\n\t"

                :
                : [rr] "r"(rr_ptr),
                  [ri] "r"(ri_ptr),
                  [cr] "r"(cr_ptr),
                  [ci] "r"(ci_ptr),
                  [out_re] "r"(&part_re),
                  [out_im] "r"(&part_im)
                : "t0", "ft0", "ft1", "memory"
            );

            acc_re += part_re;
            acc_im += part_im;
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

    if (L % RVV_CHUNK != 0) {
        std::printf("For this Part 2 implementation, L_EQ must be a multiple of %d\n", RVV_CHUNK);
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

    for (int rep = 0; rep < REPEAT; rep++) {
        complex_equalizer_rvv_reduction(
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

    std::printf("Complex FIR Channel Equalizer - Part 2 RVV Vector Reduction\n");
    std::printf("N_SYM=%d, L_EQ=%d, Nout=%d, REPEAT=%d\n",
                N, L, Nout, REPEAT);

    std::printf("Channel: r[n] = x[n] + (%.3f%+.3fj) x[n-1] + noise\n",
                a_re, a_im);

    std::printf("RVV chunk size=%d float32 lanes per reduction\n", RVV_CHUNK);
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
