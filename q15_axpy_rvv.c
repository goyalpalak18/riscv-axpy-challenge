#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#if defined(__riscv) && defined(__riscv_vector)
#include <riscv_vector.h>
#endif

// -------------------- Scalar reference (no intrinsics) --------------------
static inline int16_t sat_q15_scalar(int32_t v) {
    if (v >  32767) return  32767;
    if (v < -32768) return -32768;
    return (int16_t)v;
}

void q15_axpy_ref(const int16_t *a, const int16_t *b,
                  int16_t *y, int n, int16_t alpha)
{
    for (int i = 0; i < n; ++i) {
        int32_t acc = (int32_t)a[i] + (int32_t)alpha * (int32_t)b[i];
        y[i] = sat_q15_scalar(acc);
    }
}

// -------------------- RVV implementation --------------------
void q15_axpy_rvv(const int16_t *a, const int16_t *b,
                  int16_t *y, int n, int16_t alpha)
{
#if !defined(__riscv) || !defined(__riscv_vector) || (__riscv_v_intrinsic < 1000000)
    // Fallback (keeps correctness off-target)
    q15_axpy_ref(a, b, y, n, alpha);
#else
    size_t vl;
    for (; n > 0; n -= vl) {
        vl = __riscv_vsetvli(n, RVV_E16, RVV_M1);

        // Load b[i]
        vint16m1_t vb = __riscv_vle16_v_i16m1(b, vl);
        b += vl;

        // Widening signed multiply: vprod = alpha * b (int32_t)
        // SEW=16, LMUL=1 -> Widening -> SEW=32, LMUL=2
        vint32m2_t vprod = __riscv_vwmul_vx_i32m2(vb, alpha, vl);

        // Load a[i]
        vint16m1_t va = __riscv_vle16_v_i16m1(a, vl);
        a += vl;

        // Widening signed addition: vacc = vprod + va (int32_t)
        vint32m2_t vacc = __riscv_vwadd_wv_i32m2(vprod, va, vl);

        // Narrowing with saturation: y[i] = sat16(vacc)
        // vnclip.wi handles saturating narrowing from int32 to int16
        // Fixed-point rounding mode (vxrm) is assumed to be 0 (rnear)
        vint16m1_t vy = __riscv_vnclip_wi_i16m1(vacc, 0, __RISCV_VXRM_RNear, vl);

        // Store y[i]
        __riscv_vse16_v_i16m1(y, vy, vl);
        y += vl;
    }
#endif
}

// -------------------- Verification & tiny benchmark -----------------------
static int verify_equal(const int16_t *ref, const int16_t *test, int n, int32_t *max_diff) {
    int ok = 1;
    int32_t md = 0;
    for (int i = 0; i < n; ++i) {
        int32_t d = (int32_t)ref[i] - (int32_t)test[i];
        if (d < 0) d = -d;
        if (d > md) md = d;
        if (d != 0) ok = 0;
    }
    *max_diff = md;
    return ok;
}

#if defined(__riscv)
static inline uint64_t rdcycle(void) { uint64_t c; asm volatile ("rdcycle %0" : "=r"(c)); return c; }
#endif

int main(void) {
    int ok = 1;
    const int N = 4096;
    int16_t *a  = (int16_t*)malloc(N * sizeof(int16_t));
    int16_t *b  = (int16_t*)malloc(N * sizeof(int16_t));
    int16_t *y0 = (int16_t*)malloc(N * sizeof(int16_t));
    int16_t *y1 = (int16_t*)malloc(N * sizeof(int16_t));

    // Seed for reproducibility
    for (int i = 0; i < N; ++i) {
        a[i] = (int16_t)((i * 12345) % 65536 - 32768);
        b[i] = (int16_t)((i * 54321) % 65536 - 32768);
    }

    const int16_t alpha = 3;

#if defined(__riscv)
    uint32_t c0 = rdcycle();
#endif
    q15_axpy_ref(a, b, y0, N, alpha);
#if defined(__riscv)
    uint32_t c1 = rdcycle();
    printf("Cycles ref: %u\n", c1 - c0);
#endif

    int32_t md = 0;
    q15_axpy_rvv(a, b, y1, N, alpha);
    
    ok = verify_equal(y0, y1, N, &md);
    printf("Verify RVV: %s (max diff = %d)\n", ok ? "OK" : "FAIL", md);

#if defined(__riscv)
    c0 = rdcycle();
    q15_axpy_rvv(a, b, y1, N, alpha);
    c1 = rdcycle();
    printf("Cycles RVV: %llu\n", (unsigned long long)(c1 - c0));
#endif

    free(a); free(b); free(y0); free(y1);
    return ok ? 0 : 1;
}
