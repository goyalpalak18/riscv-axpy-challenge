# RISC-V LFX Challenge: Q15 AXPY Implementation

This repository contains my solution for the **LFX Mentorship (RISC-V Custom Computing)** coding challenge.

The goal was to optimize a fixed-point Q1.15 AXPY operation (`alpha * x + y`) using **RISC-V Vector (RVV) intrinsics**, ensuring correct saturation and overflow handling.

## Files
* `q15_axpy_rvv.c`: The complete source code. It includes:
  * **Scalar Reference:** A standard C implementation used to verify correctness.
  * **RVV Implementation:** The vectorized function using widening multiplies and saturating narrowing.
  * **Test Harness:** A `main()` function that runs both versions, verifies the output, and benchmarks the cycle count.

## Implementation Details
To ensure precision and avoid overflow, I used the following strategy:
1.  **Widening Multiply:** `vwmul.vx` expands 16-bit inputs into 32-bit intermediate results.
2.  **Widening Add:** `vwadd.wv` accumulates the 16-bit `y` vector into the 32-bit product.
3.  **Saturating Narrow:** `vnclip.wi` packs the 32-bit result back into 16-bit, automatically handling saturation (clamping values to -32768 / +32767).

## Performance Results
Running on the Spike simulator (checking against the scalar reference):
* **Correctness:** Passed (Max difference = 0).
* **Speedup:** Approximately **13.4x faster** than the scalar implementation.

## How to Run
If you have the RISC-V GNU toolchain and Spike simulator installed, you can compile and run the code with these commands:

```bash
# Compile (targeting RV64 with Vector extension)
riscv64-unknown-elf-gcc -march=rv64gcv -O2 q15_axpy_rvv.c -o axpy.elf

# Run on Spike
spike pk axpy.elf
