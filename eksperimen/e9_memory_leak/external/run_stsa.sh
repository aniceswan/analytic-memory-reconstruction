#!/bin/bash
# args: case n classes seed precision budget
cd "$(dirname "$0")"; export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
printf '%s\n' "apple3 3 1 0 f64 600" "apple3_f32 3 1 0 f32 600" "apple3_s1 3 1 1 f32 600" "apple3_s2 3 1 2 f32 600" "one20 20 1 3 f32 900" "ten50 50 10 4 f32 900" "ten100 100 10 5 f32 1500" "one100 100 1 6 f32 1500" "ten200 200 10 7 f32 3000" "one200 200 1 8 f32 3000" "ten100_f64 100 10 5 f64 1500" "ten200_f64 200 10 7 f64 3000" "hundred500_f64 500 100 9 f64 7200" | xargs -P 4 -L 1 "${PYTHON:-python3}" stsa_gram.py
