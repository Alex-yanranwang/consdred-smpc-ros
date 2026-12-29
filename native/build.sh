#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
prefix=${ACADOS_PREFIX:?Set ACADOS_PREFIX to the ACADOS installation directory}
mkdir -p build
"${CC:-cc}" -O3 -std=c99 -fPIC -shared native/dense_qp.c \
    -I"$prefix/include" -I"$prefix/include/hpipm/include" -I"$prefix/include/blasfeo/include" \
    -L"$prefix/lib" -Wl,-rpath,"$prefix/lib" -lacados -lhpipm -lblasfeo -lm \
    -o build/consdred_acados.so
