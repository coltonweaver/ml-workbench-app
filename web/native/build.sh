#!/bin/sh
# Compiles wasm_loops.c to wasm_loops.wasm, which is committed, so building the app needs
# no compiler. Needs the Emscripten release that this Pyodide was built with
# (5.0.3) and the headers of its Python and NumPy:
#   EM=…/emscripten PYTHON=…/include/python3.14 NUMPY=…/numpy/_core/include ./build.sh
set -eu
cd "$(dirname "$0")"
"$EM/emcc" wasm_loops.c -o wasm_loops.wasm -O3 -msimd128 -fPIC -Wall -Wno-unused-function \
  -I"$PYTHON" -I"$NUMPY" \
  -sSIDE_MODULE=2 -sEXPORTED_FUNCTIONS=_PyInit_wasm_loops -fwasm-exceptions -sSUPPORT_LONGJMP=wasm
ls -l wasm_loops.wasm
