# Running the ACADOS experiment

The reference run used the [ACADOS dense QP interface](https://docs.acados.org/c_interface/dense_qp_interface.html) at [revision 38aca69](https://github.com/acados/acados/tree/38aca69e759f1deb2c73ab90cf95530cdfb63ad0) with HPIPM and BLASFEO. The bridge in [native/dense_qp.c](../native/dense_qp.c) solves the condensed quadratic subproblems of Eq. (11). Its C ABI depends on the installed ACADOS headers and libraries. Build the bridge locally against the pinned version.

## Build on macOS or Linux

Start in the repository root with Python 3.12, a C/C++ toolchain, Git and the Python dependencies in the [quick start](../README.md#quick-start). The commands below use a fresh build directory and install everything under it.

```bash
. .venv/bin/activate
python -m pip install cmake==3.31.10
mkdir -p build
git clone https://github.com/acados/acados.git build/acados
git -C build/acados checkout 38aca69e759f1deb2c73ab90cf95530cdfb63ad0
git -C build/acados submodule update --init external/blasfeo external/hpipm
export ACADOS_PREFIX="$PWD/build/acados-install"
cmake -S build/acados -B build/acados-build -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_INSTALL_PREFIX="$ACADOS_PREFIX" -DBLASFEO_TARGET=GENERIC -DHPIPM_TARGET=GENERIC
cmake --build build/acados-build --target install -j 4
./native/build.sh
export CONSDRED_ACADOS="$PWD/build/consdred_acados.so"
./run.sh test
./run.sh eval --out runs/acados
./run.sh report runs/acados
```

Set `CONSDRED_ACADOS` in each new shell that should use ACADOS. An invalid path or failure of the nominal solve stops simulation. For a failed constrained projection the code retries the same bounds with Clarabel and records the retry count. The main experiment required zero retries. With the variable unset the portable solver uses NumPy and Clarabel. The ROS adapter uses the sampled translational model in both cases. The `solver` field in the output `run.json` identifies the standalone evaluation backend.

## Rebuild the archived experiment

```bash
export CONSDRED_ACADOS="$PWD/build/consdred_acados.so"
./run.sh reproduce runs/reproduction
./run.sh stress --checkpoint runs/reproduction/actor.pt --out runs/reproduction
```

The reproduction command trains three separate policies, validates their final checkpoints against 48 common random winds and evaluates each on all 880 paired trials. It copies the selected result into the output root and runs the arrival-radius sensitivity study. The tighter MPC limits in the stress test are separate from Table III. Compare the generated CSVs, numerical tolerances and success masks when changing platform or solver. Checkpoint file hashes are specific to a serialization.

For the optimizer ablation, run the following from the same shell. The original Adam training runs used the portable solver. Their evaluation uses ACADOS.

```bash
for seed in 7 11 23; do
    out="runs/adam$seed"
    CONSDRED_ACADOS="" ./run.sh train --seed "$seed" --optimizer adam --out "$out"
    ./run.sh eval --checkpoint "$out/actor.pt" --out "$out"
done
```
