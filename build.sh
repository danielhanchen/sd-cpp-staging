set -eo pipefail; H=$1; X=$2; V=$3; P=$4
git clone -q https://github.com/unslothai/stable-diffusion.cpp fk; cd fk; git checkout -q 1cffa3d4; git submodule update --init --recursive ggml; git apply $H/fprs.diff
for p in scripts/unsloth/ggml-patches/*.patch; do git -C ggml apply ../$p; done; git -C ggml apply $H/f16pack.patch; cd ..; $P $H/gate.py fk/ggml/src/ggml-cpu/arch/x86/cpu-feats.cpp
printf 'add_executable(opbench %s/opbench.cpp)\ntarget_link_libraries(opbench PRIVATE ggml)\ntarget_compile_features(opbench PRIVATE cxx_std_17)\n' "$H" >> fk/ggml/CMakeLists.txt
cmake -S fk/ggml -B b -G Ninja $X -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=OFF -DGGML_LLAMAFILE=ON -DBUILD_SHARED_LIBS=ON -DGGML_BACKEND_DL=ON -DGGML_CPU_ALL_VARIANTS=ON -DGGML_BUILD_TESTS=OFF -DGGML_BUILD_EXAMPLES=OFF -DCMAKE_BUILD_RPATH_USE_ORIGIN=ON > cmake.log 2>&1 || { tail -30 cmake.log; exit 1; }
cmake --build b -j 4 --target opbench ggml-cpu-haswell $V > build.log 2>&1 || { tail -60 build.log; exit 1; }
mkdir -p bin; find b \( -name '*.so*' -o -name '*.dll' -o -name 'opbench*' \) \( -type f -o -type l \) ! -name '*.o' ! -name '*.obj' ! -name '*.cpp*' -exec cp -a {} bin/ \; ; ls bin
