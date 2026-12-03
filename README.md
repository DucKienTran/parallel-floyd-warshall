# Parallel Floyd–Warshall (OpenMP & Intel TBB)

C++17 implementations, benchmarks, and visualization scripts for the **All-Pairs Shortest Path (APSP)** problem using the Floyd–Warshall algorithm on multi-core CPUs.

## Implemented Algorithms

| Variant | Source Files | Description |
| --- | --- | --- |
| Sequential | `src/fw_serial.hpp`, `src/fw_serial.cpp` | Standard triple-nested loop Floyd–Warshall baseline |
| OpenMP (Regular, 3-Phase & 2-Phase Blocked) | `src/fw_openmp.hpp`, `src/fw_openmp.cpp` | Loop-level `omp parallel for`, cache-blocked 3-phase, and 2-phase coarsened task execution |
| Intel TBB (Regular & 3-Phase Blocked) | `src/fw_tbb.hpp`, `src/fw_tbb.cpp` | Task-based `tbb::parallel_for` and 3-phase blocked execution |
| Intel TBB 2-Phase Coarsened Blocked | `src/fw_tbb_dag.hpp`, `src/fw_tbb_dag.cpp` | Group-based ($G \times G$) dependency-driven 2-phase execution eliminating the barrier between Phase 2 and Phase 3 |

## Repository Structure

```text
.
├── src/
│   ├── common.hpp / common.cpp       # Graph initialization, timing helpers, CSV paths
│   ├── fw_serial.hpp / .cpp          # Sequential Floyd–Warshall
│   ├── fw_openmp.hpp / .cpp          # OpenMP Regular & 3-Phase Blocked
│   ├── fw_tbb.hpp / .cpp             # Intel TBB Regular & 3-Phase Blocked
│   ├── fw_tbb_dag.hpp / .cpp         # Intel TBB 2-Phase Coarsened Blocked
│   ├── main_benchmark.cpp            # Main benchmark suite (N scaling, threads, block sizes)
│   ├── main_dag.cpp                  # 2-Phase Coarsened DAG benchmark
│   ├── bench_extra.cpp               # Additional experiments (thread scaling & G sweep)
│   └── build.ps1                     # Windows MSVC + oneTBB build script
└── charts/
    ├── data/                         # Benchmark CSV outputs
    ├── plot_charts.py                # Matplotlib chart generator
    └── *.png                         # Generated performance charts
```

## Build & Run (Windows)

### Prerequisites
- Visual Studio 2022 Build Tools (`cl` with `/openmp:llvm` and C++17)
- `oneTBB` installed via `vcpkg` (`tbb:x64-windows` at `C:\vcpkg\installed\x64-windows`)
- Python 3 with `matplotlib` for plotting charts

### Build Binaries
```powershell
powershell -ExecutionPolicy Bypass -File src/build.ps1
```
Outputs `fw_benchmark.exe` and `fw_dag.exe` into `src/bin/`.

### Run Benchmarks & Plot Charts
```powershell
# Main benchmark suite (N scaling, thread scaling, block sizes)
.\src\bin\fw_benchmark.exe

# 2-Phase Coarsened TBB benchmark (G = 4)
.\src\bin\fw_dag.exe

# Re-generate all charts from CSVs in charts/data/
python charts\plot_charts.py
```

### Example: Compile & Run Additional Experiments (`bench_extra.cpp`)
```powershell
cmd /c "`"C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat`" && cl /O2 /EHsc /openmp:llvm /std:c++17 /I C:\vcpkg\installed\x64-windows\include src\common.cpp src\fw_serial.cpp src\fw_openmp.cpp src\fw_tbb.cpp src\fw_tbb_dag.cpp src\bench_extra.cpp /Fosrc\bin\ /Fe:src\bin\bench_extra.exe /link /LIBPATH:C:\vcpkg\installed\x64-windows\lib tbb12.lib"

.\src\bin\bench_extra.exe --omp-2phase
.\src\bin\bench_extra.exe --threads-dag
.\src\bin\bench_extra.exe --sweep-g
```

## Summary Results (AMD Ryzen 7 5700U, 8 Threads, $b = 16$)

At $N = 4096$:
- **Sequential**: `75.41 s`
- **TBB Regular**: `29.68 s` (`2.54x`)
- **OpenMP Regular**: `35.43 s` (`2.13x`)
- **TBB 3-Phase Blocked**: `23.13 s` (`3.26x`)
- **OpenMP 3-Phase Blocked**: `18.95 s` (`3.98x`)
- **OpenMP 2-Phase Blocked ($G = 4$)**: `18.52 s` (`4.07x`)
- **TBB 2-Phase Blocked ($G = 4$)**: `14.98 s` (`5.03x`)

## Authors

- **Trần Đức Kiên** (`23000131`)
- **Tạ Tiến Nam** (`23000143`)
- **Tạ Văn Nghĩa** (`23000145`)
