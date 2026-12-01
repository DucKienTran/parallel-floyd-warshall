$ErrorActionPreference = "Stop"

$srcDir = $PSScriptRoot
$binDir = Join-Path $srcDir "bin"
New-Item -ItemType Directory -Force -Path $binDir | Out-Null

$vcvars = "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
$inc = "C:\vcpkg\installed\x64-windows\include"
$lib = "C:\vcpkg\installed\x64-windows\lib"

cmd /c "`"$vcvars`" && cl /O2 /EHsc /openmp:llvm /std:c++17 /I `"$inc`" `"$srcDir\common.cpp`" `"$srcDir\fw_serial.cpp`" `"$srcDir\fw_openmp.cpp`" `"$srcDir\fw_tbb.cpp`" `"$srcDir\main_benchmark.cpp`" /Fo`"$binDir\\`" /Fe:`"$binDir\fw_benchmark.exe`" /link /LIBPATH:`"$lib`" tbb12.lib"
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

cmd /c "`"$vcvars`" && cl /O2 /EHsc /std:c++17 /I `"$inc`" `"$srcDir\common.cpp`" `"$srcDir\fw_serial.cpp`" `"$srcDir\fw_tbb.cpp`" `"$srcDir\fw_tbb_dag.cpp`" `"$srcDir\main_dag.cpp`" /Fo`"$binDir\\`" /Fe:`"$binDir\fw_dag.exe`" /link /LIBPATH:`"$lib`" tbb12.lib"
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Copy-Item "C:\vcpkg\installed\x64-windows\bin\tbb12.dll" $binDir -Force
Write-Host "Build succeeded! Binaries are in $binDir"
