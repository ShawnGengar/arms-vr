# Build and run arms_vr.exe from the portable toolchain. Usage: pwsh src/tools/run.ps1 [--keep-going]
param([string[]]$GameArgs = @())
$r = Resolve-Path "$PSScriptRoot\..\.."
$t = "$r\Tools\toolchain"
$env:PATH = "$t\cmake-4.5.1-windows-x86_64\bin;$t;$t\llvm-mingw-20261117-ucrt-x86_64\bin;$env:PATH"
if (-not (Test-Path "$r\build\build.ninja")) {
    cmake -S "$r\src" -B "$r\build" -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=clang++ | Out-Null
}
$out = cmake --build "$r\build" 2>&1 | Select-String 'error|warning|FAILED'
if ($out) { $out | ForEach-Object { $_.Line }; exit 1 }
& "$r\build\arms_vr.exe" @GameArgs "$r\extracted" 2>&1 | ForEach-Object { "$_" }
exit $LASTEXITCODE
