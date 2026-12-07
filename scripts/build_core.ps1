# spire_core C++ 拡張ビルドスクリプト（PC 負荷を抑えるため並列数を 8 に制限）
param(
    [int]$Jobs = 8,
    [switch]$Clean
)

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path "$PSScriptRoot\..").Path
$BuildDir = Join-Path $RepoRoot "build"
$VenvScripts = Join-Path $RepoRoot ".venv\Scripts"
$PythonExe = Join-Path $VenvScripts "python.exe"
$CmakeExe = Join-Path $VenvScripts "cmake.exe"
$NinjaExe = Join-Path $VenvScripts "ninja.exe"

if ($Clean -and (Test-Path $BuildDir)) {
    Remove-Item -Recurse -Force $BuildDir
}

$PybindDir = & $PythonExe -m pybind11 --cmakedir
$VcVars = "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"

if (-not (Test-Path $VcVars)) {
    throw "Visual Studio 2022 の vcvars64.bat が見つかりません: $VcVars"
}

Write-Host "=== Apply MSVC Compatibility Patches ==="
& $PythonExe (Join-Path $RepoRoot "scripts\patch_sts_lightspeed.py")
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "=== CMake Configure (Ninja / MSVC) ==="
$ConfigureCmd = "`"$VcVars`" && `"$CmakeExe`" -S `"$RepoRoot`" -B `"$BuildDir`" -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_POLICY_DEFAULT_CMP0141=NEW -DCMAKE_MSVC_DEBUG_INFORMATION_FORMAT=Embedded -DCMAKE_MAKE_PROGRAM=`"$NinjaExe`" -DPython_EXECUTABLE=`"$PythonExe`" -Dpybind11_DIR=`"$PybindDir`""
cmd /c $ConfigureCmd
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "=== Build spire_core (-j $Jobs) ==="
$BuildCmd = "`"$VcVars`" && `"$CmakeExe`" --build `"$BuildDir`" --target spire_core -j $Jobs"
cmd /c $BuildCmd
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "=== ビルド完了 ==="
Get-ChildItem (Join-Path $RepoRoot "src\spire_ai\spire_core*")
