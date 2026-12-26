#requires -Version 7.0
[CmdletBinding()]
param(
    [string]$LlvmRoot = $env:LLVM_MINGW_ROOT,
    [string]$NdkRoot = $env:ANDROID_NDK_HOME,
    [string]$CMakeBin,
    [string]$DotnetRoot = $env:DOTNET_ROOT,
    [string]$NativeDir = (Join-Path $PSScriptRoot 'out/native'),
    [string]$DistDir = (Join-Path $PSScriptRoot '../dist'),
    [string]$InstallerCompiler,
    [switch]$CachedRuntimeOnly,
    [switch]$SkipZip,
    [ValidateRange(1,16)][int]$Jobs=3
)
$ErrorActionPreference = 'Stop'
$oldPath = $env:PATH
function Find-StellaBuildTool([string]$Name,[string]$Dir) {
    if (!$Dir) { return (Get-Command $Name -CommandType Application -ErrorAction Stop | Select-Object -First 1).Source }
    return (Resolve-Path -LiteralPath (Join-Path $Dir $Name)).Path
}
function Assert-StellaBuildStep([string]$Name) {
    if ($LASTEXITCODE -ne 0) { throw "$Name exited with code $LASTEXITCODE" }
}
if (!$NdkRoot -and $env:ANDROID_HOME) { $NdkRoot = Join-Path $env:ANDROID_HOME 'ndk/29.0.14206865' }
if (!$CMakeBin -and $env:ANDROID_HOME) {
    $tools = Join-Path $env:ANDROID_HOME 'cmake/3.31.6/bin'
    if (Test-Path -LiteralPath $tools) { $CMakeBin = $tools }
}
$bin = if ($LlvmRoot) {Join-Path $LlvmRoot 'bin'}
$clang = Find-StellaBuildTool 'x86_64-w64-mingw32-clang++.exe' $bin
$cmake = Find-StellaBuildTool 'cmake.exe' $CMakeBin
$ninja = Find-StellaBuildTool 'ninja.exe' $CMakeBin
$dotnet = Find-StellaBuildTool 'dotnet.exe' $DotnetRoot
if ($NdkRoot) {
    $glslc = Find-StellaBuildTool 'glslc.exe' (Join-Path $NdkRoot 'shader-tools/windows-x86_64')
    $headers = Join-Path $NdkRoot 'toolchains/llvm/prebuilt/windows-x86_64/sysroot/usr/include'
} elseif ($env:VULKAN_SDK) {
    $glslc = Find-StellaBuildTool 'glslc.exe' (Join-Path $env:VULKAN_SDK 'Bin')
    $headers = Join-Path $env:VULKAN_SDK 'Include'
} else { throw 'Set ANDROID_HOME, ANDROID_NDK_HOME or VULKAN_SDK.' }
$NativeDir = [IO.Path]::GetFullPath($NativeDir)
$DistDir = [IO.Path]::GetFullPath($DistDir)
try {
    $env:PATH = "$(Split-Path $clang);$(Split-Path $cmake);$(Split-Path $dotnet);$oldPath"
    & $cmake -G Ninja -S "$PSScriptRoot/native" -B $NativeDir -DCMAKE_BUILD_TYPE=Release "-DSTELLA_GLSLC=$glslc" "-DVK_HEADERS=$headers" "-DCMAKE_CXX_COMPILER=$clang" "-DCMAKE_MAKE_PROGRAM=$ninja"
    Assert-StellaBuildStep 'CMake'
    & $cmake --build $NativeDir --target stella_native --parallel $Jobs
    Assert-StellaBuildStep 'Native build'
    & "$PSScriptRoot/prepare-llama.ps1" -Destination "$NativeDir/llama"
    & "$PSScriptRoot/prepare-image.ps1" -Destination "$NativeDir/image"
    & "$PSScriptRoot/build-installer.ps1" -Compiler $InstallerCompiler -Dotnet $dotnet -NativeDir $NativeDir -DistDir $DistDir -Portable -SkipZip:$SkipZip -CachedRuntimeOnly:$CachedRuntimeOnly
} finally { $env:PATH = $oldPath }
