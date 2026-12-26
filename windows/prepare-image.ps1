#requires -Version 7.2
# Pin binaries and the C header to one upstream release. Each worker gets its own
# module directory. The ggml DLLs in the text engine are not ABI-compatible.
[CmdletBinding()]
param(
    [string]$Destination = (Join-Path $PSScriptRoot 'out/native/image'),
    [string]$Cache = (Join-Path $PSScriptRoot '../.runtime/image')
)
$ErrorActionPreference = 'Stop'
$tag = 'master-1307-0a45f1e'
$base = "https://github.com/leejet/stable-diffusion.cpp/releases/download/$tag"
$header = 'https://raw.githubusercontent.com/leejet/stable-diffusion.cpp/0a45f1ec4c4dde81ac8fe1b231bed42756498649/include/stable-diffusion.h'
$source = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '../engine/image'))
$Destination = [IO.Path]::GetFullPath($Destination)
$Cache = [IO.Path]::GetFullPath($Cache)
$include = Join-Path $Cache 'win-include'
New-Item -Path $Cache,$include,"$Destination/cuda","$Destination/vulkan" -ItemType Directory -Force | Out-Null

function Get-StellaImageArchive([string]$Name,[string]$Url,[string]$Hash) {
    $path = Join-Path $Cache $Name
    if (!(Test-Path -LiteralPath $path -PathType Leaf)) {
        $temp = "$path.partial"
        & curl.exe -fsSL --retry 4 --proto '=https' --proto-redir '=https' --continue-at - $Url -o $temp
        if ($LASTEXITCODE) { throw "Download failed for $Name. Run the build again to resume." }
        if ((Get-FileHash -LiteralPath $temp).Hash -ne $Hash) { throw "Checksum mismatch for $Name" }
        [IO.File]::Move($temp,$path)
    }
    if ((Get-FileHash -LiteralPath $path).Hash -ne $Hash) {throw "Invalid cached $Name"}
    return $path
}
$null = Get-StellaImageArchive 'win-include/stable-diffusion.h' $header 'aca91452d06c3d5df5bed5ed85afe3da96d1657c7e37bacde724080ab54c15db'
$cuda = Get-StellaImageArchive 'cuda.zip' "$base/sd-master-0a45f1e-bin-win-cuda12-x64.zip" 'b5af0f0f6ef5e758646ff217bada1ac2a922890c9ffab1871120efcd1a9f51c7'
$vk = Get-StellaImageArchive 'vulkan.zip' "$base/sd-master-0a45f1e-bin-win-vulkan-x64.zip" 'c5243240d92027d2b59e835e8e863d83bfad5494b2ba551707189767ef56b8f8'
$rt = Get-StellaImageArchive 'cudart.zip' "$base/cudart-sd-bin-win-cu12-x64.zip" 'fe20366827d357c00797eebb58244dddab7fd9a348d70090c3871004c320f38d'
$common = @('stable-diffusion.dll','ggml-base.dll','ggml.dll','ggml-cpu-x64.dll',
    'ggml-cpu-haswell.dll','ggml-cpu-alderlake.dll','libwebp.dll','libwebpdemux.dll','libwebpmux.dll','libsharpyuv.dll','webm.dll')
function Expand-StellaImageModules([string]$From,[string]$To,[string[]]$Files) {
    $inputZip = [IO.Compression.ZipFile]::OpenRead($From)
    try {
        foreach($name in $Files) {
            $item=$inputZip.GetEntry($name)
            if(!$item) {throw "Missing $name in $From"}
            $file=Join-Path $To $name
            [IO.Compression.ZipFileExtensions]::ExtractToFile($item,$file,$true)
        }
    } finally { $inputZip.Dispose() }
}
Expand-StellaImageModules $cuda "$Destination/cuda" ($common+'ggml-cuda.dll')
Expand-StellaImageModules $vk "$Destination/vulkan" ($common+'ggml-vulkan.dll')
Expand-StellaImageModules $rt "$Destination/cuda" @('cublas64_12.dll','cublasLt64_12.dll','cudart64_12.dll')
& llvm-dlltool.exe -m i386:x86-64 -d "$source/worker.def" -l "$Cache/sd.lib"
if ($LASTEXITCODE) { throw 'Image C API import failed' }
& x86_64-w64-mingw32-clang++.exe -std=c++17 -O2 -static -DSD_BUILD_SHARED_LIB "-I$include" "$source/windows.cpp" "$Cache/sd.lib" -o "$Destination/cuda/StellaImage.exe"
if ($LASTEXITCODE) { throw 'Image worker build failed' }
Copy-Item -LiteralPath "$Destination/cuda/StellaImage.exe" -Destination "$Destination/vulkan/StellaImage.exe" -Force
