# Match the headers in engine/llama.cmake and the release asset SHA-256
# digests from https://github.com/ggml-org/llama.cpp/releases/tag/b13368.
[CmdletBinding()]
param(
    [string]$Destination = (Join-Path $PSScriptRoot 'out/native/llama'),
    [string]$Cache = (Join-Path $PSScriptRoot '../.runtime/llama')
)
$ErrorActionPreference = 'Stop'
New-Item -ItemType Directory -Path $Destination,$Cache -Force | Out-Null
function Export-StellaModules {
    param([string]$Archive,[string]$Hash,[string[]]$Modules)
    $path = Join-Path $Cache $Archive
    if (!(Test-Path -LiteralPath $path -PathType Leaf)) {
        $url = "https://github.com/ggml-org/llama.cpp/releases/download/b13368/$Archive"
        $incoming = "$path.partial"
        & curl.exe --fail --silent --show-error --location --retry 2 --proto '=https' --proto-redir '=https' $url -o $incoming
        if ($LASTEXITCODE) { throw "Download failed for $Archive" }
        if ((Get-FileHash -LiteralPath $incoming -Algorithm SHA256).Hash -ne $Hash) {
            throw "Checksum mismatch for $Archive"
        }
        Move-Item -LiteralPath $incoming -Destination $path
    }
    if ((Get-FileHash -LiteralPath $path -Algorithm SHA256).Hash -ne $Hash) {
        throw "Checksum mismatch for $Archive. Check the archive in $Cache."
    }
    & tar.exe -xf $path -C $Destination @Modules
    if ($LASTEXITCODE) { throw "Cannot extract $Archive" }
}
Export-StellaModules 'llama-b13368-bin-win-vulkan-x64.zip' `
    '77549767d85ad0fa04d8c5823394baad7b24ee032e2f444b065c65d51e125a07' `
    @('ggml-base.dll','ggml.dll','libomp.dll','llama.dll','ggml-cpu-x64.dll','ggml-cpu-haswell.dll','ggml-cpu-alderlake.dll','ggml-vulkan.dll')
Export-StellaModules 'llama-b13368-bin-win-cuda-13.5-x64.zip' `
    '587ec596e095bfdfa796197e47a8cd7116e580bf654d853f46fa5dd6e4efe70e' `
    @('ggml-cuda.dll')
Export-StellaModules 'cudart-llama-bin-win-cuda-13.5-x64.zip' `
    'c2bf4cc202bfbaaa7a0b75f5082457c3811326947bb216059b72839d844e9cba' `
    @('cublas64_13.dll','cublasLt64_13.dll','cudart64_13.dll')
