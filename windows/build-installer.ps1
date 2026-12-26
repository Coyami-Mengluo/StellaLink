#requires -Version 7.2
[CmdletBinding()]
param(
    [string]$Compiler = 'ISCC.exe',
    [string]$Dotnet = 'dotnet.exe',
    [string]$NativeDir = (Join-Path $PSScriptRoot 'out/native'),
    [string]$DistDir = (Join-Path $PSScriptRoot '../dist'),
    [string]$Staging = (Join-Path $PSScriptRoot 'out/installers'),
    [switch]$Portable,
    [switch]$SkipZip,
    [switch]$CachedRuntimeOnly
)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$dist = [IO.Path]::GetFullPath($DistDir)
$native = [IO.Path]::GetFullPath($NativeDir)
$version = ([xml](Get-Content -LiteralPath "$PSScriptRoot/Directory.Build.props" -Raw)).Project.PropertyGroup.Version
if ($version -notmatch '^(\d+\.\d+\.\d+)(?:-preview\.[1-9][0-9]*)?$') {throw "Invalid version $version"}
$numeric = $Matches[1] + '.0'
$edition = 'standard'
$title = 'StellaLink'
$name = "StellaLink-Windows-x64-Setup"
if ($Compiler) { $compilerPath = (Get-Command $Compiler -CommandType Application -ErrorAction Stop | Select-Object -First 1).Source }
$dotnetPath = (Get-Command $Dotnet -CommandType Application -ErrorAction Stop | Select-Object -First 1).Source
# Each publish goes into a fresh directory. Never recursively package an existing user installation.
$payload = Join-Path ([IO.Path]::GetFullPath($Staging)) ($edition+'-'+[Guid]::NewGuid().ToString('N'))
New-Item -Path $dist,$payload -ItemType Directory -Force | Out-Null
$options = @()
if (!$CachedRuntimeOnly) { $options += @('--source','https://api.nuget.org/v3/index.json') }
& $dotnetPath publish "$PSScriptRoot/StellaLink/StellaLink.csproj" --configfile "$PSScriptRoot/NuGet.Config" @options -c Release -m:1 -r win-x64 --self-contained true --nologo -v:q -p:UseSharedCompilation=false -p:DebugSymbols=false -p:DebugType=None "-p:NativeDir=$native" -o $payload
if ($LASTEXITCODE) {throw 'Self-contained publish failed'}
$licenses = Join-Path $payload 'licenses'
New-Item -Path $licenses -ItemType Directory -Force | Out-Null
Copy-Item -LiteralPath "$root/LICENSE","$root/NOTICE","$PSScriptRoot/README.md" -Destination $payload
$guides = New-Item -ItemType Directory -Path (Join-Path $payload 'docs') -Force
Copy-Item -LiteralPath "$root/docs/images.md","$root/docs/windows-api.md" -Destination $guides.FullName
$readme = Join-Path $payload 'README.md'
[IO.File]::WriteAllText($readme,[IO.File]::ReadAllText($readme).Replace('](../docs/','](docs/'))
$notices = Get-ChildItem -File -Path "$root/engine/third_party/LICENSE.*","$PSScriptRoot/licenses/LICENSE-*"
Copy-Item -LiteralPath $notices.FullName -Destination $licenses
$assets = Get-Content -LiteralPath "$PSScriptRoot/StellaLink/obj/project.assets.json" -Raw | ConvertFrom-Json -AsHashtable
$packages = $assets.project.restore.packagesPath
foreach ($pack in @('Microsoft.NETCore.App','Microsoft.WindowsDesktop.App','Microsoft.AspNetCore.App')) {
    $dependency = $assets.project.frameworks.Values.downloadDependencies | Where-Object { $_.name -eq "$pack.Runtime.win-x64" } | Select-Object -First 1
    if (!$dependency) { throw "Runtime license missing for $pack" }
    $runtime = Join-Path $packages ($dependency.name.ToLowerInvariant()+'/'+$dependency.version.TrimStart('[').Split(',')[0])
    $terms = Get-ChildItem $runtime -File | Where-Object { $_.Name -in @('LICENSE','LICENSE.TXT','THIRD-PARTY-NOTICES.TXT') }
    if (!$terms) { throw "License file missing in $runtime" }
    foreach ($item in $terms) {Copy-Item -LiteralPath $item.FullName -Destination (Join-Path $licenses "$pack-$($item.Name)")}
}
[IO.File]::WriteAllLines((Join-Path $payload 'installed.txt'),@($edition,$version))
foreach ($required in @('StellaLink.exe','StellaLink.dll','StellaLink.Core.dll','stella_native.dll','llama/llama.dll','coreclr.dll','PresentationFramework.dll','Microsoft.AspNetCore.Server.Kestrel.Core.dll')) {
    if (!(Test-Path -LiteralPath (Join-Path $payload $required) -PathType Leaf)) { throw "Missing $required" }
}
if (!(Test-Path "$payload/llama/ggml-cuda.dll")) { throw 'Missing CUDA module' }
foreach ($required in @('cuda/StellaImage.exe','cuda/stable-diffusion.dll','cuda/ggml-cuda.dll','cuda/cudart64_12.dll',
    'vulkan/StellaImage.exe','vulkan/stable-diffusion.dll','vulkan/ggml-vulkan.dll')) {
    if (!(Test-Path "$payload/image/$required")) {throw "Missing image module $required"}
}
$unexpected = Get-ChildItem -File -LiteralPath $payload -Recurse -Force | Where-Object { $_.LinkType -or $_.Name -match '\.(gguf|safetensors|ckpt|dat|dpapi|pem|key|jks|p12|pfx|pdb|cs|log|zip|part|bin)$' }
if ($unexpected) { throw "Unexpected files in payload: $($unexpected.Name -join ', ')" }
Write-Output "Payload $payload"
if ($Portable) {
    $portableName = "StellaLink-Windows-x64"
    $target = Join-Path $dist $portableName
    $files = Get-ChildItem -Recurse -LiteralPath $payload -File | Where-Object { $_.Name -ne 'installed.txt' }
    $temp = Join-Path $dist ($portableName + '-' + [Guid]::NewGuid().ToString('N') + '.zip')
    if (!$SkipZip) { $zip = [IO.Compression.ZipFile]::Open($temp,[IO.Compression.ZipArchiveMode]::Create) }
    try {
        foreach ($file in $files) {
            $relative = [IO.Path]::GetRelativePath($payload,$file.FullName).Replace('\','/')
            $destination = Join-Path $target $relative
            [IO.Directory]::CreateDirectory([IO.Path]::GetDirectoryName($destination)) | Out-Null
            [IO.File]::Copy($file.FullName,$destination,$true)
            if (!$SkipZip) {
                [IO.Compression.ZipFileExtensions]::CreateEntryFromFile($zip,$file.FullName,"$portableName/$relative",
                    [IO.Compression.CompressionLevel]::Optimal) | Out-Null
            }
        }
    } finally { if (!$SkipZip) { $zip.Dispose() } }
    Write-Output (Join-Path $target 'StellaLink.exe')
    if (!$SkipZip) {
        [IO.File]::Move($temp,"$target.zip",$true)
        Write-Output "$target.zip"
        Get-FileHash -LiteralPath "$target.zip" -Algorithm SHA256
    }
}
if (!$Compiler) { return }
& $compilerPath /Qp "/DPayload=$payload" "/DTitle=$title" "/DEdition=$edition" "/DAppVersion=$version" "/DNumericVersion=$numeric" "/DOutput=$dist" "/DOutputName=$name" "$PSScriptRoot/setup.iss"
if ($LASTEXITCODE) {throw 'ISCC failed'}
$setup = Get-Item -LiteralPath (Join-Path $dist "$name.exe")
if ($setup.VersionInfo.ProductVersion.Trim() -cne $version) {throw "Setup has wrong product version $($setup.VersionInfo.ProductVersion)"}
Write-Output $setup.FullName
Get-FileHash -LiteralPath $setup.FullName
