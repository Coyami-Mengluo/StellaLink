#requires -Version 7.2
[CmdletBinding()]
param(
    [string]$KeyFile = (Join-Path $PSScriptRoot '../.runtime/windows-release/update-signing.dpapi'),
    [string]$DistDir = (Join-Path $PSScriptRoot '../dist'),
    [switch]$Initialize
)
$ErrorActionPreference = 'Stop'
$KeyFile = [IO.Path]::GetFullPath($KeyFile)
$public = Join-Path $PSScriptRoot 'StellaLink.Core/UpdatePublicKey.txt'
$scope = [Security.Cryptography.DataProtectionScope]::CurrentUser
$curve = [Security.Cryptography.ECCurve+NamedCurves]::nistP256
$key = [Security.Cryptography.ECDsa]::Create($curve)
try {
    if ($Initialize) {
        if ((Test-Path -LiteralPath $KeyFile) -or (Test-Path -LiteralPath $public)) { throw 'Signing material already exists.' }
        if (!$KeyFile.EndsWith('.dpapi')) { throw 'Use a .dpapi key file outside release folders.' }
        New-Item -ItemType Directory -Path (Split-Path -Parent $KeyFile) -Force | Out-Null
        $plain = $key.ExportPkcs8PrivateKey()
        try {
            $protected = [Security.Cryptography.ProtectedData]::Protect($plain,$null,$scope)
            $stream = [IO.File]::Open($KeyFile, [IO.FileMode]::CreateNew)
            try { $stream.Write($protected,0,$protected.Length) } finally { $stream.Dispose() }
        } finally { [Array]::Clear($plain,0,$plain.Length) }
        [IO.File]::WriteAllText($public,[Convert]::ToBase64String($key.ExportSubjectPublicKeyInfo()) + [Environment]::NewLine)
        Write-Output "Public verification key: $public"
        return
    }
    $plain = [Security.Cryptography.ProtectedData]::Unprotect([IO.File]::ReadAllBytes($KeyFile),$null,$scope)
    try {
        $n = 0
        $key.ImportPkcs8PrivateKey($plain,[ref]$n)
        if ($n -ne $plain.Length -or [Convert]::ToBase64String($key.ExportSubjectPublicKeyInfo()) -cne [IO.File]::ReadAllText($public).Trim()) {
            throw 'The update key does not match this build.'
        }
    } finally { [Array]::Clear($plain,0,$plain.Length) }
    $version = ([xml](Get-Content -LiteralPath "$PSScriptRoot/Directory.Build.props" -Raw)).Project.PropertyGroup.Version
    $name = "StellaLink-Windows-x64-Setup.exe"
    $item = Get-Item -LiteralPath (Join-Path $DistDir $name)
    if ($item.VersionInfo.ProductVersion.Trim() -cne $version) {throw "Version mismatch in $name"}
    $assets = [ordered]@{
        edition = 'standard'
        name = $name
        bytes = $item.Length
        sha256 = (Get-FileHash -LiteralPath $item.FullName).Hash.ToLowerInvariant()
    }
    $json = [ordered]@{ format=1; product='StellaLink-Windows-x64'; version=$version; assets=@($assets) } |
        ConvertTo-Json -Compress -Depth 4
    $payload = [Text.Encoding]::UTF8.GetBytes($json)
    $signature = $key.SignData($payload, [Security.Cryptography.HashAlgorithmName]::SHA256,
        [Security.Cryptography.DSASignatureFormat]::IeeeP1363FixedFieldConcatenation)
    $envelope = [ordered]@{
        payload = [Convert]::ToBase64String($payload)
        signature = [Convert]::ToBase64String($signature)
    }
    $dest = Join-Path $DistDir 'windows-x64.json'
    [IO.File]::WriteAllText($dest,($envelope | ConvertTo-Json -Compress))
    Write-Output $dest
} finally { $key.Dispose() }
