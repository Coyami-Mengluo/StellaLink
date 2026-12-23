#Requires -Version 7.0
# Package a previously signed, single-APK Android release. Does not sign, upload or access credentials.
[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$SignedApk,
    [Parameter(Mandatory)][string]$ReleaseNotes,
    [string]$OutputDirectory = "dist/release",
    [string]$SdkDirectory = $env:ANDROID_HOME,
    [string]$BuildTools = "35.0.0"
)
$ErrorActionPreference = "Stop"
if (!$SdkDirectory) { throw "Set ANDROID_HOME or pass -SdkDirectory." }
$bin = Join-Path $SdkDirectory "build-tools/$BuildTools"
$apksigner = Join-Path $bin $(if ($IsWindows) {"apksigner.bat"} else {"apksigner"})
$aapt = Join-Path $bin $(if ($IsWindows) {"aapt.exe"} else {"aapt"})
$align = Join-Path $bin $(if ($IsWindows) {"zipalign.exe"} else {"zipalign"})
$apk = Get-Item -LiteralPath $SignedApk
if (!$apk.Length -or $apk.Length -gt 128MB) { throw "Invalid APK length." }
& $apksigner verify --print-certs --min-sdk-version 29 $apk.FullName
if ($LASTEXITCODE -ne 0) { throw "APK signing verification failed." }
& $align -c -P 16 4 $apk.FullName
if ($LASTEXITCODE -ne 0) { throw "APK alignment check failed." }
$badging = & $aapt dump badging $apk.FullName
if ($LASTEXITCODE -ne 0 -or $badging -match '^application-debuggable' -or
    !($badging -match "^native-code: 'arm64-v8a'\s*$")) { throw "Expected a non-debuggable arm64 APK." }
$pkg = ($badging | Where-Object { $_ -match '^package:' } | Select-Object -First 1)
if ($pkg -notmatch "^package: name='io\.stellalink\.app' versionCode='([1-9][0-9]*)' versionName='([0-9]+\.[0-9]+\.[0-9]+)'") {
    throw "Invalid package ID, versionCode or versionName."
}
$code = [long]$Matches[1]
$version = $Matches[2]
if ($version -notmatch '^(0|[1-9][0-9]{0,6})(\.(0|[1-9][0-9]{0,6})){2}$' -or $code -gt [int]::MaxValue) {
    throw "The APK must use a stable version and a valid Android versionCode."
}
$notes = (Get-Content -LiteralPath $ReleaseNotes -Raw -Encoding utf8).Trim()
if (!$notes -or $notes.Length -gt 1600) { throw "Use 1-1600 characters of release notes." }
$out = New-Item -Type Directory -Path $OutputDirectory -Force
$name = "StellaLink-$version-arm64.apk"
$dest = Join-Path $out.FullName $name
$hash = (Get-FileHash -LiteralPath $apk.FullName -Algorithm SHA256).Hash.ToLowerInvariant()
if (Test-Path -LiteralPath $dest) {
    if ((Get-FileHash -LiteralPath $dest -Algorithm SHA256).Hash -ne $hash) { throw "Use a fresh directory for a different APK." }
} else {
    Copy-Item -LiteralPath $apk.FullName -Destination $dest
}
if ((Get-FileHash -LiteralPath $dest -Algorithm SHA256).Hash -ne $hash) { throw "Copy verification failed." }
$manifest = [ordered]@{
    schema=1
    package="io.stellalink.app"
    version=$version
    versionCode=$code
    name=$name
    size=$apk.Length
    sha256=$hash
    notes=$notes
}
$info = Join-Path $out.FullName "update.json"
$manifest | ConvertTo-Json -Depth 3 | Set-Content -LiteralPath $info -Encoding utf8NoBOM
$infoHash = (Get-FileHash -LiteralPath $info -Algorithm SHA256).Hash.ToLowerInvariant()
@("$hash  $name", "$infoHash  update.json") | Set-Content -LiteralPath (Join-Path $out.FullName "SHA256SUMS.txt") -Encoding ascii
Write-Output "v$version / code $code / $name / SHA-256 $hash"
