param([switch]$Offline, [switch]$Fit3dLab, [string]$OutputDirectory, [switch]$DigitalLab)
$ErrorActionPreference = 'Stop'
if ($Fit3dLab -and $DigitalLab) { throw 'Choose only one lab build.' }
$repoRoot = Split-Path -Parent $PSScriptRoot
$frontendRoot = Join-Path $repoRoot 'frontend'
$jdkCandidates = @($env:JAVA_HOME)
$toolchains = Join-Path $env:LOCALAPPDATA 'FitMind/toolchains'
if (Test-Path -LiteralPath $toolchains) { $jdkCandidates += Get-ChildItem -LiteralPath $toolchains -Directory | Select-Object -ExpandProperty FullName }
$jdk = $jdkCandidates | Where-Object { $_ -and (Test-Path -LiteralPath (Join-Path $_ 'bin/jlink.exe')) -and ((Get-Content -LiteralPath (Join-Path $_ 'release')) -match '^JAVA_VERSION="(21|2[2-9]|[3-9][0-9])\.') } | Select-Object -First 1
if (-not $jdk) { throw 'JDK 21 or newer is required.' }
$env:JAVA_HOME = $jdk
$sdk = if ($env:ANDROID_HOME) { $env:ANDROID_HOME } else { Join-Path $env:LOCALAPPDATA 'Android/Sdk' }
if (-not (Test-Path -LiteralPath (Join-Path $sdk 'platform-tools/adb.exe'))) { throw 'Android SDK is missing.' }
$env:ANDROID_HOME = $sdk

# Keep Gradle paths short without moving or copying the current APP checkout.
$alias = Join-Path $env:LOCALAPPDATA 'FitMind/webapp-workspace'
if (Test-Path -LiteralPath $alias) {
    $existing = Get-Item -LiteralPath $alias
    $existingTarget = @($existing.Target)[0]
    $sameTarget = $existing.LinkType -eq 'Junction' -and $existingTarget -and
        ([System.IO.Path]::GetFullPath($existingTarget).TrimEnd('\') -ieq [System.IO.Path]::GetFullPath($frontendRoot).TrimEnd('\'))
    if (-not $sameTarget) {
        if ($existing.LinkType -ne 'Junction') { throw "Build alias belongs to another workspace: $alias" }
        # The junction is managed by this script and points at a stale checkout; remove only the link.
        [System.IO.Directory]::Delete($alias)
    }
}
if (-not (Test-Path -LiteralPath $alias)) {
    New-Item -ItemType Directory -Force -Path (Split-Path -Parent $alias) | Out-Null
    New-Item -ItemType Junction -Path $alias -Target $frontendRoot | Out-Null
}
[System.IO.File]::WriteAllText((Join-Path $frontendRoot 'android/local.properties'), 'sdk.dir=' + $sdk.Replace('\','/') + [Environment]::NewLine)
Push-Location $frontendRoot
try {
    & npm.cmd run build:mobile:debug
    if ($LASTEXITCODE -ne 0) { throw 'Mobile frontend build failed.' }
    & npx.cmd cap sync android
    if ($LASTEXITCODE -ne 0) { throw 'Capacitor sync failed.' }
} finally { Pop-Location }
Push-Location (Join-Path $alias 'android')
try {
    $gradleArguments = @(':app:assembleDebug','--console=plain')
    if ($Offline) { $gradleArguments += '--offline' }
    if ($DigitalLab) { $gradleArguments += '-PdigitalLab' }
    & .\gradlew.bat @gradleArguments
    if ($LASTEXITCODE -ne 0) { throw 'Android build failed.' }
} finally { Pop-Location }
$artifactDir = Join-Path $repoRoot 'release/android'
if ($Fit3dLab) { $artifactDir = Join-Path $artifactDir 'fit3d' }
if ($DigitalLab) { $artifactDir = Join-Path $artifactDir 'digital' }
if ($OutputDirectory) { $artifactDir = $OutputDirectory }
New-Item -ItemType Directory -Force -Path $artifactDir | Out-Null
$apk = Join-Path $artifactDir 'FitMind-WebApp-0.3.0-debug.apk'
if ($Fit3dLab) { $apk = Join-Path $artifactDir 'YuanshenZhijie-FIT3D-debug.apk' }
if ($DigitalLab) { $apk = Join-Path $artifactDir 'YuanshenZhijie-Digital-debug.apk' }
$metadata = Get-Content -LiteralPath (Join-Path $frontendRoot 'android/app/build/outputs/apk/debug/output-metadata.json') -Raw | ConvertFrom-Json
$expectedId = 'com.fitmind.webapp.debug'
if ($DigitalLab) { $expectedId += '.digital' }
if ($metadata.applicationId -ne $expectedId) { throw 'Unexpected Android package ID.' }
Copy-Item -LiteralPath (Join-Path $frontendRoot 'android/app/build/outputs/apk/debug/app-debug.apk') -Destination $apk
$receipt = [ordered]@{ appId='com.fitmind.webapp.debug'; version='0.3.0-web-debug'; builtAt=(Get-Date).ToUniversalTime().ToString('o'); apkFile=(Split-Path -Leaf $apk); sha256=(Get-FileHash -LiteralPath $apk -Algorithm SHA256).Hash; backend='http://127.0.0.1:5001 via adb reverse'; productionReady=$false }
$receipt.appId = $metadata.applicationId
$receipt | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $artifactDir 'build-receipt.json') -Encoding UTF8
Write-Output "APK: $apk"
