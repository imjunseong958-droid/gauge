<#
.SYNOPSIS
    Build the editor and its tools for Windows and pack them into a folder that runs
    on its own, as a zip: unpack it anywhere and run gauge-editor.exe. The same folder
    also becomes an installer, for the current user alone, with a Start menu entry,
    gauge:// links and an uninstaller (apps/gauge-editor/packaging/windows/gauge.iss).

.DESCRIPTION
    Needs, as a Windows build of the editor does: Rust, Visual Studio's C++ tools (the
    linker, the resource compiler that puts the icon in gauge-editor.exe, and the C++
    runtime to carry), a Windows 10 or 11 SDK (its fxc.exe compiles GPUI's
    shaders; GPUI_FXC_PATH names another), a shared LGPL version 3 build of FFmpeg in FFMPEG_DIR,
    LIBCLANG_PATH for its bindings, and Inno Setup 6 for the installer (choco install
    innosetup). The editor is one Rust program drawn with GPUI (DirectX 11): it carries
    no toolkit.

    FFmpeg is dynamically linked under LGPLv3 (no GPL); publish the package with
    FFmpeg's corresponding source (scripts/collect-gauge-windows-sources.sh makes that,
    of this commit).

    The package finds everything beside gauge-editor.exe. check-gauge-windows.ps1 runs it
    once with nothing else on PATH and lists what the editor loaded, so a library that
    was left out stops the package here and not on someone else's machine.

.PARAMETER OutDir
    Where the folder and the zip go, under the repository unless absolute.

.PARAMETER SkipBuild
    Pack what was last built.

.PARAMETER SkipRun
    Do not run the package, nor install and uninstall the installer. For a machine with
    no desktop to run it on.

.PARAMETER SkipInstaller
    Make the zip alone.

.EXAMPLE
    pwsh scripts/package-gauge-windows.ps1
#>
[CmdletBinding()]
param(
    [string]$OutDir = 'target/package',
    [string]$FfmpegDir = $env:FFMPEG_DIR,
    [switch]$SkipBuild,
    [switch]$SkipRun,
    [switch]$SkipInstaller
)

$ErrorActionPreference = 'Stop'
$root = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
if (-not [System.IO.Path]::IsPathRooted($OutDir)) { $OutDir = Join-Path $root $OutDir }

# No param block: named parameters would take a tool's own -p as theirs.
function Invoke-Tool {
    $program, $arguments = $args
    & $program @arguments
    if ($LASTEXITCODE -ne 0) { throw "$program $arguments failed with exit code $LASTEXITCODE" }
}

# The Visual C++ runtime (vcruntime140.dll) the editor and the other Rust programs link
# to, which a Windows without Visual Studio may not have: from the folder Microsoft keeps
# for redistributing it.
function Find-CppRuntime {
    $vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
    if (-not (Test-Path $vswhere)) { throw "vswhere.exe not found at $vswhere" }
    $studio = & $vswhere -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
    if (-not $studio) { throw 'No Visual Studio with the C++ tools was found' }
    $redist = Get-ChildItem (Join-Path $studio 'VC\Redist\MSVC') -Directory |
        Where-Object { $_.Name -match '^\d+\.\d+' } |
        Sort-Object { [version]$_.Name } -Descending |
        ForEach-Object { Get-ChildItem (Join-Path $_.FullName 'x64') -Directory -Filter 'Microsoft.VC*.CRT' -ErrorAction SilentlyContinue } |
        Select-Object -First 1
    if (-not $redist) { throw "No C++ runtime to redistribute under $studio" }
    return $redist.FullName
}

# The Windows SDK's shader compiler, which a release build of GPUI runs. Left to itself
# GPUI looks on PATH, which outside a developer prompt has none, and in the folder of one
# SDK version, so with any other SDK its build stops: this takes the newest there is.
function Find-Fxc {
    $found = Get-Command fxc.exe -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($found) { return $found.Source }
    $installed = Get-ItemProperty 'HKLM:\SOFTWARE\WOW6432Node\Microsoft\Windows Kits\Installed Roots' -ErrorAction SilentlyContinue
    $kits = if ($installed.KitsRoot10) { $installed.KitsRoot10 } else { Join-Path ${env:ProgramFiles(x86)} 'Windows Kits\10' }
    $fxc = Get-ChildItem (Join-Path $kits 'bin') -Directory -ErrorAction SilentlyContinue |
        Where-Object { $_.Name -match '^\d+(\.\d+){3}$' } |
        Sort-Object { [version]$_.Name } -Descending |
        ForEach-Object { Join-Path $_.FullName 'x64\fxc.exe' } |
        Where-Object { Test-Path $_ } |
        Select-Object -First 1
    if (-not $fxc) { throw "No fxc.exe on PATH or under ${kits}: install a Windows SDK (Visual Studio's C++ workload offers one), or set GPUI_FXC_PATH" }
    return $fxc
}

# Inno Setup's compiler, wherever its installer put it.
function Find-InnoSetup {
    $found = (Get-Command ISCC.exe -ErrorAction SilentlyContinue).Source
    if ($found) { return $found }
    foreach ($folder in @(${env:ProgramFiles(x86)}, $env:ProgramFiles, (Join-Path $env:LOCALAPPDATA 'Programs'))) {
        if (-not $folder) { continue }
        $candidate = Join-Path $folder 'Inno Setup 6\ISCC.exe'
        if (Test-Path $candidate) { return $candidate }
    }
    throw 'Inno Setup 6 was not found: install it (choco install innosetup), or pass -SkipInstaller'
}

if (-not $FfmpegDir -or -not (Test-Path (Join-Path $FfmpegDir 'bin\ffmpeg.exe'))) {
    throw 'Set FFMPEG_DIR, or pass -FfmpegDir, to a shared build of FFmpeg (with bin\ffmpeg.exe)'
}

# What the package says about its licence and its source has to hold.
$ffmpegBuild = & (Join-Path $FfmpegDir 'bin\ffmpeg.exe') -hide_banner -buildconf
if ($LASTEXITCODE -ne 0) { throw 'The FFmpeg build did not run' }
if ($ffmpegBuild -match '--enable-nonfree') { throw 'This FFmpeg build is nonfree, and may not be given to anyone' }
if ($ffmpegBuild -match '--enable-gpl') {
    throw 'This FFmpeg build is GPL, which conflicts with PolyForm-Noncommercial-1.0.0; use a shared LGPLv3 build'
}
if (-not ($ffmpegBuild -match '--enable-version3')) {
    throw 'THIRD-PARTY.txt and SOURCE.txt describe an LGPL version 3 build of FFmpeg, and this is not one'
}
$lgplText = Join-Path $FfmpegDir 'LICENSE.txt'
if (-not (Test-Path $lgplText) -or -not (Select-String -Path $lgplText -Quiet -Pattern 'GNU LESSER GENERAL PUBLIC LICENSE')) {
    throw "No LGPL text at $lgplText"
}
if (& git -C $root status --porcelain --untracked-files=no) {
    throw 'Commit first: the package names the commit its source comes from'
}
$commit = & git -C $root rev-parse HEAD

$version = (Select-String -Path (Join-Path $root 'Cargo.toml') -Pattern '^version = "(.+)"' | Select-Object -First 1).Matches[0].Groups[1].Value
$name = "Industrial-Gauge-$version-windows-x64"
$release = Join-Path $root 'target/release'

Push-Location $root
try {
    if (-not $SkipBuild) {
        # Optimized: the editor's live preview and its exports draw frames in gauge-bridge,
        # which it links.
        # GPUI passes over a GPUI_FXC_PATH that is not there.
        if (-not $env:GPUI_FXC_PATH -or -not (Test-Path $env:GPUI_FXC_PATH)) { $env:GPUI_FXC_PATH = Find-Fxc }
        Write-Host "GPUI's shaders are compiled with $env:GPUI_FXC_PATH"
        Invoke-Tool cargo build --release `
            -p gauge-editor --bin gauge-editor `
            -p gauge-cli --bin gauge `
            -p gauged --bin gauged `
            -p gauge-mcp --bin gauge-mcp
    }

    $stage = Join-Path $OutDir $name
    if (Test-Path $stage) { Remove-Item $stage -Recurse -Force }
    New-Item -ItemType Directory -Force -Path $stage | Out-Null

    # The editor looks beside itself for gauged and gauge-mcp. gauge opens the editor beside it.
    foreach ($tool in 'gauge-editor', 'gauged', 'gauge', 'gauge-mcp') { Copy-Item (Join-Path $release "$tool.exe") $stage }

    # Windows starts a program's child from the parent's folder before PATH, so these are
    # the ffmpeg and ffprobe that gauged and the editor run.
    $ffmpegBin = Join-Path $FfmpegDir 'bin'
    Copy-Item (Join-Path $ffmpegBin '*.dll') $stage
    foreach ($tool in 'ffmpeg', 'ffprobe') { Copy-Item (Join-Path $ffmpegBin "$tool.exe") $stage }

    Copy-Item (Join-Path (Find-CppRuntime) '*.dll') $stage

    Copy-Item LICENSE (Join-Path $stage 'LICENSE.txt')
    Copy-Item apps/gauge-editor/packaging/windows/THIRD-PARTY.txt $stage
    Copy-Item licenses (Join-Path $stage 'licenses') -Recurse
    New-Item -ItemType Directory -Path (Join-Path $stage 'fonts') | Out-Null
    Copy-Item apps/gauge-editor/assets/fonts/*-LICENSE.txt (Join-Path $stage 'fonts')
    Copy-Item $lgplText (Join-Path $stage 'COPYING-LGPLv3.txt')
    # LGPLv3 is a supplement to GPLv3; LGPLv3 §4(b) requires distributing both license texts.
    Copy-Item licenses\COPYING-GPLv3.txt (Join-Path $stage 'COPYING-GPLv3.txt')
    $ffmpegBuild | Set-Content -Path (Join-Path $stage 'FFmpeg-BUILD.txt') -Encoding utf8
    @"
GAUGE $version for Windows, from commit $commit.
Its source: https://github.com/imjunseong958-droid/gauge

GAUGE's own code is under the PolyForm Noncommercial License 1.0.0 (LICENSE.txt;
noncommercial use only). This package dynamically links a GNU Lesser General Public License
version 3 build of FFmpeg (COPYING-LGPLv3.txt, incorporating COPYING-GPLv3.txt by reference).
You may replace the shared FFmpeg DLLs in this folder with compatible modified versions per
LGPLv3 section 4(d)(1).

The corresponding source is $name-source.tar, published beside this package wherever you got
it. It holds Gauge and its Rust crates (GPUI, which draws the editor, among them), FFmpeg,
each library built into FFmpeg, and the scripts that built them.

Which licence covers which part is in THIRD-PARTY.txt.
"@ | Set-Content -Path (Join-Path $stage 'SOURCE.txt') -Encoding utf8

    if (-not $SkipRun) {
        # With nothing else on PATH, it has to find all it needs beside itself, and the
        # editor may load nothing the package carries from anywhere else.
        & (Join-Path $PSScriptRoot 'check-gauge-windows.ps1') -Package $stage
    }

    $zip = Join-Path $OutDir "$name.zip"
    if (Test-Path $zip) { Remove-Item $zip -Force }
    Compress-Archive -Path $stage -DestinationPath $zip -CompressionLevel Optimal
    $hash = (Get-FileHash $zip -Algorithm SHA256).Hash.ToLowerInvariant()
    "$hash  $name.zip" | Set-Content -Path "$zip.sha256" -Encoding ascii
    $megabytes = [math]::Round((Get-Item $zip).Length / 1MB)
    Write-Host "Packed $zip ($megabytes MB), sha256 $hash"

    if (-not $SkipInstaller) {
        # The same folder as an installer: for this user, with no administrator, a Start menu
        # entry, gauge:// links opening the editor, and an uninstaller.
        $iscc = Find-InnoSetup
        $source = $stage.Replace('/', '\')
        $output = $OutDir.Replace('/', '\')
        Invoke-Tool $iscc /Qp "/DSource=$source" "/DVersion=$version" "/DOutputDir=$output" "/DOutputName=$name-setup" `
            (Join-Path $root 'apps/gauge-editor/packaging/windows/gauge.iss')
        $setup = Join-Path $OutDir "$name-setup.exe"
        if (-not (Test-Path $setup)) { throw "Inno Setup made no $setup" }
        $hash = (Get-FileHash $setup -Algorithm SHA256).Hash.ToLowerInvariant()
        "$hash  $name-setup.exe" | Set-Content -Path "$setup.sha256" -Encoding ascii
        $megabytes = [math]::Round((Get-Item $setup).Length / 1MB)
        Write-Host "Made $setup ($megabytes MB), sha256 $hash"
        # Installed, followed by a gauge:// link, and uninstalled, for this user.
        if (-not $SkipRun) { & (Join-Path $PSScriptRoot 'check-gauge-windows-installer.ps1') -Installer $setup }
    }
} finally {
    Pop-Location
}
