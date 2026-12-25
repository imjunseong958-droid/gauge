<#
.SYNOPSIS
    Install Gauge with its Windows installer, check what it put where, and uninstall it.

.DESCRIPTION
    Installs for the current user, silently, into a folder of its own, then:
    runs the installed copy as check-gauge-windows.ps1 runs a package; finds its Start menu
    entry, pointing at the installed editor; finds gauge:// registered as Explorer sees it
    (AssocQueryString), and follows a gauge:// link as a click would, which has to start the
    installed editor with the link; then uninstalls it and finds each of those gone.

    Where the editor has Gauge's icon (from 0.1.2), gauge:// links have to take theirs from
    the installed editor, and the installer's own icon has to be the editor's.

    It installs for the user running it, so it refuses to run where GAUGE is
    installed already: its uninstall at the end would take that copy away.

    package-gauge-windows.ps1 runs this on the installer it makes, and
    .github/workflows/verify-release.yml on a published one, on a fresh runner.

.PARAMETER Installer
    The installer, Industrial-Gauge-<version>-windows-x64-setup.exe.

.EXAMPLE
    pwsh scripts/check-gauge-windows-installer.ps1 -Installer target/package/Industrial-Gauge-0.1.1-windows-x64-setup.exe
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$Installer
)

$ErrorActionPreference = 'Stop'
$Installer = (Resolve-Path $Installer).Path
. (Join-Path $PSScriptRoot 'gauge-windows-icon.ps1')

# The installer's AppId (apps/gauge-editor/packaging/windows/gauge.iss), as Inno Setup names its
# uninstall entry.
$uninstallKey = 'HKCU:\Software\Microsoft\Windows\CurrentVersion\Uninstall\{2226F529-6D3C-47F0-9585-839485B795C2}_is1'
$schemeKey = 'HKCU:\Software\Classes\gauge'
$shortcut = Join-Path ([Environment]::GetFolderPath('Programs')) 'GAUGE.lnk'

if (Test-Path $uninstallKey) {
    throw "GAUGE is installed for this user already ($((Get-ItemProperty $uninstallKey).InstallLocation)); this check would uninstall it"
}

Add-Type -Namespace GaugeCheck -Name Shell -MemberDefinition @'
[DllImport("shlwapi.dll", CharSet = CharSet.Unicode)]
public static extern int AssocQueryString(int flags, int str, string assoc, string extra, System.Text.StringBuilder result, ref int length);
'@

# The command Explorer runs to open a gauge:// link; empty when none is registered.
function Get-GaugeLinkCommand {
    $length = 1024
    $command = New-Object System.Text.StringBuilder $length
    # ASSOCSTR_COMMAND, for the scheme's open verb.
    $result = [GaugeCheck.Shell]::AssocQueryString(0, 1, 'gauge', 'open', $command, [ref]$length)
    if ($result -ne 0) { return '' }
    return $command.ToString()
}

# Where Explorer takes the icon of a gauge:// link from, as "file,index"; empty when none.
function Get-GaugeLinkIcon {
    $length = 1024
    $icon = New-Object System.Text.StringBuilder $length
    # ASSOCSTR_DEFAULTICON.
    $result = [GaugeCheck.Shell]::AssocQueryString(0, 15, 'gauge', $null, $icon, [ref]$length)
    if ($result -ne 0) { return '' }
    return $icon.ToString()
}

# Under LOCALAPPDATA, which Windows gives in full: TEMP may be in 8.3 form (RUNNER~1), which
# the paths Windows reports for the installed editor would not match.
$scratch = Join-Path $env:LOCALAPPDATA "gauge-installer-check-$([guid]::NewGuid())"
$target = Join-Path $scratch 'GAUGE'
New-Item -ItemType Directory -Path $scratch | Out-Null
$installed = $false
try {
    $log = Join-Path $scratch 'install.log'
    $setup = Start-Process -FilePath $Installer -Wait -PassThru -ArgumentList @(
        '/VERYSILENT', '/SUPPRESSMSGBOXES', '/NORESTART',
        "/DIR=`"$target`"", "/LOG=`"$log`"")
    $installed = $true
    $editor = Join-Path $target 'gauge-editor.exe'
    if ($setup.ExitCode -ne 0 -or -not (Test-Path $editor)) {
        Get-Content $log -ErrorAction SilentlyContinue | Select-Object -Last 40 | Write-Host
        if ($setup.ExitCode -ne 0) { throw "The installer failed with exit code $($setup.ExitCode)" }
        throw "The installer put no gauge-editor.exe in $target"
    }
    if (-not (Test-Path $uninstallKey)) { throw 'The installer left no uninstall entry' }

    # The installed copy runs on its own, as the zip does.
    & (Join-Path $PSScriptRoot 'check-gauge-windows.ps1') -Package $target

    # The Start menu entry opens the installed editor.
    if (-not (Test-Path $shortcut)) { throw "No Start menu entry at $shortcut" }
    $link = (New-Object -ComObject WScript.Shell).CreateShortcut($shortcut)
    if ($link.TargetPath -ne $editor) { throw "The Start menu entry opens $($link.TargetPath), not $editor" }

    # gauge:// as Explorer sees it, then followed as a click on a link is.
    $expected = "`"$editor`" `"%1`""
    $command = Get-GaugeLinkCommand
    if ($command -ne $expected) { throw "gauge:// opens with '$command', not '$expected'" }

    # Gauge's icon: links take the installed editor's, and the installer wears the same
    # one (SetupIconFile), compared by its largest picture. An editor from before 0.1.2
    # has none, which check-gauge-windows.ps1 has said above.
    $editorIcon = Get-GaugeProgramIcon $editor
    if ($editorIcon.Count -gt 0) {
        $linkIcon = (Get-GaugeLinkIcon).Replace('"', '')
        if ($linkIcon -ne "$editor,0") { throw "gauge:// links take their icon from '$linkIcon', not '$editor,0'" }
        $setupIcon = Assert-GaugeProgramIcon $Installer
        $ours = ($editorIcon | Where-Object { $_.Side -eq 256 } | Select-Object -First 1).Data
        $theirs = ($setupIcon | Where-Object { $_.Side -eq 256 } | Select-Object -First 1).Data
        if (-not [System.Linq.Enumerable]::SequenceEqual([byte[]]$ours, [byte[]]$theirs)) {
            throw "The installer's icon is not the editor's: Inno Setup's own, with no SetupIconFile?"
        }
        Write-Host "The installer and gauge:// links have the editor's icon."
    }

    $review = 'gauge://gauge-installer-check/rev1@00:00:01:00'
    Start-Process $review
    $deadline = (Get-Date).AddSeconds(60)
    $opened = $null
    while (-not $opened -and (Get-Date) -lt $deadline) {
        $opened = Get-CimInstance Win32_Process -Filter "Name = 'gauge-editor.exe'" |
            Where-Object { $_.ExecutablePath -eq $editor -and $_.CommandLine -like "*$review*" } |
            Select-Object -First 1
        if (-not $opened) { Start-Sleep -Milliseconds 500 }
    }
    if (-not $opened) { throw "Following $review started no installed gauge-editor.exe with the link" }
    # It says the project is not on this computer, and waits for an answer nobody gives.
    Stop-Process -Id $opened.ProcessId -Force
    Wait-Process -Id $opened.ProcessId -Timeout 30 -ErrorAction SilentlyContinue
    Write-Host "Following $review started $editor with it."

    # The uninstaller runs a copy of itself from the temporary folder and returns at once:
    # wait for what it removes.
    $uninstall = Start-Process -FilePath (Join-Path $target 'unins000.exe') -Wait -PassThru -ArgumentList @(
        '/VERYSILENT', '/SUPPRESSMSGBOXES', '/NORESTART')
    if ($uninstall.ExitCode -ne 0) { throw "The uninstaller failed with exit code $($uninstall.ExitCode)" }
    $deadline = (Get-Date).AddSeconds(120)
    while (((Test-Path $uninstallKey) -or (Test-Path $editor)) -and (Get-Date) -lt $deadline) { Start-Sleep -Milliseconds 500 }
    $installed = $false
    $left = @()
    if (Test-Path $editor) { $left += "gauge-editor.exe in $target" }
    if (Test-Path $uninstallKey) { $left += 'the uninstall entry' }
    if (Test-Path $shortcut) { $left += 'the Start menu entry' }
    if (Test-Path $schemeKey) { $left += 'the gauge:// registration' }
    if (Get-GaugeLinkCommand) { $left += 'a command for gauge:// links' }
    if ($left) { throw "Uninstalling left $($left -join ', ')" }
    Write-Host 'The installer installed for this user, with a Start menu entry and gauge:// links, and uninstalled cleanly.'
} finally {
    if ($installed -and (Test-Path (Join-Path $target 'unins000.exe'))) {
        Start-Process -FilePath (Join-Path $target 'unins000.exe') -Wait -ArgumentList @('/VERYSILENT', '/SUPPRESSMSGBOXES', '/NORESTART') -ErrorAction SilentlyContinue
    }
    Get-Process gauge-editor -ErrorAction SilentlyContinue | Where-Object { $_.Path -like "$target*" } | Stop-Process -Force -ErrorAction SilentlyContinue
    Remove-Item $scratch -Recurse -Force -ErrorAction SilentlyContinue
}
