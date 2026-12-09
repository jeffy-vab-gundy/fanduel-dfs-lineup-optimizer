# free_memory.ps1 - close background apps to free RAM before a build or backtest.
# Undo with restore_memory.ps1 (restarts only what this script closed).
#   -DryRun           show what would be closed, close nothing
#   -IncludeBrowsers  also close Opera / Edge / Chrome (not reopened by restore)
# Never touches: Claude, python (web app / backtests), RustDesk, Tailscale, Riot Vanguard, Windows.
# Services (MySQL80) are only stopped when run as administrator.
param([switch]$DryRun, [switch]$IncludeBrowsers)

$root  = Split-Path -Parent $MyInvocation.MyCommand.Path
$logs  = Join-Path $root 'logs'
if (-not (Test-Path $logs)) { New-Item -ItemType Directory -Path $logs | Out-Null }
$state = Join-Path $logs 'free_memory_state.json'
$log   = Join-Path $logs 'free_memory.log'

function Write-Log($m) { $line = "{0}  {1}" -f (Get-Date -Format 'yyyy-MM-dd HH:mm:ss'), $m; Write-Host $line; Add-Content -Path $log -Value $line }
function Get-FreeGB { [math]::Round((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory / 1MB, 1) }

# Key, process names, startup entry name (used by restore; '' = not reopened)
$apps = @(
  @{Key='Docker';      Procs=@('Docker Desktop','com.docker.backend','com.docker.build','vpnkit','com.docker.extensions'); Startup='Docker Desktop'},
  @{Key='Steam';       Procs=@('steam','steamwebhelper');                     Startup='Steam'},
  @{Key='Epic';        Procs=@('EpicGamesLauncher','EpicWebHelper');           Startup='EpicGamesLauncher'},
  @{Key='EA';          Procs=@('EADesktop','EABackgroundService','EALocalHostSvc'); Startup='EADM'},
  @{Key='RiotClient';  Procs=@('RiotClientServices','RiotClientUx','RiotClientUxRender','RiotClientCrashHandler'); Startup='RiotClient'},
  @{Key='Discord';     Procs=@('Discord');                                    Startup='Discord'},
  @{Key='Plex';        Procs=@('Plex Media Server','PlexScriptHost','Plex Tuner Service','Plex Update Service'); Startup='Plex Media Server'},
  @{Key='BitTorrent';  Procs=@('btweb');                                      Startup='btweb'},
  @{Key='PiNetwork';   Procs=@('Pi Network');                                 Startup='electron.app.Pi Network'},
  @{Key='OperaAssist'; Procs=@('browser_assistant');                          Startup='Opera GX Browser Assistant'},
  @{Key='OneDrive';    Procs=@('OneDrive');                                   Startup='OneDrive'},
  @{Key='Copilot';     Procs=@('copilotapp');                                 Startup=''},
  @{Key='PhoneLink';   Procs=@('PhoneExperienceHost');                        Startup=''},
  @{Key='Edge';        Procs=@('msedge');                                     Startup=''}
)
if ($IncludeBrowsers) {
  $apps += @{Key='Opera';  Procs=@('opera');  Startup=''}
  $apps += @{Key='Chrome'; Procs=@('chrome'); Startup=''}
}

# Phone Link restarts itself unless its background permission is off (per user, no admin needed).
# restore_memory.ps1 puts the old values back.
$plKey = 'HKCU:\Software\Microsoft\Windows\CurrentVersion\BackgroundAccessApplications\Microsoft.YourPhone_8wekyb3d8bbwe'
$plOld = $null
if ((Get-Process PhoneExperienceHost -ErrorAction SilentlyContinue) -or (Test-Path $plKey)) {
  $cur = Get-ItemProperty -Path $plKey -ErrorAction SilentlyContinue
  if (-not ($cur -and $cur.Disabled -eq 1)) {
    if ($DryRun) { Write-Host "  would turn off Phone Link background permission" }
    else {
      $plOld = @{ existed = [bool](Test-Path $plKey); Disabled = $(if ($cur) { $cur.Disabled } else { $null }); DisabledByUser = $(if ($cur) { $cur.DisabledByUser } else { $null }) }
      if (-not (Test-Path $plKey)) { New-Item -Path $plKey -Force | Out-Null }
      Set-ItemProperty -Path $plKey -Name Disabled -Value 1 -Type DWord
      Set-ItemProperty -Path $plKey -Name DisabledByUser -Value 1 -Type DWord
    }
  }
}
$services = @('MySQL80')

$isAdmin = ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
$before  = Get-FreeGB
Write-Log ("FREE MEMORY start{0} - free RAM {1} GB, admin={2}" -f ($(if ($DryRun) {' (DRY RUN)'} else {''})), $before, $isAdmin)

# Keep anything already recorded from an earlier run that was not restored yet
$closed = @(); $stoppedSvcs = @(); $prevPl = $null
if (Test-Path $state) {
  try { $old = Get-Content $state -Raw | ConvertFrom-Json; $closed = @($old.apps); $stoppedSvcs = @($old.services); $prevPl = $old.phonelink } catch {}
}
if ($prevPl) { $plOld = $prevPl }   # keep the ORIGINAL values from the first unrestored run
if ($plOld -and -not $prevPl) { Write-Log "  Phone Link background permission turned off (restore turns it back on)" }

foreach ($a in $apps) {
  $procs = @(Get-Process -Name $a.Procs -ErrorAction SilentlyContinue)
  if ($procs.Count -eq 0) { continue }
  $mb = [int](($procs | Measure-Object PrivateMemorySize64 -Sum).Sum / 1MB)
  if ($DryRun) { Write-Log ("  would close {0} ({1} processes, {2} MB)" -f $a.Key, $procs.Count, $mb); continue }
  try {
    if ($a.Key -eq 'OneDrive') {
      $exe = ($procs | Where-Object { $_.Path } | Select-Object -First 1).Path
      if ($exe) { Start-Process -FilePath $exe -ArgumentList '/shutdown' -ErrorAction SilentlyContinue; Start-Sleep -Seconds 3 }
    } elseif ($a.Key -eq 'Steam') {
      $exe = (Get-Process steam -ErrorAction SilentlyContinue | Where-Object { $_.Path } | Select-Object -First 1).Path
      if ($exe) { Start-Process -FilePath $exe -ArgumentList '-shutdown' -ErrorAction SilentlyContinue
        for ($i = 0; $i -lt 10 -and (Get-Process -Name $a.Procs -ErrorAction SilentlyContinue); $i++) { Start-Sleep -Seconds 1 } }
    }
    Get-Process -Name $a.Procs -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue
    if ($a.Key -eq 'Docker') { & wsl.exe --shutdown 2>$null }
    if ($closed -notcontains $a.Key) { $closed += $a.Key }
    Write-Log ("  closed {0} ({1} processes, {2} MB)" -f $a.Key, $procs.Count, $mb)
  } catch { Write-Log ("  could not close {0}: {1}" -f $a.Key, $_.Exception.Message) }
}

foreach ($s in $services) {
  $svc = Get-Service -Name $s -ErrorAction SilentlyContinue
  if (-not $svc -or $svc.Status -ne 'Running') { continue }
  if ($DryRun) { Write-Log "  would stop service $s"; continue }
  if (-not $isAdmin) { Write-Log "  skipped service $s (run as administrator to stop it)"; continue }
  try { Stop-Service -Name $s -Force -ErrorAction Stop; if ($stoppedSvcs -notcontains $s) { $stoppedSvcs += $s }; Write-Log "  stopped service $s" }
  catch { Write-Log ("  could not stop service {0}: {1}" -f $s, $_.Exception.Message) }
}

if (-not $DryRun) {
  @{ when = (Get-Date -Format 's'); apps = $closed; services = $stoppedSvcs; phonelink = $plOld } | ConvertTo-Json | Set-Content -Path $state -Encoding UTF8
  Start-Sleep -Seconds 3
}
$after = Get-FreeGB
Write-Log ("FREE MEMORY done - free RAM {0} GB -> {1} GB (+{2} GB). Undo: restore_memory.bat" -f $before, $after, [math]::Round($after - $before, 1))
