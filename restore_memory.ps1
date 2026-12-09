# restore_memory.ps1 - reopen what free_memory.ps1 closed (from logs\free_memory_state.json).
# Apps are relaunched with their own Windows startup command (e.g. Steam -silent), so they start in the tray.
#   -DryRun  show what would be reopened, reopen nothing
param([switch]$DryRun)

$root  = Split-Path -Parent $MyInvocation.MyCommand.Path
$logs  = Join-Path $root 'logs'
$state = Join-Path $logs 'free_memory_state.json'
$log   = Join-Path $logs 'free_memory.log'

function Write-Log($m) { $line = "{0}  {1}" -f (Get-Date -Format 'yyyy-MM-dd HH:mm:ss'), $m; Write-Host $line; Add-Content -Path $log -Value $line }

# Same keys as free_memory.ps1 -> startup entry name
$startupName = @{ Docker='Docker Desktop'; Steam='Steam'; Epic='EpicGamesLauncher'; EA='EADM'; RiotClient='RiotClient';
  Discord='Discord'; Plex='Plex Media Server'; BitTorrent='btweb'; PiNetwork='electron.app.Pi Network';
  OperaAssist='Opera GX Browser Assistant'; OneDrive='OneDrive' }

if (-not (Test-Path $state)) { Write-Log "RESTORE: nothing to restore (no state file)"; exit 0 }
$st = Get-Content $state -Raw | ConvertFrom-Json
Write-Log ("RESTORE start{0} - closed at {1}: {2}" -f ($(if ($DryRun) {' (DRY RUN)'} else {''})), $st.when, (@($st.apps) -join ', '))

$cmds = @{}
Get-CimInstance Win32_StartupCommand | ForEach-Object { $cmds[$_.Name] = $_.Command }

function Split-Command([string]$c) {
  $c = $c.Trim()
  if ($c.StartsWith('"')) { $i = $c.IndexOf('"', 1); return @($c.Substring(1, $i - 1), $c.Substring($i + 1).Trim()) }
  $m = [regex]::Match($c, '^(.+?\.exe)\s*(.*)$', 'IgnoreCase')
  if ($m.Success) { return @($m.Groups[1].Value, $m.Groups[2].Value) }
  return @($c, '')
}

$isAdmin = ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
$left = @(); $leftSvcs = @()

foreach ($k in @($st.apps)) {
  $name = $startupName[$k]
  if (-not $name) { Write-Log "  ${k}: not reopened automatically (open it yourself if you want it)"; continue }
  $cmd = $cmds[$name]
  if (-not $cmd) { Write-Log "  ${k}: no startup command found ('$name'); open it yourself"; continue }
  $exe, $args2 = Split-Command $cmd
  if ($DryRun) { Write-Log "  would reopen $k : $exe $args2"; continue }
  try {
    if ($args2) { Start-Process -FilePath $exe -ArgumentList $args2 -ErrorAction Stop } else { Start-Process -FilePath $exe -ErrorAction Stop }
    Write-Log "  reopened $k"
  } catch { Write-Log ("  could not reopen {0}: {1}" -f $k, $_.Exception.Message); $left += $k }
}

foreach ($s in @($st.services)) {
  if (-not $s) { continue }
  if ($DryRun) { Write-Log "  would start service $s"; continue }
  if (-not $isAdmin) { Write-Log "  service $s needs administrator to start; left stopped"; $leftSvcs += $s; continue }
  try { Start-Service -Name $s -ErrorAction Stop; Write-Log "  started service $s" }
  catch { Write-Log ("  could not start service {0}: {1}" -f $s, $_.Exception.Message); $leftSvcs += $s }
}

# Phone Link background permission back to how it was
if ($st.phonelink) {
  $plKey = 'HKCU:\Software\Microsoft\Windows\CurrentVersion\BackgroundAccessApplications\Microsoft.YourPhone_8wekyb3d8bbwe'
  if ($DryRun) { Write-Log "  would turn Phone Link background permission back on" }
  else {
    try {
      foreach ($n in 'Disabled','DisabledByUser') {
        $v = $st.phonelink.$n
        if ($null -eq $v) { Remove-ItemProperty -Path $plKey -Name $n -ErrorAction SilentlyContinue }
        else { Set-ItemProperty -Path $plKey -Name $n -Value ([int]$v) -Type DWord }
      }
      Write-Log "  Phone Link background permission restored (it starts again on its own)"
    } catch { Write-Log ("  could not restore Phone Link permission: {0}" -f $_.Exception.Message) }
  }
}

if (-not $DryRun) {
  if ($left.Count -or $leftSvcs.Count) {
    @{ when = $st.when; apps = $left; services = $leftSvcs } | ConvertTo-Json | Set-Content -Path $state -Encoding UTF8
  } else {
    Move-Item -Path $state -Destination (Join-Path $logs ("free_memory_state_restored_{0}.json" -f (Get-Date -Format 'yyyyMMdd_HHmmss'))) -Force
  }
}
Write-Log "RESTORE done"
