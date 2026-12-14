# One transfer from gpu-gw to H200 for the active Slurm campaign. Requires the local VPN.
[CmdletBinding()]
param([switch]$Check)

$ErrorActionPreference = 'Stop'
$src = '/home/ids/vmorozov/ml_world_models_20261207/runs/flanks_v1'
$dest = '/data/materials_rev_20261209/runs/rate_v1'
$node = 'root@10.0.116.16'
$dir = Join-Path (Split-Path -Parent $PSScriptRoot) 'runs/rate_v1'
$opts = @('-o','BatchMode=yes','-o','ConnectTimeout=12','-o','ServerAliveInterval=30','-o','ServerAliveCountMax=3')
$transfer = Join-Path $dir 'slope-edges.tar'
function Test-QueueHosts {
    ssh @opts gpu-gw "cd $src && test -f slope_report.id && cat slope_report.id"
    if ($LASTEXITCODE) {throw 'Cannot find slope array'}
    ssh @opts -p 40125 $node "cd $dest && bash -n tools/rate/slopes_after.sh && command -v flock && test -d edge_data/raw"
    if ($LASTEXITCODE) {throw 'H200 queue is unavailable'}
}
if ($Check) {Test-QueueHosts; return}
$until = (Get-Date).AddHours(24)
Write-Output "$(Get-Date -Format o) Waiting for the slopes archive"
do {
    $msg = ssh @opts gpu-gw "cd $src && if test -s slope-edges.tar.sha256; then cat slope-edges.tar.sha256; else echo pending; fi"
    if (!$LASTEXITCODE -and "$msg" -match '^([a-f0-9]{64})  slope-edges\.tar$') {
        $digest = $Matches[1]
        scp @opts "gpu-gw:$src/slope-edges.tar" "$transfer.part"
        if (!$LASTEXITCODE -and (Get-FileHash -LiteralPath "$transfer.part").Hash -eq $digest) {
            Move-Item -LiteralPath "$transfer.part" -Destination $transfer -Force
            scp @opts -P 40125 $transfer "$node$(':')$dest/slope-edges.tar.part"
            if (!$LASTEXITCODE) {
                $cmd = "cd $dest && echo '$digest  slope-edges.tar.part' | sha256sum --quiet -c - && mv slope-edges.tar.part slope-edges.tar && { nohup bash tools/rate/slopes_after.sh $digest >rate/slopes_after.log 2>&1 </dev/null & echo submitted; }"
                $reply = ssh @opts -p 40125 $node $cmd
                if (!$LASTEXITCODE -and "$reply" -eq 'submitted') {
                    Write-Output "$(Get-Date -Format o) Verified and handed over $digest"
                    return
                }
            }
        }
    }
    Start-Sleep -Seconds 180
} while ((Get-Date) -lt $until)
throw 'No verified slopes archive transferred within 24 hours.'
