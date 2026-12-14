# Finite handoff for a split training queue. The scheduler itself runs on Linux.
[CmdletBinding()]
param([switch]$Once, [int[]]$Jobs = @(2,3,6,7,10,11), [int]$Hours = 13)
$ErrorActionPreference = 'Stop'
if ($Jobs | Where-Object { $_ -notin @(2,3,6,7,10,11) }) { throw 'Unexpected task index' }
$cache = Join-Path (Split-Path -Parent $PSScriptRoot) 'runs/motion_v3/return'
$null = New-Item -ItemType Directory -Force $cache
$gw = '/home/ids/vmorozov/ml_world_models_20261207/runs/motion_v3'
$h200 = '/data/materials_rev_20261209/runs/motion_v3'
$server = 'root@10.0.116.16'
$common = @('-o','BatchMode=yes','-o','ConnectTimeout=12','-o','ServerAliveInterval=20','-o','ServerAliveCountMax=3')
$limit = [datetime]::UtcNow.AddHours($Hours)
$remaining = @($Jobs)
$names = @{ 2='metals-balance-42'; 3='lj-balance-42'; 6='metals-mix-42'; 7='lj-mix-42'; 10='metals-mix_base-42'; 11='lj-mix_base-42' }

function Sync-MotionArchive([int]$Index) {
    $name = $names[$Index]
    $sender = 'gpu-gw'
    if ($Index -in @(10,11)) {
        $sender = 'work-pc'
        $gw = '/home/tehbek/code/PointCloudMaterials/tri_ib_world_model/runs/motion_v3'
    }
    $dest = "$h200/motion/return"
    $status = ssh -n @common -p 40125 $server "cd $h200 && if test -f motion/mixed/$name/ready.json; then echo imported; elif test -f motion/return/$Index.tgz; then echo received; else echo needed; fi"
    if ($LASTEXITCODE) { throw 'H200 unavailable' }
    if ($status -eq 'imported') { return $true }
    if ($status -eq 'received') { return $false }
    $entry = ssh -n @common $sender "cd $gw && if test -f motion/return/$Index.sha;then cat motion/return/$Index.sha;else echo pending;fi"
    if ($LASTEXITCODE) { throw "$sender unavailable" }
    if ($entry -eq 'pending') { return $false }
    if ($entry -notmatch "^([0-9a-f]{64})  motion/return/$Index\.tgz$") { throw 'Invalid checksum manifest' }
    $digest = $Matches[1]
    $file = Join-Path $cache "$Index.tgz"
    scp @common -q "$($sender):$gw/motion/return/$Index.tgz" $file
    if ($LASTEXITCODE -or (Get-FileHash -LiteralPath $file).Hash -ne $digest) { throw 'Archive download failed' }
    scp @common -q -P 40125 $file ("{0}:{1}/{2}.part" -f $server,$dest,$Index)
    if ($LASTEXITCODE) { throw 'Archive upload failed' }
    ssh -n @common -p 40125 $server "cd $dest && echo '$digest  $Index.part' | sha256sum --quiet -c - && mv $Index.part $Index.tgz"
    if ($LASTEXITCODE) { throw 'H200 checksum failed' }
    Write-Host "$(Get-Date -Format o) delivered $name $digest"
    return $false
}

do {
    foreach ($j in @($remaining)) {
        try {
            if (Sync-MotionArchive $j) {
                $remaining = @($remaining | Where-Object { $_ -ne $j })
                Write-Host "$(Get-Date -Format o) published $($names[$j])"
            }
        } catch {
            if ($Once) { throw }
            Write-Warning "$(Get-Date -Format o) $j $_"
        }
    }
    $msg = "$(Get-Date -Format o) pending $remaining"
    Add-Content -LiteralPath (Join-Path $cache 'status.log') -Value $msg
    Write-Host $msg
    if ($Once -or !$remaining.Count) { break }
    Start-Sleep -Seconds 90
} while ([datetime]::UtcNow -lt $limit)
if (!$Once -and $remaining.Count) { throw "Still pending $remaining" }
