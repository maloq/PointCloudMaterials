# Run from Windows with PowerShell 7.3+. Only -Pack writes files, under runs/releases.
[CmdletBinding()]
param([switch]$Pack, [switch]$Runs)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$pc = '/home/tehbek/code/PointCloudMaterials/tri_ib_world_model'
$h200 = '/data/materials_rev_20261209'
$gateway = '/home/ids/vmorozov/ml_world_models_20261207'
$main = @('README.md', 'MACHINES.md', 'IDEAS.md', '.gitignore',
    'fibwm/*.py', 'ttt/*.py', 'ttt/*.md', 'tests/*.py',
    'research/*.md', 'research/hypotheses/*.md',
    'tools/*.ps1', 'tools/*/*.py', 'tools/*/*.sbatch', 'tools/*/*.sh')

function Get-SourceManifest([string[]]$Patterns) {
    $paths = Get-Item -Path $Patterns -Force | ForEach-Object {
        $_.FullName.Substring($root.Length + 1).Replace('\','/')
    }
    foreach ($path in ($paths | Sort-Object -Unique -CaseSensitive)) {
        (Get-FileHash -LiteralPath $path -Algorithm SHA256).Hash.ToLowerInvariant() + '  ' + $path
    }
}

function Get-SourceId([string[]]$Lines) {
    $bytes = [Text.Encoding]::UTF8.GetBytes(($Lines -join [char]10) + [char]10)
    [Convert]::ToHexString([Security.Cryptography.SHA256]::HashData($bytes)).Substring(0,12).ToLowerInvariant()
}

function Compare-SourceTree($Label, [string[]]$Connection, $Directory) {
    $patterns = $main
    $command = 'cd ' + $Directory + ' && for f in ' + ($patterns -join ' ') +
        '; do if test -f "$f"; then sha256sum "$f" || exit 1; fi; done'
    $lines = ssh -o BatchMode=yes -o ConnectTimeout=10 @Connection $command
    if ($LASTEXITCODE -or !$lines) { throw "Cannot inspect $Label $Directory" }
    $remote = @{}
    foreach ($line in $lines) {
        if ($line -notmatch '^([a-f0-9]{64})  (.+)$') { throw "Unexpected output from $Label $line" }
        $remote[$Matches[2]] = $Matches[1]
    }
    $changed = @($remote.Keys | Where-Object { $local.ContainsKey($_) -and $local[$_] -ne $remote[$_] } | Sort-Object)
    $extra = @($remote.Keys | Where-Object { !$local.ContainsKey($_) } | Sort-Object)
    $missing = @($local.Keys | Where-Object { !$remote.ContainsKey($_) } | Sort-Object)
    $id = Get-SourceId ($lines | Sort-Object -Property { $_.Substring(66) } -CaseSensitive)
    Write-Host "$Label  $id  $($remote.Count) files  $Directory"
    if ($changed) { Write-Host "  modified  $changed" }
    if ($extra) { Write-Host "  remote only  $extra" }
    if ($missing) { Write-Host "  local only  $missing" }
    if ($changed -or $extra -or $missing) { throw 'Source trees differ. Review before publishing.' }
}

Push-Location -LiteralPath $root
try {
    $manifest = @(Get-SourceManifest $main)
    $local = @{}
    foreach ($line in $manifest) { $local[$line.Substring(66)] = $line.Substring(0,64) }
    $version = Get-SourceId $manifest
    Write-Host "Windows  $version  $($manifest.Count) files  $root"
    Compare-SourceTree work-pc @('work-pc') $pc
    if ($Runs) {
        $node = @('-p','40125','root@10.0.116.16')
        Compare-SourceTree '5090 tests' @('work-pc') "$pc/runs/sphere_ib_v1"
        Compare-SourceTree 'H200' $node "$h200/runs/sphere_ib_v1"
        Compare-SourceTree 'gpu-gw' @('gpu-gw') "$gateway/runs/sphere_ib_v1"
    }
    if ($Pack) {
        $dir = "runs/releases/fibwm-$version"
        $archive = "$dir.tar.gz"
        if (!(Test-Path -LiteralPath $archive)) {
            New-Item -ItemType Directory -Force $dir | Out-Null
            [IO.File]::WriteAllText("$root/$dir/SHA256SUMS", ($manifest -join [char]10) + [char]10)
            $list = @($manifest | ForEach-Object { $_.Substring(66) })
            tar -czf "$archive.part" @list -C $dir SHA256SUMS
            if ($LASTEXITCODE) { throw 'Cannot create archive' }
            Move-Item -LiteralPath "$archive.part" -Destination $archive
        }
        Get-FileHash -LiteralPath $archive | Format-List
    }
}
finally { Pop-Location }
