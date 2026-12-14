# Deliver the fixed 12-epoch inputs to work-pc. Verify every training field before starting.
[CmdletBinding()]
param([ValidateSet("lj","metals")][string]$Source="metals")
$ErrorActionPreference='Stop'
$root=Split-Path -Parent $PSScriptRoot
$remote="/home/tehbek/code/PointCloudMaterials/tri_ib_world_model/runs/motion_v3"
$options=@("-o","BatchMode=yes","-o","ConnectTimeout=12","-o","ServerAliveInterval=20","-o","ServerAliveCountMax=3")
$dir=Join-Path $root "runs/motion_v3"
$log=Join-Path $dir "stage-$Source.log"

function Write-StageLog([string]$Message) {
    Add-Content -LiteralPath $log -Value "$(Get-Date -Format o) $Message"
}
function Send-VerifiedArchive([string]$Local, [string]$Target) {
    $file=Get-Item -LiteralPath $Local
    $digest=(Get-FileHash -LiteralPath $Local).Hash.ToLowerInvariant()
    $path="$remote/$Target"
    $state=ssh -n @options work-pc "if test -f '$path' && echo '$digest  $path' | sha256sum --quiet -c - 2>/dev/null;then echo ready;else echo missing;fi"
    if($LASTEXITCODE){throw "Remote check failed for $Target"}
    if($state -eq "ready"){return}
    Write-StageLog "sending $Target $($file.Length) bytes"
    scp -q @options $Local "work-pc:$path.part"
    if($LASTEXITCODE){throw "Transfer failed for $Target"}
    ssh -n @options work-pc "cd $remote && echo '$digest  $Target.part' | sha256sum --quiet -c - && mv '$Target.part' '$Target'"
    if($LASTEXITCODE){throw "Bad checksum for $Target"}
}

for($attempt=1;$attempt -le 3;$attempt++){
    try {
        $prefix="cd $remote && mkdir -p motion/transfer && "
        $verify="sha256sum --quiet -c motion/transfer/$Source.sha"
        if ($Source -eq "lj") {
            $verify+=" && grep -v motion_truth.npz existing.sha | sha256sum --quiet -c -"
        }
        $status=ssh -n @options work-pc ($prefix+"if test -s motion/transfer/$Source.sha && ($verify) >/dev/null 2>&1;then echo ready;else echo missing;fi")
        if($LASTEXITCODE){throw "Cannot verify training directory"}
        if($status -ne 'ready') {
            if ($Source -eq "lj") {
                Send-VerifiedArchive "$dir/existing.sha" "existing.sha"
                Send-VerifiedArchive "$dir/dev320.tgz" "dev320.tgz"
                Send-VerifiedArchive "$root/runs/conditional_v1/md-fate-lj_sources-1.tar" "md-fate-lj_sources-1.tar"
                ssh -n @options work-pc ($prefix+"tar xf dev320.tgz -C motion && tar xf md-fate-lj_sources-1.tar")
                if($LASTEXITCODE){throw "LJ extraction failed"}
            }
            Send-VerifiedArchive "$dir/$Source.tar" "$Source.tar"
            ssh -n @options work-pc ($prefix+"tar xf $Source.tar")
            if($LASTEXITCODE){throw "Extraction failed for $Source"}
        }
        ssh -n @options work-pc ($prefix+"($verify) && touch motion/transfer/$Source.ready")
        if($LASTEXITCODE){throw "Training field verification failed"}
        Write-StageLog "ready"
        exit 0
    } catch {
        Write-StageLog "$attempt $_"
        if($attempt -ge 3){throw}
        Start-Sleep -Seconds 30
    }
}
