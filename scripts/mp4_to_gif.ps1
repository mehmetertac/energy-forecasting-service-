param(
    [Parameter(Mandatory = $true)][string]$InputMp4,
    [Parameter(Mandatory = $true)][string]$OutputGif,
    [int]$Fps = 10,
    [int]$Width = 1280,
    [int]$StartSec = 0,
    [int]$TrimSec = 0
)
$ErrorActionPreference = "Stop"
$pal = [System.IO.Path]::ChangeExtension($InputMp4, ".palette.png")
$trimArgs = @()
if ($StartSec -gt 0) { $trimArgs += @("-ss", "$StartSec") }
if ($TrimSec -gt 0) { $trimArgs += @("-t", "$TrimSec") }
& ffmpeg -y @trimArgs -i $InputMp4 -vf "fps=$Fps,scale=${Width}:-1:flags=lanczos,palettegen=stats_mode=diff" -frames:v 1 -update 1 $pal
& ffmpeg -y @trimArgs -i $InputMp4 -i $pal -lavfi "fps=$Fps,scale=${Width}:-1:flags=lanczos[x];[x][1:v]paletteuse=dither=bayer" $OutputGif
Remove-Item $pal -ErrorAction SilentlyContinue
Get-Item $OutputGif | Select-Object FullName, Length
