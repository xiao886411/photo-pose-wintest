param([string]$ver)
$mm = ($ver -split '\.')[0..1] -join '.'
$url = "https://download.blender.org/release/Blender$mm/blender-$ver-windows-x64.zip"
Write-Host $url
for ($i = 1; $i -le 4; $i++) { try { Invoke-WebRequest -Uri $url -OutFile C:\bl.zip; break } catch { Write-Host "retry $i"; Start-Sleep 15 } }
7z x C:\bl.zip -oC:\blx -y | Out-Null
Move-Item (Get-ChildItem C:\blx -Directory | Select-Object -First 1).FullName C:\bl
& C:\bl\blender.exe --version | Select-Object -First 1
