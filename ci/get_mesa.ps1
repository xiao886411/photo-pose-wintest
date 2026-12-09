$rel = Invoke-RestMethod -Uri https://api.github.com/repos/pal1000/mesa-dist-win/releases/latest -Headers @{ 'User-Agent' = 'ci' }
$asset = $rel.assets | Where-Object { $_.name -like '*release-msvc.7z' } | Select-Object -First 1
Write-Host $asset.browser_download_url
Invoke-WebRequest -Uri $asset.browser_download_url -OutFile C:\mesa.7z
7z x C:\mesa.7z -oC:\mesa -y | Out-Null
Copy-Item C:\mesa\x64\*.dll C:\bl\ -Force
