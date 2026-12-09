param([string]$ver)
$py = (Get-ChildItem C:\bl -Recurse -Filter python.exe | Where-Object { $_.FullName -like '*\python\bin\python.exe' } | Select-Object -First 1).FullName
Write-Host "python: $py"
& $py --version
Get-ChildItem C:\bl -Filter "msvcp140*.dll" | ForEach-Object { "{0} {1}" -f $_.Name, $_.VersionInfo.FileVersion }
Get-ChildItem C:\bl -Filter "vcruntime140*.dll" | ForEach-Object { "{0} {1}" -f $_.Name, $_.VersionInfo.FileVersion }
"system msvcp140: " + (Get-Item C:\Windows\System32\msvcp140.dll).VersionInfo.FileVersion
$cands = @('onnxruntime-directml==1.24.4','onnxruntime-directml==1.23.0','onnxruntime-directml==1.22.0','onnxruntime-directml==1.21.1','onnxruntime-directml==1.20.1','onnxruntime-directml==1.19.2','onnxruntime-directml==1.18.1','onnxruntime==1.24.4','onnxruntime==1.22.1','onnxruntime==1.20.1')
$np = & $py -c "import numpy;print(numpy.__version__)"
"numpy $np"
$cv = if ($np.StartsWith('2')) { 'opencv-python-headless==4.12.0.88' } else { 'opencv-python-headless==4.10.0.84' }
foreach ($c in $cands) {
  $d = "C:\probe\" + ($c -replace '[=.]','_')
  & $py -m pip install --no-deps --target $d $c -q 2>&1 | Out-Null
  $expr = "import sys,os; sys.path.insert(0, r'$d'); os.add_dll_directory(r'$d\onnxruntime\capi');`ntry:`n import onnxruntime as o; print('PROBE_OK', '$c', o.__version__, o.get_available_providers())`nexcept Exception as e:`n print('PROBE_FAIL', '$c', str(e)[:150])"
  & C:\bl\blender.exe -b --factory-startup --python-expr $expr 2>&1 | Select-String 'PROBE_'
}
$d = "C:\probe\cv"
& $py -m pip install --no-deps --target $d $cv -q 2>&1 | Out-Null
$expr = "import sys; sys.path.insert(0, r'$d');`ntry:`n import cv2; print('PROBE_OK', '$cv', cv2.__version__)`nexcept Exception as e:`n print('PROBE_FAIL', '$cv', str(e)[:150])"
& C:\bl\blender.exe -b --factory-startup --python-expr $expr 2>&1 | Select-String 'PROBE_'
