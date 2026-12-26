@echo off
setlocal
if not defined VCToolsInstallDir (
  for /f "usebackq tokens=*" %%i in (`"%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do call "%%i\VC\Auxiliary\Build\vcvars64.bat"
)
cl.exe /nologo /std:c++17 /O2 /EHsc /LD "%~dp0raster.cpp" /Feraster.dll
exit /b %errorlevel%
