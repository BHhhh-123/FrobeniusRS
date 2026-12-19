@echo off
setlocal
if "%~2"=="" (
  echo Usage: build_m4ri.cmd output-directory m4ri-Library-directory
  exit /b 2
)
where cl >nul 2>nul
if errorlevel 1 (
  for /f "usebackq tokens=*" %%p in (`"%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do (
    call "%%p\VC\Auxiliary\Build\vcvars64.bat" >nul
  )
)
if not exist "%~f1" mkdir "%~f1"
cl /nologo /LD /O2 /MD /std:c11 /arch:AVX2 /DNDEBUG /DM4RI_USE_DLL /I"%~f2\include" /Fo"%~f1\m4ri_adapter.obj" "%~dp0m4ri_adapter.c" "%~f2\lib\m4ri.lib" /link /OUT:"%~f1\m4ri_adapter.dll" /IMPLIB:"%~f1\m4ri_adapter.lib"
if errorlevel 1 exit /b 1
copy /Y "%~f2\bin\m4ri-2.dll" "%~f1\" >nul
