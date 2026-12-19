@echo off
setlocal
if "%~1"=="" (
  echo Usage: build_projected.cmd path-to-build-directory
  exit /b 2
)
where cl >nul 2>nul
if errorlevel 1 (
  for /f "usebackq tokens=*" %%p in (`"%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do (
    call "%%p\VC\Auxiliary\Build\vcvars64.bat" >nul
  )
)
if not exist "%~f1" mkdir "%~f1"
cl /nologo /c /O2 /MD /std:c11 /arch:AVX2 /Fo"%~f1\packed.obj" "%~dp0packed_gf2.c"
if errorlevel 1 exit /b 1
cl /nologo /LD /O2 /MD /EHsc /std:c++17 /arch:AVX2 /Fo"%~f1\projected.obj" "%~dp0..\src\frobeniusrs\native\projected.cpp" "%~f1\packed.obj" /link /OUT:"%~f1\projected.dll" /IMPLIB:"%~f1\projected.lib"

if errorlevel 1 exit /b 1
if /I "%~2"=="check" (
  cl /nologo /O2 /MD /EHsc /std:c++17 /arch:AVX2 /Fo"%~f1\check_transfers.obj" /Fe"%~f1\check_transfers.exe" "%~dp0..\tests\check_transfers.cpp" "%~f1\packed.obj" /link /IMPLIB:"%~f1\check_transfers.lib"
  if errorlevel 1 exit /b 1
  "%~f1\check_transfers.exe"
  if errorlevel 1 exit /b 1
)
