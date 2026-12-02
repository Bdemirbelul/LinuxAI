@echo off
REM Project-local CUDA / MSVC / CMake environment for LinuxAI.
REM
REM This file only changes variables in the current cmd.exe process.
REM It does not read the existing PATH and it does not write the user
REM or machine PATH. Call it from the same cmd process that compiles:
REM
REM   cmd /c "call scripts\windows_build_env.cmd && nvcc ..."
REM
REM Do not pass -allow-unsupported-compiler or --allow-unsupported-compiler.
REM nvcc's own host-compiler check in host_config.h is the compatibility gate.

set "LINUXAI_ROOT=%~dp0.."
for %%I in ("%LINUXAI_ROOT%") do set "LINUXAI_ROOT=%%~fI"

set "PATH=C:\Windows\System32;C:\Windows;C:\Windows\System32\Wbem;C:\Windows\System32\WindowsPowerShell\v1.0"
set "INCLUDE="
set "LIB="
set "LIBPATH="
set "CL="
set "_CL_="
set "CUDAFLAGS="
set "VSCMD_SKIP_SENDTELEMETRY=1"
set "VSCMD_ARG_HOST_ARCH="
set "VSCMD_ARG_TGT_ARCH="

set "CUDA_PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8"
set "CUDA_PATH_V12_8=%CUDA_PATH%"
set "CUDA_HOME=%CUDA_PATH%"
set "CMAKE_PREFIX=C:\Program Files\Microsoft Visual Studio\2022\Community\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin"
set "LINUXAI_VCVARS=C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"

if not exist "%CUDA_PATH%\bin\nvcc.exe" (
  echo CUDA toolkit not found at "%CUDA_PATH%".
  exit /b 1
)
if not exist "%LINUXAI_VCVARS%" (
  echo vcvars64.bat not found at "%LINUXAI_VCVARS%".
  exit /b 1
)
if not exist "%CMAKE_PREFIX%\cmake.exe" (
  echo CMake not found at "%CMAKE_PREFIX%".
  exit /b 1
)
if not exist "%LINUXAI_ROOT%\build" mkdir "%LINUXAI_ROOT%\build"

call "%LINUXAI_VCVARS%" > "%LINUXAI_ROOT%\build\vcvars.log" 2>&1
if errorlevel 1 (
  echo MSVC environment initialization failed. See "%LINUXAI_ROOT%\build\vcvars.log".
  type "%LINUXAI_ROOT%\build\vcvars.log"
  exit /b 1
)

set "PATH=%CUDA_PATH%\bin;%CMAKE_PREFIX%;%PATH%"
set "INCLUDE=%CUDA_PATH%\include;%INCLUDE%"
set "LIB=%CUDA_PATH%\lib\x64;%LIB%"

where cl >nul 2>&1
if errorlevel 1 (
  echo cl.exe is not on the process PATH after vcvars64.bat.
  exit /b 1
)
where nvcc >nul 2>&1
if errorlevel 1 (
  echo nvcc.exe is not on the process PATH after environment initialization.
  exit /b 1
)
where cmake >nul 2>&1
if errorlevel 1 (
  echo cmake.exe is not on the process PATH after environment initialization.
  exit /b 1
)

if /I "%~1"=="quiet" exit /b 0

echo LINUXAI_DEV_ENV=ready
echo LINUXAI_ROOT=%LINUXAI_ROOT%
echo CUDA_PATH=%CUDA_PATH%
echo CMAKE_PREFIX=%CMAKE_PREFIX%
echo --- nvcc ---
nvcc --version
if errorlevel 1 exit /b 1
echo --- cmake ---
cmake --version
if errorlevel 1 exit /b 1
echo --- cl ---
call :print_cl
echo LINUXAI_DEV_ENV_TOOLS=ok
exit /b 0

:print_cl
cl
exit /b 0
