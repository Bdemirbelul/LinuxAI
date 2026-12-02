@echo off
REM Configure and build the native matmul in the same cmd process that
REM initialized MSVC, CUDA, and CMake.

call "%~dp0windows_build_env.cmd" quiet
if errorlevel 1 exit /b 1

"%CMAKE_PREFIX%\cmake.exe" -S "%LINUXAI_ROOT%\native" -B "%LINUXAI_ROOT%\build\native" -G "NMake Makefiles" -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=120 -DCMAKE_CUDA_COMPILER="%CUDA_PATH%\bin\nvcc.exe"
if errorlevel 1 exit /b 1

"%CMAKE_PREFIX%\cmake.exe" --build "%LINUXAI_ROOT%\build\native"
exit /b %ERRORLEVEL%
