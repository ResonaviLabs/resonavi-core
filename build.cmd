@echo off
setlocal
pushd "%~dp0" || exit /b 1
if /i "%VSCMD_ARG_TGT_ARCH%" == "x64" goto :compile
set "VSROOT=%ProgramFiles%\Microsoft Visual Studio\2022\Community"
if defined VSINSTALLDIR set "VSROOT=%VSINSTALLDIR%"
if not exist "%VSROOT%\VC\Auxiliary\Build\vcvars64.bat" (
  echo Run from an x64 Native Tools Command Prompt or set VSINSTALLDIR.
  exit /b 1
)
call "%VSROOT%\VC\Auxiliary\Build\vcvars64.bat" >nul || exit /b 1
:compile
if not exist build mkdir build
pushd build || exit /b 1
set "GEN=-gencode=arch=compute_80,code=sm_80 -gencode=arch=compute_120,code=sm_120 -gencode=arch=compute_80,code=compute_80"
if defined RVT_ARCH set "GEN=-arch=%RVT_ARCH%"
set "FLAGS=-std=c++17 %GEN% -I../include -DNOMINMAX -O3 -Xcompiler /utf-8,/MT --ftz=false --fmad=true --prec-div=true --cudart shared"
nvcc %FLAGS% -DRVT_BUILD_DLL -shared ../src/train.cu -lcublas -lcufft -lcuda -o resonavi_core.dll
if errorlevel 1 exit /b 1
nvcc %FLAGS% ../src/train.cu -lcublas -lcufft -lcuda -o train.exe
if errorlevel 1 exit /b 1
nvcc %FLAGS% ../tests/device.cu resonavi_core.lib -o device_test.exe
if errorlevel 1 exit /b 1
set "CLFLAGS=/nologo /O2 /MT /utf-8 /I..\include"
for %%F in (adam_test conv_test tensor_test trainer_test) do (
  cl %CLFLAGS% /std:c11 /Tc..\tests\%%F.c resonavi_core.lib /Fe:%%F.exe
  if errorlevel 1 exit /b 1
)
cl %CLFLAGS% /std:c++17 /EHsc /Tp..\tests\tensor_test.c resonavi_core.lib /Fe:tensor_cpp_test.exe
if errorlevel 1 exit /b 1
cl %CLFLAGS% /std:c++17 /EHsc ..\tests\cpp_test.cpp resonavi_core.lib /Fe:cpp_test.exe
if errorlevel 1 exit /b 1
cl %CLFLAGS% /std:c++17 /EHsc ..\examples\fixture.cpp /Fe:fixture.exe
if errorlevel 1 exit /b 1
popd
popd
exit /b 0
