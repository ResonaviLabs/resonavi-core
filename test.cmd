@echo off
setlocal
pushd "%~dp0build" || exit /b 1
for %%T in (tensor_test tensor_cpp_test conv_test adam_test cpp_test device_test) do (
    %%T.exe
    if errorlevel 1 exit /b 1
)
set "RUN=run-check-%RANDOM%-%RANDOM%"
fixture.exe "%RUN%" 1234
if errorlevel 1 exit /b 1
trainer_test.exe "%RUN%"
if errorlevel 1 exit /b 1
fc /b "%RUN%\work\librarytest.bin" "%RUN%\work\libraryrepeat.bin" >nul
if errorlevel 1 exit /b 1
echo Passed. Synthetic files are under build\%RUN%.
popd
exit /b 0
