@echo off
setlocal enabledelayedexpansion

echo ====================================================================
echo  Multi-Head CNN (MNIST / EMNIST) - C++/CLI x64 Release Build
echo ====================================================================

set "VCVARS="

:: 1. Auto-detect Visual Studio via vswhere.exe
set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
if exist "%VSWHERE%" (
    for /f "usebackq tokens=*" %%i in (`"%VSWHERE%" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do (
        if exist "%%i\VC\Auxiliary\Build\vcvarsall.bat" (
            set "VCVARS=%%i\VC\Auxiliary\Build\vcvarsall.bat"
        )
    )
)

:: 2. Fallback standard Visual Studio 2022 / 2019 paths
if "%VCVARS%"=="" (
    for %%p in (
        "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvarsall.bat"
        "C:\Program Files\Microsoft Visual Studio\2022\Professional\VC\Auxiliary\Build\vcvarsall.bat"
        "C:\Program Files\Microsoft Visual Studio\2022\Enterprise\VC\Auxiliary\Build\vcvarsall.bat"
        "C:\Program Files\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvarsall.bat"
        "C:\Program Files (x86)\Microsoft Visual Studio\2019\Community\VC\Auxiliary\Build\vcvarsall.bat"
    ) do (
        if exist %%~p if "!VCVARS!"=="" set "VCVARS=%%~p"
    )
)

if "%VCVARS%"=="" (
    echo [ERROR] Visual Studio C++ Build Tools ^(vcvarsall.bat^) not found!
    echo Please install Visual Studio 2022 with "Desktop development with C++"
    echo and the "C++/CLI support for v143 build tools" component.
    exit /b 1
)

echo [INFO] Initializing MSVC x64 environment...
call "%VCVARS%" x64 >nul
if errorlevel 1 (
    echo [ERROR] Failed to initialize MSVC x64 environment.
    exit /b 1
)

if not exist "build" mkdir "build"
if exist "MultiHeadCNN_App.exe" del /f /q "MultiHeadCNN_App.exe"

echo [INFO] Compiling src\Process.cpp and src\Main.cpp...
cl.exe /nologo /O2 /clr /EHa /MD /std:c++17 /utf-8 /Isrc ^
    src\Process.cpp src\Main.cpp ^
    /Fo:build\ /Fe:MultiHeadCNN_App.exe ^
    /link /ENTRY:main /SUBSYSTEM:WINDOWS

if errorlevel 1 (
    echo.
    echo [ERROR] Build failed! Make sure "C++/CLI support" and ".NET Framework 4.8" are installed.
    exit /b 1
)

echo.
echo [SUCCESS] Built MultiHeadCNN_App.exe successfully!
echo Run MultiHeadCNN_App.exe to start the application.
endlocal
