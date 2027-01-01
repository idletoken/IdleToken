@echo off
setlocal
cd /d "%~dp0.."
if not defined BUILD set "BUILD=build"
if not exist "%BUILD%" mkdir "%BUILD%" || exit /b 1
where gcc >nul 2>&1 || exit /b 1
where windres >nul 2>&1 || exit /b 1
set "CF=-D_GNU_SOURCE -std=gnu11 -O3 -Wall -Wextra -Iinclude -Isrc/platform/win -ffunction-sections -fdata-sections"
gcc %CF% -c src/platform/win/win_compat.c -o "%BUILD%\win_compat.o" || exit /b 1
gcc %CF% -c src/platform/win/win_utf8.c -o "%BUILD%\win_utf8.o" || exit /b 1
windres -I src/platform/win src/platform/win/idletoken_utf8.rc -O coff -o "%BUILD%\utf8.o" || exit /b 1
gcc %CF% -include src/platform/win/win_compat.h -static-libgcc -Wl,--gc-sections ^
  src/coord/local_main.c src/coord/local_sidecar.c src/common/local_net.c ^
  src/common/http.c src/common/resource.c src/common/apiconv.c ^
  "%BUILD%\win_compat.o" "%BUILD%\win_utf8.o" "%BUILD%\utf8.o" ^
  -Wl,-Bstatic -lwinpthread -Wl,-Bdynamic -lws2_32 -lbcrypt -lshell32 ^
  -o "%BUILD%\idletoken-coord-local.exe" || exit /b 1
