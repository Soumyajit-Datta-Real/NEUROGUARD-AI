@echo off
setlocal
set "ROOT=%~dp0"
set "BACKEND_URL=http://127.0.0.1:8000/api/v1/health"
set "FRONTEND_URL=http://127.0.0.1:5173"

if not exist "%ROOT%backend\.venv\Scripts\python.exe" (
    echo Backend Python environment was not found:
    echo   %ROOT%backend\.venv
    echo Install the backend requirements from the README first.
    pause
    exit /b 1
)

if not exist "%ROOT%frontend\node_modules\vite\bin\vite.js" (
    echo Frontend dependencies were not found.
    echo Run npm install in the frontend folder, then try again.
    pause
    exit /b 1
)

where npm.cmd >nul 2>&1
if errorlevel 1 (
    echo npm was not found. Install Node.js 20 or newer and reopen this file.
    pause
    exit /b 1
)

echo Starting NEUROGUARD AI...

call :backend_ready
if errorlevel 1 (
    call :port_8000_open
    if not errorlevel 1 (
        echo Port 8000 is occupied, but the NEUROGUARD API is not responding.
        echo Close the unrelated or stale process using that port, then retry.
        pause
        exit /b 1
    )
    echo Starting backend in a new terminal...
    start "NEUROGUARD AI - Backend" /D "%ROOT%backend" cmd.exe /k ""%ROOT%backend\.venv\Scripts\python.exe" -m uvicorn app.main:app --reload --host 127.0.0.1 --port 8000"
    call :wait_for_backend
    if errorlevel 1 (
        echo The backend did not become ready. Check its terminal for the error.
        pause
        exit /b 1
    )
) else (
    echo Backend is already running; reusing it.
)

call :frontend_ready
if errorlevel 1 (
    call :port_5173_open
    if not errorlevel 1 (
        echo Port 5173 is occupied, but the frontend is not responding.
        echo Close the unrelated or stale process using that port, then retry.
        pause
        exit /b 1
    )
    echo Starting frontend in a new terminal...
    start "NEUROGUARD AI - Frontend" /D "%ROOT%frontend" cmd.exe /k "npm.cmd run dev -- --host 127.0.0.1 --port 5173 --strictPort"
    call :wait_for_frontend
    if errorlevel 1 (
        echo The frontend did not become ready. Check its terminal for the error.
        pause
        exit /b 1
    )
) else (
    echo Frontend is already running; reusing it.
)

echo.
echo NEUROGUARD AI is ready at %FRONTEND_URL%
start "" "%FRONTEND_URL%"
echo Keep the backend and frontend terminal windows open while using the app.
exit /b 0

:backend_ready
powershell.exe -NoProfile -ExecutionPolicy Bypass -Command "try { $response = Invoke-WebRequest -UseBasicParsing -TimeoutSec 2 '%BACKEND_URL%'; if ($response.StatusCode -eq 200) { exit 0 } } catch {}; exit 1" >nul 2>&1
exit /b %errorlevel%

:frontend_ready
powershell.exe -NoProfile -ExecutionPolicy Bypass -Command "try { $response = Invoke-WebRequest -UseBasicParsing -TimeoutSec 2 '%FRONTEND_URL%'; if ($response.StatusCode -eq 200) { exit 0 } } catch {}; exit 1" >nul 2>&1
exit /b %errorlevel%

:port_8000_open
powershell.exe -NoProfile -ExecutionPolicy Bypass -Command "$client = New-Object Net.Sockets.TcpClient; try { $client.Connect('127.0.0.1', 8000); exit 0 } catch { exit 1 } finally { $client.Dispose() }" >nul 2>&1
exit /b %errorlevel%

:port_5173_open
powershell.exe -NoProfile -ExecutionPolicy Bypass -Command "$client = New-Object Net.Sockets.TcpClient; try { $client.Connect('127.0.0.1', 5173); exit 0 } catch { exit 1 } finally { $client.Dispose() }" >nul 2>&1
exit /b %errorlevel%

:wait_for_backend
powershell.exe -NoProfile -ExecutionPolicy Bypass -Command "$deadline = (Get-Date).AddSeconds(60); do { try { $response = Invoke-WebRequest -UseBasicParsing -TimeoutSec 2 '%BACKEND_URL%'; if ($response.StatusCode -eq 200) { exit 0 } } catch {}; Start-Sleep -Seconds 1 } while ((Get-Date) -lt $deadline); exit 1" >nul 2>&1
exit /b %errorlevel%

:wait_for_frontend
powershell.exe -NoProfile -ExecutionPolicy Bypass -Command "$deadline = (Get-Date).AddSeconds(60); do { try { $response = Invoke-WebRequest -UseBasicParsing -TimeoutSec 2 '%FRONTEND_URL%'; if ($response.StatusCode -eq 200) { exit 0 } } catch {}; Start-Sleep -Seconds 1 } while ((Get-Date) -lt $deadline); exit 1" >nul 2>&1
exit /b %errorlevel%
