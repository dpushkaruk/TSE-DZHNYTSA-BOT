# Registers scripts\ingest.ps1 as a daily Windows task for the current user (runs only
# while the user is logged in, because Docker Desktop needs the session). Default 09:00:
# by then the previous Kyiv day is complete. If the laptop was off at 09:00, the task runs
# at the next logon (StartWhenAvailable).
#   powershell -ExecutionPolicy Bypass -File scripts\schedule_ingest.ps1 [-At 09:00]
#   Unregister-ScheduledTask -TaskName DzhynsaDailyIngest      # to remove it
param([string]$At = "09:00")
$script = Join-Path $PSScriptRoot "ingest.ps1"
$action = New-ScheduledTaskAction -Execute "powershell.exe" `
    -Argument "-NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File `"$script`"" `
    -WorkingDirectory (Split-Path -Parent $PSScriptRoot)
$trigger = New-ScheduledTaskTrigger -Daily -At $At
$settings = New-ScheduledTaskSettingsSet -StartWhenAvailable -ExecutionTimeLimit (New-TimeSpan -Hours 1)
Register-ScheduledTask -TaskName "DzhynsaDailyIngest" -Action $action -Trigger $trigger `
    -Settings $settings -Description "TSE_DZHYNSA_BOT: Airflow ingest_daily for yesterday, then stop Airflow" -Force |
    Select-Object TaskName, State
