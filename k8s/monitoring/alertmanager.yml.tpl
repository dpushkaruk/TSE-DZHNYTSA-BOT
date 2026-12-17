# Rendered by scripts/up.ps1 into Secret alertmanager-config: __TELEGRAM_BOT_TOKEN__ and
# __TELEGRAM_CHAT_ID__ come from .env and are never committed.
route:
  receiver: telegram
  group_by: [alertname, feature]
  group_wait: 10s
  group_interval: 5m
  repeat_interval: 4h
receivers:
  - name: telegram
    telegram_configs:
      - bot_token: "__TELEGRAM_BOT_TOKEN__"
        chat_id: __TELEGRAM_CHAT_ID__
        send_resolved: true
        parse_mode: HTML
        message: |-
          {{ range .Alerts }}<b>{{ if eq .Status "firing" }}🔴{{ else }}✅{{ end }} {{ .Labels.alertname }}</b>
          {{ .Annotations.summary }}
          {{ if .Annotations.runbook }}{{ .Annotations.runbook }}{{ end }}
          {{ end }}
