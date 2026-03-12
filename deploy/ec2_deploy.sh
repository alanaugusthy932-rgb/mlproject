#!/usr/bin/env bash

set -euo pipefail

APP_ROOT="/home/ubuntu/mlproject"
SERVICE_ROOT="/etc/systemd/system"

declare -A APPS=(
  [mlr]="MLR:5001"
  [logistics]="Logistics:5002"
  [polynomial]="polynomial:5003"
  [combined_models]="Combined_Models:5004"
  [knn]="KNN:5005"
)

sudo apt-get update
sudo apt-get install -y python3-venv python3-pip git

if [ ! -d "$APP_ROOT/.git" ]; then
  git clone https://github.com/alanaugusthy932-rgb/mlproject.git "$APP_ROOT"
else
  git -C "$APP_ROOT" fetch origin
  git -C "$APP_ROOT" reset --hard origin/main
fi

python3 -m venv "$APP_ROOT/.venv"
"$APP_ROOT/.venv/bin/pip" install --upgrade pip
"$APP_ROOT/.venv/bin/pip" install -r "$APP_ROOT/requirements.txt"

for service_name in "${!APPS[@]}"; do
  IFS=":" read -r app_dir port <<< "${APPS[$service_name]}"
  sudo tee "$SERVICE_ROOT/${service_name}.service" > /dev/null <<EOF
[Unit]
Description=${service_name} flask service
After=network.target

[Service]
User=ubuntu
WorkingDirectory=${APP_ROOT}/${app_dir}
Environment=PORT=${port}
Environment=HOST=0.0.0.0
Environment=FLASK_DEBUG=0
ExecStart=${APP_ROOT}/.venv/bin/gunicorn --workers 2 --bind 0.0.0.0:${port} app:app
Restart=always

[Install]
WantedBy=multi-user.target
EOF
done

sudo systemctl daemon-reload

for service_name in "${!APPS[@]}"; do
  sudo systemctl enable "${service_name}.service"
  sudo systemctl restart "${service_name}.service"
done

sudo ss -tulpn | grep -E ':500[1-5]\b'
