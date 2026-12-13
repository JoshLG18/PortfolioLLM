#!/usr/bin/env bash
# One-time setup for a fresh Ubuntu VM (Oracle Cloud Always Free ARM or x86 both work).
# Run as a normal user with sudo:  bash deploy/vps/setup.sh
set -euo pipefail

# Docker + compose plugin, via Docker's official convenience script
if ! command -v docker >/dev/null; then
  curl -fsSL https://get.docker.com | sudo sh
  sudo usermod -aG docker "$USER"
fi

# Oracle's Ubuntu images ship iptables rules that reject 80/443 even after you open them in the
# cloud console, so open them on the host too.
if sudo iptables -L INPUT -n 2>/dev/null | grep -q REJECT; then
  sudo iptables -I INPUT 5 -p tcp --dport 80 -j ACCEPT
  sudo iptables -I INPUT 5 -p tcp --dport 443 -j ACCEPT
  sudo apt-get install -y iptables-persistent >/dev/null && sudo netfilter-persistent save
fi

cat <<MSG

Docker is ready. Next:
  1. cp .env.example .env   # fill in GEMINI_API_KEY, GITHUB_TOKEN, and SITE_ADDRESS (or TUNNEL_TOKEN)
  2. Log out and back in once so the docker group applies
  3. docker compose -f docker-compose.yml -f docker-compose.prod.yml --profile https up -d --build
     (use --profile tunnel instead if you're using a Cloudflare Tunnel)
Also open ports 80 and 443 in the cloud provider's firewall / security list.
MSG
