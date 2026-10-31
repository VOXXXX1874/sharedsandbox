#!/usr/bin/env bash
set -euo pipefail
directory=${1:?usage: create_certificate.sh DIRECTORY [DNS_NAME]}
hostname=${2:-localhost}
mkdir -p "$directory"
umask 077
openssl req -x509 -newkey rsa:2048 -nodes -days 7 \
  -keyout "$directory/server.key" -out "$directory/server.crt" \
  -subj "/CN=$hostname" -addext "subjectAltName=DNS:$hostname,DNS:localhost,IP:127.0.0.1"
openssl rand -hex 32 > "$directory/token"
