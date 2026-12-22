#!/usr/bin/env bash
# Télécharge les transcriptions communautaires du Liber Primus dans ./sources
# (elles ne sont pas redistribuées dans ce dépôt).
#   relikd/LiberPrayground : transcriptions vérifiées rune par rune, images des pages,
#                            corpus de référence (Guerre et Paix translittéré en runes).
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p sources
if [ ! -d sources/LiberPrayground/.git ]; then
  git clone --quiet --depth 1 https://github.com/relikd/LiberPrayground.git sources/LiberPrayground
fi
echo "sources prêtes"
