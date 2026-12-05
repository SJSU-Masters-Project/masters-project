#!/usr/bin/env bash
# Install one tagged release of the screening service on this host, without starting anything.
#
#   sudo deploy/screening/install.sh <screening-vX.Y.Z> <worker|services>
#
# Fetches the tag from GitHub, installs its locked environment under /opt/screening/releases/<tag>, fetches the
# pinned models and ESCO files (checked by hash) into /var/lib/screening, installs the systemd units for the
# host's role and points /opt/screening/current at the release. Used by setup.sh on a new host and by deploy.sh.
set -euo pipefail
TAG=${1:?tag}
ROLE=${2:?worker or services}
[[ $TAG =~ ^screening-v[0-9]+\.[0-9]+\.[0-9]+$ ]] || { echo "refused: $TAG is not a screening-v tag" >&2; exit 2; }
REPO=${SCREENING_REPO:-https://github.com/SJSU-Masters-Project/masters-project.git}
RELEASE=/opt/screening/releases/$TAG
DATA=/var/lib/screening

id screening >/dev/null 2>&1 || useradd --system --home-dir $DATA --shell /sbin/nologin screening
install -d -o screening -g screening $DATA /opt/screening/releases
command -v uv >/dev/null || { curl -LsSf https://astral.sh/uv/0.11.7/install.sh | env UV_INSTALL_DIR=/usr/local/bin sh; }

if [[ ! -d $RELEASE ]]; then
  tmp=$(mktemp -d)
  git clone --quiet --depth 1 --branch "$TAG" "$REPO" "$tmp/repo"
  cp -r "$tmp/repo/services/screening" "$RELEASE.part"
  cp -r "$tmp/repo/deploy/screening" "$RELEASE.part/deploy"
  git -C "$tmp/repo" rev-parse HEAD > "$RELEASE.part/COMMIT"
  rm -rf "$tmp"
  (cd "$RELEASE.part" && UV_PROJECT_ENVIRONMENT=.venv uv sync --frozen --no-dev --python 3.12)
  chown -R screening:screening "$RELEASE.part"
  mv "$RELEASE.part" "$RELEASE"
fi
# models and ESCO at their pinned revisions; a hash mismatch stops the install
sudo -u screening env SCREENING_DATA=$DATA HF_HOME=$DATA/hf "$RELEASE/.venv/bin/python" -m screening.assets \
  --check 2>/dev/null || sudo -u screening env SCREENING_DATA=$DATA HF_HOME=$DATA/hf \
  "$RELEASE/.venv/bin/python" -m screening.assets

if [[ $ROLE == worker ]]; then units=(screening-worker); else units=(screening-purge screening-services-scheduler); fi
for u in "${units[@]}"; do install -m 0644 "$RELEASE/deploy/$u.service" /etc/systemd/system/; done
systemctl daemon-reload
ln -sfn "$RELEASE" /opt/screening/current.new && mv -T /opt/screening/current.new /opt/screening/current
echo "installed $TAG ($(cat "$RELEASE/COMMIT")) for the $ROLE role; nothing started"
