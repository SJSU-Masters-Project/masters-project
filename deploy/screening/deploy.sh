#!/usr/bin/env bash
# Deploy a tagged release on this host; sent by the deploy workflow through AWS Systems Manager.
#
#   sudo deploy/screening/deploy.sh <screening-vX.Y.Z> <worker|services>
#
# The worker role first checks that the release's pipeline version is active or has its activation requested
# (otherwise nothing changes), then stops the running worker (it finishes its task or stops at a batch boundary),
# installs the release and starts it. The services role installs and restarts the purge and services scheduler.
set -euo pipefail
TAG=${1:?tag}
ROLE=${2:?worker or services}
HERE=$(cd "$(dirname "$0")" && pwd)
"$HERE/install.sh" "$TAG" "$ROLE"
RELEASE=/opt/screening/releases/$TAG
VERSION=$(cat "$RELEASE/versions/DEPLOY")
set -a; . /etc/screening/screening.env; set +a
if [[ $ROLE == worker ]]; then
  sudo -u screening --preserve-env "$RELEASE/.venv/bin/python" -m screening.versions check-deploy "$VERSION"
  sed -i "s/^SCREENING_VERSION=.*/SCREENING_VERSION=$VERSION/" /etc/screening/screening.env
  systemctl stop screening-worker || true
  systemctl enable --now screening-worker
  systemctl is-active --quiet screening-worker
else
  systemctl restart screening-purge screening-services-scheduler
  systemctl enable screening-purge screening-services-scheduler
fi
echo "deployed $TAG at version $VERSION on the $ROLE role"
