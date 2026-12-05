#!/usr/bin/env bash
# Prepare a new worker or team services host (Amazon Linux 2023, IMDSv2, the role's instance profile attached)
# and install a release without starting it. Rebuilding a lost host is this script plus the same tag.
#
#   sudo deploy/screening/setup.sh <screening-vX.Y.Z> <worker|services> <staging|production>
#
# Then, on a worker host where no version is active yet: bootstrap the agents-off version through Systems
# Manager (python -m screening.versions bootstrap <id>), deploy the tag, and confirm heartbeats.
set -euo pipefail
TAG=${1:?tag}
ROLE=${2:?worker or services}
ENVIRONMENT=${3:?staging or production}
HERE=$(cd "$(dirname "$0")" && pwd)
dnf install -y -q git python3.12 >/dev/null
install -d -m 0750 /etc/screening
if [[ ! -f /etc/screening/screening.env ]]; then
  sed "s/^SCREENING_ENV=.*/SCREENING_ENV=$ENVIRONMENT/; s/staging/$ENVIRONMENT/g" "$HERE/screening.env.example" \
    > /etc/screening/screening.env
  echo "wrote /etc/screening/screening.env from the example: check the bucket, region and parameter names"
fi
"$HERE/install.sh" "$TAG" "$ROLE"
