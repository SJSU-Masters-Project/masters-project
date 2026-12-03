#!/usr/bin/env bash
# Send the screening-deploy document to one environment's screening hosts and wait for the result.
#   deploy/screening/send-deploy.sh <tag> <staging|production>
set -euo pipefail
TAG=${1:?tag}
ENVIRONMENT=${2:?environment}
for role in worker services; do
  id=$(aws ssm send-command --document-name screening-deploy \
    --targets "Key=tag:screening-role,Values=$role" "Key=tag:environment,Values=$ENVIRONMENT" \
    --parameters "tag=$TAG,role=$role" --timeout-seconds 600 --query Command.CommandId --output text)
  echo "sent $TAG to the $ENVIRONMENT $role hosts: command $id"
  for _ in $(seq 1 180); do
    status=$(aws ssm list-commands --command-id "$id" --query 'Commands[0].Status' --output text)
    case $status in
      Success) echo "$role: $status"; break ;;
      Pending|InProgress|Delayed) sleep 30 ;;
      *) echo "$role: $status"; aws ssm list-command-invocations --command-id "$id" --details \
           --query 'CommandInvocations[].CommandPlugins[].Output' --output text | tail -40; exit 1 ;;
    esac
  done
  [[ $status == Success ]] || { echo "$role: timed out"; exit 1; }
done
