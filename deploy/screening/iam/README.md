# IAM for the screening hosts and deploys

Templates with `${...}` placeholders (`AccountId`, `Region`, `Environment` = staging or production,
`ResumeBucket`, `ParameterKeyArn`), filled in per environment when the roles are created.

| Role | Trust | Policy | Also attached |
|---|---|---|---|
| `screening-worker-<env>` (instance profile) | EC2 | `worker-policy.json` | `AmazonSSMManagedInstanceCore` |
| team services host role (exists) | EC2 | add `services-host-policy.json` | as set by the platform |
| `screening-deploy-<env>` | `deploy-trust.json` (GitHub OIDC, environment `screening-<env>` only) | `deploy-policy.json` | nothing |

Instances are tagged `environment=<env>` and `screening-role=worker` or `screening-role=services`. The deploy role
can send only the `screening-deploy` document, and only to instances carrying both tags of its own environment.
Instance metadata must require IMDSv2 (`HttpTokens=required`), and the worker's security group allows no inbound
traffic.

Check a role before use with the IAM policy simulator, passing the instance tags as context entries:

```bash
aws iam simulate-principal-policy --policy-source-arn <deploy role arn> --action-names ssm:SendCommand \
  --resource-arns arn:aws:ec2:<region>:<account>:instance/<id> \
  --context-entries "ContextKeyName=aws:ResourceTag/environment,ContextKeyValues=production,ContextKeyType=string" \
  "ContextKeyName=aws:ResourceTag/screening-role,ContextKeyValues=worker,ContextKeyType=string"
```

The staging deploy role must be denied for production-tagged instances.
