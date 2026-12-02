"""DRF serializers for Screening v1 request validation and OpenAPI documentation."""

from rest_framework import serializers


class ScreeningRunCreateIn(serializers.Serializer):
    job_id = serializers.CharField(required=True, allow_blank=False, trim_whitespace=True)


class ScreeningRunCreateOut(serializers.Serializer):
    run_id = serializers.CharField()
    status = serializers.CharField()
    candidate_id = serializers.CharField()
    job_id = serializers.CharField()
    execution_mode = serializers.CharField()


class ScreeningErrorOut(serializers.Serializer):
    code = serializers.CharField()
    message = serializers.CharField()


class ScreeningConfigScoreOut(serializers.Serializer):
    status = serializers.CharField()
    score = serializers.FloatField(allow_null=True)
    advances = serializers.BooleanField(allow_null=True)


class ScreeningConfigurationsOut(serializers.Serializer):
    B = ScreeningConfigScoreOut()
    BU = ScreeningConfigScoreOut()
    BT = ScreeningConfigScoreOut()
    BTU = ScreeningConfigScoreOut()


class ScreeningStageOut(serializers.Serializer):
    status = serializers.CharField()
    reason = serializers.CharField(allow_null=True)


class ScreeningStagesOut(serializers.Serializer):
    B = ScreeningStageOut()
    U = ScreeningStageOut()
    T_base = ScreeningStageOut()
    T_both = ScreeningStageOut()


class ScreeningSourceQuoteOut(serializers.Serializer):
    source_kind = serializers.CharField()
    source_id = serializers.CharField()
    text_sha256 = serializers.CharField()
    quote = serializers.CharField()
    start = serializers.IntegerField()
    end = serializers.IntegerField()


class ScreeningRequirementOut(serializers.Serializer):
    uri = serializers.CharField()
    label = serializers.CharField()
    weight = serializers.FloatField()
    source_mentions = ScreeningSourceQuoteOut(many=True)


class ScreeningEvidenceOut(serializers.Serializer):
    evidence_id = serializers.CharField()
    origin = serializers.CharField()
    uri = serializers.CharField(allow_null=True)
    credit = serializers.FloatField()
    status = serializers.CharField()
    source = ScreeningSourceQuoteOut(allow_null=True)
    relation = serializers.CharField(allow_null=True)
    supporting_uri = serializers.CharField(allow_null=True)
    call_id = serializers.CharField(allow_null=True)
    knowledge_citation = serializers.DictField(allow_null=True)


class ScreeningCreditsMapOut(serializers.Serializer):
    B = serializers.FloatField(allow_null=True)
    BU = serializers.FloatField(allow_null=True)
    BT = serializers.FloatField(allow_null=True)
    BTU = serializers.FloatField(allow_null=True)


class ScreeningContributionOut(serializers.Serializer):
    requirement_uri = serializers.CharField()
    requirement_weight = serializers.FloatField()
    credits = ScreeningCreditsMapOut()


class ScreeningResultOut(serializers.Serializer):
    schema_version = serializers.CharField()
    execution_mode = serializers.CharField()
    method = serializers.CharField()
    threshold = serializers.FloatField()
    omega = serializers.FloatField()
    configurations = ScreeningConfigurationsOut()
    stages = ScreeningStagesOut()
    requirements = ScreeningRequirementOut(many=True)
    evidence = ScreeningEvidenceOut(many=True)
    contributions = ScreeningContributionOut(many=True)
    provenance = serializers.DictField()
    limitations = serializers.ListField(child=serializers.CharField())


class ScreeningRunDetailOut(serializers.Serializer):
    run_id = serializers.CharField()
    status = serializers.CharField()
    candidate_id = serializers.CharField()
    job_id = serializers.CharField()
    execution_mode = serializers.CharField()
    candidate_revision = serializers.CharField()
    job_revision = serializers.CharField()
    created_at = serializers.CharField()
    started_at = serializers.CharField(allow_null=True)
    finished_at = serializers.CharField(allow_null=True)
    progress = serializers.DictField(allow_null=True)
    result = ScreeningResultOut(allow_null=True)
    error = ScreeningErrorOut(allow_null=True)


class ScreeningCapabilitiesStagesOut(serializers.Serializer):
    B = ScreeningStageOut()
    U = ScreeningStageOut()
    T = ScreeningStageOut()


class ScreeningCapabilitiesOut(serializers.Serializer):
    schema_version = serializers.CharField()
    worker_status = serializers.CharField()
    updated_at = serializers.CharField(allow_null=True)
    stages = ScreeningCapabilitiesStagesOut()
