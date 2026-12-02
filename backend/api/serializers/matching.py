"""DRF serializers for Matching v1 request/query validation and OpenAPI responses."""

from rest_framework import serializers

from api.serializers.jobs import JobOut


class ModelMetadataOut(serializers.Serializer):
    name = serializers.CharField()
    checkpoint = serializers.CharField()
    revision = serializers.CharField()
    score_type = serializers.CharField()
    experimental = serializers.BooleanField(required=False)
    provenance = serializers.DictField(required=False)


class RunErrorOut(serializers.Serializer):
    code = serializers.CharField()
    message = serializers.CharField()


class MatchingRunCreateIn(serializers.Serializer):
    model = serializers.CharField(required=False)


class MatchingRunCreateOut(serializers.Serializer):
    run_id = serializers.CharField()
    status = serializers.CharField()
    model = ModelMetadataOut()
    candidate_id = serializers.CharField()


class MatchingRunDetailOut(serializers.Serializer):
    run_id = serializers.CharField()
    status = serializers.CharField()
    model = ModelMetadataOut()
    candidate_id = serializers.CharField()
    created_at = serializers.CharField()
    started_at = serializers.CharField(allow_null=True)
    finished_at = serializers.CharField(allow_null=True)
    result_count = serializers.IntegerField()
    error = RunErrorOut(allow_null=True)


class MatchItemOut(serializers.Serializer):
    job = JobOut()
    score = serializers.FloatField()
    rank = serializers.IntegerField()
    evidence_status = serializers.CharField()


class MatchListOut(serializers.Serializer):
    run_id = serializers.CharField(allow_null=True)
    status = serializers.CharField()
    model = ModelMetadataOut(allow_null=True)
    items = MatchItemOut(many=True)
    total = serializers.IntegerField()
    limit = serializers.IntegerField()
    offset = serializers.IntegerField()


class ExplanationQueryIn(serializers.Serializer):
    job_id = serializers.CharField(required=True, allow_blank=False, trim_whitespace=True)
    candidate_id = serializers.CharField(required=True, allow_blank=False, trim_whitespace=True)
    run_id = serializers.CharField(required=False, allow_blank=True, trim_whitespace=True)


class EvidenceItemOut(serializers.Serializer):
    requirement = serializers.CharField()
    skill = serializers.CharField()
    status = serializers.CharField()
    source_kind = serializers.CharField()
    source_id = serializers.CharField()
    text_sha256 = serializers.CharField()
    quote = serializers.CharField()
    start = serializers.IntegerField()
    end = serializers.IntegerField()


class MatchExplanationOut(serializers.Serializer):
    run_id = serializers.CharField()
    candidate_id = serializers.CharField()
    job_id = serializers.CharField()
    model = ModelMetadataOut()
    explanation_status = serializers.CharField()
    evidence_kind = serializers.CharField()
    attribution_method = serializers.CharField()
    matched_skills = serializers.ListField(child=serializers.CharField())
    not_evidenced_skills = serializers.ListField(child=serializers.CharField())
    evidence = EvidenceItemOut(many=True)
    graph_paths = serializers.ListField()


class JobMatchingRunCreateOut(serializers.Serializer):
    run_id = serializers.CharField()
    status = serializers.CharField()
    model = ModelMetadataOut()
    job_id = serializers.CharField()


class JobMatchingRunDetailOut(serializers.Serializer):
    run_id = serializers.CharField()
    status = serializers.CharField()
    model = ModelMetadataOut()
    job_id = serializers.CharField()
    created_at = serializers.CharField()
    started_at = serializers.CharField(allow_null=True)
    finished_at = serializers.CharField(allow_null=True)
    result_count = serializers.IntegerField()
    error = RunErrorOut(allow_null=True)


class PublicCandidateSummaryOut(serializers.Serializer):
    id = serializers.CharField()
    full_name = serializers.CharField(allow_null=True)
    headline = serializers.CharField(allow_null=True)
    location = serializers.CharField(allow_null=True)
    skills = serializers.ListField(child=serializers.CharField())


class JobMatchItemOut(serializers.Serializer):
    candidate = PublicCandidateSummaryOut()
    score = serializers.FloatField()
    rank = serializers.IntegerField()
    evidence_status = serializers.CharField()


class JobMatchListOut(serializers.Serializer):
    run_id = serializers.CharField(allow_null=True)
    status = serializers.CharField()
    model = ModelMetadataOut(allow_null=True)
    job_id = serializers.CharField()
    items = JobMatchItemOut(many=True)
    total = serializers.IntegerField()
    limit = serializers.IntegerField()
    offset = serializers.IntegerField()


class JobExplanationQueryIn(serializers.Serializer):
    candidate_id = serializers.CharField(required=True, allow_blank=False, trim_whitespace=True)
    run_id = serializers.CharField(required=False, allow_blank=True, trim_whitespace=True)
