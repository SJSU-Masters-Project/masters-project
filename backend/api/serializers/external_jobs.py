from rest_framework import serializers


class ExternalJobOut(serializers.Serializer):
    id = serializers.CharField()
    source = serializers.CharField()
    company_name = serializers.CharField()
    title = serializers.CharField()
    location = serializers.CharField(allow_null=True)
    work_mode = serializers.CharField(allow_null=True)
    employment_type = serializers.CharField(allow_null=True)
    apply_url = serializers.URLField()
    posted_at = serializers.CharField(allow_null=True)
    last_seen_at = serializers.CharField()


class ExternalJobListOut(serializers.Serializer):
    items = ExternalJobOut(many=True)
    total = serializers.IntegerField()
    limit = serializers.IntegerField()
    offset = serializers.IntegerField()
