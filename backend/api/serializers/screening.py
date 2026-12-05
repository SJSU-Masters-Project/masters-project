from rest_framework import serializers


class ScreeningStatusOut(serializers.Serializer):
    enabled = serializers.BooleanField()
    version = serializers.CharField(allow_null=True)
    agents = serializers.BooleanField()
    qualified = serializers.BooleanField()


class ResumeSkillOut(serializers.Serializer):
    label = serializers.CharField()
    esco_uri = serializers.CharField()
    span = serializers.CharField()
    sentence = serializers.CharField()
    source = serializers.ChoiceField(choices=["linked", "resolved"])
    score = serializers.FloatField(allow_null=True)
    passage_title = serializers.CharField(allow_null=True, required=False)
    passage_url = serializers.CharField(allow_null=True, required=False)
    passage_licence = serializers.CharField(allow_null=True, required=False)
    hidden = serializers.BooleanField(required=False)


class UnlinkedOut(serializers.Serializer):
    span = serializers.CharField()
    sentence = serializers.CharField()
    outcome = serializers.CharField(allow_null=True)


class SkillsResumeOut(serializers.Serializer):
    id = serializers.CharField()
    filename = serializers.CharField()
    text_status = serializers.CharField()
    text_failure = serializers.CharField(allow_null=True)
    language_flag = serializers.CharField(allow_null=True)


class MeSkillsOut(serializers.Serializer):
    state = serializers.ChoiceField(
        choices=["no_resume", "pending", "processing", "empty", "failed", "ready"]
    )
    resume = SkillsResumeOut(allow_null=True)
    resolved = serializers.BooleanField()
    skills = ResumeSkillOut(many=True)
    unlinked = UnlinkedOut(many=True)
    declared = serializers.ListField(child=serializers.CharField())
