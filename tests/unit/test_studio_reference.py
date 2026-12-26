"""A studio style must accept the project's reference profile, not only a ReferenceStyle."""

from engine.creative_director.studio_edit import studio_for
from engine.reference_intelligence.models import ProjectReferenceProfile


def test_studio_style_blends_a_project_reference_profile() -> None:
    profile = ProjectReferenceProfile(references_dir="references", item_count=1)
    studio = studio_for("auto", "travel", {}, reference=profile)
    assert studio is not None
