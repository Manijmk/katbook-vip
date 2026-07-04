from pydantic import BaseModel, Field
from typing import Literal


class VideoSegmentTag(BaseModel):
    topic:            str
    subtopics:        list[str]
    content_type:     Literal["lecture", "tutorial", "demo", "discussion", "animation"]
    difficulty:       Literal["beginner", "intermediate", "advanced", "expert"]
    grade_level:      str
    subject:          str
    summary:          str
    tags:             list[str]
    speaker_role:     Literal["teacher", "student", "narrator", "unknown"]
    language:         str
    has_visual_content: bool
    confidence:       float = Field(ge=0.0, le=1.0)
