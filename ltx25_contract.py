"""Pure LTX-2.5 prompt contracts and host-side validation.

The functions in this module deliberately avoid ComfyUI and Torch imports so
the compiler policy can be regression-tested without loading the UI runtime.
"""

from __future__ import annotations

import math
import re
from typing import Any, Mapping


LTX25_CONTRACT_SCHEMA = "dg-ltx25-contract/1"
LTX25_GENERATION_MODES = (
    "auto",
    "text_to_video",
    "image_to_video",
    "first_last_frame",
)

_MODE_ALIASES = {
    "auto": "auto",
    "automatic": "auto",
    "auto_recommended": "auto",
    "text": "text_to_video",
    "t2v": "text_to_video",
    "text_to_video": "text_to_video",
    "text2video": "text_to_video",
    "image": "image_to_video",
    "i2v": "image_to_video",
    "image_to_video": "image_to_video",
    "image2video": "image_to_video",
    "first_last": "first_last_frame",
    "first_and_last": "first_last_frame",
    "first_last_frame": "first_last_frame",
    "first_last_frames": "first_last_frame",
    "flf": "first_last_frame",
    "flf2v": "first_last_frame",
}

_CUT_RE = re.compile(
    r"\b(?:hard|smash|jump|match|rapid(?:-fire)?|quick)\s+cuts?\b"
    r"(?!\s+to\s+(?:black|white)\b)|"
    r"\bafter\s+(?:a|the)\s+cuts?\b(?!\s+to\s+(?:black|white)\b)|"
    r"\b(?:a|the|another)\s+cuts?\s+(?:reveals?|shows?|switches?|transitions?|"
    r"moves?|jumps?|to(?!\s+(?:black|white)\b))\b|"
    r"\b(?:cuts?|cutting)\s+(?:to(?!\s+(?:black|white)\b)|between|back)\b|"
    r"\bcross[- ]?dissolv(?:e|es|ed|ing)\b|"
    r"\b(?:a|the)\s+(?:dissolve|wipe)\s+(?:reveals?|shows?|transitions?|moves?|to)\b|"
    r"\b(?:image|shot|view|scene|picture|frame|screen|it)\s+"
    r"(?:dissolv(?:e|es|ed|ing)|wipe(?:s|d|ing)?)\b|"
    r"\b(?:image|shot|view|scene|picture|frame|screen|it)\s+fades?\s+(?:into|to)\s+"
    r"(?!(?:black|white|darkness)\b)|"
    r"\b(?:montage|rapid-fire cuts|shot changes?)\b",
    re.IGNORECASE,
)
_NEGATED_CUT_ITEM_PATTERN = (
    r"(?:(?:hard|smash|jump|match|rapid(?:-fire)?|quick)\s+)?cuts?|"
    r"cross[- ]?dissolves?|dissolves?|wipes?|fades?"
)
_NEGATED_EDIT_ACTION_PATTERN = (
    r"(?:us(?:e|es|ed|ing)|mak(?:e|es|ing)|made|perform(?:s|ed|ing)?|"
    r"execut(?:e|es|ed|ing)|introduc(?:e|es|ed|ing))"
)
_NEGATED_CUT_SEQUENCE_RE = re.compile(
    rf"\b(?:no|without|never|not(?!\s+only\b)|avoid(?:s|ed|ing)?|do(?:es)?\s+not|"
    rf"do(?:es)?n['’]?t|must\s+not|should\s+not)\s+(?:any\s+)?(?:a\s+|an\s+|the\s+)?"
    rf"(?:{_NEGATED_EDIT_ACTION_PATTERN}\s+)?(?:any\s+)?(?:a\s+|an\s+|the\s+)?"
    rf"(?P<items>(?:{_NEGATED_CUT_ITEM_PATTERN})"
    rf"(?:\s*(?:,\s*(?:and|or|nor)?|and|or|nor|/)\s*(?:{_NEGATED_CUT_ITEM_PATTERN}))*)",
    re.IGNORECASE,
)
_SHOT_VIEWPOINT_INSERT_PATTERN = (
    r"(?:\s*,?\s*(?:at\s+|from\s+)?(?:eye[- ]level|front[- ]facing|"
    r"back[- ]facing|side(?:[- ]view)?|rear(?:[- ]view)?|low[- ]angle|"
    r"high[- ]angle|slightly\s+(?:low[- ]angle|high[- ]angle)|top[- ]down|"
    r"overhead|three[- ]quarter|over[- ]the[- ]shoulder|pov)"
    r"(?:\s+(?:angle|view))?)?"
)
_SHOT_NOUN_RE = re.compile(
    rf"\b(?:(?:extreme[- ]+wide|wide|medium|medium[- ]+wide|long|establishing|"
    rf"medium[- ]+close){_SHOT_VIEWPOINT_INSERT_PATTERN}|(?:extreme\s+)?(?:tight\s+)?"
    rf"close[- ]?up|full[- ]body|insert|over[- ]the[- ]shoulder|pov)[- ]+shot\b",
    re.IGNORECASE,
)
_SHOT_SCALE_RE = re.compile(
    rf"\b(?:"
    rf"(?:extreme[- ]+wide|wide|medium|medium[- ]+wide|long|establishing)"
    rf"{_SHOT_VIEWPOINT_INSERT_PATTERN}[- ]+(?:shot|view|composition)|"
    rf"medium[- ]+close{_SHOT_VIEWPOINT_INSERT_PATTERN}[- ]+shot|"
    rf"(?:extreme[- ]+close[- ]+up|tight[- ]+close[- ]+up|"
    rf"medium[- ]+close[- ]+up|close[- ]+up)(?:[- ]+shot)?|"
    rf"full[- ]+body(?:[- ]+shot)?"
    rf")\b",
    re.IGNORECASE,
)
_SHOT_SCALE_OBJECT_MODIFIER_RE = re.compile(
    r"^\s+(?:portrait|photo(?:graph)?|image|picture|texture|print|painting|"
    r"illustration|artwork|graphic|logo|pattern|detail)\b",
    re.IGNORECASE,
)
_SHOT_SCALE_EXPLICIT_SUFFIX_RE = re.compile(
    r"^\s+(?:shot|view|composition|of\b|frames?|shows?|captures?|holds?|centers?)\b",
    re.IGNORECASE,
)
_SHOT_SCALE_EXPLICIT_PREFIX_RE = re.compile(
    r"\b(?:in|as|from)\s+(?:an?\s+)?$",
    re.IGNORECASE,
)
_SHOT_SCALE_DESTINATION_CUE_RE = re.compile(
    r"(?:"
    r"\b(?:ends?|ending|finishes?|finishing|settles?|settling|arrives?|arriving|"
    r"resolves?|resolving|culminates?|culminating|concludes?|concluding)\b"
    r"[^.!?;]{0,96}\b(?:in|into|on|at|as|with)\s+(?:an?\s+)?"
    r"(?:(?:tighter|wider|closer|looser)\s+)?|"
    r"\b(?:push(?:es|ed|ing)?|pull(?:s|ed|ing)?|doll(?:y|ies|ied|ying)|"
    r"zoom(?:s|ed|ing)?|mov(?:e|es|ed|ing)|glid(?:e|es|ed|ing)|"
    r"transition(?:s|ed|ing)?|shift(?:s|ed|ing)?|tighten(?:s|ed|ing)?|"
    r"widen(?:s|ed|ing)?|refram(?:e|es|ed|ing)|evolv(?:e|es|ed|ing))\b"
    r"[^.!?;]{0,96}\b(?:to|into|toward(?:s)?|until|as)\s+(?:an?\s+)?"
    r"(?:(?:tighter|wider|closer|looser)\s+)?|"
    r"\b(?:becomes?|becoming|reaches?|reaching)\s+(?:an?\s+)?"
    r"(?:(?:tighter|wider|closer|looser)\s+)?"
    r")$",
    re.IGNORECASE,
)
_SHOT_SCALE_DIRECT_DESTINATION_RE = re.compile(
    r"\b(?:to|into|toward(?:s)?|until)\s+(?:an?\s+)?"
    r"(?:(?:tighter|wider|closer|looser)\s+)?$",
    re.IGNORECASE,
)
_UNAMBIGUOUS_EDIT_MATCH_RE = re.compile(
    r"\b(?:hard|smash|jump|match|rapid(?:-fire)?|quick)\s+cuts?\b|"
    r"\bcross[- ]?dissolv(?:e|es|ed|ing)\b|"
    r"\b(?:a|the)\s+(?:dissolve|wipe)\b|"
    r"\b(?:image|shot|view|scene|picture|frame|screen|it)\s+"
    r"(?:dissolv(?:e|es|ed|ing)|wipe(?:s|d|ing)?|fades?)\b|"
    r"\b(?:montage|rapid-fire cuts|shot changes?)\b",
    re.IGNORECASE,
)
_EDITORIAL_CUT_SUBJECT_RE = re.compile(
    r"\b(?:camera|image|shot|view|scene|picture|frame|screen|edit|editor|film|video|"
    r"sequence|we)\b(?:\s+\w+){0,3}\s*$",
    re.IGNORECASE,
)
_EDITORIAL_IMPERATIVE_PREFIX_RE = re.compile(
    r"^\s*(?:(?:then|next|now|finally|immediately|subsequently|afterward)\s*[,;:]?\s*)?$",
    re.IGNORECASE,
)
_EDITORIAL_DESTINATION_RE = re.compile(
    r"\b(?:(?:new|another|second|next|different)\s+)?"
    r"(?:shot|scene|view|framing|frame|image|picture|composition)\b",
    re.IGNORECASE,
)
_EDITORIAL_SHOT_CATEGORY_RE = re.compile(
    r"\b(?:pov|over[- ]the[- ]shoulder(?:\s+shot)?|insert\s+shot)\b",
    re.IGNORECASE,
)
_CAMERA_MOTION_ITEM_PATTERN = (
    r"(?:tracking\s+shot|whip[- ]pan(?:s|ned|ning)?|"
    r"push(?:es|ed|ing)?(?:[- ]in)?|pull(?:s|ed|ing)?(?:[- ]back)?|"
    r"mov(?:e|es|ed|ing)|"
    r"doll(?:y|ies|ied|ying)(?:[- ]?(?:in|out|forward|back(?:ward)?))?|"
    r"pan(?:s|ned|ning)?|tilt(?:s|ed|ing)?|"
    r"track(?:s|ed|ing)?|truck(?:s|ed|ing)?|follow(?:s|ed|ing)?|"
    r"glid(?:e|es|ed|ing)|sweep(?:s|ed|ing)?|drift(?:s|ed|ing)?|slid(?:e|es|ing)|"
    r"pedestal(?:s|ed|ing)?|boom(?:s|ed|ing)?|crane(?:s|ed|ing)?|"
    r"ris(?:e|es|ing)|rose|descend(?:s|ed|ing)?|"
    r"arc(?:s|ed|ing)?|orbit(?:s|ed|ing)?|circl(?:e|es|ed|ing)|"
    r"zoom(?:s|ed|ing)?|roll(?:s|ed|ing)?|rotat(?:e|es|ed|ing)|"
    r"shak(?:e|es|ing)|shook)"
)
_CAMERA_MOTION_CANDIDATE_RE = re.compile(
    rf"\b(?P<phrase>{_CAMERA_MOTION_ITEM_PATTERN})\b",
    re.IGNORECASE,
)
_CAMERA_MOTION_MODIFIER_PATTERN = (
    r"(?:very|slow|slowly|fast|quick|quickly|brisk|briskly|rapid|rapidly|"
    r"energetic|energetically|assertive|assertively|dynamic|dynamically|"
    r"gentle|gently|smooth|smoothly|gradual|gradually|"
    r"steady|steadily|subtle|subtly|brief|briefly|seamless|seamlessly|slight|slightly|"
    r"controlled|deliberate|deliberately|continuous|cinematic)"
)
_NEGATED_CAMERA_ITEM_PATTERN = (
    rf"(?:(?:a|an|the|any)\s+)?"
    rf"(?:camera\s+)?"
    rf"(?:(?:us(?:e|es|ed|ing)|perform(?:s|ed|ing)?|mak(?:e|es|ing)|made|"
    rf"execut(?:e|es|ed|ing)|allow(?:s|ed|ing)?|permit(?:s|ted|ting)?|"
    rf"let(?:s|ting)?)\s+)?"
    rf"(?:(?:a|an|the|any)\s+)?"
    rf"(?:{_CAMERA_MOTION_MODIFIER_PATTERN}\s+)*"
    rf"(?:camera\s+)?"
    rf"(?:(?:to|from)\s+)?"
    rf"(?:{_CAMERA_MOTION_MODIFIER_PATTERN}\s+)*"
    rf"{_CAMERA_MOTION_ITEM_PATTERN}(?:\s+(?:shot|move|movement))?"
)
_NEGATED_CAMERA_SEQUENCE_RE = re.compile(
    rf"\b(?:no|without|never|not(?!\s+only\b)|avoid(?:s|ed|ing)?|do(?:es)?\s+not|"
    rf"do(?:es)?n['’]?t|(?:is|are|was|were)\s+not|(?:is|are|was|were)n['’]?t|"
    rf"cannot|can['’]?t|must\s+not|should\s+not|"
    rf"forbid(?:s|den)?|prohibit(?:s|ed)?)\s+"
    rf"(?P<items>{_NEGATED_CAMERA_ITEM_PATTERN}"
    rf"(?:\s*(?:,\s*(?:and|or|nor)?|and|or|nor|/)\s*{_NEGATED_CAMERA_ITEM_PATTERN})*)",
    re.IGNORECASE,
)
_CAMERA_SUPPORT_RE = re.compile(
    r"\b(?:steadicam|gimbal|handheld|tripod|shoulder[- ]mounted|jib|drone|stabili[sz]ed)\b",
    re.IGNORECASE,
)
_CAMERA_BINDING_TAIL_RE = re.compile(
    rf"\b(?:camera|view|framing|lens|shot)\b"
    rf"(?:\s+(?:is|as\s+it|it|begins?|starts?|continues?|"
    rf"then|now|still|never|not|only|do(?:es)?\s+not|do(?:es)?n['’]?t|to|by|a|an|the|"
    rf"{_CAMERA_MOTION_MODIFIER_PATTERN}))*\s*$",
    re.IGNORECASE,
)
_CAMERA_NOMINAL_PREFIX_RE = re.compile(
    rf"\b(?:a|an|the)\s+(?:{_CAMERA_MOTION_MODIFIER_PATTERN}\s+)+(?:camera\s+)?$",
    re.IGNORECASE,
)
_CAMERA_NOMINAL_SUFFIX_RE = re.compile(
    r"^\s+(?:left|right|up(?:ward)?|down(?:ward)?|forward|back(?:ward)?|"
    r"toward|away|across|along|around|past|through|into|out\b)",
    re.IGNORECASE,
)
_CAMERA_EQUIPMENT_SUFFIX_RE = re.compile(
    r"^[- ]+(?:shutter|artifact|marker|lens|arm|track|rail|rig|support|system|device|"
    r"hardware|head|handle|cage)\b",
    re.IGNORECASE,
)
_CAMERA_POSTPOSED_RE = re.compile(
    r"^\s+(?:camera|shot|view|framing)\b",
    re.IGNORECASE,
)
_CAMERA_VIEWPOINT_BRIDGE_PATTERN = (
    r"(?:\s+(?:at|from)\s+(?:an?\s+)?(?:eye[- ]level|low[- ]angle|high[- ]angle|"
    r"front(?:al)?|side|rear|overhead|top[- ]down|three[- ]quarter)(?:\s+(?:angle|view))?)?"
)
_CAMERA_CONTINUATION_RE = re.compile(
    r"^\s*(?:(?:and|or|then|next|afterward|subsequently|finally|while|as|simultaneously|"
    r"but|yet|instead|only|"
    r"smoothly|slowly|quickly|briskly|rapidly|energetically|assertively|dynamically|"
    r"gently|gradually|steadily|subtly|briefly|seamlessly|slightly|"
    r"further|also|still|now|left|right|up(?:ward)?|down(?:ward)?|forward|back(?:ward)?|"
    r"in|out|away|it|camera|the\s+camera|continues?|continuing|begins?|starts?|"
    r"keeps?|moves?|transitions?|shifts?)\b[\s,]*)*$",
    re.IGNORECASE,
)
_CAMERA_SEQUENTIAL_RE = re.compile(
    r"\b(?:then|next|before|after|later|afterward|subsequently|finally|followed\s+by|"
    r"but\s+instead|yet|transitions?\s+to|shifts?\s+to|ends?\s+with|ending\s+with|"
    r"settles?\s+into)\b",
    re.IGNORECASE,
)
_CAMERA_STATE_PATTERNS = (
    re.compile(
        r"\b(?:no|without)\s+(?:any\s+)?camera\s+(?:motion|movement)\b|"
        r"\bcamera\s+(?:does\s+not|doesn['’]?t|never)\s+move\b",
        re.IGNORECASE,
    ),
    re.compile(
        rf"\b(?:camera|shot|view|framing){_CAMERA_VIEWPOINT_BRIDGE_PATTERN}\s+"
        r"(?:is|remains?|stays?)\s+"
        r"(?:perfectly\s+|completely\s+)?(?:static|locked(?:[- ]off)?|fixed|stationary|steady|still)\b",
        re.IGNORECASE,
    ),
    re.compile(
        rf"\b(?:camera|shot|view|framing){_CAMERA_VIEWPOINT_BRIDGE_PATTERN}\s+"
        r"(?:locks?\s+off|(?:holds?|holding|held)\s+"
        r"(?:perfectly\s+|completely\s+)?"
        r"(?:static|still|steady|position|on\b(?!\s+(?:focus|exposure))))",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:static|locked(?:[- ]off)?|fixed|stationary|steady)\s+"
        r"(?:(?:extreme|tight|medium|wide|long|full[- ]body|establishing|insert|close[- ]?up|"
        r"eye[- ]level|low[- ]angle|high[- ]angle)\s+){0,4}"
        r"(?:camera|shot|view|framing|close[- ]?up|composition)\b",
        re.IGNORECASE,
    ),
)
_VIEWPOINT_RE = re.compile(
    r"\b(?:eye[- ]level|low[- ]angle|high[- ]angle|overhead|bird['\u2019]?s[- ]eye|ground[- ]level|"
    r"waist[- ]height|shoulder[- ]height|profile|side\s+view|front(?:al)?\s+view|rear\s+view|"
    r"from\s+(?:behind|above|below|the\s+left|the\s+right)|three[- ]quarter\s+view|pov)\b",
    re.IGNORECASE,
)
_CONDITIONED_VIEWPOINT_CONTINUITY_RE = re.compile(
    r"\b(?:"
    r"(?:from|at|preserv(?:e|es|ing))\s+(?:the\s+)?(?:exact\s+|same\s+)?(?:supplied\s+)?"
    r"(?:first|last)(?:[- ]frame)?\s+(?:camera\s+)?(?:viewpoint|angle|framing)"
    r"|camera\s+starts?\s+(?:from|with)\s+(?:the\s+)?(?:exact\s+|same\s+)?(?:supplied\s+)?"
    r"(?:first[- ]frame\s+)?(?:viewpoint|angle|framing|this\s+(?:viewpoint|angle|framing))"
    r"|camera\s+starts?\s+with\s+this\s+(?:static\s+)?framing"
    r")\b",
    re.IGNORECASE,
)
_MAJOR_ACTION_RE = re.compile(
    r"\b(?:begins?\s+to|starts?\s+to|then|suddenly|before|after|while|as\s+she|as\s+he|"
    r"turns?|walks?|runs?|jumps?|falls?|strikes?|hits?|kicks?|punches?|throws?|catches?|"
    r"opens?|closes?|enters?|exits?|disappears?|appears?|transforms?|explodes?|collides?)\b",
    re.IGNORECASE,
)
_AUDIO_LAYER_RE = re.compile(
    r"\b(?:dialogue|voiceover|narration|narrator|whispers?|says?|speaks?|sings?|music|score|"
    r"song|ambience|ambient|room tone|footsteps?|heartbeat|foley|wind|rain|traffic|sirens?|"
    r"machinery|engine|gunshot|impact|echo(?:es|ing)?|silence)\b",
    re.IGNORECASE,
)
_SPEECH_CUE_RE = re.compile(
    r"\b(?:voiceover|narrat(?:or|es?|ion)|says?|speaks?|whispers?|shouts?|calls?|sings?|dialogue|words?)\b",
    re.IGNORECASE,
)


def normalize_ltx25_generation_mode(value: Any) -> str:
    text = str(value or "auto").strip().lower()
    text = re.sub(r"[^a-z0-9]+", "_", text).strip("_")
    if text.startswith("auto"):
        return "auto"
    if text.startswith("text_to_video"):
        return "text_to_video"
    if text.startswith("image_to_video"):
        return "image_to_video"
    if text.startswith("first_last") or text.startswith("first_and_last"):
        return "first_last_frame"
    if text == "legacy_video":
        return "legacy_video"
    return _MODE_ALIASES.get(text, "auto")


def _truthy(metadata: Mapping[str, Any], key: str) -> bool:
    return metadata.get(key) is True


def resolve_ltx25_generation_mode(
    configured_mode: Any,
    media_metadata: Mapping[str, Any] | None,
    image_count: int = 0,
) -> dict[str, Any]:
    metadata = dict(media_metadata or {})
    configured = normalize_ltx25_generation_mode(configured_mode)
    hint = normalize_ltx25_generation_mode(metadata.get("ltx_generation_mode_hint", "auto"))
    first_attached = _truthy(metadata, "ltx_first_frame_attached")
    last_attached = _truthy(metadata, "ltx_last_frame_attached")
    ltx_context = bool(metadata.get("ltx25_context_schema"))
    source = str(metadata.get("source", "none") or "none").strip().lower()
    h3_context = bool(metadata.get("minimax_h3_mode")) or source.startswith("minimax_h3")
    warnings: list[str] = []

    if configured != "auto":
        resolved = configured
        resolution_source = "target_profile"
    elif hint != "auto":
        resolved = hint
        resolution_source = "ltx_context"
    elif first_attached and last_attached:
        resolved = "first_last_frame"
        resolution_source = "attached_frames"
    elif first_attached:
        resolved = "image_to_video"
        resolution_source = "attached_frames"
    elif last_attached:
        # A last frame alone is not a valid conditioning contract. Resolve to
        # FLF so readiness reports the missing first anchor explicitly.
        resolved = "first_last_frame"
        resolution_source = "attached_frames"
    elif source in {"video", "image+video"} or str(metadata.get("media_synthesis_mode", "")).lower() == "image_identity_video_control":
        resolved = "legacy_video"
        resolution_source = "legacy_video_context"
    elif image_count > 0 or source == "image":
        resolved = "image_to_video"
        resolution_source = "legacy_context_images"
        warnings.append("ltx_mode_inferred_from_generic_image_context")
    else:
        resolved = "text_to_video"
        resolution_source = "no_conditioning_frames"

    if h3_context:
        warnings.append("ltx_h3_reference_context_incompatible")
    if configured != "auto" and hint != "auto" and configured != hint:
        warnings.append("ltx_explicit_mode_overrides_context_hint")

    return {
        "schema": LTX25_CONTRACT_SCHEMA,
        "configured_mode": configured,
        "resolved_mode": resolved,
        "resolution_source": resolution_source,
        "ltx_context": ltx_context,
        "first_frame_attached": first_attached,
        "last_frame_attached": last_attached,
        "analysis_image_count": max(0, int(image_count or 0)),
        "warnings": list(dict.fromkeys(warnings)),
    }


def ltx25_complexity_budget(mode: Any, duration_seconds: Any) -> dict[str, Any]:
    normalized_mode = normalize_ltx25_generation_mode(mode)
    if normalized_mode == "auto":
        normalized_mode = "text_to_video"
    try:
        duration = float(duration_seconds)
    except (TypeError, ValueError):
        duration = 0.0
    duration = duration if math.isfinite(duration) and duration > 0 else 5.0

    if normalized_mode in {"image_to_video", "first_last_frame"}:
        max_shots = 1
        max_cuts = 0
    else:
        max_shots = 1 if duration < 6.0 else 2 if duration < 10.0 else 3 if duration < 14.0 else 4
        max_cuts = max(0, max_shots - 1)
    # Camera motion is a path-continuity concern, not an official hard count.
    # Keep a duration-scaled advisory so diagnostics can flag unusually dense
    # choreography without preventing generation.
    recommended_camera_motion_phases = max(1, min(4, int(math.ceil(duration / 5.0))))
    if normalized_mode not in {"image_to_video", "first_last_frame"}:
        recommended_camera_motion_phases = max(max_shots, recommended_camera_motion_phases)

    return {
        "duration_seconds": round(duration, 3),
        "max_shots": max_shots,
        "max_cuts": max_cuts,
        "recommended_camera_motion_phases": recommended_camera_motion_phases,
        "max_major_actions": max(1, min(8, int(math.floor(duration / 2.5)) + 1)),
        "max_audio_layers": max(1, min(5, int(math.ceil(duration / 4.0)) + 1)),
        "max_spoken_words": max(4, int(math.floor(duration * 2.4))),
        "recommended_word_range": [150, 220],
    }


def _unique_match_count(pattern: re.Pattern[str], text: str) -> int:
    return len({match.group(0).casefold() for match in pattern.finditer(text)})


def _camera_motion_family(phrase: str) -> str:
    value = phrase.casefold().replace("-", " ")
    if re.search(r"\b(?:push|pull|doll)", value):
        return "dolly"
    if re.search(r"\b(?:track|truck|follow)", value):
        return "track"
    if re.search(r"\b(?:mov|glid|sweep|drift|slid)", value):
        return "move"
    if re.search(r"\b(?:whip\s+pan|pan)", value):
        return "pan"
    if re.search(r"\btilt", value):
        return "tilt"
    if re.search(r"\b(?:pedestal|boom|crane|ris|rose|descend)", value):
        return "vertical"
    if re.search(r"\b(?:arc|orbit|circl)", value):
        return "orbit"
    if re.search(r"\bzoom", value):
        return "zoom"
    if re.search(r"\bsh(?:ak|ook)", value):
        return "shake"
    return "roll"


def _camera_motion_tail(text: str, end: int) -> str:
    tail_end = min(len(text), end + 72)
    next_motion = _CAMERA_MOTION_CANDIDATE_RE.search(text, end, tail_end)
    if next_motion is not None:
        tail_end = min(tail_end, next_motion.start())
    tail = text[end:tail_end]
    boundary = re.search(
        r"[,.!?;:]|\b(?:then|next|before|after|later|afterward|subsequently|finally)\b",
        tail,
        re.IGNORECASE,
    )
    return tail[: boundary.start()] if boundary is not None else tail


def _first_direction(window: str, choices: tuple[tuple[str, str], ...]) -> str:
    matches: list[tuple[int, str]] = []
    for direction, pattern in choices:
        match = re.search(pattern, window, re.IGNORECASE)
        if match is not None:
            matches.append((match.start(), direction))
    return min(matches, default=(0, "unspecified"), key=lambda item: item[0])[1]


def _camera_motion_direction(text: str, start: int, end: int, phrase: str, family: str) -> str:
    del start
    window = (phrase + " " + _camera_motion_tail(text, end)).casefold().replace("-", " ")
    if family == "dolly":
        return _first_direction(
            window,
            (
                ("forward", r"\b(?:push\w*\s+in|doll\w*\s+(?:in|forward)|in|forward|toward)\b"),
                ("backward", r"\b(?:pull\w*\s+back|doll\w*\s+(?:out|back(?:ward)?)|out|back(?:ward)?|away)\b"),
            ),
        )
    if family == "zoom":
        return _first_direction(window, (("in", r"\bin\b"), ("out", r"\bout\b")))
    if family in {"pan", "track"}:
        return _first_direction(
            window,
            (
                ("left", r"\bleft\b"),
                ("right", r"\bright\b"),
                ("forward", r"\b(?:forward|toward)\b"),
                ("backward", r"\b(?:back(?:ward)?|away)\b"),
            ),
        )
    if family == "move":
        return _first_direction(
            window,
            (
                ("left", r"\bleft\b"),
                ("right", r"\bright\b"),
                ("up", r"\b(?:up|upward)\b"),
                ("down", r"\b(?:down|downward)\b"),
                ("forward", r"\b(?:forward|toward)\b"),
                ("backward", r"\b(?:back(?:ward)?|away)\b"),
            ),
        )
    if family in {"tilt", "vertical"}:
        return _first_direction(
            window,
            (("up", r"\b(?:up|upward|rise|rises|rising)\b"), ("down", r"\b(?:down|downward|descend\w*)\b")),
        )
    if family in {"orbit", "roll"}:
        return _first_direction(
            window,
            (
                ("counterclockwise", r"\b(?:counter[- ]?clockwise|anticlockwise)\b"),
                ("clockwise", r"\bclockwise\b"),
                ("left", r"\bleft\b"),
                ("right", r"\bright\b"),
            ),
        )
    return "unspecified"


def _camera_sentence_start(text: str, position: int) -> int:
    return max(text.rfind(".", 0, position), text.rfind("!", 0, position), text.rfind("?", 0, position)) + 1


def _camera_motion_is_equipment(text: str, start: int, end: int, family: str) -> bool:
    prefix = text[max(0, start - 28) : start]
    suffix = text[end : min(len(text), end + 32)]
    if _CAMERA_EQUIPMENT_SUFFIX_RE.search(suffix):
        return True
    if family == "track" and re.search(r"\bdolly\s*$", prefix, re.IGNORECASE):
        return True
    return False


def _camera_motion_is_intrinsic(text: str, start: int, end: int, family: str) -> bool:
    phrase = text[start:end].casefold()
    if re.fullmatch(r"(?:whip[- ]pan\w*|push[- ]in|pull[- ]back|dolly[- ](?:in|out)|tracking\s+shot)", phrase):
        return True
    prefix = text[max(0, start - 72) : start]
    suffix = text[end : min(len(text), end + 40)]
    nominal_phrase = bool(
        re.fullmatch(
            r"(?:pan|tilt|zoom|doll(?:y|ies)|orbit|arc|push|pull|pedestal)",
            phrase,
            re.IGNORECASE,
        )
    )
    if nominal_phrase and _CAMERA_NOMINAL_PREFIX_RE.search(prefix):
        return True
    if nominal_phrase and re.search(r"\b(?:a|an|the)\s+$", prefix, re.IGNORECASE) and _CAMERA_NOMINAL_SUFFIX_RE.search(suffix):
        return True
    if phrase.endswith("ing") and _CAMERA_POSTPOSED_RE.search(suffix):
        return True
    return False


def _camera_motion_has_explicit_context(text: str, start: int) -> bool:
    sentence_start = _camera_sentence_start(text, start)
    prefix = text[max(sentence_start, start - 180) : start]
    normalized = re.sub(r",[^,]{0,80},", " ", prefix)
    normalized = re.sub(r"[,;:]+", " ", normalized)
    normalized = re.sub(r"\s+", " ", normalized)
    return bool(_CAMERA_BINDING_TAIL_RE.search(normalized))


def _camera_motion_is_continuation(text: str, previous_end: int, start: int) -> bool:
    between = text[previous_end:start]
    # Camera ellipsis normally resumes after the latest comma/semicolon/colon:
    # "the camera pans right, smoothly dollies forward, and tilts up".
    tail = re.split(r"[,;:]", between)[-1]
    return bool(_CAMERA_CONTINUATION_RE.fullmatch(tail))


def _camera_negated_ranges(text: str) -> list[tuple[int, int]]:
    ranges = [(match.start("items"), match.end("items")) for match in _NEGATED_CAMERA_SEQUENCE_RE.finditer(text)]
    postfix = re.compile(
        rf"\b{_CAMERA_MOTION_ITEM_PATTERN}\b(?:(?![.!?;]).){{0,32}}?"
        r"\b(?:is|are)\s+(?:forbidden|prohibited|excluded|not\s+allowed)\b",
        re.IGNORECASE,
    )
    ranges.extend((match.start(), match.end()) for match in postfix.finditer(text))
    return ranges


def _span_within_any(start: int, end: int, ranges: list[tuple[int, int]]) -> bool:
    return any(start >= range_start and end <= range_end for range_start, range_end in ranges)


def _span_overlaps_any(start: int, end: int, ranges: list[tuple[int, int]]) -> bool:
    return any(start < range_end and end > range_start for range_start, range_end in ranges)


def _cut_negated_ranges(text: str) -> list[tuple[int, int]]:
    return [
        (match.start("items"), match.end("items"))
        for match in _NEGATED_CUT_SEQUENCE_RE.finditer(text)
    ]


def _cut_match_is_editorial(text: str, match: re.Match[str]) -> bool:
    """Disambiguate edit language from physical cuts and cutting actions.

    Qualified cuts, dissolves, wipes, and image fades are intrinsically
    editorial. Bare ``a cut`` / ``cuts to`` phrases need a shot destination or
    a nearby editorial subject; otherwise ordinary wounds, material cuts, and
    lateral cutting actions must not invalidate a conditioned single take.
    """

    matched = match.group(0)
    if _UNAMBIGUOUS_EDIT_MATCH_RE.search(matched):
        return True

    sentence_start = _camera_sentence_start(text, match.start())
    prefix = text[max(sentence_start, match.start() - 96) : match.start()]
    tail = text[match.end() : min(len(text), match.end() + 160)]
    tail = re.split(r"[.!?;]", tail, maxsplit=1)[0]
    destination_named = bool(
        _SHOT_SCALE_RE.search(tail)
        or _EDITORIAL_DESTINATION_RE.search(tail)
        or _EDITORIAL_SHOT_CATEGORY_RE.search(tail)
    )

    # Article-led and "after a cut" forms are grammatically indistinguishable
    # from physical cuts without a destination cue. The LTX contract already
    # requires the new shot's scale, so that cue is both safe and expected.
    if re.match(r"\s*(?:after\s+)?(?:a|the|another)\s+cuts?\b", matched, re.IGNORECASE):
        return destination_named

    if (
        re.match(r"\s*(?:cut|cutting)\s+(?:to|between|back)\b", matched, re.IGNORECASE)
        and _EDITORIAL_IMPERATIVE_PREFIX_RE.fullmatch(prefix)
    ):
        return True

    # Verb-led forms such as "the camera cuts to" are editorial when their
    # subject is explicitly cinematic, or when the destination names a shot.
    return destination_named or bool(_EDITORIAL_CUT_SUBJECT_RE.search(prefix))


def _active_cut_matches(text: str) -> list[re.Match[str]]:
    negated_ranges = _cut_negated_ranges(text)
    return [
        match
        for match in _CUT_RE.finditer(text)
        if not _span_overlaps_any(match.start(), match.end(), negated_ranges)
        and _cut_match_is_editorial(text, match)
    ]


def _camera_state_is_negated(text: str, start: int) -> bool:
    sentence_start = _camera_sentence_start(text, start)
    prefix = text[max(sentence_start, start - 64) : start]
    return bool(
        re.search(
            r"\b(?:no|without|never|not(?!\s+only\b)|avoid(?:s|ed|ing)?)\s+"
            r"(?:any\s+)?(?:(?:a|an|the)\s+)?$",
            prefix,
            re.IGNORECASE,
        )
    )


def _camera_shot_index(cut_spans: list[tuple[int, int]], position: int) -> int:
    return 1 + sum(1 for _start, end in cut_spans if end <= position)


def _canonical_shot_scale(phrase: str) -> str:
    value = re.sub(r"[-\s]+", " ", phrase.casefold()).strip()
    if "extreme wide" in value:
        return "extreme wide shot"
    if "medium close" in value:
        return "medium close-up"
    if "extreme close" in value:
        return "extreme close-up"
    if "tight close" in value or "close up" in value:
        return "close-up"
    if "medium wide" in value:
        return "medium-wide shot"
    if "full body" in value:
        return "full-body shot"
    if "establishing" in value:
        return "establishing shot"
    if "long" in value:
        return "long shot"
    if "wide" in value:
        return "wide shot"
    return "medium shot"


def _shot_scale_band(scale: str) -> str:
    value = scale.casefold()
    if "close" in value:
        return "close"
    if any(token in value for token in ("wide", "long", "full-body", "establishing")):
        return "wide"
    return "medium"


def _analyze_shot_scale_language(
    text: str,
    cut_spans: list[tuple[int, int]],
) -> dict[str, Any]:
    """Classify scale mentions by shot and whether they cover its opening.

    LTX's framing triple describes the *opening* geometry of every shot.  A
    destination scale later in a continuous move is useful caption detail but
    cannot substitute for that opening type.  Keeping both kinds of mention in
    diagnostics preserves the historical raw count while making readiness use
    per-shot opening coverage.
    """

    mentions: list[dict[str, Any]] = []
    opening_shot_indices: set[int] = set()
    any_scale_shot_indices: set[int] = set()
    for match in _SHOT_SCALE_RE.finditer(text):
        start, end = match.span()
        shot_index = _camera_shot_index(cut_spans, start)
        segment_start = 0 if shot_index <= 1 else cut_spans[shot_index - 2][1]
        sentence_start = _camera_sentence_start(text, start)
        prefix = text[max(segment_start, sentence_start, start - 140) : start]
        suffix = text[end : min(len(text), end + 100)]
        prior_in_shot = any(
            int(item["shot_index"]) == shot_index
            and item.get("role") in {"opening", "destination"}
            for item in mentions
        )
        negated = bool(
            re.search(
                r"\b(?:no|not|never|without|avoid(?:s|ed|ing)?|rather\s+than|instead\s+of)"
                r"\s+(?:an?\s+)?$",
                prefix,
                re.IGNORECASE,
            )
        )
        destination = not negated and (
            bool(_SHOT_SCALE_DESTINATION_CUE_RE.search(prefix))
            or (prior_in_shot and bool(_SHOT_SCALE_DIRECT_DESTINATION_RE.search(prefix)))
        )
        canonical = _canonical_shot_scale(match.group(0))
        explicit_scale_context = bool(
            re.search(r"\b(?:shot|view|composition)\b", match.group(0), re.IGNORECASE)
            or _SHOT_SCALE_EXPLICIT_PREFIX_RE.search(prefix)
            or _SHOT_SCALE_EXPLICIT_SUFFIX_RE.match(suffix)
            or destination
        )
        object_modifier = bool(
            not negated
            and not destination
            and _shot_scale_band(canonical) == "close"
            and not explicit_scale_context
            and _SHOT_SCALE_OBJECT_MODIFIER_RE.match(suffix)
        )
        role = (
            "negated"
            if negated
            else "object_modifier"
            if object_modifier
            else "destination"
            if destination
            else "opening"
        )
        mentions.append(
            {
                "text": match.group(0),
                "canonical_scale": canonical,
                "scale_band": _shot_scale_band(canonical),
                "span": [start, end],
                "shot_index": shot_index,
                "role": role,
                "covers_opening": role == "opening",
                "explicit_scale_context": explicit_scale_context,
            }
        )
        if role not in {"negated", "object_modifier"}:
            any_scale_shot_indices.add(shot_index)
        if role == "opening":
            opening_shot_indices.add(shot_index)

    estimated_shots = max(1 if text else 0, len(cut_spans) + 1)
    missing = [
        shot_index
        for shot_index in range(1, estimated_shots + 1)
        if shot_index not in opening_shot_indices
    ]
    active_mentions = [
        item for item in mentions if item.get("role") in {"opening", "destination"}
    ]
    ignored_mentions = [
        item for item in mentions if item.get("role") not in {"opening", "destination"}
    ]
    return {
        "mentions": active_mentions,
        "ignored_mentions": ignored_mentions,
        "raw_mentions": mentions,
        "mention_count": len(active_mentions),
        "raw_mention_count": len(mentions),
        "scale_shot_indices": sorted(any_scale_shot_indices),
        "opening_shot_indices": sorted(opening_shot_indices),
        "missing_opening_shot_indices": missing,
        "opening_coverage_count": len(opening_shot_indices),
    }


def _analyze_camera_language(text: str, cut_spans: list[tuple[int, int]]) -> dict[str, Any]:
    negated_ranges = _camera_negated_ranges(text)
    candidates = list(_CAMERA_MOTION_CANDIDATE_RE.finditer(text))
    active: list[dict[str, Any]] = []
    negated: list[dict[str, Any]] = []
    previous_active_end = -1
    previous_camera_end = -1
    previous_camera_sentence = -1
    phase_by_shot: dict[int, int] = {}

    for match in candidates:
        start, end = match.span("phrase")
        phrase = text[start:end]
        family = _camera_motion_family(phrase)
        if _camera_motion_is_equipment(text, start, end, family):
            continue
        direction = _camera_motion_direction(text, start, end, phrase, family)
        shot_index = _camera_shot_index(cut_spans, start)
        sentence_start = _camera_sentence_start(text, start)
        explicit = _camera_motion_has_explicit_context(text, start)
        intrinsic = _camera_motion_is_intrinsic(text, start, end, family)
        continuation = bool(
            previous_camera_end >= 0
            and previous_camera_sentence == sentence_start
            and _camera_motion_is_continuation(text, previous_camera_end, start)
        )
        record = {
            "family": family,
            "direction": direction,
            "text": phrase,
            "span": [start, end],
            "shot_index": shot_index,
        }
        if _span_within_any(start, end, negated_ranges):
            negated.append(record)
            if explicit or intrinsic or continuation:
                previous_camera_end = end
                previous_camera_sentence = sentence_start
            continue

        if not (explicit or intrinsic or continuation):
            continue

        if shot_index not in phase_by_shot:
            phase_by_shot[shot_index] = 1
        elif previous_active_end >= 0 and _CAMERA_SEQUENTIAL_RE.search(text[previous_active_end:start]):
            phase_by_shot[shot_index] += 1
        record["phase_index"] = phase_by_shot[shot_index]
        active.append(record)
        previous_active_end = end
        previous_camera_end = end
        previous_camera_sentence = sentence_start

    support_matches = [
        {
            "text": match.group(0),
            "span": [match.start(), match.end()],
            "shot_index": _camera_shot_index(cut_spans, match.start()),
        }
        for match in _CAMERA_SUPPORT_RE.finditer(text)
    ]
    state_matches: list[dict[str, Any]] = []
    seen_state_spans: set[tuple[int, int]] = set()
    for pattern in _CAMERA_STATE_PATTERNS:
        for match in pattern.finditer(text):
            span = match.span()
            if span in seen_state_spans or _camera_state_is_negated(text, match.start()):
                continue
            seen_state_spans.add(span)
            state_matches.append(
                {
                    "text": match.group(0),
                    "span": [match.start(), match.end()],
                    "shot_index": _camera_shot_index(cut_spans, match.start()),
                }
            )
    state_matches.sort(key=lambda item: (int(item["span"][0]), int(item["span"][1])))

    return {
        "active_motion_mentions": active,
        "negated_motion_mentions": negated,
        "support_mentions": support_matches,
        "state_mentions": state_matches,
        "distinct_families": sorted({str(item["family"]) for item in active}),
        "motion_phase_count": len({(int(item["shot_index"]), int(item["phase_index"])) for item in active}),
        "motion_shot_indices": sorted({int(item["shot_index"]) for item in active}),
        "state_shot_indices": sorted({int(item["shot_index"]) for item in state_matches}),
    }


def analyze_ltx25_prompt_complexity(
    prompt: Any,
    mode: Any,
    duration_seconds: Any,
) -> dict[str, Any]:
    text = re.sub(r"\s+", " ", str(prompt or "")).strip()
    normalized_mode = normalize_ltx25_generation_mode(mode)
    if normalized_mode == "auto":
        normalized_mode = "text_to_video"
    budget = ltx25_complexity_budget(normalized_mode, duration_seconds)
    cut_matches = _active_cut_matches(text)
    cut_count = len(cut_matches)
    cut_spans = [match.span() for match in cut_matches]
    shot_nouns = len(list(_SHOT_NOUN_RE.finditer(text)))
    estimated_shots = max(1 if text else 0, cut_count + 1)
    camera_diagnostics = _analyze_camera_language(text, cut_spans)
    camera_motion_matches = list(camera_diagnostics["active_motion_mentions"])
    camera_moves = len(camera_diagnostics["distinct_families"])
    camera_states = len(camera_diagnostics["state_mentions"])
    scale_diagnostics = _analyze_shot_scale_language(text, cut_spans)
    shot_scales = int(scale_diagnostics["mention_count"])
    viewpoints = len(list(_VIEWPOINT_RE.finditer(text)))
    conditioned_viewpoint_anchors = 0
    if normalized_mode in {"image_to_video", "first_last_frame"}:
        conditioned_viewpoint_anchors = len(
            list(_CONDITIONED_VIEWPOINT_CONTINUITY_RE.finditer(text))
        )
        # A conditioning frame already supplies the actual camera geometry.
        # A source-relative continuity statement is safer than guessing a
        # low/high/three-quarter angle that the evidence ledger may not name.
        viewpoints = max(viewpoints, conditioned_viewpoint_anchors)
    major_actions = _unique_match_count(_MAJOR_ACTION_RE, text)
    audio_layers = _unique_match_count(_AUDIO_LAYER_RE, text)
    spoken_words = 0
    for quote_match in re.finditer(r'["\u201c]([^"\u201d]+)["\u201d]', text):
        attribution = text[max(0, quote_match.start() - 180) : quote_match.start()]
        if _SPEECH_CUE_RE.search(attribution):
            spoken_words += len(re.findall(r"\b[\w'-]+\b", quote_match.group(1)))
    word_count = len(re.findall(r"\b[\w'-]+\b", text))
    reasons: list[str] = []
    warnings: list[str] = []

    if normalized_mode in {"image_to_video", "first_last_frame"} and cut_count:
        reasons.append("ltx_conditioned_mode_requires_single_continuous_take")
    if re.search(r"\b(?:rapid(?:-fire)?|quick)\s+cuts?\b", text, flags=re.IGNORECASE):
        reasons.append("ltx_unspecified_rapid_cuts")
    if estimated_shots > int(budget["max_shots"]):
        reasons.append("ltx_shot_count_exceeds_duration_budget")
    if int(camera_diagnostics["motion_phase_count"]) > int(budget["recommended_camera_motion_phases"]):
        warnings.append("ltx_camera_complexity_at_duration_limit")
    if major_actions > int(budget["max_major_actions"]) + 2:
        reasons.append("ltx_action_density_exceeds_duration_budget")
    elif major_actions > int(budget["max_major_actions"]):
        warnings.append("ltx_action_density_at_duration_limit")
    if audio_layers > int(budget["max_audio_layers"]) + 2:
        reasons.append("ltx_audio_density_exceeds_duration_budget")
    elif audio_layers > int(budget["max_audio_layers"]):
        warnings.append("ltx_audio_density_at_duration_limit")
    if spoken_words > int(budget["max_spoken_words"]):
        reasons.append("ltx_speech_exceeds_duration_budget")
    if text and normalized_mode != "legacy_video":
        if scale_diagnostics["missing_opening_shot_indices"]:
            reasons.append("ltx_shot_scale_missing")
        camera_covered_shots = set(camera_diagnostics["motion_shot_indices"]) | set(
            camera_diagnostics["state_shot_indices"]
        )
        if len(camera_covered_shots) < estimated_shots:
            reasons.append("ltx_camera_state_missing")
        if normalized_mode == "text_to_video" and viewpoints < estimated_shots:
            reasons.append("ltx_viewpoint_missing")
    if text and word_count < 140:
        warnings.append("ltx_prompt_below_recommended_detail")
    elif word_count > 240:
        warnings.append("ltx_prompt_above_recommended_detail")

    return {
        "schema": LTX25_CONTRACT_SCHEMA,
        "mode": normalized_mode,
        "budget": budget,
        "observed": {
            "word_count": word_count,
            "estimated_shots": estimated_shots,
            "explicit_shot_phrases": shot_nouns,
            "shot_scale_count": shot_scales,
            "shot_scale_raw_mention_count": scale_diagnostics["raw_mention_count"],
            "shot_scale_mentions": scale_diagnostics["mentions"],
            "ignored_shot_scale_mentions": scale_diagnostics["ignored_mentions"],
            "shot_scale_shot_indices": scale_diagnostics["scale_shot_indices"],
            "opening_shot_scale_shot_indices": scale_diagnostics["opening_shot_indices"],
            "missing_opening_shot_scale_shot_indices": scale_diagnostics[
                "missing_opening_shot_indices"
            ],
            "opening_shot_scale_coverage_count": scale_diagnostics[
                "opening_coverage_count"
            ],
            "cut_count": cut_count,
            "distinct_camera_moves": camera_moves,
            "distinct_camera_states": camera_states,
            "camera_motion_matches": camera_motion_matches,
            "camera_motion_mention_count": len(camera_motion_matches),
            "camera_motion_phase_count": int(camera_diagnostics["motion_phase_count"]),
            "negated_camera_move_count": len(camera_diagnostics["negated_motion_mentions"]),
            "camera_support_count": len(camera_diagnostics["support_mentions"]),
            "camera_diagnostics": camera_diagnostics,
            "viewpoint_count": viewpoints,
            "conditioned_viewpoint_anchor_count": conditioned_viewpoint_anchors,
            "distinct_major_actions": major_actions,
            "distinct_audio_layers": audio_layers,
            "quoted_spoken_words": spoken_words,
        },
        "reasons": list(dict.fromkeys(reasons)),
        "warnings": list(dict.fromkeys(warnings)),
    }


def _frame_claims(
    media_metadata: Mapping[str, Any],
    asset_ids: set[str],
) -> list[dict[str, Any]]:
    ledger = media_metadata.get("verified_grounding_ledger")
    if not isinstance(ledger, Mapping):
        return []
    claims: list[dict[str, Any]] = []
    for fact in ledger.get("observed_facts", []):
        if not isinstance(fact, Mapping) or str(fact.get("confidence", "")).lower() not in {"high", "medium"}:
            continue
        evidence = fact.get("evidence")
        if not isinstance(evidence, list) or not any(
            isinstance(item, Mapping) and str(item.get("asset_id", "")).lower() in asset_ids
            for item in evidence
        ):
            continue
        claims.append(dict(fact))
    return claims


def _first_frame_claims(media_metadata: Mapping[str, Any]) -> list[dict[str, Any]]:
    return _frame_claims(media_metadata, {"image:1", "picture:1"})


def _last_frame_claims(media_metadata: Mapping[str, Any]) -> list[dict[str, Any]]:
    return _frame_claims(media_metadata, {"image:2", "picture:2"})


def _grounding_coverage(claims: list[dict[str, Any]], has_verified_ledger: bool) -> dict[str, Any]:
    categories = {
        str(category)
        for fact in claims
        for category in fact.get("categories", [])
        if isinstance(category, str)
    }
    families: list[str] = []
    if categories & {"identity", "appearance", "object", "count"}:
        families.append("subject")
    if categories & {"environment", "lighting", "color"}:
        families.append("setting_light")
    if categories & {"camera", "composition", "spatial"}:
        families.append("composition")
    return {
        "available": bool(claims),
        "status": "verified" if len(families) >= 2 else "incomplete" if has_verified_ledger else "not_verifiable",
        "families": families,
        "fact_count": len(claims),
    }


def _opening_text(prompt: str) -> str:
    sentences = re.split(r"(?<=[.!?])\s+", prompt.strip())
    return " ".join(sentences[:2])[:700]


def _source_opening_conflicts(prompt: str, media_metadata: Mapping[str, Any]) -> list[str]:
    claims = _first_frame_claims(media_metadata)
    source = " ".join(str(item.get("claim", "")) for item in claims).lower()
    source_scale_text = " ".join(
        str(item.get("claim", ""))
        for item in claims
        if {
            str(category).casefold()
            for category in item.get("categories", [])
            if isinstance(category, str)
        }
        & {"camera", "composition", "spatial"}
    ).lower()
    opening = _opening_text(prompt).lower()
    conflicts: list[str] = []
    axes = (
        ("daylight_to_night", r"\b(?:daylight|daytime|sunlit|bright day|blue sky)\b", r"\b(?:night|nighttime|moonlight|after dark|midnight)\b"),
        ("night_to_daylight", r"\b(?:night|nighttime|moonlight|after dark|midnight)\b", r"\b(?:daylight|daytime|sunlit|bright day|blue sky)\b"),
        ("indoor_to_outdoor", r"\b(?:indoors?|interior|inside a|inside the)\b", r"\b(?:outdoors?|exterior|outside|open sky)\b"),
        ("outdoor_to_indoor", r"\b(?:outdoors?|exterior|outside|open sky|street)\b", r"\b(?:indoors?|interior|inside a|inside the)\b"),
    )
    for name, source_pattern, opening_pattern in axes:
        if re.search(source_pattern, source) and re.search(opening_pattern, opening):
            conflicts.append(name)

    # Scale evolution later in the same continuous take is not an opening
    # contradiction. Compare the source geometry only with the first scale
    # classified as opening shot coverage, never with a destination close-up
    # or wide shot mentioned in the following sentence.
    source_scale = _analyze_shot_scale_language(source_scale_text, [])["mentions"]
    prompt_cuts = [match.span() for match in _active_cut_matches(prompt)]
    prompt_scale = _analyze_shot_scale_language(prompt, prompt_cuts)["mentions"]
    source_opening = next(
        (item for item in source_scale if item.get("role") == "opening"),
        None,
    )
    prompt_opening = next(
        (
            item
            for item in prompt_scale
            if item.get("role") == "opening" and int(item.get("shot_index", 0)) == 1
        ),
        None,
    )
    if source_opening and prompt_opening:
        source_band = str(source_opening.get("scale_band", ""))
        prompt_band = str(prompt_opening.get("scale_band", ""))
        if source_band == "close" and prompt_band == "wide":
            conflicts.append("closeup_to_wide")
        elif source_band == "wide" and prompt_band == "close":
            conflicts.append("wide_to_closeup")
    return conflicts


def validate_ltx25_prompt(
    prompt: Any,
    mode_report: Mapping[str, Any],
    media_metadata: Mapping[str, Any] | None,
    duration_seconds: Any,
) -> dict[str, Any]:
    metadata = dict(media_metadata or {})
    mode = normalize_ltx25_generation_mode(mode_report.get("resolved_mode", "text_to_video"))
    text = re.sub(r"\s+", " ", str(prompt or "")).strip()
    reasons: list[str] = []
    warnings = list(mode_report.get("warnings", [])) if isinstance(mode_report.get("warnings"), list) else []

    first_attached = bool(mode_report.get("first_frame_attached"))
    last_attached = bool(mode_report.get("last_frame_attached"))
    if "ltx_h3_reference_context_incompatible" in warnings:
        reasons.append("ltx_h3_reference_context_incompatible")
    if mode == "text_to_video" and (first_attached or last_attached):
        reasons.append("ltx_t2v_has_conditioning_frame")
    elif mode == "image_to_video" and not first_attached:
        if mode_report.get("resolution_source") == "legacy_context_images":
            warnings.append("ltx_first_frame_role_unverified_in_generic_context")
        else:
            reasons.append("ltx_i2v_first_frame_missing")
    elif mode == "first_last_frame":
        if not first_attached:
            reasons.append("ltx_flf_first_frame_missing")
        if not last_attached:
            reasons.append("ltx_flf_last_frame_missing")

    coverage: dict[str, Any] = {"available": False, "status": "not_applicable", "families": []}
    last_coverage: dict[str, Any] = {"available": False, "status": "not_applicable", "families": []}
    if mode in {"image_to_video", "first_last_frame"} and first_attached:
        claims = _first_frame_claims(metadata)
        has_verified_ledger = isinstance(metadata.get("verified_grounding_ledger"), Mapping)
        coverage = _grounding_coverage(claims, has_verified_ledger)
        if has_verified_ledger and coverage["status"] != "verified":
            reasons.append("ltx_first_frame_grounding_incomplete")
        elif not has_verified_ledger:
            warnings.append("ltx_first_frame_feasibility_not_verifiable")
    if mode == "first_last_frame" and last_attached:
        has_verified_ledger = isinstance(metadata.get("verified_grounding_ledger"), Mapping)
        last_coverage = _grounding_coverage(_last_frame_claims(metadata), has_verified_ledger)
        if has_verified_ledger and last_coverage["status"] != "verified":
            reasons.append("ltx_last_frame_grounding_incomplete")
        elif not has_verified_ledger:
            warnings.append("ltx_last_frame_feasibility_not_verifiable")

    contradictions = (
        _source_opening_conflicts(text, metadata)
        if mode in {"image_to_video", "first_last_frame"} and first_attached
        else []
    )
    if contradictions:
        reasons.append("ltx_first_frame_prompt_conflict")

    complexity = analyze_ltx25_prompt_complexity(text, mode, duration_seconds)
    if mode in {"image_to_video", "first_last_frame"} and first_attached:
        # The conditioning frame supplies the real camera geometry.  Keep the
        # compiler instruction that asks for the full framing triple, but do
        # not force the text model to guess an angle or scale that the pixels
        # already determine. Missing scale/viewpoint remains a hard error for
        # unconditioned T2V, and every post-cut shot still needs its own scale.
        observed = complexity["observed"]
        missing_scale_shots = [
            int(item)
            for item in observed.get("missing_opening_shot_scale_shot_indices", [])
            if isinstance(item, int) or (isinstance(item, str) and item.isdigit())
        ]
        inherited_opening_scale = 1 in missing_scale_shots
        effective_missing_scale_shots = [
            shot_index for shot_index in missing_scale_shots if shot_index != 1
        ]
        observed["conditioned_shot_scale_inherited_from_frame"] = inherited_opening_scale
        observed["effective_missing_opening_shot_scale_shot_indices"] = (
            effective_missing_scale_shots
        )
        if inherited_opening_scale:
            complexity["warnings"] = list(
                dict.fromkeys(
                    [
                        *complexity["warnings"],
                        "ltx_conditioned_shot_scale_inherited_from_frame",
                    ]
                )
            )
            if not effective_missing_scale_shots:
                complexity["reasons"] = [
                    reason
                    for reason in complexity["reasons"]
                    if reason != "ltx_shot_scale_missing"
                ]
        if int(observed.get("viewpoint_count", 0)) < int(observed.get("estimated_shots", 0)):
            complexity["warnings"] = list(
                dict.fromkeys(
                    [
                        *complexity["warnings"],
                        "ltx_conditioned_viewpoint_inherited_from_frame",
                    ]
                )
            )
            observed["conditioned_viewpoint_inherited_from_frame"] = True
    reasons.extend(complexity["reasons"])
    warnings.extend(complexity["warnings"])
    return {
        "schema": LTX25_CONTRACT_SCHEMA,
        "mode": mode,
        "ready": not reasons,
        "reasons": list(dict.fromkeys(reasons)),
        "warnings": list(dict.fromkeys(warnings)),
        "first_frame_grounding": coverage,
        "last_frame_grounding": last_coverage,
        "first_frame_conflicts": contradictions,
        "complexity": complexity,
    }


def ltx25_compiler_contract(
    mode: Any,
    duration_seconds: Any,
    budget: Mapping[str, Any] | None = None,
) -> str:
    normalized_mode = normalize_ltx25_generation_mode(mode)
    if normalized_mode == "auto":
        normalized_mode = "text_to_video"
    limits = dict(budget or ltx25_complexity_budget(normalized_mode, duration_seconds))
    duration = float(limits.get("duration_seconds", 5.0))
    common = (
        "Write the LTX-2.5 positive prompt as one continuous chronological natural-English training caption, normally 150-220 words. "
        "Describe only objective visible and audible facts in active present tense; do not explain intent or emotion that cannot be seen or heard. "
        "For every shot, weave in exactly one official opening shot type—extreme wide shot, wide shot, medium shot, medium close-up, close-up, or extreme close-up—followed by its viewpoint or angle, then say whether the camera remains explicitly locked/static or how it moves through a physically continuous subject-relative path. Use flowing grammar such as 'a medium shot frames the subject, captured from a front-facing angle'; never emit framing tags or labels. "
        "A continuous path may evolve shot scale and viewpoint without creating a new shot. Compatible simultaneous or sequential motion phases may occur within that path; describe their direction, speed, support, parallax, timing, and start-to-end framing without turning them into cuts. "
        "Integrate sound beside the event that causes it. Preserve exact requested speech in ordinary straight double quotes with speaker and delivery attribution. "
    )
    limits_text = (
        f"The clip lasts {duration:.3f} seconds. Use at most {int(limits['max_shots'])} shot(s), "
        f"{int(limits['max_cuts'])} cut(s), and about {int(limits['max_major_actions'])} major action beat(s); "
        "keep camera motion physically achievable in the available time and simplify the brief rather than cramming more events into the duration. "
    )
    if normalized_mode == "image_to_video":
        mode_text = (
            "This is image-to-video. Begin by describing the supplied first frame exactly: existing subjects and count, appearance and wardrobe, environment, lighting, composition, exactly one opening shot type from the official list, viewpoint, and opening camera geometry. The opening shot type must describe the supplied frame; an ending or destination scale later in the camera move does not replace it. "
            "Name the observed angle when it is clear; otherwise say that the camera starts from the exact supplied first-frame camera viewpoint instead of guessing an angle. "
            "The generated motion starts from that exact frame without changing its time of day, location, subject identity, subject count, or opening framing. "
            "A single still frame does not determine the future camera path or establish that the camera remains static after the opening instant. Explicit user or verified-evidence camera behavior always wins. When the future path is unspecified, choose a physically suitable camera state or path according to the selected creativity mode and depart smoothly from the exact opening geometry. "
            "Use one continuous take with no hard cuts, montage, teleports, discontinuous reframing, or newly invented off-frame participant required to make the main action work. "
            "One continuous take constrains editing and spatial continuity, not camera speed, spatial travel, or the number of compatible camera-motion phases. Do not default to a slow zoom, generic pan, or static hold merely because the input is a still. "
            "Introduce only motion and details that can plausibly develop from the visible first-frame geometry during the available duration. "
        )
    elif normalized_mode == "first_last_frame":
        mode_text = (
            "This is first-and-last-frame video. Describe the supplied first frame exactly, including exactly one opening shot type from the official list, then one physically continuous take that bridges to the supplied last frame, and finish on the last frame's exact subjects, environment, lighting, composition, destination shot scale, and viewpoint. The destination scale never substitutes for the opening shot type. "
            "Name observed endpoint angles when they are clear; otherwise describe the move from the exact supplied first-frame camera viewpoint to the exact supplied last-frame camera viewpoint instead of guessing. "
            "Do not use hard cuts, montage, teleports, identity swaps, discontinuous lighting changes, or a camera path that cannot connect both anchors. "
            "The still endpoints do not determine the camera path between them or require an inert bridge. Explicit user or verified-evidence camera behavior always wins. When the bridge is unspecified, choose physically suitable choreography according to the selected creativity mode; non-faithful modes may make it assertive, fast, or compound. "
            "The continuous bridge may use compatible simultaneous or sequential motion phases when they form one feasible path between the anchored viewpoints; endpoint constraints limit discontinuity, not motion ambition. "
            "Every intermediate action must causally move the first-frame state toward the last-frame state within the available duration. "
        )
    elif normalized_mode == "legacy_video":
        mode_text = (
            "This is a legacy source-video recreation or image-identity/video-control workflow. Preserve the supplied clip chronologically: its opening framing, subject-camera relationship, action and blocking, camera path or static hold, focus and lens changes, and closing framing. "
            "When an identity image is also supplied, transfer only that image's subject identity and appearance while the source video continues to control pose, motion, timing, composition, camera choreography, and scene geometry. "
        )
    else:
        mode_text = (
            "This is text-to-video with no conditioning frame. Establish the opening subject, setting, lighting, composition, shot scale, viewpoint, and camera state directly from the brief. "
            "A cut is allowed only when it reveals a genuinely new subject, space, state, viewpoint, or time and remains inside the shot budget. "
        )
    return common + mode_text + limits_text


__all__ = [
    "LTX25_CONTRACT_SCHEMA",
    "LTX25_GENERATION_MODES",
    "analyze_ltx25_prompt_complexity",
    "ltx25_compiler_contract",
    "ltx25_complexity_budget",
    "normalize_ltx25_generation_mode",
    "resolve_ltx25_generation_mode",
    "validate_ltx25_prompt",
]
