"""Prompt scaffold for image-to-3D reference images (Qwen-Image-2.1).

TRELLIS.2 reconstructs what it sees, so the reference image decides most of the
mesh quality. For humanoids the useful image is a rigging pose: front view,
whole body in frame, limbs clear of the torso, fingers spread so they come out
as separate geometry, and flat light so shading is not baked into the albedo.

Background: by default the image is generated as RGBA with a transparent
background (Qwen-Image-2.1 decodes a real alpha channel when the prompt starts
with the RGBA wrapper - same trick as qwen-image-2.1_t2i_transparent_1024). The
TRELLIS.2 workflow then masks from that alpha and skips BiRefNet. bg="grey" gives
the opaque plain-grey variant (needs BiRefNet for the mask).
"""

POSES = {
    "t": ("Strict T-pose: arms stretched straight out to the sides at shoulder height, "
          "parallel to the ground, palms facing down"),
    "a": ("Strict A-pose: arms straight and angled down about 45 degrees away from the body, "
          "hands well clear of the hips and thighs, palms facing the thighs"),
}

COMMON = (
    "Full-body 3D character reference of {subject}. "
    "{pose}, all five fingers on each hand spread wide apart and clearly separated. "
    "Standing upright, facing the camera directly, legs straight and slightly apart with feet "
    "at shoulder width, toes pointing forward, nothing crossing in front of the body. "
    "The entire figure is visible from the top of the head to the soles of the feet, centered, "
    "with empty margin on every side. Orthographic front view at chest height, no perspective "
    "distortion. Even, flat, shadowless studio lighting, no rim light, no shadows on the "
    "ground. {background}, no floor, no props, no text, no watermark. Clean game-ready "
    "character concept, neutral expression, mouth closed."
)

OBJECT = (
    "Single isolated 3D asset reference of {subject}. Shown whole and centered, three-quarter "
    "view from slightly above, with empty margin on every side. Even, flat, shadowless studio "
    "lighting. {background}, no floor, no other objects, no text, no watermark. "
    "Clean game-ready concept."
)

RGBA_PREFIX = "This is an RGBA format image with transparency. "
BACKGROUNDS = {
    "alpha": "Transparent background: the image has an alpha channel and everything around "
             "the subject is fully transparent",
    "grey": "Plain solid light grey background",
}


def build(subject, pose="t", bg="alpha"):
    """pose: 't' / 'a' for humanoids, 'object' for props/buildings/weapons.
    bg: 'alpha' (RGBA, transparent background) or 'grey' (opaque)."""
    tpl = OBJECT if pose == "object" else COMMON
    text = tpl.format(subject=subject, pose=POSES.get(pose, ""), background=BACKGROUNDS[bg])
    return (RGBA_PREFIX + text) if bg == "alpha" else text
