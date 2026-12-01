"""Mode abstraction: one UI shell, per-sport calibration / events / metrics.

A ``ModeProfile`` declares, per training mode, which calibration steps are
shown, which event types exist, which metrics are computed, which summary
views are offered, which detector weights are used, and how racket contact
is obtained. The wall-tennis profile reproduces the current behaviour
exactly; table tennis is purely additive.

Player side A/B (table mode) is defined RELATIVE TO THE NET LINE from the
table calibration: which side of the net line a player is on. It is NOT
left/right, because the camera may sit behind one end of the table where
players appear near/far instead of left/right.
"""

from __future__ import annotations

from dataclasses import dataclass, field

WALL_TENNIS = "wall_tennis"
TABLE_TENNIS = "table_tennis"
DEFAULT_MODE = WALL_TENNIS

# table physical size (m); normalized 0..1 storage uses these
TABLE_LENGTH_M = 2.74
TABLE_WIDTH_M = 1.525

# racket-contact sources
CONTACT_RACKET_MODEL = "racket_model"
CONTACT_POSE_WRIST_TURN = "pose_wrist_turn"  # works without a racket model


@dataclass(frozen=True)
class ModeProfile:
    id: str
    display_name: str
    calibration_steps: tuple[str, ...]
    event_types: tuple[str, ...]
    metrics: tuple[str, ...]
    summary_views: tuple[str, ...]
    model_key: str
    model_default: str | None = None  # relative to project root; configurable
    num_poses: int = 1
    contact_sources: tuple[str, ...] = (CONTACT_RACKET_MODEL, CONTACT_POSE_WRIST_TURN)
    player_sides: tuple[str, ...] = ()  # empty = no per-player split
    shot_kinds: tuple[str, ...] = ("unknown", "forehand", "backhand")
    extra: dict = field(default_factory=dict)

    def supports(self, event_type: str) -> bool:
        return event_type in self.event_types


WALL_TENNIS_PROFILE = ModeProfile(
    id=WALL_TENNIS,
    display_name="Duvar tenisi",
    calibration_steps=("wall_tl", "wall_tr", "wall_br", "wall_bl", "target", "distance_m"),
    event_types=("racket_contact", "wall_contact", "unknown", "forehand", "backhand"),
    metrics=(
        "strokes", "forehand", "backhand", "unknown", "localized", "unlocalized",
        "hits", "hit_rate", "approach_kmh", "peak_kmh", "forehand_kmh", "backhand_kmh",
        "reviewed", "mean_interval_s", "placement_spread",
    ),
    summary_views=("overview", "wall_chart", "speed_chart", "history"),
    model_key="wall",
    model_default="models/wall-nano.pth",
    num_poses=1,
    contact_sources=(CONTACT_RACKET_MODEL, CONTACT_POSE_WRIST_TURN),
    player_sides=(),
    shot_kinds=("unknown", "forehand", "backhand"),
)

TABLE_TENNIS_PROFILE = ModeProfile(
    id=TABLE_TENNIS,
    display_name="Masa tenisi",
    calibration_steps=("table_tl", "table_tr", "table_br", "table_bl", "net_a", "net_b"),
    event_types=("table_bounce", "racket_contact", "net_contact", "rally_start", "rally_end"),
    metrics=(
        "table_bounce_heatmap_a", "table_bounce_heatmap_b", "rally_lengths",
        "hits_per_player", "forehand_backhand_per_player", "net_count", "in_count", "out_count",
    ),
    summary_views=("overview", "table_heatmap", "rally_chart", "history"),
    model_key="table",
    model_default="models/table-nano.pth",  # NOT bundled; clear message if missing
    num_poses=2,  # two persons; side A/B relative to the net line, not left/right
    contact_sources=(CONTACT_RACKET_MODEL, CONTACT_POSE_WRIST_TURN),
    player_sides=("A", "B"),
    shot_kinds=("unknown", "forehand", "backhand"),
    extra={"table_length_m": TABLE_LENGTH_M, "table_width_m": TABLE_WIDTH_M},
)

MODES: dict[str, ModeProfile] = {p.id: p for p in (WALL_TENNIS_PROFILE, TABLE_TENNIS_PROFILE)}


def get_profile(mode: str | None) -> ModeProfile:
    """Profile for a mode id. Unknown / missing -> wall tennis (old sessions open)."""
    if not mode:
        return WALL_TENNIS_PROFILE
    return MODES.get(mode, WALL_TENNIS_PROFILE)


def mode_ids() -> list[str]:
    return list(MODES)
