"""The special strategies for transition clips (see mixer.Strategy) and the choice
between them: plan_transition. Each planner returns a plan, or None when the two
songs do not allow its strategy.

Order of preference: a pad A ends on, A's kick or bassline, a snare in both
songs, the classic beat match (mixer.plan_mix) when it is good, a tempo ramp
where C's tempo is too far from A's for C to follow, and else an ending for A:
an effect (echo, reverb, filter sweep), or a drop where A stops on a bar line
and C comes in on it (tape stop, beat roll, noise riser).

Where both songs' stems are known (stems.py), a good beat match becomes a stem
blend before anything else: drums and bass swap on a bar line, the melodies
cross over it, and the voices never meet.

What the AI models hear in the two songs (taste.Taste) has a say: songs far
apart are not beat-matched, alike ones blend more readily, and the ending is
picked by how well it suits the genres and moods.

All of them start on bar lines where the bars of the songs are known, and bring
C's mids and highs in later (or end A's effect sooner) where the keys of the two
songs clash or both would sing at once."""

import zlib
from collections.abc import Callable
from functools import partial

import numpy as np

from detect import BASS_LOOP_BEATS, drumminess, fade_start, find_groove, find_snare, pad_at_end, pad_at_start
from dsp import ramp_time
from mixer import (BAND_GROUPS, BEATS_PER_BAR, C_END_MARGIN_SEC, C_ENTRY_BEATS, CONTEXT_SEC, MIX_TYPES, MUTE_DB, OFF_BEAT_TYPES,
                   MAX_BEAT_LAG_SEC, beat_lag,
                   VOCAL_CLASH_SHARE, VOCAL_STEP_SEC, Strategy, Track, _automation, _beat_grid, _content_bounds,
                   NoFit, allows, allows_either, _score, bass_swap, build_plan, gain_db, keyframer, keys_clash, plan_mix, tempo_curve, tempo_rate,
                   swap_points, two_fades,
                   vocal_share)
from render import RENDER_SR, STEMS
import plus
import swap
import drumgrid
from taste import Taste

# In a transition C must not be heard slowing down after the mix, so it may be
# sped up to match A only this little; slowed down to match, it speeds up after.
MAX_TRANSITION_SPEEDUP = 0.02
# Beats are only matched if C's own come within this many beats of its entry.
MAX_LATE_BEATS = 8
SOFT_DRUMS = 6.5
BAD_SCORE = 0.45

# Holds: the outgoing song is kept going (groove loop or stretched pad) under C.
HOLD_LEAD_BEATS = 8
HOLD_BEATS = 16
HOLD_BEATS_CHOICES = (12, 16, 20)
KICK_LOOP_BEATS = 4
SNARE_LOOP_BEATS = 4
HOLD_PRE_SEC = 0.02
SWAP_GROOVE_BEATS = 8
# A straight grid is trusted this many beats past the groove it was fitted on.
GROOVE_TRUST_BEATS = 16
PAD_OVERLAP_SEC = (13.0, 18.0)
PAD_MIN_OVERLAP_SEC = (6.0, 9.0)
PAD_CLASH_OVERLAP_SEC = (5.0, 7.0)
PAD_MAX_STRETCH = 2.0
PAD_LEAD_SEC = 1.0  # original pad before the stretched part, so the clip starts on A's own samples
PAD_END_MARGIN_SEC = 0.5
# Where keys or voices clash, C's mids and highs come in this late (share of the lead).
LATE_MID_FADE = (0.75, 1.5)
LATE_HIGH_FADE = (0.6, 1.25)
LATE_SNARE_FADE = (0.7, 1.3)

# Tempo ramp: A's tempo moves to C's (at most this far, this much per beat, over
# one of these numbers of beats), then the two blend over one of these overlaps.
MAX_RAMP_SHIFT = 0.12
MAX_RAMP_PER_BEAT = 0.005
RAMP_BEATS = (8, 16, 24)
RAMP_OVERLAP_BEATS = (16, 32)

# Effects: A ends in one where the songs cannot be blended well.
EFFECT_LEAD_BEATS = 4
EFFECT_BPM_RANGE = (80.0, 160.0)
BIG_ROOM_SEC = 4.0
BIG_ONE_IN = 1.25
# Echoes come on A's beat, at most this fast, and only where A's beats are this
# even and C's tempo (or double, or half of it) is this close.
MAX_ECHO_BPM = 160.0
ECHO_BEAT_SPREAD = 0.04
ECHO_TEMPO_APART = 0.05
FILTER_BEATS = [8, 16, 16, 24]
FILTER_MIN_BEATS = 8
# A's and C's drums, not matched, are heard together at most this long.
FILTER_DRUM_OVERLAP_BEATS = 8
FILTER_BASS_SWAP = (0.35, 0.5)
# A cut on a bar line, or before A's voice where C sings, is looked for this far back.
EFFECT_CUT_BACK_BEATS = 8
C_SINGS_SEC = 8.0
# Where keys or voices clash, the effect's tail is this much shorter and softer.
TAME = {"tail_beats": 0.75, "tail_sec": 0.75, "level": 0.8, "decay_sec": 0.8}
# A big ring-out stays big even there.
BIG_TAME = {"tail_beats": 0.85, "tail_sec": 0.85, "level": 0.95, "decay_sec": 0.9}
# Under a big ring-out C comes in through an opening lowpass, over this share of what is left of the tail.
BIG_C_OPENS = 0.7
# Endings: (weight for a soft A, for a drummy one, whether A's beat must be
# steady), times how well the ending suits the music (taste.Taste.fit). The drops
# count this much more where a blend would clash, as A and C do not overlap.
ENDINGS = {
    "reverb": (2.0, 0.0, False),
    "echo": (1.0, 2.0, True),
    "filter": (0.0, 0.5, False),
    "tape_stop": (0.6, 1.6, False),
    "cut": (0.2, 1.4, True),
    "backspin": (0.6, 1.6, False),
    "beat_roll": (0.2, 1.0, True),
    "riser": (0.4, 0.5, False),
    "chop": (0.5, 1.5, True),
}
DROPS = ("tape_stop", "beat_roll", "riser", "chop", "cut", "backspin")
# A cut needs a hit of C this near its first beat, and C loud from there: at most
# this far below what its head mostly is.
CUT_HIT_SEC = 0.08
CUT_C_BELOW_DB = 5.0
# A backspin lasts one of these numbers of beats.
BACKSPIN_BEATS = [1, 2]
DROP_CLASH = 2.0
# Drops: C's pickup before its first downbeat may play under A's last this many
# beats; C's drums must start within a bar of it; the clip goes on this many beats into C.
DROP_PICKUP_BEATS = 2
DROP_C_BEATS = 8
# Tape stop: A brakes to a halt over one of these numbers of beats.
TAPE_STOP_BEATS = [1, 2, 2]
# Beat roll: the start of A's last beats repeated ever shorter, [beats, times];
# the drastic one is two bars long.
BEAT_ROLLS = [[[1, 2], [0.5, 2], [0.25, 4], [0.125, 8]], [[1, 1], [0.5, 2], [0.25, 4], [0.125, 8]]]
BIG_BEAT_ROLL = [[2, 1], [1, 2], [0.5, 4], [0.25, 8]]
# Chop drop: eight beats of ever shorter and higher pieces under rising noise, right up to the drop.
CHOP = [[1, 4], [0.5, 4], [0.25, 4], [0.125, 8]]
CHOP_RISER_LEVEL = 0.5
# Stem blend: a stem is playing in a beat where it is at most this far below the
# song; C's drums and bass take over on a bar line at least this many beats
# from the end; a voice is faded out over this many beats.
STEM_ACTIVE_DB = 25.0
STEM_LAST_SWAP_BEATS = 4
VOICE_FADE_BEATS = 1
# A stem blend is at least this long where the songs allow. As C drops in, a reverb
# of A's voice and melodies (from the last STEM_THROW_BEATS before) rings on over
# it, this loud against them.
STEM_BEATS = 16
STEM_THROW_BEATS = 2
STEM_THROW_LEVEL = 0.7
STEM_THROW_DECAY_SEC = 8.0
STEM_CUT_SEC = 0.01
# Where A sings in this share of the beats and the keys go together, a stem blend
# may be a mashup instead: A's voice alone over the whole of C but its voice.
MASHUP_VOICE_SHARE = 0.5
MASHUP_CHANCE = 0.6
MASHUP_DRUMS_SHARE = 0.75
# Extended stem blend: where the match is near perfect and A's rhythm repeats bar
# after bar, A's last bars before the swap (four, two or one) are played again
# for one of EXTEND_BEATS more beats, without A's voice, while C's drums join
# underneath at EXTEND_C_DRUMS_DB (and C's melodies wait where the keys clash);
# then the swap goes on as in the stem blend. It needs a blend scoring under
# EXTEND_MAX_SCORE, A's beat grid within EXTEND_SNAP_SEC of its detected beats at
# both ends of the loop, drums and bass making at least EXTEND_RHYTHM_SHARE of
# the loop, A's drums in all but one of its beats, each of A's last two bars or
# more before the swap at least EXTEND_BAR_SIMILARITY like the next, and C's
# drums in EXTEND_C_DRUMS_SHARE of its beats from the loop on.
EXTEND_LOOP_BEATS = (16, 8, 4)
EXTEND_BEATS = [8, 16, 16]
EXTEND_MAX_SCORE = 0.3
EXTEND_RHYTHM_SHARE = 0.2
EXTEND_BAR_SIMILARITY = 0.75
EXTEND_SNAP_SEC = 0.03
EXTEND_C_DRUMS_SHARE = 0.75
EXTEND_C_DRUMS_DB = -9.0
EXTEND_ENVELOPE_STEPS = 4
# Names of the endings in the notes of plan_transition.
ENDING_NAMES = {"reverb": "Reverb", "echo": "Echo", "filter": "Filter Sweep", "tape_stop": "Tape Stop",
                "beat_roll": "Beat Roll", "riser": "Noise Riser",
                "chop": "Chop Drop", "cut": "Cut", "backspin": "Backspin"}
ENDING_STRATEGIES = {"reverb": (Strategy.REVERB_OUT, Strategy.BIG_REVERB_OUT),
                     "echo": (Strategy.ECHO_OUT, Strategy.BIG_ECHO_OUT), "filter": (Strategy.FILTER_SWEEP,),
                     "tape_stop": (Strategy.TAPE_STOP,), "beat_roll": (Strategy.BEAT_ROLL,),
                     "riser": (Strategy.NOISE_RISER,), "chop": (Strategy.CHOP_DROP,),
                     "cut": (Strategy.CUT,), "backspin": (Strategy.BACKSPIN,)}
# Noise riser: this many beats of rising noise (the drastic one longer), this
# loud against A at its peak.
RISER_BEATS = 8
BIG_RISER_BEATS = 16
RISER_LEVEL = (0.45, 0.65)
# How much each mix may differ: (low, high) is any value between, [..] one of the
# list. Whole beats only where the beat is involved; pitch is never varied. The
# order of the keys is the order of the random draws, so keep it.
ECHO = {"feedback": (0.78, 0.86), "delay_beats": [1.0, 1.0, 1.0], "enter_beats": [3, 4, 5],
        "tail_beats": [8, 10, 12], "level": (0.8, 0.95), "pan_depth": (0.5, 0.8)}
BIG_ECHO = {"feedback": (0.89, 0.93), "delay_beats": [1.0, 1.0, 1.0], "enter_beats": [6, 8, 8],
            "tail_beats": [16, 20, 24], "level": (0.85, 1.0), "pan_depth": (0.75, 1.0)}
REVERB = {"decay_sec": (10.0, 14.0), "level": (0.6, 0.8), "enter_sec": (1.2, 2.2), "tail_sec": (6.0, 8.0),
          "pan_depth": (0.3, 0.55)}
BIG_REVERB = {"decay_sec": (30.0, 45.0), "level": (0.8, 1.0), "enter_sec": (3.0, 5.0), "tail_sec": (12.0, 17.0),
              "pan_depth": (0.55, 0.9)}
WIDTH = (0.4, 0.8)
BIG_WIDTH = (0.8, 1.1)
PAN_STEP_BEATS = [1, 2, 2, 4]
PAN_SWAP_CHANCE = 0.8

NO_GRID = {"source": "none", "strength": 0.0}
# The plan keeps the last this many notes of how the choice went (they go to the player in a header).
MAX_REASONS = 5


def plan_transition(map_a: dict, map_c: dict, attack_a: dict, attack_c: dict, grid: str = "beats",
                    vocals_a: list[dict] | None = None, vocals_c: list[dict] | None = None,
                    music_a: dict | None = None, music_c: dict | None = None,
                    note: Callable[[str], None] | None = None, stems_a=None, stems_c=None,
                    allowed: frozenset[str] | None = None, with_plus: bool = True,
                    blocked: list[str] | None = None) -> dict:
    """The plan for a transition clip: a special strategy where the songs allow
    one, else plan_mix. A held A plays past its own audio (see a.hold). vocals_a
    and vocals_c (analysis.vocal_segments) keep the voices from meeting; music_a
    and music_c (analysis.edge_listen) let the music have a say (see taste.py).
    `note` is told, in words, how the choice goes. stems_a and stems_c are the
    stems of A's tail and C's head (stems.EdgeStems), where known. With
    `allowed`, only those strategies; NoFit if none of them fits. Without
    with_plus (a clip the DJ speaks over) never a plus version, mashup or chop
    drop. Why no kick swap or stem blend was planned is added to `blocked`."""
    tell = note or (lambda text: None)
    reasons: list[str] = []

    def note(text: str) -> None:
        reasons.append(text)
        tell(text)

    if not with_plus:  # nor a voice or a chopped beat under the DJ
        allowed = frozenset(MIX_TYPES if allowed is None else allowed) - {Strategy.MASHUP, Strategy.CHOP_DROP, Strategy.CUT, Strategy.BACKSPIN}
    taste = Taste(music_a, music_c)
    # Where the whole mix does not show a beat for certain, the drums may.
    if (stems_a is not None and stems_c is not None
            and not (map_a.get("grid_trusted", True) and map_c.get("grid_trusted", True))):
        drummed = drumgrid.patched(map_a, map_c, stems_a, stems_c)
        if drummed:
            map_a, map_c = drummed
            note("The beat is taken from the drums")
    plan = _choose(map_a, map_c, attack_a, attack_c, grid, vocals_a, vocals_c, taste, note, stems_a, stems_c, allowed,
                   blocked)
    # The AI decided only where its view of the music changed the choice: the
    # same songs planned by the rules alone (neutral weights, the same draws)
    # would have come out otherwise.
    without = None
    if taste.known:
        plan["music"] = taste.summary()
        try:
            rules = _choose(map_a, map_c, attack_a, attack_c, grid, vocals_a, vocals_c, Taste(None, None),
                            lambda text: None, stems_a, stems_c, allowed)
        except NoFit:  # the rules alone find none of the allowed ones
            rules = None
        if rules and rules["strategy"] != plan["strategy"]:
            without = rules["strategy_name"]
            note(f"Without AI the rules would choose {without}")
    by_ai = without is not None
    base = plan["strategy"]
    c = Track(map_c, vocals_c)
    draw = _variation(Track(map_a, vocals_a), c, "plus").random()
    if with_plus and plus.wants_plus(allowed, base, draw):
        plan = plus.choose(plan)
    elif not allows(allowed, base):
        raise NoFit("no allowed mix fits these songs")
    elif with_plus:
        plan = plus.shape(plan)
    note(f"{'AI' if by_ai else 'Rules'} chose {plan['strategy_name']}")
    plan["decision"] = {"by": "ai" if by_ai else "rules", "heard": taste.heard(), "without_ai": without,
                        "reasons": reasons[-MAX_REASONS:]}
    return plan


def _choose(map_a: dict, map_c: dict, attack_a: dict, attack_c: dict, grid: str, vocals_a, vocals_c,
            taste: Taste, note: Callable[[str], None], stems_a, stems_c,
            allowed: frozenset[str] | None = None, blocked: list[str] | None = None) -> dict:
    a, c = Track(map_a, vocals_a), Track(map_c, vocals_c)
    blocked = [] if blocked is None else blocked
    offset_a = float(map_a.get("segment_offset_sec", 0.0))
    # A kick or bassline handed over comes first. It finds its beats in the stems themselves.
    if stems_a is not None and stems_c is not None:
        swapped = swap.plan(a, c, stems_a, stems_c, offset_a, allowed, note,
                            min(float(map_a.get("key_strength", 0)), float(map_c.get("key_strength", 0))), blocked)
        if swapped:
            return swapped
    together = a.trusted and c.trusted
    if together and tempo_rate(a.bpm, c.bpm, MAX_TRANSITION_SPEEDUP)[1]:
        together = abs(beat_lag(a, c)) <= MAX_BEAT_LAG_SEC
    if not together:
        note("The beat of these songs is not certain enough to mix to")
        a.trusted = c.trusted = False
        map_a, map_c = map_a | {"grid_trusted": False}, map_c | {"grid_trusted": False}
        # A cut needs only A's own beat: C starts after it.
        off_beat = OFF_BEAT_TYPES | ({Strategy.CUT} if a.own_beat else set())
        allowed = off_beat if allowed is None else allowed & off_beat
    plan = None
    if stems_a is None or stems_c is None:
        blocked.append("kick swap and stem blend: no stems")
    else:
        plan = _stem_blend_plan(a, c, map_a, map_c, grid, vocals_a, vocals_c, taste, note, stems_a, stems_c,
                                float(map_a.get("segment_offset_sec", 0.0)), allowed)
    if plan is None and stems_a is not None and stems_c is not None:
        blocked.append("stem blend: " + _no_stem_blend(a, c, map_a, map_c, grid, vocals_a, vocals_c, taste))
    return plan or _transition(a, c, map_a, map_c, attack_a, attack_c, grid, vocals_a, vocals_c, taste, note,
                               allowed)


def _transition(a: Track, c: Track, map_a: dict, map_c: dict, attack_a: dict, attack_c: dict, grid: str,
                vocals_a: list[dict] | None, vocals_c: list[dict] | None, taste: Taste,
                note: Callable[[str], None], allowed: frozenset[str] | None = None) -> dict:
    def listed(plan: dict | None) -> dict | None:
        return plan if plan and allows_either(allowed, plan["strategy"]) else None

    hold_beats = _vary(_variation(a, c), list(HOLD_BEATS_CHOICES))
    plan = listed(_pad_plan(a, c, note))
    for planner in (_groove_plan, _snare_plan):
        for beats in (hold_beats, HOLD_BEATS):
            plan = plan or listed(planner(a, c, attack_a, attack_c, beats))
    if plan:
        return plan
    try:
        plan = plan_mix(map_a, map_c, grid, MAX_TRANSITION_SPEEDUP, vocals_a, vocals_c)
    except ValueError:
        plan = None
    note("No pad, kick, bassline or snare to carry the mix")
    good = BAD_SCORE + taste.score_bonus()
    matched = bool(plan and plan["tempo_matched"])
    if matched and plan["score"]["total"] < good and not _beats_late(c, plan["c"]["start_from_sec"]):
        if taste.may_beat_match() and listed(plan):
            note("The beats match and the songs blend well")
            return plan
        note("A beat match is not in the list" if taste.may_beat_match()
             else "The beats would match, but the songs are too far apart to blend")
    elif matched:
        note("The beats match, but a blend would clash")
    elif taste.may_ramp():
        ramp = listed(_ramp_plan(a, c, grid, good))
        if ramp:
            note(f"The tempos differ: A can move from {a.bpm:.0f} to {a.bpm * ramp['a']['ramp']['rate']:.0f} BPM "
                 "to meet C")
            return ramp
        note("No beat match or tempo ramp fits these songs")
    else:
        note("The tempos differ, and the songs are " + ("too far apart" if taste.far else "not danceable enough")
             + " for a tempo ramp")
    plan = _effect_plan(a, c, taste, note, allowed) or listed(plan)
    if plan is None:
        raise NoFit("segments too short for any beat-aligned overlap" if allowed is None
                    else "no allowed mix fits these songs")
    return plan


def may_stem_blend(map_a: dict, map_c: dict, grid: str = "beats", vocals_a: list[dict] | None = None,
                   vocals_c: list[dict] | None = None, music_a: dict | None = None,
                   music_c: dict | None = None) -> bool:
    """Whether a stem blend could be the plan for these songs, judged without
    their stems: the beats match, the blend scores well and the songs are alike
    enough. Where not, stems would not be used and need not be made."""
    a, c = Track(map_a, vocals_a), Track(map_c, vocals_c)
    return _stem_blend_match(a, c, map_a, map_c, grid, vocals_a, vocals_c, Taste(music_a, music_c)) is not None


def _stem_blend_match(a: Track, c: Track, map_a: dict, map_c: dict, grid: str, vocals_a, vocals_c,
                      taste: Taste) -> dict | None:
    """The beat match a stem blend would cross part by part, if it is good enough for one:
    a long one where the songs have room for it, so there is time to hear them together."""
    for min_beats in (STEM_BEATS, 0):
        try:
            plan = plan_mix(map_a, map_c, grid, MAX_TRANSITION_SPEEDUP, vocals_a, vocals_c, min_beats=min_beats)
        except ValueError:
            continue
        if (plan["tempo_matched"] and plan["score"]["total"] < BAD_SCORE + taste.score_bonus()
                and taste.may_beat_match() and not _beats_late(c, plan["c"]["start_from_sec"])
                and plan["overlap_beats"] >= 2 * BEATS_PER_BAR):
            return plan
    return None


def _no_stem_blend(a: Track, c: Track, map_a: dict, map_c: dict, grid: str, vocals_a, vocals_c, taste: Taste) -> str:
    """Why there is no stem blend, in a few words."""
    if not (a.trusted and c.trusted):
        return "beat not certain"
    if not tempo_rate(a.bpm, c.bpm, MAX_TRANSITION_SPEEDUP)[1]:
        return "tempos too far apart"
    if _stem_blend_match(a, c, map_a, map_c, grid, vocals_a, vocals_c, taste) is None:
        return "no clean long blend"
    return "not allowed, or not enough of the songs' stems"


def _stem_blend_plan(a: Track, c: Track, map_a: dict, map_c: dict, grid: str, vocals_a, vocals_c, taste: Taste,
                     note: Callable[[str], None], stems_a, stems_c, offset_a: float,
                     allowed: frozenset[str] | None = None) -> dict | None:
    """The best beat match, its parts crossed one by one: C's drums and bass take
    over on a bar line where C's drums play, C's melodies come in before it and
    A's go after it, and A's voice is faded out in a pause before C sings (by the
    swap where the keys clash), so the voices never meet."""
    plan = _stem_blend_match(a, c, map_a, map_c, grid, vocals_a, vocals_c, taste)
    if plan is None:
        return None
    a_in, c_in = plan["a"]["mix_start_sec"], plan["c"]["start_from_sec"]
    rate, beats = plan["c"]["playback_rate"], plan["overlap_beats"]
    beat = 60 / a.bpm
    length = beats * beat
    if (not stems_a.covers(a_in + offset_a, a_in + offset_a + length)
            or not stems_c.covers(c_in, c_in + length * rate)):
        return None

    def active(stems, start: float, step: float) -> dict[str, np.ndarray]:
        """Per stem, whether it plays in each beat of the overlap."""
        n = int(round(step * RENDER_SR))
        song = sum(stems.at(name, start, beats * n) for name in STEMS)
        floor = 10 * np.log10(np.mean(song ** 2) + 1e-12) - STEM_ACTIVE_DB
        out = {}
        for name in STEMS:
            x = stems.at(name, start, beats * n).reshape(beats, n, 2)
            out[name] = 10 * np.log10((x ** 2).mean(axis=(1, 2)) + 1e-12) > floor
        return out

    on_a, on_c = active(stems_a, a_in + offset_a, beat), active(stems_c, c_in, beat * rate)
    # Drums and bass swap on a bar line from the middle on, once C's drums play.
    first_drums = int(np.argmax(on_c["drums"])) if on_c["drums"].any() else beats
    last_swap = beats - STEM_LAST_SWAP_BEATS
    swap = min(max(beats // 2, first_drums), last_swap)
    swap = min(int(np.ceil(swap / BEATS_PER_BAR)) * BEATS_PER_BAR, last_swap)
    # A's voice goes before C's comes: in a pause of A's if there is one.
    first_voice = int(np.argmax(on_c["vocals"])) if on_c["vocals"].any() else None
    last_voice = beats if first_voice is None else first_voice
    if keys_clash(a, c):
        last_voice = min(last_voice, swap)
    loop = None
    if allows_either(allowed, Strategy.EXTENDED_STEM_BLEND):
        loop = _stem_loop(a, c, plan, stems_a, stems_c, swap, beat, offset_a)
    if loop:
        # A's voice is gone before its bars come round again.
        last_voice = min(last_voice, swap)
    pauses = [j for j in range(max(VOICE_FADE_BEATS, last_voice - 2 * BEATS_PER_BAR), last_voice + 1)
              if j == beats or not on_a["vocals"][j]]
    voice_out = max(pauses) if pauses else max(last_voice, VOICE_FADE_BEATS)

    if not loop:
        clash = keys_clash(a, c)
        # A mashup needs a voice worth hearing over C, in a key that goes with it.
        mashup = (allows_either(allowed, Strategy.MASHUP) and beats >= STEM_BEATS and not clash
                  and on_a["vocals"][:beats - beats // 4].mean() >= MASHUP_VOICE_SHARE
                  # The voice needs C's beat under it from the first moment.
                  and on_c["drums"][0] and on_c["drums"][:beats - beats // 4].mean() >= MASHUP_DRUMS_SHARE
                  and (not allows_either(allowed, Strategy.STEM_BLEND)
                       or _variation(a, c, "mashup").random() < MASHUP_CHANCE))
        if mashup or allows_either(allowed, Strategy.STEM_BLEND):
            return _stem_drop_plan(plan, beats, beat, first_drums, clash, note, mashup)
    if not loop or not allows_either(allowed, Strategy.EXTENDED_STEM_BLEND):
        return None
    extra = loop["repeats"] * (loop["to_sec"] - loop["from_sec"])
    t = lambda j: j * beat  # noqa: E731
    at_swap = t(swap) + extra  # C drops in, after A's bars played again
    total = length + extra

    def curve(points: list[tuple[float, float]]) -> list[dict]:
        out = [{"t": round(min(max(p, 0.0), total), 3), "db": round(max(db, MUTE_DB), 1)} for p, db in points]
        return [p for i, p in enumerate(out) if i == 0 or p["t"] > out[i - 1]["t"]]

    def fade(t0: float, t1: float, top: float, rising: bool) -> list[tuple[float, float]]:
        shape = np.sin if rising else np.cos
        return [(t0 + (t1 - t0) * f, top + 20 * np.log10(max(shape(f * np.pi / 2), 1e-6)))
                for f in np.linspace(0, 1, 9)]

    held = _switched(total, True, (at_swap, False))
    drop = _switched(total, False, (at_swap, True))
    stem_automation = {
        "a": {"drums": held, "bass": held, "other": held,
              "vocals": curve([(0, 0)] + fade(t(voice_out - VOICE_FADE_BEATS), t(voice_out), 0.0, False)
                              + [(total, MUTE_DB)])},
        "c": {
            # C's drums build up under A's bars coming round again.
            "drums": curve([(0, MUTE_DB), (t(swap), MUTE_DB)]
                           + fade(t(swap), t(swap) + BEATS_PER_BAR * beat, EXTEND_C_DRUMS_DB, True)
                           + [(at_swap, EXTEND_C_DRUMS_DB), (at_swap + STEM_CUT_SEC, 0), (total, 0)]),
            "bass": drop, "other": drop, "vocals": drop,
        },
    }
    voices = ("A's voice ends before C's starts" if first_voice is not None and on_a["vocals"].any()
              else "the voices never meet")
    bars = int(round((loop["to_sec"] - loop["from_sec"]) / beat)) // BEATS_PER_BAR
    times = {1: "once", 2: "twice"}.get(loop["repeats"], f"{loop['repeats']} times")
    what, verb = ("last bar", "plays") if bars == 1 else (f"last {bars} bars", "play")
    note(f"A near perfect match: A's {what} before the swap {verb} again {times} while C's drums join, "
         f"then C drops in whole; {voices}")
    extra_beats = int(round(extra / beat))
    stretch = total / length
    for band in plan["automation"].values():
        for p in band:
            p["t"] = round(p["t"] * stretch, 3)
    plan["a"]["stop_sec"] = round(plan["a"]["stop_sec"] + extra, 3)
    plan["a"]["loop"] = loop
    plan["overlap_beats"] = beats + extra_beats
    plan["overlap_sec"] = round(total, 3)
    plan["tempo"] = tempo_curve(c, c_in, rate, total)
    plan |= {"strategy": Strategy.EXTENDED_STEM_BLEND.value,
             "strategy_name": Strategy.EXTENDED_STEM_BLEND.label, "stem_automation": stem_automation,
             "stem_drop_sec": round(at_swap, 3),
             "stem_throw": _throw_entry(at_swap, beat, ["vocals"] if keys_clash(a, c) else ["vocals", "other"])}
    return plan


def _switched(total: float, start_on: bool, *switches: tuple[float, bool]) -> list[dict]:
    """The gain of a stem switched on or off at these times, with no fade to speak of."""
    level = 0.0 if start_on else MUTE_DB
    points = [(0.0, level)]
    for at, on in switches:
        points.append((at, level))
        for f in np.linspace(0, 1, 9)[1:]:  # even in gain, so a change over leaves no hole
            gain = f if on else 1 - f
            points.append((at + STEM_CUT_SEC * f, max(round(float(20 * np.log10(max(gain, 1e-6))), 1), MUTE_DB)))
        level = 0.0 if on else MUTE_DB
    points.append((total, level))
    out = [{"t": round(min(max(p, 0.0), total), 3), "db": db} for p, db in points]
    return [p for i, p in enumerate(out) if i == 0 or p["t"] > out[i - 1]["t"]]


def _throw_entry(drop: float, beat: float, stems: list[str]) -> dict:
    return {"from_sec": round(max(drop - STEM_THROW_BEATS * beat, 0.0), 3), "to_sec": round(drop, 3), "stems": stems,
            "level": STEM_THROW_LEVEL, "decay_sec": STEM_THROW_DECAY_SEC}


def _stem_drop_plan(plan: dict, beats: int, beat: float, first_drums: int, clash: bool,
                    note: Callable[[str], None], mashup: bool = False) -> dict:
    """A stem blend you can hear. C's drums cut in over A's for its voice and melodies
    to ride on, C's bass takes over under them, then everything stops for a beat but
    the echo of A's voice, and the whole of C drops in."""
    def bar(j: float) -> int:
        return int(round(j / BEATS_PER_BAR)) * BEATS_PER_BAR

    total = beats * beat
    drop = bar(beats - max(BEATS_PER_BAR, beats // 4))
    drums = min(int(np.ceil(first_drums / BEATS_PER_BAR)) * BEATS_PER_BAR, drop - BEATS_PER_BAR)
    bass = min(max(bar((drums + drop) / 2), drums + BEATS_PER_BAR), drop)
    if mashup:  # all of C but its voice, from the start
        drums = bass = 0
    t_drums, t_bass, t_drop = drums * beat, bass * beat, drop * beat
    # In a short blend there is no bar for C's bass before the drop: A's holds until then.
    early_bass = bass < drop

    curve = partial(_switched, total)
    stem_automation = {
        "a": {
            "drums": curve(True, (t_drums, False)),
            "bass": curve(True, (t_bass if early_bass else t_drop, False)),
            "other": curve(True, (t_bass if clash and early_bass else t_drop, False)),
            "vocals": curve(True, (t_drop, False)),
        },
        "c": {
            "drums": curve(False, (t_drums, True)),
            "bass": curve(False, (t_bass if early_bass else t_drop, True)),
            "other": curve(False, (t_drop, True)),
            "vocals": curve(False, (t_drop, True)),
        },
    }
    strategy = Strategy.STEM_BLEND
    if mashup:
        strategy = Strategy.MASHUP
        for name in ("drums", "bass", "other"):
            stem_automation["a"][name] = curve(True, (0.0, False))
            stem_automation["c"][name] = curve(True)
    note(f"Both songs have stems: C's beat takes over under A on beat {drums + 1} of {beats}, "
         f"and C drops in whole on beat {drop + 1}")
    plan |= {"strategy": strategy.value, "strategy_name": strategy.label,
             "stem_automation": stem_automation, "stem_drop_sec": round(t_drop, 3),
             # No echo of melodies that had already gone.
             "stem_throw": _throw_entry(t_drop, beat, ["vocals"] if mashup or (clash and early_bass)
                                        else ["vocals", "other"])}
    return plan


def _stem_loop(a: Track, c: Track, plan: dict, stems_a, stems_c, swap: int, beat: float,
               offset_a: float) -> dict | None:
    """A's bars to play again before the swap of a stem blend, {"from_sec",
    "to_sec", "repeats"} (times of A's tail segment, on the beat grid of the
    blend), where the blend is near perfect and those bars repeat cleanly (see
    EXTEND_*)."""
    if plan["score"]["total"] >= EXTEND_MAX_SCORE or len(a.beats) < 2:
        return None
    a_in, c_in = plan["a"]["mix_start_sec"], plan["c"]["start_from_sec"]
    rate, beats = plan["c"]["playback_rate"], plan["overlap_beats"]
    for loop_beats in EXTEND_LOOP_BEATS:
        if swap < loop_beats:
            continue
        # On the blend's own grid, so that C's beats stay on A's after each repeat.
        start, stop = a_in + (swap - loop_beats) * beat, a_in + swap * beat
        if max(float(np.min(np.abs(a.beats - x))) for x in (start, stop)) > EXTEND_SNAP_SEC:
            continue
        if not _repeats_cleanly(stems_a, start + offset_a, stop + offset_a, loop_beats, beat):
            continue
        repeats = max(1, int(_vary(_variation(a, c, "extend"), EXTEND_BEATS)) // loop_beats)
        extra = repeats * (stop - start)
        total = beats * beat + extra
        c_end = c_in + total * rate
        if c_end + C_END_MARGIN_SEC > c.duration or not stems_c.covers(c_in, c_end):
            continue
        # C's drums play from the loop on, so they can join under A's.
        steps = int(round(total / beat))
        n = int(round(beat * rate * RENDER_SR))
        song = sum(stems_c.at(name, c_in, steps * n) for name in STEMS)
        floor = 10 * np.log10(np.mean(song ** 2) + 1e-12) - STEM_ACTIVE_DB
        drums = stems_c.at("drums", c_in, steps * n).reshape(steps, n, 2)
        on = 10 * np.log10((drums ** 2).mean(axis=(1, 2)) + 1e-12) > floor
        if on[swap:].mean() < EXTEND_C_DRUMS_SHARE:
            continue
        return {"from_sec": round(start, 4), "to_sec": round(stop, 4), "repeats": repeats}
    return None


def _repeats_cleanly(stems, start: float, stop: float, beats: int, beat: float) -> bool:
    """A's `beats` from `start` to `stop` (file seconds) are made of drums and
    bass, the drums in all but one beat, and each of its last bars (at least two)
    sounds like the next."""
    n = int(round(beat * RENDER_SR))
    drums, bass = stems.at("drums", start, beats * n), stems.at("bass", start, beats * n)
    song = sum(stems.at(name, start, beats * n) for name in STEMS)
    power = lambda x: float(np.mean(x ** 2)) + 1e-12  # noqa: E731
    if (power(drums) + power(bass)) / power(song) < EXTEND_RHYTHM_SHARE:
        return False
    floor = 10 * np.log10(power(song)) - STEM_ACTIVE_DB
    per_beat = 10 * np.log10((drums.reshape(beats, n, 2) ** 2).mean(axis=(1, 2)) + 1e-12)
    if (per_beat <= floor).sum() > 1:
        return False
    # The rhythm's loudness in quarter beats, bar by bar, over two bars at least.
    beats = max(beats, 2 * BEATS_PER_BAR)
    at = stop - beats * beat
    if not stems.covers(at, stop):
        return False
    rhythm = (stems.at("drums", at, beats * n) + stems.at("bass", at, beats * n)).mean(axis=1)
    step = n // EXTEND_ENVELOPE_STEPS
    rhythm = rhythm[:beats * EXTEND_ENVELOPE_STEPS * step]
    env = np.sqrt((rhythm.reshape(-1, step) ** 2).mean(axis=1))
    bars = env.reshape(beats // BEATS_PER_BAR, -1)
    likeness = [float(np.corrcoef(x, y)[0, 1]) for x, y in zip(bars, bars[1:])]
    return bool(likeness) and min(likeness) >= EXTEND_BAR_SIMILARITY


def _special_plan(strategy: Strategy, a: Track, c: Track, a_in: float, c_in: float, length: float, beats: int,
                  a_extra: dict, automation: dict, *, rate: float = 1.0, matched: bool = False,
                  grid_a: dict | None = None, grid_c: dict | None = None, delay: float = 0.0,
                  score: dict | None = None) -> dict:
    return build_plan(strategy, a, c, a_in, c_in, rate, length, beats, automation, matched=matched,
                      gain=gain_db(a, c, a_in, c_in + (length - delay) * rate),
                      grid_a=grid_a or dict(NO_GRID), grid_c=grid_c or dict(NO_GRID), a_extra=a_extra, delay=delay,
                      score=score)


def _variation(a: Track, c: Track, salt: str = "") -> np.random.Generator:
    """Different for every pair of songs, the same each time for one pair (and
    `salt`, so that a new choice does not change the draws of the others)."""
    text = f"{a.bpm}{a.key}{a.scale}{c.bpm}{c.key}{c.scale}{a.rms_db.sum():.1f}{c.rms_db.sum():.1f}{salt}"
    return np.random.default_rng(zlib.crc32(text.encode()))


def _vary(rng: np.random.Generator, setting):
    if isinstance(setting, list):
        return setting[int(rng.integers(len(setting)))]
    return float(rng.uniform(*setting))


def _pan_sides(rng: np.random.Generator, count: int, depth: float) -> list[float]:
    """Places from -depth to depth: the center first, then mostly, not always,
    changing sides, starting on either."""
    side, out = (1 if rng.random() < 0.5 else -1), [0.0]
    while len(out) < count:
        out.append(round(float(side * depth * rng.uniform(0.45, 1.0)), 2))
        if rng.random() < PAN_SWAP_CHANCE:
            side = -side
    return out


def _pan_path(rng: np.random.Generator, beat: float, seconds: float, depth: float) -> list[list[float]]:
    """A wandering way between the sides that turns on beats: [seconds, side]."""
    times = [0.0]
    while times[-1] < seconds:
        times.append(round(times[-1] + beat * _vary(rng, PAN_STEP_BEATS), 3))
    return [list(p) for p in zip(times, _pan_sides(rng, len(times), depth))]


def _beats_start(c: Track, c_in: float) -> float:
    """Where C's drums begin, at or after c_in; its end if they do not."""
    for t in np.arange(c_in, c.times[-1] - 2, 0.5):
        if drumminess(c, t, t + 2) > SOFT_DRUMS:
            return float(t)
    return float(c.times[-1])


def _beats_late(c: Track, c_in: float) -> bool:
    return _beats_start(c, c_in) - c_in > MAX_LATE_BEATS * 60 / c.bpm


def _on_bar(track: Track, groove, k: int, bar_beat: int, step: int, reach: int) -> int:
    """The beat of the groove nearest k (going `step` at a time, at most `reach`
    beats) that is beat `bar_beat` of its bar; k itself where the bars are not
    known or none is."""
    for j in range(k, k + step * (reach // abs(step) + 1), step):
        if track.bar_beat(groove.at(j)) in (None, bar_beat):
            return j
    return k


def _clash(a: Track, c: Track, a_in: float, c_in: float, rate: float, t0: float, t1: float) -> bool:
    """The keys clash, or both songs sing in [t0, t1) of the mix."""
    return keys_clash(a, c) or vocal_share(a, c, a_in, c_in, rate, t0, t1) > VOCAL_CLASH_SHARE


def _matched_rate(ga, gc, half_double: bool = False) -> float | None:
    """C's rate for its beats to land on A's, if allowed (half or double time
    only with half_double)."""
    rate, matched = tempo_rate(ga.bpm, gc.bpm, MAX_TRANSITION_SPEEDUP)
    if not matched or (not half_double and abs(rate - ga.bpm / gc.bpm) > 1e-9):
        return None
    return rate


def _groove_info(g, source: str) -> dict:
    return {"source": source, "residual_ms": round(g.residual * 1000, 1)}


def _pad_plan(a: Track, c: Track, note: Callable[[str], None] | None = None) -> dict | None:
    """A ends on a pad: let it ring, stretched if it is short, while C comes in
    slowly; if C starts on a pad too, the two pads are blended."""
    pad_a = pad_at_end(a)
    if pad_a is None:
        return None
    pad_c = pad_at_start(c)
    strategy = Strategy.PAD_BLEND if pad_c else Strategy.PAD_HOLD
    rng = _variation(a, c)
    limit = _vary(rng, PAD_OVERLAP_SEC if pad_c else PAD_MIN_OVERLAP_SEC)
    if pad_c:
        limit = min(limit, pad_c[1] - pad_c[0])
    if keys_clash(a, c):
        limit = min(limit, _vary(rng, PAD_CLASH_OVERLAP_SEC))

    pad_end = min(pad_a[1], float(a.times[-1])) - PAD_END_MARGIN_SEC
    have = pad_end - pad_a[0]
    length = min(limit, have * PAD_MAX_STRETCH)
    a_in = pad_end - min(have, length)
    c_in = max(0.0, pad_c[0] if pad_c else _content_bounds(c)[0])
    if c_in + length > c.times[-1]:
        return None

    kf = keyframer(a_in, c_in, 1.0)
    # A carries on at full level first, C has the last part for itself; where both
    # sing, C's voice waits until A's is going.
    sing = vocal_share(a, c, a_in, c_in, 1.0, 0.0, length * 0.6) > VOCAL_CLASH_SHARE
    bands = {
        "low": two_fades(kf, (length * 0.2, length * 0.6), (length * 0.2, length * 0.6), length),
        "mid": two_fades(kf, (length * 0.2, length * 0.8) if sing else (length * 0.25, length),
                         (length * 0.4, length * 0.95) if sing else (0, length * 0.8), length),
        "high": two_fades(kf, (length * 0.15, length * 0.9),
                          (length * 0.3, length * 0.85) if sing else (0, length * 0.7), length),
    }
    if note:
        note(f"A's ending pad lasts {have:.1f} s, stretched {length / have:.1f}x to fill "
             f"{length:.1f} s{'; C starts on a pad too' if pad_c else ''}")
    hold = {"kind": "pad", "from_sec": round(a_in + PAD_LEAD_SEC, 3), "to_sec": round(pad_end, 3),
            "duration_sec": round(length - PAD_LEAD_SEC, 3)}
    return _special_plan(strategy, a, c, a_in, c_in, length, int(round(length * a.bpm / 60)), {"hold": hold}, bands)


def _groove_plan(a: Track, c: Track, attack_a: dict, attack_c: dict, hold_beats: int) -> dict | None:
    """The beats fit: after A's groove ends only its kick (or bassline) is kept
    going as a loop, C comes in above it, and then C's low end takes over. C may
    be in half or double time, its downbeats on A's."""
    ga, gc = find_groove(a, True, attack_a), find_groove(c, False, attack_c)
    if ga is None or gc is None or ga.kind is None or gc.kind is None:
        return None
    # A bassline is a melody: kept going under C, it must be in a key that fits.
    if ga.kind == "bass" and keys_clash(a, c):
        return None
    rate = _matched_rate(ga, gc, half_double=True)
    loop_beats = KICK_LOOP_BEATS if ga.kind == "kick" else BASS_LOOP_BEATS
    # The hold starts on a downbeat, and so do A's mix start and the loop.
    last = _on_bar(a, ga, ga.beats - 1, 0, -1, BEATS_PER_BAR - 1)
    if rate is None or last < max(loop_beats, HOLD_LEAD_BEATS):
        return None

    beat = ga.period
    beats = HOLD_LEAD_BEATS + hold_beats
    length, lead = beats * beat, HOLD_LEAD_BEATS * beat
    hold_at = ga.at(last)
    a_in = hold_at - lead
    if a_in < a.times[0] + CONTEXT_SEC:
        return None

    # C's groove has to be running by the time its low end comes in. Its beats
    # per beat of A: 1, or 2 or 1/2 in double or half time.
    per = round(beat * rate / gc.period * 2) / 2
    first = int(np.ceil((max(_content_bounds(c)[0], 0.0) - c.hop - gc.start) / gc.period))
    swap_beat = beats - BEATS_PER_BAR
    k = max(first, -int(swap_beat * per))
    while gc.at(k) < 0:
        k += 1
    k = _on_bar(c, gc, k, 0, 1, BEATS_PER_BAR - 1)
    c_in = gc.at(k)
    if (k + int(np.ceil((swap_beat + SWAP_GROOVE_BEATS) * per)) > gc.beats + GROOVE_TRUST_BEATS
            or _beats_late(c, c_in)):
        return None
    c_out = c_in + length * rate
    if c_out > c.times[-1] or c_out > c.duration - C_END_MARGIN_SEC:
        return None

    kf = keyframer(a_in, c_in, rate)
    late = _clash(a, c, a_in, c_in, rate, lead * 0.25, lead)
    bands = {
        "low": bass_swap(kf, swap_beat * beat, beat / 8, length),
        "mid": two_fades(kf, (0, lead), _part(lead, LATE_MID_FADE if late else (0.25, 1.5)), length),
        "high": two_fades(kf, (0, lead), _part(lead, LATE_HIGH_FADE if late else (0.0, 1.25)), length),
    }
    hold = {
        "kind": ga.kind,
        "from_sec": round(hold_at - HOLD_PRE_SEC, 4),
        "to_sec": round(hold_at - HOLD_PRE_SEC, 4),
        "loop_start_sec": round(hold_at - loop_beats * beat - HOLD_PRE_SEC, 4),
        "loop_beats": loop_beats,
        "beat_sec": round(beat, 6),
        "duration_sec": round(length - lead + HOLD_PRE_SEC, 4),
    }
    strategy = Strategy.KICK_HOLD if ga.kind == "kick" else Strategy.BASS_HOLD
    return _special_plan(strategy, a, c, a_in, c_in, length, beats, {"hold": hold}, bands, rate=rate, matched=True,
                         grid_a=_groove_info(ga, "groove"), grid_c=_groove_info(gc, "groove"))


def _snare_plan(a: Track, c: Track, attack_a: dict, attack_c: dict, hold_beats: int) -> dict | None:
    """Both songs have a clear snare: A thins out to its snare alone, which carries
    on as a loop while C, snare on snare, takes over from below."""
    ga, gc = find_snare(a, True, attack_a), find_snare(c, False, attack_c)
    rate = None if ga is None or gc is None else _matched_rate(ga, gc)
    if rate is None:
        return None
    beat = ga.period
    # Snares are on the second and fourth beats: the hold starts on a second one.
    hold_at = ga.at(_on_bar(a, ga, (ga.beats - 1) // 2 * 2, 1, -2, BEATS_PER_BAR))
    a_in = hold_at - HOLD_LEAD_BEATS * beat
    if a_in < a.times[0] + CONTEXT_SEC:
        return None

    beats = HOLD_LEAD_BEATS + hold_beats
    length, lead = beats * beat, HOLD_LEAD_BEATS * beat
    # C enters on one of its snares, so they land on A's.
    k = 2 * int(np.ceil((_content_bounds(c)[0] - c.hop - gc.start) / gc.period / 2))
    k = max(k, 2 * int(np.ceil(-gc.start / gc.period / 2)), -HOLD_LEAD_BEATS)
    k = _on_bar(c, gc, k, 1, 2, BEATS_PER_BAR)
    if k + HOLD_LEAD_BEATS + SWAP_GROOVE_BEATS > gc.beats + GROOVE_TRUST_BEATS:
        return None
    c_in = gc.at(k)
    c_out = c_in + length * rate
    if c_in < 0 or _beats_late(c, c_in) or c_out > c.times[-1] or c_out > c.duration - C_END_MARGIN_SEC:
        return None

    kf = keyframer(a_in, c_in, rate)
    c_fade = _part(lead, LATE_SNARE_FADE if _clash(a, c, a_in, c_in, rate, lead * 0.25, lead) else (0.25, 1.25))
    bands = {
        "low": bass_swap(kf, lead, beat / 8, length),
        "mid": two_fades(kf, (length * 0.999, length), c_fade, length),
        "high": two_fades(kf, (length * 0.999, length), c_fade, length),
    }
    hold = {
        "kind": "snare",
        "lead_sec": round(lead, 4),
        "from_sec": round(hold_at - HOLD_PRE_SEC, 4),
        "to_sec": round(hold_at - HOLD_PRE_SEC, 4),
        "loop_start_sec": round(hold_at - SNARE_LOOP_BEATS * beat - HOLD_PRE_SEC, 4),
        "loop_beats": SNARE_LOOP_BEATS,
        "beat_sec": round(beat, 6),
        "duration_sec": round(length - lead + HOLD_PRE_SEC, 4),
        "fade_sec": round((hold_beats / 2) * beat, 4),
    }
    return _special_plan(Strategy.SNARE_HOLD, a, c, a_in, c_in, length, beats, {"hold": hold}, bands, rate=rate,
                         matched=True, grid_a=_groove_info(ga, "snare"), grid_c=_groove_info(gc, "snare"))


def _ramp_plan(a: Track, c: Track, grid: str, good: float) -> dict | None:
    """The tempos are too far apart for C to follow A: A's tempo moves to C's
    (over more beats the further it goes), then the two blend beat on beat as in
    the classic mix. C plays at its own speed throughout."""
    if a.bpm <= 0 or c.bpm <= 0:
        return None
    to = round(min((c.bpm * f / a.bpm for f in (0.5, 1.0, 2.0)), key=lambda r: abs(r - 1)), 5)
    ramp_beats = next((b for b in RAMP_BEATS if abs(to - 1) <= b * MAX_RAMP_PER_BEAT), None)
    if ramp_beats is None or abs(to - 1) > MAX_RAMP_SHIFT:
        return None
    beat = 60 / a.bpm
    ramp = round(ramp_beats * beat, 4)
    rate = 1 / to  # C's seconds per second of A once A is at C's tempo
    (a_grid, grid_a), (c_grid, grid_c) = _beat_grid(a, grid), _beat_grid(c, grid)
    _, a_end = _content_bounds(a)
    c_room = min(float(c.times[-1]), c.duration - C_END_MARGIN_SEC)
    entries = [float(t) for t in c_grid[c_grid >= _content_bounds(c)[0] - c.hop][:C_ENTRY_BEATS]
               if t >= 0 and not _beats_late(c, float(t))]
    best = None
    for n in RAMP_OVERLAP_BEATS:
        span = n * beat
        for s in a_grid:
            s, o = float(s), float(s) + ramp
            if s < a.times[0] + CONTEXT_SEC or o + span > a_end + a.hop:
                continue
            length = float(ramp_time(o, s, ramp, to)) - s + span / to
            for c_in in entries:
                if c_in + length > c_room:
                    continue
                score = _score(a, c, o, c_in, span, rate, a_end)
                if best is None or score["total"] < best[0]["total"]:
                    best = (score, s, o, c_in, n, length)
    if best is None or best[0]["total"] >= good:
        return None

    score, s, o, c_in, n, length = best
    delay = float(ramp_time(o, s, ramp, to)) - s
    start = {"t": 0.0, "a_time": round(s, 3), "c_time": round(c_in, 3), "a_db": 0.0, "c_db": MUTE_DB}
    automation = {band: [start] + [p | {"t": round(delay + p["t"] / to, 3)} for p in points]
                  for band, points in _automation(a, c, o, c_in, rate, beat, n).items()}
    return _special_plan(Strategy.TEMPO_RAMP, a, c, s, c_in, length, ramp_beats + n,
                         {"ramp": {"from_sec": round(s, 4), "length_sec": ramp, "rate": to}}, automation,
                         matched=True, grid_a=grid_a, grid_c=grid_c, delay=delay,
                         score={k: round(v, 4) for k, v in score.items() if k != "c_gain_db"})


def _part(lead: float, shares: tuple[float, float]) -> tuple[float, float]:
    return lead * shares[0], lead * shares[1]


def _sings_from(c: Track, c_in: float) -> bool:
    """C sings soon after its entry."""
    return bool(c.vocals) and bool(c.voiced(np.arange(c_in, c_in + C_SINGS_SEC, VOCAL_STEP_SEC)).mean()
                                   > VOCAL_CLASH_SHARE)


def _effect_cut(a: Track, c: Track, before: np.ndarray, c_in: float) -> float:
    """Where A ends in its effect: its last beat before it fades, or a little
    earlier, on a bar line and, where C sings soon after its entry, before A's
    voice in the beat that is echoed or left to ring."""
    beat = 60 / a.bpm
    c_sings = _sings_from(c, c_in)
    near = [float(b) for b in before[::-1] if b >= before[-1] - EFFECT_CUT_BACK_BEATS * beat + 1e-6]

    def quiet(b: float) -> bool:
        return not c_sings or not a.voiced(np.arange(b - beat, b, VOCAL_STEP_SEC)).any()

    def on_bar(b: float) -> bool:
        return a.bar_beat(b) in (None, 0)

    reach = [b for b in near if b >= near[0] - (BEATS_PER_BAR - 0.5) * beat]
    return next((b for b in near if on_bar(b) and quiet(b)), next((b for b in reach if on_bar(b)), near[0]))


def _effect_entry(a: Track, c: Track, cut: float, c_in: float, enter: float, tail: float, beat: float) -> float:
    """How long after A's cut C comes in: so that C's first downbeat falls on one
    of A's where both songs' bars are known, else C's first beat on A's beat."""
    bar_a = BEATS_PER_BAR * 60 / a.bpm
    if a.bar_beat(cut) == 0 and c.downbeat is not None:
        bar_c = BEATS_PER_BAR * 60 / c.bpm
        down = c.downbeat + np.ceil((c_in - c.downbeat) / bar_c - 1e-6) * bar_c
        if down - c_in < 8 + bar_c:
            shift = (down - c_in + enter) % bar_a
            on_bar = enter - shift if enter >= shift else enter - shift + bar_a
            if on_bar < tail - beat:
                return on_bar
    first = float(c.beats[0]) if len(c.beats) else c_in
    return enter - ((first - c_in + enter) % beat if first - c_in < 8 else 0.0)


def _effect_beat(bpm: float) -> float:
    low, high = EFFECT_BPM_RANGE
    while bpm < low:
        bpm *= 2
    while bpm > high:
        bpm /= 2
    return 60 / bpm


def _effect_plan(a: Track, c: Track, taste: Taste, note: Callable[[str], None] = lambda text: None,
                 allowed: frozenset[str] | None = None) -> dict | None:
    """The songs do not blend: A ends and C starts as it begins by itself, on A's
    beat. Which ending is a draw, weighted by what A's ending allows (ENDINGS:
    soft endings mostly ring out in a reverb, steady ones echo, drummy ones are
    also swept away by a filter or end in a drop) and by how well it suits the
    music. With room in C, or now and then (more often between songs far
    apart), the ending is a drastic one."""
    if a.bpm <= 0 or not len(a.beats):
        return None
    beat = _effect_beat(a.bpm)
    before = a.beats[a.beats <= min(fade_start(a), float(a.times[-1]))]
    if not len(before):
        return None
    c_in = max(0.0, _content_bounds(c)[0] - HOLD_PRE_SEC)
    cut = _effect_cut(a, c, before, c_in)
    rng = _variation(a, c)
    drastic = bool(_beats_start(c, c_in) - c_in >= BIG_ROOM_SEC or rng.random() < taste.drastic_factor() / BIG_ONE_IN)

    soft = drumminess(a, max(a.times[0], cut - 8), cut) < SOFT_DRUMS
    steady = float(np.std(np.diff(a.beats[-16:]))) < 0.03 * 60 / a.bpm if len(a.beats) >= 8 else False
    # A's harmony or voice going on over C's: a shorter, softer tail, and more drops.
    clash = keys_clash(a, c) or (_sings_from(c, c_in) and bool(a.voiced(np.arange(cut - beat, cut, VOCAL_STEP_SEC)).any()))

    weights = {}
    for kind, (soft_weight, drummy_weight, needs_steady) in ENDINGS.items():
        if kind == "cut" and not a.own_beat:  # off A's beat it sounds like a fault
            continue
        weight = soft_weight if soft else drummy_weight
        if (weight > 0 and (steady or not needs_steady)
                and any(allows_either(allowed, name) for name in ENDING_STRATEGIES[kind])):
            weights[kind] = weight * taste.fit("beat_roll" if kind == "chop" else kind) * (DROP_CLASH if clash and kind in DROPS else 1.0)
    pick = _variation(a, c, "ending")
    if weights:
        total = sum(weights.values())
        odds = sorted(weights.items(), key=lambda kw: -kw[1])
        note("AI weighs the endings: " + ", ".join(f"{ENDING_NAMES[k]} {round(100 * w / total)}%" for k, w in odds))
    while weights:
        kinds = list(weights)
        p = np.array([weights[k] for k in kinds])
        kind = kinds[int(pick.choice(len(kinds), p=p / p.sum()))]
        if kind in ("reverb", "echo"):
            # ENDING_STRATEGIES lists the plain ring-out first, the big one second.
            big = drastic if allows_either(allowed, ENDING_STRATEGIES[kind][drastic]) else not drastic
            plan = _ring_plan(a, c, cut, c_in, beat, rng, big, clash, kind)
        elif kind == "filter":
            plan = _filter_plan(a, c, cut, c_in, beat, rng)
        elif kind == "tape_stop":
            plan = _tape_stop_plan(a, c, cut, c_in, beat)
        elif kind == "beat_roll":
            plan = _beat_roll_plan(a, c, cut, c_in, beat, drastic)
        elif kind == "chop":
            plan = _chop_plan(a, c, cut, c_in, beat)
        elif kind == "cut":
            plan = _cut_plan(a, c, cut, c_in, beat)
        elif kind == "backspin":
            plan = _backspin_plan(a, c, cut, c_in, beat)
        else:
            plan = _riser_plan(a, c, cut, c_in, beat, drastic)
        if plan:
            return plan
        del weights[kind]
    return None


def _echo_beat(a: Track, c: Track) -> float | None:
    """The time between echoes of A: one of its beats, as detected, not faster than
    MAX_ECHO_BPM. None where echoes would not be in time: A's beat is unsure, or
    C goes at another tempo."""
    if len(a.beats) < 8 or a.bpm <= 0 or c.bpm <= 0:
        return None
    gaps = np.diff(a.beats[-16:])
    beat = float(np.median(gaps))
    if beat <= 0 or float(np.std(gaps)) > ECHO_BEAT_SPREAD * beat:
        return None
    while 60 / beat > MAX_ECHO_BPM:
        beat *= 2
    ratio = np.log2(c.bpm * beat / 60)  # 0, 1 or -1: the same, double or half the tempo
    if abs(2 ** (ratio - round(ratio)) - 1) > ECHO_TEMPO_APART:
        return None
    return beat


def _ring_plan(a: Track, c: Track, cut: float, c_in: float, beat: float, rng: np.random.Generator,
               drastic: bool, tame: bool, kind: str) -> dict | None:
    """A rings out in a reverb or echoes away from its cut while C comes in."""
    if kind == "echo":
        beat = _echo_beat(a, c)
        if beat is None:
            return None
    lead = EFFECT_LEAD_BEATS * beat
    a_in = cut - lead
    if a_in < a.times[0] + CONTEXT_SEC:
        return None

    def sized(settings: dict) -> dict:
        size = {k: _vary(rng, v) for k, v in settings.items()}
        soften = BIG_TAME if drastic else TAME
        return {k: v * soften.get(k, 1.0) for k, v in size.items()} if tame else size

    if kind == "reverb":
        size = sized(BIG_REVERB if drastic else REVERB)
        strategy = Strategy.BIG_REVERB_OUT if drastic else Strategy.REVERB_OUT
        effect = {"kind": "reverb", "decay_sec": round(size["decay_sec"], 2), "level": round(size["level"], 3),
                  "pan_path": _pan_path(rng, beat, size["tail_sec"], size["pan_depth"])}
        enter, tail = size["enter_sec"], size["tail_sec"]
    else:
        size = sized(BIG_ECHO if drastic else ECHO)
        strategy = Strategy.BIG_ECHO_OUT if drastic else Strategy.ECHO_OUT
        repeats = int(np.ceil(size["tail_beats"] / size["delay_beats"]))
        effect = {"kind": "echo", "repeats": repeats, "pans": _pan_sides(rng, repeats, size["pan_depth"]),
                  "feedback": round(size["feedback"], 3), "level": round(size["level"], 3),
                  "delay_sec": round(size["delay_beats"] * beat, 4), "source_sec": round(beat, 4)}
        enter, tail = size["enter_beats"] * beat, size["tail_beats"] * beat
    effect |= {"cut_sec": round(cut, 4), "drastic": drastic, "tamed": tame,
               "width": round(_vary(rng, BIG_WIDTH if drastic else WIDTH), 3)}
    enter = _effect_entry(a, c, cut, c_in, enter, tail, beat)
    delay = lead + max(enter, 0.0)
    length = lead + tail
    if drastic:
        effect["open_sec"] = round((length - delay) * BIG_C_OPENS, 3)
    if c_in + length - delay + C_END_MARGIN_SEC > c.duration:
        return None

    kf = keyframer(a_in, c_in, 1.0)
    flat = [kf(0, 0, 0), kf(length, 0, 0)]
    return _special_plan(strategy, a, c, a_in, c_in, length, int(round(length / beat)), {"effect": effect},
                         {band: list(flat) for band in BAND_GROUPS}, delay=delay)


def _first_hit(c: Track, c_in: float) -> float | None:
    """C's first downbeat from about c_in on, or its first beat where its bars
    are not known."""
    early = c_in - 0.05
    if c.downbeat is not None:
        bar = BEATS_PER_BAR * 60 / c.bpm
        return float(c.downbeat + np.ceil((early - c.downbeat) / bar) * bar)
    later = c.beats[c.beats >= early]
    return float(later[0]) if len(later) else None


def _drop_plan(strategy: Strategy, a: Track, c: Track, cut: float, c_in: float, beat: float, run: float,
               lead: float, effect: dict) -> dict | None:
    """A plays from `lead` before its last `run` seconds, in which the effect acts
    (from effect cut_sec = cut - run), and stops on the bar line at `cut`, where
    C comes in on its first downbeat. Only for a C whose beat starts right away."""
    a_in = cut - run - lead
    hit = _first_hit(c, c_in)
    if a_in < a.times[0] + CONTEXT_SEC or hit is None:
        return None
    # C's pickup, if any, plays under A's last beats; its drums come in with its downbeat.
    pickup = hit - c_in
    if pickup > min(run, DROP_PICKUP_BEATS * beat) or _beats_start(c, c_in) - hit > BEATS_PER_BAR * 60 / c.bpm:
        return None
    delay = lead + run - pickup
    length = lead + run + DROP_C_BEATS * beat
    if c_in + length - delay + C_END_MARGIN_SEC > c.duration:
        return None
    effect |= {"cut_sec": round(cut - run, 4)}
    kf = keyframer(a_in, c_in, 1.0)
    flat = [kf(0, 0, 0), kf(length, 0, 0)]
    return _special_plan(strategy, a, c, a_in, c_in, length, int(round(length / beat)), {"effect": effect},
                         {band: list(flat) for band in BAND_GROUPS}, delay=delay)


def _tape_stop_plan(a: Track, c: Track, cut: float, c_in: float, beat: float) -> dict | None:
    """A brakes to a halt like a turntable switched off, and C drops in where A's
    next bar would have begun."""
    brake = _vary(_variation(a, c, "tape_stop"), TAPE_STOP_BEATS) * beat
    effect = {"kind": "tape_stop", "brake_sec": round(brake, 4), "drastic": False, "tamed": False, "width": 0.0}
    return _drop_plan(Strategy.TAPE_STOP, a, c, cut, c_in, beat, brake, EFFECT_LEAD_BEATS * beat, effect)


def _cut_plan(a: Track, c: Track, cut: float, c_in: float, beat: float) -> dict | None:
    """A plays up to the bar line and C is there: nothing in between. A ends only
    as much before it as C has of a pickup."""
    hit = _first_hit(c, c_in)
    if hit is None or not np.any(np.abs(c.low_onsets - hit) <= CUT_HIT_SEC):  # C must start with a clear hit
        return None
    if c.mean_rms_db(hit, hit + 4 * 60 / c.bpm) < c.mean_rms_db(hit, float(c.times[-1])) - CUT_C_BELOW_DB:
        return None
    run = float(np.clip(hit - c_in, 0.02, DROP_PICKUP_BEATS * beat))
    effect = {"kind": "cut", "drastic": False, "tamed": False, "width": 0.0}
    return _drop_plan(Strategy.CUT, a, c, cut, c_in, beat, run, EFFECT_LEAD_BEATS * beat, effect)


def _backspin_plan(a: Track, c: Track, cut: float, c_in: float, beat: float) -> dict | None:
    """A is spun back like a record and C drops in where A's next bar would have begun."""
    spin = _vary(_variation(a, c, "backspin"), BACKSPIN_BEATS) * beat
    effect = {"kind": "backspin", "spin_sec": round(spin, 4), "drastic": False, "tamed": False, "width": 0.0}
    return _drop_plan(Strategy.BACKSPIN, a, c, cut, c_in, beat, spin, EFFECT_LEAD_BEATS * beat, effect)


def _beat_roll_plan(a: Track, c: Track, cut: float, c_in: float, beat: float, drastic: bool) -> dict | None:
    """The start of A's last bar (or two) repeated ever faster, a beat, half a
    beat, a quarter, while it thins out, and C drops in on the next bar line."""
    pattern = BIG_BEAT_ROLL if drastic else _vary(_variation(a, c, "beat_roll"), BEAT_ROLLS)
    run = sum(beats * times for beats, times in pattern) * beat
    effect = {"kind": "beat_roll", "beat_sec": round(beat, 6), "pattern": pattern, "drastic": drastic,
              "tamed": False, "width": 0.0}
    return _drop_plan(Strategy.BEAT_ROLL, a, c, cut, c_in, beat, run, EFFECT_LEAD_BEATS * beat, effect)


def _chop_plan(a: Track, c: Track, cut: float, c_in: float, beat: float) -> dict | None:
    """A's beat chopped ever faster and higher, and C drops in."""
    run = sum(beats * times for beats, times in CHOP) * beat
    effect = {"kind": "chop", "beat_sec": round(beat, 6), "pattern": CHOP, "run_sec": round(run, 4),
              "level": CHOP_RISER_LEVEL, "drastic": True, "tamed": False, "width": 0.0}
    return _drop_plan(Strategy.CHOP_DROP, a, c, cut, c_in, beat, run, EFFECT_LEAD_BEATS * beat, effect)


def _riser_plan(a: Track, c: Track, cut: float, c_in: float, beat: float, drastic: bool) -> dict | None:
    """Noise rises over A's last bars while A thins out, and C drops in on the
    bar line where it peaks. Noise has no key or tempo, so it fits any two songs."""
    run = (BIG_RISER_BEATS if drastic else RISER_BEATS) * beat
    effect = {"kind": "riser", "rise_sec": round(run, 4), "beat_sec": round(beat, 6),
              "level": round(_vary(_variation(a, c, "riser"), RISER_LEVEL), 3), "drastic": drastic,
              "tamed": False, "width": 0.0}
    return _drop_plan(Strategy.NOISE_RISER, a, c, cut, c_in, beat, run, 0.0, effect)


def _filter_plan(a: Track, c: Track, cut: float, c_in: float, beat: float,
                 rng: np.random.Generator) -> dict | None:
    """A thins out under a rising highpass while C, under an opening lowpass,
    takes over the low end partway."""
    beats = _vary(rng, FILTER_BEATS)
    # A's and C's drums are not matched: heard together only briefly. Keys that
    # clash are kept short too.
    room = _beats_start(c, c_in) - c_in + FILTER_DRUM_OVERLAP_BEATS * beat
    beats = min(beats, max(FILTER_MIN_BEATS, int(room / beat) // BEATS_PER_BAR * BEATS_PER_BAR))
    if keys_clash(a, c):
        beats = FILTER_MIN_BEATS
    length = beats * beat
    a_in = cut - length
    if a_in < a.times[0] + CONTEXT_SEC or c_in + length + C_END_MARGIN_SEC > c.duration:
        return None
    kf = keyframer(a_in, c_in, 1.0)
    # Where both sing, C's voice comes in as A's goes.
    late = _clash(a, c, a_in, c_in, 1.0, 0.0, length)
    bands = {
        "low": bass_swap(kf, length * _vary(rng, FILTER_BASS_SWAP), beat / 2, length),
        "mid": two_fades(kf, (length * 0.5, length), (length * 0.5, length) if late else (0, beat * 2), length),
        "high": two_fades(kf, (length * 0.6, length), (length * 0.4, length) if late else (0, beat * 2), length),
    }
    effect = {"kind": "filter", "cut_sec": round(cut, 4), "open_sec": round(length * 0.7, 3), "drastic": False,
              "beat_sec": round(beat, 6), "width": round(_vary(rng, WIDTH), 3)}
    return _special_plan(Strategy.FILTER_SWEEP, a, c, a_in, c_in, length, beats, {"effect": effect}, bands)
