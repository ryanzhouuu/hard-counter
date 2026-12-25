"""Build an on-demand player report from recent official battles."""

from dataclasses import replace
from datetime import datetime
from itertools import product
from math import exp, fsum, log
from pathlib import Path
from typing import cast

from pydantic import BaseModel, Field

from clash_sos.application.live_model import DeckPair, TowerPair, score_live_decks
from clash_sos.application.rolling_sos import summarize_observations
from clash_sos.domain.analytics import MatchupPrediction, RollingSoSObservation
from clash_sos.infrastructure.card_inputs import load_live_card_catalog
from clash_sos.infrastructure.clash_royale.adapter import (
    LiveBattle,
    LiveCard,
    LivePartner,
    adapt_battle,
)
from clash_sos.infrastructure.clash_royale.tower_adapter import LiveTower


class LiveRanked(BaseModel):
    league: int
    trophies: int | None
    rank: int | None


class LivePlayer(BaseModel):
    tag: str
    name: str
    trophies: int | None
    ranked: LiveRanked | None = None


class LiveCardReport(BaseModel):
    name: str
    identity: str | None
    icon_url: str | None


class LiveTowerReport(BaseModel):
    name: str
    identity: str | None
    level: int | None
    icon_url: str | None


class LivePartnerReport(BaseModel):
    name: str
    cards: tuple[LiveCardReport, ...]
    tower: LiveTowerReport | None


class LiveBattleReport(BaseModel):
    timestamp: datetime | None
    mode: str
    opponent_name: str
    outcome: str
    player_cards: tuple[LiveCardReport, ...]
    opponent_cards: tuple[LiveCardReport, ...]
    skip_reason: str | None
    win_probability: float | None = Field(ge=0, le=1)
    in_window: bool
    player_tower: LiveTowerReport | None = None
    opponent_tower: LiveTowerReport | None = None
    partner: LivePartnerReport | None = None
    opponent_partner: LivePartnerReport | None = None


class LiveSchedule(BaseModel):
    status: str
    requested_window: int
    eligible_count: int
    excluded_count: int
    strength_of_schedule: float | None
    expected_wins: float | None
    actual_wins: int | None
    performance_above_expectation: float | None


class LiveModelReport(BaseModel):
    model_version: str
    dataset_version: str
    catalog_version: str
    training_era_id: str
    input_scope: str = "deck_only"


class LiveAnalysisResponse(BaseModel):
    player: LivePlayer
    model: LiveModelReport
    schedule: LiveSchedule
    battles: tuple[LiveBattleReport, ...]


def _int_or_none(value: object) -> int | None:
    return value if type(value) is int else None


def _ranked(profile: dict[str, object]) -> LiveRanked | None:
    season = profile.get("currentPathOfLegendSeasonResult")
    if not isinstance(season, dict):
        return None
    values = cast(dict[str, object], season)
    league = _int_or_none(values.get("leagueNumber"))
    if league is None:
        return None
    return LiveRanked(
        league=league,
        trophies=_int_or_none(values.get("trophies")),
        rank=_int_or_none(values.get("rank")),
    )


def _player(profile: dict[str, object], tag: str) -> LivePlayer:
    """Use only the requested profile and public display fields."""
    if profile.get("tag") != tag:
        raise ValueError("profile_tag_mismatch")
    name = profile.get("name")
    trophies = profile.get("trophies")
    return LivePlayer(
        tag=tag,
        name=name if isinstance(name, str) and name else tag,
        trophies=_int_or_none(trophies),
        ranked=_ranked(profile),
    )


def _card_reports(cards: tuple[LiveCard, ...]) -> tuple[LiveCardReport, ...]:
    return tuple(
        LiveCardReport(name=card.name, identity=card.identity, icon_url=card.icon_url)
        for card in cards
    )


def _tower_report(tower: LiveTower | None) -> LiveTowerReport | None:
    if tower is None:
        return None
    return LiveTowerReport(
        name=tower.name, identity=tower.identity, level=tower.level, icon_url=tower.icon_url
    )


def _partner_report(partner: LivePartner | None) -> LivePartnerReport | None:
    if partner is None:
        return None
    return LivePartnerReport(
        name=partner.name,
        cards=_card_reports(partner.cards),
        tower=_tower_report(partner.tower),
    )


def _matchups(battle: LiveBattle) -> list[tuple[DeckPair, TowerPair]]:
    """Pair every deck on the player's side with every opposing deck."""
    own = [(battle.player_deck, battle.player_tower)]
    other = [(battle.opponent_deck, battle.opponent_tower)]
    if battle.partner is not None:
        own.append((battle.partner.deck, battle.partner.tower))
    if battle.opponent_partner is not None:
        other.append((battle.opponent_partner.deck, battle.opponent_partner.tower))
    return [
        ((deck, rival), (tower and tower.identity, rival_tower and rival_tower.identity))
        for (deck, tower), (rival, rival_tower) in product(own, other)
    ]


def _win_chance(predictions: tuple[MatchupPrediction, ...]) -> float | None:
    """Average log-odds so swapping sides always yields the complementary chance."""
    chances = [
        prediction.side_a_win_probability
        for prediction in predictions
        if prediction.side_a_win_probability is not None
    ]
    if len(chances) != len(predictions):
        return None
    if len(chances) == 1:
        return chances[0]
    bounded = [min(max(chance, 1e-12), 1 - 1e-12) for chance in chances]
    log_odds = fsum(log(chance / (1 - chance)) for chance in bounded) / len(bounded)
    return 1 / (1 + exp(-log_odds))


def _coverage_reason(battle: LiveBattle, input_scope: str) -> str:
    """Prefer a specific tower problem when the model needs towers."""
    if input_scope != "deck_and_tower":
        return "model_coverage"
    towers = [battle.player_tower, battle.opponent_tower]
    towers += [side.tower for side in (battle.partner, battle.opponent_partner) if side is not None]
    issues = (tower.issue for tower in towers if tower is not None and tower.issue is not None)
    return next(issues, "model_coverage")


def _report(battle: LiveBattle, probability: float | None, in_window: bool) -> LiveBattleReport:
    return LiveBattleReport(
        timestamp=battle.timestamp,
        mode=battle.mode,
        opponent_name=battle.opponent_name,
        outcome=battle.outcome,
        player_cards=_card_reports(battle.player_cards),
        opponent_cards=_card_reports(battle.opponent_cards),
        skip_reason=battle.skip_reason,
        win_probability=probability,
        in_window=in_window,
        player_tower=_tower_report(battle.player_tower),
        opponent_tower=_tower_report(battle.opponent_tower),
        partner=_partner_report(battle.partner),
        opponent_partner=_partner_report(battle.opponent_partner),
    )


def analyze_live_player(
    profile: dict[str, object],
    raw_battles: list[dict[str, object]],
    *,
    tag: str,
    artifact: Path,
    window_size: int,
    catalog_path: Path | None = None,
) -> LiveAnalysisResponse:
    """Score known decisive battles but summarize only the newest eligible 1v1 window."""
    player = _player(profile, tag)
    catalog = load_live_card_catalog(catalog_path)
    battles = [adapt_battle(raw, tag, catalog=catalog) for raw in raw_battles]
    eligible = [battle for battle in battles if battle.skip_reason is None]
    matchups = [_matchups(battle) for battle in eligible]
    flat = [matchup for group in matchups for matchup in group]
    info, predictions = score_live_decks(
        artifact,
        [decks for decks, _ in flat],
        tower_pairs=[towers for _, towers in flat],
    )
    remaining = iter(predictions)
    observations: list[RollingSoSObservation] = []
    probabilities: dict[str, float] = {}
    unsupported: set[str] = set()
    for battle, group in zip(eligible, matchups, strict=True):
        probability = _win_chance(tuple(next(remaining) for _ in group))
        if probability is None:
            unsupported.add(battle.fingerprint)
            continue
        if battle.timestamp is None:
            raise ValueError("eligible_battle_unscored")
        probabilities[battle.fingerprint] = probability
        if battle.partner is not None:
            continue
        observations.append(
            RollingSoSObservation(
                timestamp=battle.timestamp,
                battle_fingerprint=battle.fingerprint,
                player_win_probability=probability,
                actual_win=int(battle.outcome == "win"),
                difficulty=1 - probability,
                provenance=info.provenance,
            )
        )
    for index, battle in enumerate(battles):
        if battle.fingerprint in unsupported:
            reason = _coverage_reason(battle, info.input_scope)
            battles[index] = replace(battle, skip_reason=reason)
    summary = summarize_observations(
        tag,
        observations,
        window_size=window_size,
        excluded_count=len(battles) - len(observations),
    )
    window = {observation.battle_fingerprint for observation in summary.window}
    ordered = sorted(
        battles,
        key=lambda battle: battle.timestamp.timestamp() if battle.timestamp else 0,
        reverse=True,
    )
    return LiveAnalysisResponse(
        player=player,
        model=LiveModelReport(**vars(info)),
        schedule=LiveSchedule(
            status=summary.status.value,
            requested_window=summary.requested_window,
            eligible_count=summary.eligible_count,
            excluded_count=summary.excluded_count,
            strength_of_schedule=summary.strength_of_schedule,
            expected_wins=summary.expected_wins,
            actual_wins=summary.actual_wins,
            performance_above_expectation=summary.performance_above_expectation,
        ),
        battles=tuple(
            _report(battle, probabilities.get(battle.fingerprint), battle.fingerprint in window)
            for battle in ordered
        ),
    )
