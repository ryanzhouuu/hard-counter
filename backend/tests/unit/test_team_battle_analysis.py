"""2v2 win chances average four deck matchups and never affect schedule totals."""

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import pytest
from test_royale_adapter import battle
from test_team_battle_adapter import team_battle

from clash_sos.application import live_analysis
from clash_sos.application.live_analysis import LiveAnalysisResponse
from clash_sos.application.live_model import DeckPair, LiveModelInfo, TowerPair
from clash_sos.domain.analytics import MatchupPrediction, PredictionState
from clash_sos.domain.canonical import RecordIssue

INFO = LiveModelInfo("pair", "data", "catalog", "2026-06", "deck_and_tower")
Chance = Callable[[DeckPair], float | None]


def _prediction(chance: float | None) -> MatchupPrediction:
    if chance is None:
        return MatchupPrediction(
            state=PredictionState.UNAVAILABLE, issue=RecordIssue.UNAVAILABLE_MODEL_COVERAGE
        )
    return MatchupPrediction(
        state=PredictionState.AVAILABLE, side_a_win_probability=chance, provenance=INFO.provenance
    )


def _stub_model(monkeypatch: pytest.MonkeyPatch, chance: Chance) -> list[TowerPair]:
    """Record tower pairs because each deck must keep its own tower."""
    towers: list[TowerPair] = []

    def score(
        _artifact: Path, pairs: Sequence[DeckPair], *, tower_pairs: Sequence[TowerPair]
    ) -> tuple[LiveModelInfo, tuple[MatchupPrediction, ...]]:
        towers.extend(tower_pairs)
        return INFO, tuple(_prediction(chance(pair)) for pair in pairs)

    monkeypatch.setattr(live_analysis, "score_live_decks", score)
    return towers


def _analyze(raw: list[dict[str, Any]], tag: str = "#ABC") -> LiveAnalysisResponse:
    return live_analysis.analyze_live_player(
        {"tag": tag, "name": "Player"}, raw, tag=tag, artifact=Path("model"), window_size=1
    )


def _by_lead_card(pair: DeckPair) -> float:
    """Give each cross-team pairing a distinct, swap-complementary chance."""
    chances = {
        ("knight:base", "barbarians:base"): 0.9,
        ("knight:base", "prince:base"): 0.9,
        ("mini-pekka:base", "barbarians:base"): 0.5,
        ("mini-pekka:base", "prince:base"): 0.5,
    }
    lead = (pair[0][0], pair[1][0])
    return chances[lead] if lead in chances else 1 - chances[lead[1], lead[0]]


def test_averages_the_log_odds_of_all_cross_team_pairings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _stub_model(monkeypatch, _by_lead_card)

    result = _analyze([team_battle()]).battles[0]

    assert result.win_probability == pytest.approx(0.75)
    assert result.skip_reason is None
    assert result.partner is not None and result.partner.name == "Ally"
    assert result.opponent_partner is not None and result.opponent_partner.name == "Second"
    assert len(result.partner.cards) == len(result.opponent_partner.cards) == 8


def test_opposing_players_get_complementary_chances(monkeypatch: pytest.MonkeyPatch) -> None:
    _stub_model(monkeypatch, _by_lead_card)

    assert _analyze([team_battle()], "#DEF").battles[0].win_probability == pytest.approx(0.25)


def test_each_deck_is_scored_with_its_own_tower(monkeypatch: pytest.MonkeyPatch) -> None:
    towers = _stub_model(monkeypatch, _by_lead_card)
    raw = team_battle()
    raw["team"][0]["supportCards"] = [{"id": 159000000, "name": "Tower Princess"}]

    _analyze([raw])

    assert sorted(towers, key=str) == [
        ("tower-princess:tower", None),
        ("tower-princess:tower", None),
        (None, None),
        (None, None),
    ]


def test_team_battles_leave_schedule_totals_unchanged(monkeypatch: pytest.MonkeyPatch) -> None:
    _stub_model(monkeypatch, lambda _: 0.6)
    solo = battle()
    newer_team = team_battle() | {"battleTime": "20260926T120000.000Z"}

    alone, mixed = _analyze([solo]), _analyze([newer_team, solo])

    assert mixed.schedule.model_dump(exclude={"excluded_count"}) == alone.schedule.model_dump(
        exclude={"excluded_count"}
    )
    assert mixed.schedule.excluded_count == 1
    assert [entry.in_window for entry in mixed.battles] == [False, True]


def test_one_uncovered_pairing_removes_the_team_chance(monkeypatch: pytest.MonkeyPatch) -> None:
    _stub_model(monkeypatch, lambda pair: None if pair[1][0] == "prince:base" else 0.6)
    raw = team_battle()
    tower = {"supportCards": [{"id": 159000000, "name": "Tower Princess"}]}
    for side in (*raw["team"], *raw["opponent"]):
        side |= tower

    result = _analyze([raw]).battles[0]

    assert result.win_probability is None
    assert result.skip_reason == "model_coverage"


def test_reports_a_partner_tower_problem(monkeypatch: pytest.MonkeyPatch) -> None:
    _stub_model(monkeypatch, lambda _: None)
    raw = team_battle()
    tower = {"supportCards": [{"id": 159000000, "name": "Tower Princess"}]}
    for side in (*raw["team"], raw["opponent"][0]):
        side |= tower

    assert _analyze([raw]).battles[0].skip_reason == "missing_tower"
