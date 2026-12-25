"""2v2 logs keep all four players and identify the searched player by tag."""

from copy import deepcopy
from typing import Any

from test_royale_adapter import battle

from clash_sos.infrastructure.clash_royale.adapter import adapt_battle


def team_battle() -> dict[str, Any]:
    """List the searched player second, as official logs often do."""
    raw = battle(mode="TeamVsTeam")
    ally, second = deepcopy(raw["team"][0]), deepcopy(raw["opponent"][0])
    ally |= {"tag": "#ALLY", "name": "Ally"}
    ally["cards"][0]["name"] = "Mini P.E.K.K.A"
    second |= {"tag": "#GHI", "name": "Second"}
    second["cards"][0]["name"] = "Prince"
    raw["team"].insert(0, ally)
    raw["opponent"].append(second)
    return raw


def test_reads_all_four_decks_when_player_is_listed_second() -> None:
    result = adapt_battle(team_battle(), "#ABC")

    assert result.skip_reason is None
    assert result.outcome == "win"
    assert result.player_deck[0] == "knight:base"
    assert result.partner is not None and result.opponent_partner is not None
    assert (result.partner.name, result.partner.deck[0]) == ("Ally", "mini-pekka:base")
    assert (result.opponent_name, result.opponent_deck[0]) == ("Opponent", "barbarians:base")
    assert (result.opponent_partner.name, result.opponent_partner.deck[0]) == (
        "Second",
        "prince:base",
    )


def test_orients_the_result_when_player_is_on_the_opponent_side() -> None:
    result = adapt_battle(team_battle(), "#GHI")

    assert result.outcome == "loss"
    assert result.player_deck[0] == "prince:base"
    assert result.partner is not None and result.partner.name == "Opponent"
    assert result.opponent_name == "Ally"
    assert result.opponent_partner is not None and result.opponent_partner.name == "Player"


def test_keeps_each_partner_tower() -> None:
    raw = team_battle()
    raw["team"][0]["supportCards"] = [{"id": 159000000, "name": "Tower Princess", "level": 11}]

    result = adapt_battle(raw, "#ABC")

    assert result.partner is not None and result.partner.tower.level == 11
    assert result.player_tower is not None and result.player_tower.issue == "missing_tower"


def test_any_unknown_partner_card_blocks_scoring_but_keeps_the_result() -> None:
    for side, index in (("team", 0), ("opponent", 1)):
        raw = team_battle()
        raw[side][index]["cards"][0]["name"] = "Future Card"

        result = adapt_battle(raw, "#ABC")

        assert result.skip_reason == "unknown_card"
        assert result.outcome == "win"


def test_drawn_team_battle_is_not_scored() -> None:
    raw = team_battle()
    for side in raw["opponent"]:
        side["crowns"] = 3

    assert adapt_battle(raw, "#ABC").skip_reason == "draw"


def test_uneven_teams_stay_unsupported() -> None:
    raw = team_battle()
    raw["opponent"].pop()

    result = adapt_battle(raw, "#ABC")

    assert result.skip_reason == "team_battle"
    assert result.partner is None and result.opponent_partner is None


def test_one_on_one_battles_have_no_partners() -> None:
    result = adapt_battle(battle(), "#ABC")

    assert result.partner is None and result.opponent_partner is None
