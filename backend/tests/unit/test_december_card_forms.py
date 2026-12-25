"""November and December identities stay distinct through live parsing and collection."""

import pytest
from test_collector_normalize import battle

from clash_sos.infrastructure.clash_royale.adapter import adapt_battle
from clash_sos.infrastructure.clash_royale.card_media import parse_card_media
from clash_sos.infrastructure.clash_royale.catalog import (
    CURRENT_CARD_ATTRIBUTES,
    CURRENT_CARD_CATALOG,
)
from clash_sos.infrastructure.clash_royale.collector_normalize import (
    BattleRejected,
    normalize_battle,
)

ICONS = "https://api-assets.clashroyale.com/"


def test_december_identities_append_without_renumbering() -> None:
    assert [
        (entry.source_id, entry.card.identity_key) for entry in CURRENT_CARD_CATALOG.entries[184:]
    ] == [
        (184, "giant:evolution"),
        (185, "mirror:evolution"),
        (186, "archer-queen:evolution"),
        (187, "barbarian-king:champion"),
    ]


@pytest.mark.parametrize(
    ("name", "api_id", "max_level", "markers", "identity"),
    [
        ("Giant", 26000003, 14, {"evolutionLevel": 1}, "giant:evolution"),
        ("Giant", 26000003, 14, {"evolutionLevel": 2}, "giant:hero"),
        ("Mirror", 28000006, 11, {}, "mirror:base"),
        ("Mirror", 28000006, 11, {"evolutionLevel": 1}, "mirror:evolution"),
        ("Archer Queen", 26000072, 6, {}, "archer-queen:champion"),
        ("Archer Queen", 26000072, 6, {"evolutionLevel": 1}, "archer-queen:evolution"),
        ("Barbarian King", 26000108, 6, {}, "barbarian-king:champion"),
    ],
)
def test_december_cards_normalize_to_their_own_identity(
    name: str, api_id: int, max_level: int, markers: dict[str, int], identity: str
) -> None:
    raw = battle()
    raw["team"][0]["cards"][3] = {
        "name": name,
        "id": api_id,
        "level": max_level,
        "maxLevel": max_level,
        **markers,
    }
    adapted = adapt_battle(raw, "#ABC")
    assert adapted.skip_reason is None
    assert adapted.player_deck[3] == identity
    normalized = normalize_battle(raw, "#ABC")
    assert normalized.exclusion_reason is None
    assert (identity, 16) in normalized.sides[0].cards


@pytest.mark.parametrize(
    ("name", "form"), [("Barbarian King", 1), ("Archer Queen", 2), ("Mirror", 2), ("Giant", 3)]
)
def test_unreleased_forms_reject_without_base_substitution(name: str, form: int) -> None:
    raw = battle()
    raw["team"][0]["cards"][3].update(name=name, evolutionLevel=form)
    with pytest.raises(BattleRejected, match="unknown_card"):
        normalize_battle(raw, "#ABC")


def test_barbarian_king_costs_seven_and_his_ground_attack_has_no_air_role() -> None:
    king = CURRENT_CARD_ATTRIBUTES.for_identity("barbarian-king:champion")
    assert king.elixir == 7 and king.roles == frozenset()


def test_official_card_list_supplies_barbarian_king_media() -> None:
    media = parse_card_media(
        {
            "items": [
                {
                    "id": 26000108,
                    "name": "Barbarian King",
                    "elixirCost": 7,
                    "iconUrls": {"medium": f"{ICONS}king.png"},
                }
            ]
        }
    )
    assert media.icon("barbarian-king:champion") == f"{ICONS}king.png"
    assert media.elixir["barbarian-king"] == 7
