import { useId, useState } from "react";

import type { Battle, Outcome } from "../../api/playerAnalysis";
import { fullTime, modeLabel, percent, relativeTime, skipLabel } from "../../lib/format";
import { type Upset, upsetOf } from "../../lib/upset";
import { DeckGrid, MiniDeck } from "./DeckGrid";
import "./battles.css";

const OUTCOMES: Record<Outcome, { letter: string; label: string }> = {
  win: { letter: "W", label: "Win" },
  loss: { letter: "L", label: "Loss" },
  draw: { letter: "D", label: "Draw" },
  unknown: { letter: "–", label: "Unknown result" },
};

function WinChance({ probability, upset }: { probability: number; upset: Upset | null }) {
  const value = percent(probability);
  return (
    <span className={upset ? `win-chance upset-${upset}` : "win-chance"}>
      <span className="win-chance-track" aria-hidden="true">
        <span style={{ width: value }} />
      </span>
      <span className="num">{value}</span>
      <span className="visually-hidden"> win chance{upset && `, upset ${upset}`}</span>
    </span>
  );
}

function detailMeta(battle: Battle, upset: Upset | null): string {
  return [modeLabel(battle.mode), fullTime(battle.timestamp), upset && `upset ${upset}`]
    .filter(Boolean)
    .join(" · ");
}

function opponentLabel({ opponent_name, opponent_partner }: Battle): string {
  return opponent_partner ? `${opponent_name} & ${opponent_partner.name}` : opponent_name;
}

type ChanceBarProps = { probability: number; opponent: string; isTeam: boolean };

function ChanceBar({ probability, opponent, isTeam }: ChanceBarProps) {
  const you = percent(probability);
  return (
    <div className="chance-bar">
      <div className="chance-bar-labels num">
        <span>
          {isTeam ? "Your team" : "You"} {you}
        </span>
        <span>
          {percent(1 - probability)} {opponent}
        </span>
      </div>
      <div
        className="chance-bar-track"
        role="meter"
        aria-label={isTeam ? "Your team's win chance" : "Your win chance"}
        aria-valuemin={0}
        aria-valuemax={100}
        aria-valuenow={Math.round(probability * 100)}
      >
        <span style={{ width: you }} />
      </div>
    </div>
  );
}

type BattleRowProps = { battle: Battle };

function BattleRow({ battle }: BattleRowProps) {
  const [open, setOpen] = useState(false);
  const detailId = useId();
  const outcome = OUTCOMES[battle.outcome];
  const upset = upsetOf(battle);
  const opponent = opponentLabel(battle);
  return (
    <li className={open ? "battle battle-open" : "battle"}>
      <button
        type="button"
        className="battle-row"
        aria-expanded={open}
        aria-controls={detailId}
        onClick={() => setOpen((value) => !value)}
      >
        <span className={`outcome outcome-${battle.outcome}`}>
          <span aria-hidden="true">{outcome.letter}</span>
          <span className="visually-hidden">{outcome.label}</span>
        </span>
        <span className="battle-opponent">{opponent}</span>
        <span className="mini-side mini-side-player">
          <MiniDeck cards={battle.player_cards} />
          {battle.partner && <MiniDeck cards={battle.partner.cards} />}
        </span>
        <span className="battle-vs" aria-hidden="true">
          vs
        </span>
        <span className="mini-side mini-side-opponent">
          <MiniDeck cards={battle.opponent_cards} />
          {battle.opponent_partner && <MiniDeck cards={battle.opponent_partner.cards} />}
        </span>
        {battle.win_probability === null ? (
          <span className="battle-skip">{skipLabel(battle.skip_reason)}</span>
        ) : (
          <WinChance probability={battle.win_probability} upset={upset} />
        )}
        <time
          className="battle-ago"
          dateTime={battle.timestamp ?? undefined}
          title={fullTime(battle.timestamp) || undefined}
        >
          {relativeTime(battle.timestamp)}
        </time>
        <span className="battle-chevron" aria-hidden="true" />
      </button>
      <div id={detailId} className="battle-detail" hidden={!open}>
        {open && (
          <>
            <div className="duel">
              <div className="duel-side">
                <DeckGrid
                  label="You"
                  cards={battle.player_cards}
                  tower={battle.player_tower}
                  isPlayer
                />
                {battle.partner && (
                  <DeckGrid
                    label={battle.partner.name}
                    cards={battle.partner.cards}
                    tower={battle.partner.tower}
                  />
                )}
              </div>
              <div className="duel-side">
                <DeckGrid
                  label={battle.opponent_name}
                  cards={battle.opponent_cards}
                  tower={battle.opponent_tower}
                  mirrored
                />
                {battle.opponent_partner && (
                  <DeckGrid
                    label={battle.opponent_partner.name}
                    cards={battle.opponent_partner.cards}
                    tower={battle.opponent_partner.tower}
                    mirrored
                  />
                )}
              </div>
            </div>
            {battle.win_probability === null ? (
              <p className="battle-skip-note">{skipLabel(battle.skip_reason)}</p>
            ) : (
              <ChanceBar
                probability={battle.win_probability}
                opponent={opponent}
                isTeam={battle.partner !== null}
              />
            )}
            <p className="battle-meta">{detailMeta(battle, upset)}</p>
          </>
        )}
      </div>
    </li>
  );
}

export { BattleRow };
