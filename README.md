# Hard Counter

Hard Counter is a project for understanding how difficult a player's Clash Royale
matches were. The goal is a tool that combines deck matchup estimates with match
history to show rolling strength of schedule, expected wins, and performance
relative to expectation.

## Current capabilities

- Audit and prepare ranked match data from the Kaggle version 6 archive.
- Train and evaluate deck matchup models, including LightGBM, card-pair baselines, and an optional attention model.
- Prepare normalized official battle snapshots and train attention models that
  consume eight cards plus each side's recorded tower troop.
- Look up a player on demand through the backend's `/api/player-analysis` route.
  The web app shows the resulting report, including each battle's decks and
  estimated win chance.
- See 2v2 battles in that report with all four decks. Their win chance averages the
  log-odds of the four cross-team 1v1 matchups, so it ignores teammate synergy, and
  they do not count toward schedule totals.
- Build two eight-card decks in the web app's Matchup page and compare their
  predicted win chances, including tower troops when required by the selected model.

Model outputs estimate matchups under an equal-skill assumption.
The deployed model was trained on June 2026 ranked level-16 battles, then fine-tuned
on battles from September 24 to October 11 and December 17 to 29, 2026. Later battle
estimates extend beyond that training population; identities absent from the selected
artifact are skipped. Tower-aware estimates require a new trained artifact; existing
deck-only artifacts remain compatible.
Live battle history is not saved locally.

## Development

See [SETUP.md](docs/SETUP.md) for installation, local commands, data
preparation, model training, and quality checks.

See [DEPLOYMENT.md](docs/DEPLOYMENT.md) for publishing a pinned model and deploying
the frontend and API together on Vercel.

See [MODEL_INPUTS.md](docs/MODEL_INPUTS.md) for selected card catalogs and
attributes, attention cache rebuilding, and live model coverage.

See [experiments/README.md](experiments/README.md) for reproducible ML study and
artifact conventions.
