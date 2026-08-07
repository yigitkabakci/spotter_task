"""Train the final model on the whole of train-test.csv and save it.

Milestone 3 fixed the rule: model selection happens on rolling-origin folds, and the model that
produces the submission is retrained on every labelled row. There is no split here by design.

    python scripts/train.py
"""
from __future__ import annotations

import argparse
import time

from freight_rate.config import load_config
from freight_rate.predict import save_artifact, train_final_model


def main() -> None:
    argparse.ArgumentParser(description=__doc__).parse_args()

    config = load_config()
    print(f"Training {config['models']['n_estimators']} iterations, seed {config['seed']}, "
          f"smearing {'on' if config['models'].get('smearing') else 'off'}")

    started = time.perf_counter()
    artifact = train_final_model(config)
    elapsed = time.perf_counter() - started

    path = save_artifact(artifact, config)
    print(f"\n{artifact}")
    print(f"trained in {elapsed:.1f}s")
    print(f"saved to {path}")
    print("\nmodels/ is gitignored, so the artifact is not committed — the pipeline is")
    print("reproduced by running this script, not by shipping a binary.")


if __name__ == "__main__":
    main()
