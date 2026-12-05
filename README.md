Player_Piano investigates whether traditional RBF/linear SVR and a two-branch 1D CNN can predict job automation probability for 2030.

- `main`: project scaffold, Kaggle import, contract, and contract tests.
- `daniel/stand-in`: working stand-in implementation for loading, splitting, preprocessing, skill ordering, and linear-SVR experiments.
- `zoey/models`: Zoey's RBF SVR and CNN model work; branched from `daniel/stand-in`.
- `daniel/real`: future branch containing Daniel's real implementation.
- The stand-in is marked `STAND_IN = True` and will be replaced behind the same contract.
- Run `python -m pytest tests/contract -q` to validate the Daniel pipeline contract.
- Raw Kaggle data belongs in `data/raw/`; retained splits and reports belong in `artifacts/`.
- Setup: create `.venv`, install `requirements.txt`, and run `pip install -e .`.
- Phase 2 contract details are in `CONTRACT.md`; implementation swaps are in `SWAP_GUIDE.md`.
- The held-out test set is excluded from fitting and tuning.
- Both model methods use the same data partitions.
- Part 2 begins on `zoey/models` and may run RBF SVR and CNN experiments.
- The target is `Automation_Probability_2030`, bounded in `[0, 1]`.
- The Kaggle dataset is simulated and is used only to compare modeling methods.
