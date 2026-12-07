"""Training and testing the daily model.

    train.py       the command: python daily_model/training/train.py --underlying NIFTY
    validation.py  the splits: random (default) or expanding walk-forward folds
    lags.py        the days back: which features of the 2 / 3 days before are added
    baselines.py   the rules a model has to beat
    evaluate.py    metrics and the report
    models/        one file per model kind, and what they share (ensemble.py)
"""
