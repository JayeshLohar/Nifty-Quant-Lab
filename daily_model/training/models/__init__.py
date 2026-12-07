"""The model kinds, one file each: a direction classifier and a severity regressor, built from
config.toml's settings.

    lightgbm_model.py   LightGBM
    catboost_model.py   CatBoost
    xgboost_model.py    XGBoost
    mlp_model.py        neural network (hidden layers)
    iterations.py       iterations, stopping, the losses and the progress printed
    ensemble.py         seeds, calibration, the ensemble, Uncertain, SHAP

A new kind is a file with classifier(cfg, seed), regressor(cfg, seed), fit(...) (setting
est.losses_) and contributions(est, X), its settings section in config.toml, and an entry in
ensemble.KINDS.
"""
