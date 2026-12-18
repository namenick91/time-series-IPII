"""Параметры интерпретируемой N-BEATS"""

from hw4 import config as hw4

SEED = 17

NBEATS = {
    "h":              hw4.HORIZON,
    "stack_types":    ["trend", "seasonality"],
    "n_blocks":       [1, 1],
    "mlp_units":      [[64, 64], [64, 64]],
    "basis":          "polynomial",
    "n_basis":        2,
    "n_harmonics":    3,
    "activation":     "ReLU",
    "scaler_type":    "identity",

    "random_seed":    SEED,
    "max_steps":      1000,
    "learning_rate":  1e-3,
    "num_lr_decays":  3,

    "batch_size":         32,
    "windows_batch_size": 512,
    "valid_batch_size":   256,

    "start_padding_enabled":                False,
    "training_data_availability_threshold": 1.0,

    "accelerator":          "cpu",
    "deterministic":        True,
    "logger":               False,
    "enable_progress_bar":  False,
    "enable_model_summary": False,
    "enable_checkpointing": False,
}
