"""Параметры общего эксперимента"""

TRAIN_END      = "2011-09-29"
VALIDATION_END = "2011-10-27"
TEST_END       = "2011-12-08"

CALENDAR_HORIZON = 14
MIN_HISTORY      = 84  # календарных дней на train

# Шаги моделей без суббот
PERIOD    = 6
HORIZON   = 12
CONTEXTS  = (24, 48)
LAGS      = [1, 6, 12]
QUANTILES = (0.1, 0.5, 0.9)

SEED       = 7
SAMPLES    = 100
EPOCHS     = 8
BATCH_SIZE = 64
EMBEDDING  = 8

DEEPAR = {
    "num_layers":   2,
    "hidden_size":  32,
    "dropout_rate": 0.1,
    "lr":           1e-3,
    "scaling":      True,
}
