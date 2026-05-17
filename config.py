from pathlib import Path

ROOT = Path(__file__).parent

# Data directories
DATA_RAW       = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
DATA_FEATURES  = ROOT / "data" / "features"
MODELS_DIR     = ROOT / "models"

# Ensure directories exist on import
for _dir in [DATA_RAW, DATA_PROCESSED, DATA_FEATURES, MODELS_DIR]:
    _dir.mkdir(parents=True, exist_ok=True)

# Data generation parameters
N_SYSTEMS         = 59
START_DATE        = "2015-01-01"
END_DATE          = "2024-12-31"
RANDOM_SEED       = 42

# BWA label parameters
BWA_BASE_RATE         = 0.025   # ~2.5% of system-days are positive class
BWA_SIGNAL_STRENGTH   = 0.80   # Strength of feature-to-BWA correlation

# Model parameters (used in Phase 3)
TEST_SIZE             = 0.20
VALIDATION_SIZE       = 0.10
CV_N_SPLITS           = 5
BWA_RISK_THRESHOLD    = 0.35   # Probability above which we flag HIGH risk

# API parameters (used in Phase 5)
API_HOST = "0.0.0.0"
API_PORT = 8000
