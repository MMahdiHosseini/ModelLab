import os
import sys
import tempfile
from pathlib import Path

# must happen before `core` is imported: use a throw-away data folder
os.environ["MODELLAB_DATA_DIR"] = tempfile.mkdtemp(prefix="modellab-test-")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import warnings

warnings.filterwarnings("ignore")
