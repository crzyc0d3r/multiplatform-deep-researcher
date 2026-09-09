"""pytest configuration: make the package importable and keep every test offline."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


@pytest.fixture(autouse=True)
def _no_live_credentials(monkeypatch):
    """Tests must never pick up real keys from the developer's environment or .env."""
    for name in ("BRIGHT_DATA_API_TOKEN", "OPENAI_API_KEY", "SEARCH_MODEL", "SPECIALIST_MODEL", "RESPONSE_MODEL", "MAX_URLS_PER_PLATFORM"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("DEEP_RESEARCHER_NO_DOTENV", "1")
    yield
