import pytest
from django.conf import settings


@pytest.fixture
def settings_fixture(db, settings):
    """Fixture to provide access to Django settings."""
    return settings


@pytest.fixture(autouse=True)
def _jobs_inline(settings):
    """Run background jobs synchronously so view tests don't need cross-thread DB access."""
    settings.JOBS_INLINE = True


@pytest.fixture(autouse=True)
def _chatterbox_engine(settings):
    """Keep a developer's .env from switching which engine the tests exercise."""
    settings.NARRATION_ENGINE = "chatterbox"
