import logging
import os
import sys

from django.apps import AppConfig

logger = logging.getLogger(__name__)


class ReaderConfig(AppConfig):
    default_auto_field = "django.db.models.BigAutoField"
    name = "reader"

    def ready(self):
        if _serving():
            release_abandoned_claims()


def _serving():
    """True when this process is a server rather than a one-shot management command.

    Under manage.py only `runserver` serves; every other command (migrate, shell,
    loaddata, ...) is a short-lived process that may run alongside a live server, and
    releasing claims there would fail a book that server is mid-pipeline on. A
    deny-list of commands can't keep up with what manage.py offers, so this is an
    allow-list. Anything not launched through manage.py (gunicorn, uvicorn) is a server.

    pytest is detected by import rather than by argv, which catches `python -m pytest`
    and IDE runners too — under those, argv[0] is a __main__.py path naming nothing.
    """
    if "pytest" in sys.modules:
        return False
    if os.path.basename(sys.argv[0]) == "manage.py":
        return len(sys.argv) > 1 and sys.argv[1] == "runserver"
    return True


def release_abandoned_claims():
    """Fail any book left "processing" by a process that is no longer running.

    stream_view claims a book by flipping its status to "processing", and nothing
    resets that flag if the process dies mid-run (crash, restart, Ctrl-C), so the book
    stays locked until views.STALE_PROCESSING_AFTER elapses. This process starting up
    means every claim already in the table belongs to a dead one, so release them now
    instead of making the user wait out the timeout on a book nobody is working on.

    updated_at is set explicitly because QuerySet.update() bypasses auto_now.
    """
    from django.db import DatabaseError
    from django.utils import timezone

    from reader.models import ProcessedBook

    try:
        released = ProcessedBook.objects.filter(status="processing").update(
            status="failed",
            error_message="Interrupted by a server restart.",
            updated_at=timezone.now(),
        )
    except DatabaseError:
        # Unmigrated or unreachable database. ready() runs before anything can be
        # served, so a failure here must not stop the process from starting at all.
        logger.debug("could not release abandoned claims", exc_info=True)
        return
    if released:
        logger.info("released %d abandoned processing claim(s)", released)
