import sys
from datetime import timedelta
from unittest.mock import patch

from django.db import DatabaseError
from django.test import TestCase
from django.utils import timezone

from reader import views
from reader.apps import _serving, release_abandoned_claims
from reader.ingestion import compute_hash
from reader.models import ProcessedBook


class ReleaseAbandonedClaimsTest(TestCase):
    """A process dying mid-run used to lock its book for views.STALE_PROCESSING_AFTER;
    startup releases the claim instead, since a new process means the owner is gone.
    """

    def setUp(self):
        self.hash = compute_hash("abandoned claim text")
        self.book = ProcessedBook.objects.create(
            content_hash=self.hash, title="Abandoned", status="processing",
            output_path=f"outputs/{self.hash}/",
        )

    def _age_book(self, delta):
        ProcessedBook.objects.filter(pk=self.book.pk).update(
            updated_at=timezone.now() - delta
        )

    def test_processing_book_is_failed(self):
        release_abandoned_claims()
        book = ProcessedBook.objects.get(pk=self.book.pk)
        self.assertEqual(book.status, "failed")
        self.assertIn("restart", book.error_message)

    def test_released_book_is_immediately_claimable(self):
        # The point of the whole exercise: no waiting out the staleness timeout.
        self._age_book(timedelta(seconds=5))
        release_abandoned_claims()
        self.assertEqual(views._claim_for_processing(self.hash), 1)

    def test_release_advances_updated_at(self):
        # QuerySet.update() bypasses auto_now, so a stale timestamp would survive the
        # release and leave the staleness check reasoning about the dead owner's clock.
        self._age_book(timedelta(hours=2))
        stale = ProcessedBook.objects.get(pk=self.book.pk).updated_at
        release_abandoned_claims()
        self.assertGreater(ProcessedBook.objects.get(pk=self.book.pk).updated_at, stale)

    def test_other_statuses_are_untouched(self):
        for status in ("pending", "done", "failed"):
            content_hash = compute_hash(f"{status} book text")
            ProcessedBook.objects.create(
                content_hash=content_hash, title=status, status=status,
                output_path=f"outputs/{content_hash}/",
            )
        release_abandoned_claims()
        for status in ("pending", "done"):
            book = ProcessedBook.objects.get(title=status)
            self.assertEqual(book.status, status)
            self.assertEqual(book.error_message, "")

    def test_database_error_does_not_propagate(self):
        # An unmigrated or unreachable database must not stop the process from starting.
        with patch(
            "reader.models.ProcessedBook.objects.filter",
            side_effect=DatabaseError("relation does not exist"),
        ):
            release_abandoned_claims()


class ServingTest(TestCase):
    """ready() only releases claims when this process actually serves the app."""

    def _without_pytest(self):
        """Drop pytest from sys.modules so _serving() sees a non-test process."""
        ctx = patch.dict(sys.modules)
        ctx.start()
        del sys.modules["pytest"]
        self.addCleanup(ctx.stop)

    def test_runserver_serves(self):
        self._without_pytest()
        with patch("sys.argv", ["manage.py", "runserver"]):
            self.assertTrue(_serving())

    def test_bare_wsgi_invocation_serves(self):
        self._without_pytest()
        with patch("sys.argv", ["gunicorn"]):
            self.assertTrue(_serving())

    def test_migrate_does_not_serve(self):
        # The table does not exist yet on a fresh database.
        self._without_pytest()
        with patch("sys.argv", ["manage.py", "migrate"]):
            self.assertFalse(_serving())

    def test_other_manage_commands_do_not_serve(self):
        # A `manage.py shell` next to a live runserver must not fail its running book.
        self._without_pytest()
        for command in ("shell", "dbshell", "loaddata", "createsuperuser"):
            with patch("sys.argv", ["manage.py", command]):
                self.assertFalse(_serving(), command)

    def test_pytest_does_not_serve(self):
        # No patching: pytest really is imported right now, which is the whole signal.
        # A test run points at the dev database while runserver may be mid-pipeline
        # against it, and releasing there would steal that live claim.
        with patch("sys.argv", ["manage.py", "runserver"]):
            self.assertFalse(_serving())
