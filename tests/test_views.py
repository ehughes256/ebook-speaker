from datetime import timedelta
from unittest.mock import patch

import pytest
from pathlib import Path
from django.test import TestCase, TransactionTestCase, Client
from django.urls import reverse
from django.utils import timezone
import threading

from reader import jobs, views
from reader.models import ProcessedBook
from reader.ingestion import compute_hash
from reader.sse import sse


class UploadViewTest(TestCase):
    def setUp(self):
        self.client = Client()

    def test_get_upload_returns_200(self):
        response = self.client.get(reverse("reader:upload"))
        self.assertEqual(response.status_code, 200)

    def test_get_upload_contains_form(self):
        response = self.client.get(reverse("reader:upload"))
        self.assertContains(response, "<form")


class ProcessViewTest(TestCase):
    def setUp(self):
        self.client = Client()

    def test_post_text_creates_processedbook(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp_dir:
            with self.settings(OUTPUTS_DIR=tmp_dir):
                response = self.client.post(
                    reverse("reader:process"),
                    {"input_text": "Hello world. \"Hi,\" she said."},
                )
        self.assertEqual(ProcessedBook.objects.count(), 1)

    def test_upload_with_no_extractable_text_is_rejected(self):
        # A scanned PDF extracts to nothing; every one would share a single empty book.
        import tempfile
        from django.core.files.uploadedfile import SimpleUploadedFile
        with tempfile.TemporaryDirectory() as tmp_dir:
            with self.settings(OUTPUTS_DIR=tmp_dir):
                with patch("reader.views.normalize_input", return_value=("\n\n", "scan")):
                    response = self.client.post(
                        reverse("reader:process"),
                        {"input_file": SimpleUploadedFile("scan.pdf", b"%PDF-1.4")},
                    )
        self.assertEqual(response.status_code, 400)
        self.assertEqual(ProcessedBook.objects.count(), 0)

    def test_reupload_restores_raw_text_lost_after_row_was_created(self):
        # The row can exist without raw.txt if a request died between the two writes.
        import tempfile
        text = "Hello world. \"Hi,\" she said."
        with tempfile.TemporaryDirectory() as tmp_dir:
            with self.settings(OUTPUTS_DIR=tmp_dir):
                ProcessedBook.objects.create(content_hash=compute_hash(text), title="t", output_path="x")
                self.client.post(reverse("reader:process"), {"input_text": text})
                self.assertEqual((Path(tmp_dir) / compute_hash(text) / "raw.txt").read_text(), text)

    def test_pasted_text_title_is_not_sent_to_openlibrary(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp_dir:
            with self.settings(OUTPUTS_DIR=tmp_dir):
                with patch("reader.views.fetch_openlibrary_cover") as fetch:
                    self.client.post(reverse("reader:process"), {"input_text": "A private first line.\n\nMore."})
        fetch.assert_not_called()

    def test_post_text_redirects_to_progress(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp_dir:
            with self.settings(OUTPUTS_DIR=tmp_dir):
                response = self.client.post(
                    reverse("reader:process"),
                    {"input_text": "Hello world."},
                )
        book = ProcessedBook.objects.first()
        self.assertRedirects(
            response,
            reverse("reader:progress", args=[book.content_hash]),
            fetch_redirect_response=False,
        )

    def test_post_same_text_twice_reuses_record(self):
        import tempfile
        text = "Identical content."
        with tempfile.TemporaryDirectory() as tmp_dir:
            with self.settings(OUTPUTS_DIR=tmp_dir):
                self.client.post(reverse("reader:process"), {"input_text": text})
                self.client.post(reverse("reader:process"), {"input_text": text})
        self.assertEqual(ProcessedBook.objects.count(), 1)

    def test_post_done_book_redirects_to_results(self):
        import tempfile
        text = "Already done."
        content_hash = compute_hash(text)
        ProcessedBook.objects.create(
            content_hash=content_hash,
            title="Done",
            status="done",
            output_path=f"outputs/{content_hash}/",
        )
        with tempfile.TemporaryDirectory() as tmp_dir:
            with self.settings(OUTPUTS_DIR=tmp_dir):
                # A genuinely-complete book has annotated.txt; otherwise process_view
                # treats it as incomplete and re-runs (redirecting to progress).
                from pathlib import Path
                out = Path(tmp_dir) / content_hash
                out.mkdir(parents=True, exist_ok=True)
                (out / "annotated.txt").write_text("[NARRATOR] Already done.")
                response = self.client.post(reverse("reader:process"), {"input_text": text})
        self.assertRedirects(
            response,
            reverse("reader:results", args=[content_hash]),
            fetch_redirect_response=False,
        )

    def test_post_empty_input_returns_400(self):
        response = self.client.post(reverse("reader:process"), {})
        self.assertEqual(response.status_code, 400)

    def test_post_both_inputs_returns_400(self):
        from django.core.files.uploadedfile import SimpleUploadedFile
        response = self.client.post(
            reverse("reader:process"),
            {
                "input_text": "some text",
                "input_file": SimpleUploadedFile("test.txt", b"file content", content_type="text/plain"),
            },
        )
        self.assertEqual(response.status_code, 400)


class ProcessViewChapterTest(TestCase):
    def setUp(self):
        self.client = Client()

    def test_post_chaptered_text_writes_chapters_json(self):
        import tempfile, json
        text = "Chapter 1\n\nFirst chapter.\n\nChapter 2\n\nSecond chapter."
        with tempfile.TemporaryDirectory() as tmp_dir:
            with self.settings(OUTPUTS_DIR=tmp_dir):
                self.client.post(reverse("reader:process"), {"input_text": text})
            book = ProcessedBook.objects.first()
            from pathlib import Path
            chapters_path = Path(tmp_dir) / book.content_hash / "chapters.json"
            assert chapters_path.exists()
            data = json.loads(chapters_path.read_text())
            assert len(data) == 2
            assert data[0]["title"] == "Chapter 1"

    def test_post_plain_text_does_not_write_chapters_json(self):
        import tempfile
        text = "Just some plain text without chapters."
        with tempfile.TemporaryDirectory() as tmp_dir:
            with self.settings(OUTPUTS_DIR=tmp_dir):
                self.client.post(reverse("reader:process"), {"input_text": text})
            book = ProcessedBook.objects.first()
            from pathlib import Path
            chapters_path = Path(tmp_dir) / book.content_hash / "chapters.json"
            assert not chapters_path.exists()


class ListenListViewTest(TestCase):
    def setUp(self):
        self.client = Client()

    def test_listen_list_returns_200(self):
        response = self.client.get(reverse("reader:listen"))
        self.assertEqual(response.status_code, 200)

    def test_listen_list_only_shows_books_with_audio(self):
        import tempfile, json
        from pathlib import Path
        with tempfile.TemporaryDirectory() as tmp_dir:
            with self.settings(OUTPUTS_DIR=tmp_dir):
                b1 = ProcessedBook.objects.create(
                    content_hash="aaa111",
                    title="Has Audio",
                    status="done",
                    output_path="outputs/aaa111/",
                )
                p1 = Path(tmp_dir) / "aaa111" / "compiled"
                p1.mkdir(parents=True)
                (p1 / "full.mp3").write_bytes(b"fake")

                ProcessedBook.objects.create(
                    content_hash="bbb222",
                    title="No Audio",
                    status="done",
                    output_path="outputs/bbb222/",
                )
                Path(tmp_dir, "bbb222").mkdir(parents=True)

                response = self.client.get(reverse("reader:listen"))
                available = response.context["available"]
        self.assertEqual(len(available), 1)
        self.assertEqual(available[0]["book"].content_hash, "aaa111")

    def test_listen_list_multi_chapter_counts_audio_chapters(self):
        import tempfile, json
        from pathlib import Path
        with tempfile.TemporaryDirectory() as tmp_dir:
            with self.settings(OUTPUTS_DIR=tmp_dir):
                ProcessedBook.objects.create(
                    content_hash="ccc333",
                    title="Multi",
                    status="done",
                    output_path="outputs/ccc333/",
                )
                out = Path(tmp_dir) / "ccc333"
                out.mkdir()
                chapters_meta = [{"index": 1, "title": "Ch 1"}, {"index": 2, "title": "Ch 2"}]
                (out / "chapters.json").write_text(json.dumps(chapters_meta))
                ch1 = out / "chapters" / "01" / "compiled"
                ch1.mkdir(parents=True)
                (ch1 / "full.mp3").write_bytes(b"fake")

                response = self.client.get(reverse("reader:listen"))
                available = response.context["available"]
        self.assertEqual(len(available), 1)
        self.assertEqual(available[0]["chapter_count"], 1)


class ListenBookViewTest(TestCase):
    def setUp(self):
        self.client = Client()

    def test_listen_book_single_chapter(self):
        import tempfile
        from pathlib import Path
        content_hash = "d" * 64
        with tempfile.TemporaryDirectory() as tmp_dir:
            with self.settings(OUTPUTS_DIR=tmp_dir):
                ProcessedBook.objects.create(
                    content_hash=content_hash,
                    title="Single",
                    status="done",
                    output_path=f"outputs/{content_hash}/",
                )
                p = Path(tmp_dir) / content_hash / "compiled"
                p.mkdir(parents=True)
                (p / "full.mp3").write_bytes(b"fake")

                response = self.client.get(reverse("reader:listen_book", args=[content_hash]))
        self.assertEqual(response.status_code, 200)
        chapters = response.context["chapters"]
        self.assertEqual(len(chapters), 1)
        self.assertIn(f"/audio/{content_hash}/", chapters[0]["audio_url"])

    def test_listen_book_multi_chapter(self):
        import tempfile, json
        from pathlib import Path
        content_hash = "e" * 64
        with tempfile.TemporaryDirectory() as tmp_dir:
            with self.settings(OUTPUTS_DIR=tmp_dir):
                ProcessedBook.objects.create(
                    content_hash=content_hash,
                    title="Multi",
                    status="done",
                    output_path=f"outputs/{content_hash}/",
                )
                out = Path(tmp_dir) / content_hash
                out.mkdir()
                meta = [{"index": 1, "title": "Ch 1"}, {"index": 2, "title": "Ch 2"}]
                (out / "chapters.json").write_text(json.dumps(meta))
                for i in (1, 2):
                    p = out / "chapters" / f"0{i}" / "compiled"
                    p.mkdir(parents=True)
                    (p / "full.mp3").write_bytes(b"fake")

                response = self.client.get(reverse("reader:listen_book", args=[content_hash]))
        self.assertEqual(response.status_code, 200)
        chapters = response.context["chapters"]
        self.assertEqual(len(chapters), 2)
        self.assertIn(f"/audio/{content_hash}/1/", chapters[0]["audio_url"])

    def test_listen_book_404_when_no_audio(self):
        import tempfile
        from pathlib import Path
        content_hash = "f" * 64
        with tempfile.TemporaryDirectory() as tmp_dir:
            with self.settings(OUTPUTS_DIR=tmp_dir):
                ProcessedBook.objects.create(
                    content_hash=content_hash,
                    title="No Audio",
                    status="done",
                    output_path=f"outputs/{content_hash}/",
                )
                Path(tmp_dir, content_hash).mkdir(parents=True)
                response = self.client.get(reverse("reader:listen_book", args=[content_hash]))
        self.assertEqual(response.status_code, 404)


class PathTraversalValidationTest(TestCase):
    """FIX #1 — content_hash / slug params must be rejected unless they match the
    expected charset, blocking path traversal into the filesystem."""

    def setUp(self):
        self.client = Client()

    def _valid_hash(self):
        return "a" * 64

    def test_results_rejects_non_hex_content_hash(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp_dir:
            with self.settings(OUTPUTS_DIR=tmp_dir):
                # "abc" is not 64 hex chars — must 404 before any DB/filesystem hit.
                response = self.client.get(reverse("reader:results", args=["abc"]))
        self.assertEqual(response.status_code, 404)

    def test_cover_rejects_traversal_content_hash(self):
        import tempfile
        from urllib.parse import quote
        with tempfile.TemporaryDirectory() as tmp_dir:
            with self.settings(OUTPUTS_DIR=tmp_dir):
                # Encoded ".." traversal attempt resolves to a non-hex segment -> 404.
                response = self.client.get("/cover/" + quote("..%2f..", safe="") + "/")
        self.assertEqual(response.status_code, 404)

    def test_results_accepts_valid_hash_but_404_when_absent(self):
        # A well-formed hash passes validation; absence of the book still 404s
        # (proves the helper isn't blanket-rejecting valid hashes).
        import tempfile
        with tempfile.TemporaryDirectory() as tmp_dir:
            with self.settings(OUTPUTS_DIR=tmp_dir):
                response = self.client.get(reverse("reader:results", args=[self._valid_hash()]))
        self.assertEqual(response.status_code, 404)

    def test_voice_rejects_bad_slug(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp_dir:
            with self.settings(OUTPUTS_DIR=tmp_dir):
                ProcessedBook.objects.create(
                    content_hash=self._valid_hash(),
                    title="Book",
                    status="done",
                    output_path=f"outputs/{self._valid_hash()}/",
                )
                # Uppercase / slash not in [a-z0-9_] -> 404 before touching the fs.
                response = self.client.get(
                    "/voice/" + self._valid_hash() + "/Bad%2FSlug/"
                )
        self.assertEqual(response.status_code, 404)

    def test_voice_valid_slug_404_when_file_absent(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp_dir:
            with self.settings(OUTPUTS_DIR=tmp_dir):
                ProcessedBook.objects.create(
                    content_hash=self._valid_hash(),
                    title="Book",
                    status="done",
                    output_path=f"outputs/{self._valid_hash()}/",
                )
                response = self.client.get(
                    reverse("reader:voice", args=[self._valid_hash(), "narrator"])
                )
        self.assertEqual(response.status_code, 404)


class UploadSizeCapTest(TestCase):
    """FIX #15 — uploads and pasted text over MAX_UPLOAD_MB are rejected with 400."""

    def setUp(self):
        self.client = Client()

    def test_oversized_file_returns_400(self):
        import tempfile
        from django.core.files.uploadedfile import SimpleUploadedFile
        # 1 MB cap, send 2 MB.
        payload = b"x" * (2 * 1024 * 1024)
        with tempfile.TemporaryDirectory() as tmp_dir:
            with self.settings(
                OUTPUTS_DIR=tmp_dir,
                MAX_UPLOAD_MB=1,
                DATA_UPLOAD_MAX_MEMORY_SIZE=10 * 1024 * 1024,
            ):
                response = self.client.post(
                    reverse("reader:process"),
                    {"input_file": SimpleUploadedFile(
                        "big.txt", payload, content_type="text/plain")},
                )
        self.assertEqual(response.status_code, 400)
        self.assertEqual(ProcessedBook.objects.count(), 0)

    def test_oversized_pasted_text_returns_400(self):
        import tempfile
        big_text = "a" * (2 * 1024 * 1024)
        with tempfile.TemporaryDirectory() as tmp_dir:
            with self.settings(
                OUTPUTS_DIR=tmp_dir,
                MAX_UPLOAD_MB=1,
                DATA_UPLOAD_MAX_MEMORY_SIZE=10 * 1024 * 1024,
            ):
                response = self.client.post(
                    reverse("reader:process"), {"input_text": big_text}
                )
        self.assertEqual(response.status_code, 400)
        self.assertEqual(ProcessedBook.objects.count(), 0)

    def test_small_valid_text_still_processes(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp_dir:
            with self.settings(OUTPUTS_DIR=tmp_dir, MAX_UPLOAD_MB=50):
                response = self.client.post(
                    reverse("reader:process"),
                    {"input_text": "A short valid book."},
                )
        self.assertEqual(response.status_code, 302)
        self.assertEqual(ProcessedBook.objects.count(), 1)


class StreamViewClaimTest(TransactionTestCase):
    """stream_view claims a book so two requests can't run one pipeline twice, and
    re-claims one whose owner died mid-run (see views.STALE_PROCESSING_AFTER).

    TransactionTestCase, not TestCase: _event_stream calls close_old_connections(),
    which closes the connection TestCase's wrapping transaction lives on.
    """

    def setUp(self):
        self.client = Client()
        self.hash = compute_hash("claim test text")
        self.book = ProcessedBook.objects.create(
            content_hash=self.hash, title="Claim", status="pending",
            output_path=f"outputs/{self.hash}/",
        )

    def _seed_raw(self, tmp_dir):
        (Path(tmp_dir) / self.hash).mkdir()
        (Path(tmp_dir) / self.hash / "raw.txt").write_text("claim test text")

    def _stream(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp_dir:
            with self.settings(OUTPUTS_DIR=tmp_dir):
                self._seed_raw(tmp_dir)
                with patch("reader.views.run_pipeline", return_value=iter([sse("done")])):
                    response = self.client.get(reverse("reader:stream", args=[self.hash]))
                    return b"".join(response.streaming_content).decode()

    def _age_book(self, delta):
        ProcessedBook.objects.filter(pk=self.book.pk).update(
            updated_at=timezone.now() - delta
        )

    def test_pending_book_is_claimed_and_runs(self):
        body = self._stream()
        self.assertIn("data: done", body)
        self.assertEqual(ProcessedBook.objects.get(pk=self.book.pk).status, "done")

    def test_failed_book_can_be_reclaimed(self):
        ProcessedBook.objects.filter(pk=self.book.pk).update(status="failed")
        self.assertIn("data: done", self._stream())

    def test_live_processing_book_is_refused(self):
        ProcessedBook.objects.filter(pk=self.book.pk).update(status="processing")
        self._age_book(timedelta(seconds=5))
        body = self._stream()
        self.assertIn("Another process is already handling this book.", body)
        # The live owner keeps its claim.
        self.assertEqual(ProcessedBook.objects.get(pk=self.book.pk).status, "processing")

    def test_stale_processing_book_is_reclaimed(self):
        # Regression: a process that died mid-run used to leave the book in
        # "processing" forever, locking the user out with no way back via the UI.
        ProcessedBook.objects.filter(pk=self.book.pk).update(status="processing")
        self._age_book(views.STALE_PROCESSING_AFTER + timedelta(minutes=1))
        body = self._stream()
        self.assertIn("data: done", body)
        self.assertEqual(ProcessedBook.objects.get(pk=self.book.pk).status, "done")

    def test_claim_refreshes_updated_at(self):
        # QuerySet.update() bypasses auto_now, so the staleness check only works if
        # the claim sets updated_at explicitly.
        self._age_book(timedelta(hours=2))
        stale = ProcessedBook.objects.get(pk=self.book.pk).updated_at
        views._claim_for_processing(self.hash)
        self.assertGreater(ProcessedBook.objects.get(pk=self.book.pk).updated_at, stale)

    def test_done_book_streams_done_without_reclaiming(self):
        ProcessedBook.objects.filter(pk=self.book.pk).update(status="done")
        response = self.client.get(reverse("reader:stream", args=[self.hash]))
        self.assertIn("data: done", b"".join(response.streaming_content).decode())

    # --- background job behaviour (real threads, so JOBS_INLINE is off) ---

    def _threaded_stream(self, pipeline):
        """Context: a seeded book whose run_pipeline is `pipeline`, jobs on real threads."""
        import contextlib
        import tempfile

        @contextlib.contextmanager
        def _ctx():
            with tempfile.TemporaryDirectory() as tmp_dir:
                with self.settings(OUTPUTS_DIR=tmp_dir, JOBS_INLINE=False):
                    self._seed_raw(tmp_dir)
                    with patch("reader.views.run_pipeline", side_effect=lambda *a, **k: pipeline()) as run:
                        yield run
        return _ctx()

    def _wait_for_job(self):
        import time
        job = jobs.get(("process", self.hash))
        deadline = time.monotonic() + 5
        while not job.finished and time.monotonic() < deadline:
            time.sleep(0.01)
        self.assertTrue(job.finished)

    def _gated_pipeline(self, gate):
        def _pipeline():
            yield sse("parsing")
            gate.wait(5)
            yield sse("chunk_progress 1 1")
            yield sse("done")
        return _pipeline

    def test_closing_the_stream_does_not_stop_the_pipeline(self):
        gate = threading.Event()
        with self._threaded_stream(self._gated_pipeline(gate)):
            response = self.client.get(reverse("reader:stream", args=[self.hash]))
            next(iter(response.streaming_content))
            response.close()  # what the server does when the browser goes away
            gate.set()
            self._wait_for_job()
        self.assertEqual(ProcessedBook.objects.get(pk=self.book.pk).status, "done")

    def test_second_request_attaches_instead_of_refusing(self):
        gate = threading.Event()
        with self._threaded_stream(self._gated_pipeline(gate)) as run:
            first = self.client.get(reverse("reader:stream", args=[self.hash]))
            next(iter(first.streaming_content))
            second = self.client.get(reverse("reader:stream", args=[self.hash]))
            gate.set()
            body = b"".join(second.streaming_content).decode()
            b"".join(first.streaming_content)
            self._wait_for_job()
        self.assertNotIn("Another process", body)
        self.assertIn("data: parsing", body)
        self.assertIn("data: done", body)
        self.assertEqual(run.call_count, 1)

    def test_reopened_stream_replays_earlier_events(self):
        gate = threading.Event()
        with self._threaded_stream(self._gated_pipeline(gate)):
            first = self.client.get(reverse("reader:stream", args=[self.hash]))
            next(iter(first.streaming_content))
            first.close()
            second = self.client.get(reverse("reader:stream", args=[self.hash]))
            gate.set()
            body = b"".join(second.streaming_content).decode()
            self._wait_for_job()
        self.assertTrue(body.index("data: parsing") < body.index("data: chunk_progress"))

    def test_failed_job_does_not_block_retry(self):
        def _failing():
            yield sse("error x")
        with self._threaded_stream(_failing) as run:
            b"".join(self.client.get(reverse("reader:stream", args=[self.hash])).streaming_content)
            self._wait_for_job()
            self.assertEqual(ProcessedBook.objects.get(pk=self.book.pk).status, "failed")
            b"".join(self.client.get(reverse("reader:stream", args=[self.hash])).streaming_content)
            self._wait_for_job()
        self.assertEqual(run.call_count, 2)

    def test_missing_raw_text_is_an_error_not_an_empty_book(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp_dir:
            with self.settings(OUTPUTS_DIR=tmp_dir):
                response = self.client.get(reverse("reader:stream", args=[self.hash]))
                body = b"".join(response.streaming_content).decode()
        self.assertIn("data: error", body)
        # Not claimed, so a re-upload (which now restores raw.txt) can still run it.
        self.assertEqual(ProcessedBook.objects.get(pk=self.book.pk).status, "pending")

    def test_failing_pipeline_records_single_line_error(self):
        import tempfile

        def _boom():
            # run_pipeline is a generator function, so a real failure surfaces on
            # iteration, not on the call. side_effect would raise too early.
            raise RuntimeError("ffmpeg failed:\nInvalid data")
            yield

        with tempfile.TemporaryDirectory() as tmp_dir:
            with self.settings(OUTPUTS_DIR=tmp_dir):
                self._seed_raw(tmp_dir)
                with patch("reader.views.run_pipeline", return_value=_boom()):
                    response = self.client.get(reverse("reader:stream", args=[self.hash]))
                    body = b"".join(response.streaming_content).decode()

        # The whole message survives in one frame rather than being truncated at
        # the newline.
        self.assertIn("data: error ffmpeg failed: Invalid data", body)
        self.assertEqual(body.count("\n\n"), 1)
        book = ProcessedBook.objects.get(pk=self.book.pk)
        self.assertEqual(book.status, "failed")
        self.assertIn("Invalid data", book.error_message)


class ChapterPaddingConsistencyTest(TestCase):
    """process_view writes chapter dirs; the pipeline and _has_incomplete_chapters read
    them back. All three must agree on zero-padding, which is why the rule lives only in
    output.chapter_dir_path. A 100-chapter book pads to 3 digits, so a stale 2-digit
    copy of the rule would break here and nowhere else."""

    def setUp(self):
        self.client = Client()

    def _post_book(self, tmp_dir, n_chapters):
        text = "\n\n".join(
            f"Chapter {i}\n\nBody of chapter {i} with enough words to matter."
            for i in range(1, n_chapters + 1)
        )
        with self.settings(OUTPUTS_DIR=tmp_dir):
            self.client.post(reverse("reader:process"), {"input_text": text})
        return ProcessedBook.objects.get()

    def test_written_chapter_dirs_are_the_ones_readers_look_for(self):
        import tempfile
        from pathlib import Path
        from reader.output import chapter_dir_path, load_chapters

        with tempfile.TemporaryDirectory() as tmp_dir:
            book = self._post_book(tmp_dir, 100)
            out_dir = Path(tmp_dir) / book.content_hash
            chapters_meta = load_chapters(out_dir)
            self.assertEqual(len(chapters_meta), 100)

            # Padding is 3 digits at this chapter count, and every raw.txt that
            # process_view wrote sits exactly where chapter_dir_path points.
            self.assertEqual(chapter_dir_path(out_dir, 1, 100).name, "001")
            for i in range(1, 101):
                self.assertTrue(
                    (chapter_dir_path(out_dir, i, 100) / "raw.txt").exists(),
                    f"chapter {i} raw.txt not where readers expect it",
                )

    def test_has_incomplete_chapters_agrees_with_written_layout(self):
        import tempfile
        from pathlib import Path
        from reader.output import chapter_dir_path

        with tempfile.TemporaryDirectory() as tmp_dir:
            book = self._post_book(tmp_dir, 100)
            out_dir = Path(tmp_dir) / book.content_hash

            self.assertTrue(views._has_incomplete_chapters(out_dir))
            for i in range(1, 101):
                (chapter_dir_path(out_dir, i, 100) / "annotated.txt").write_text("[NARRATOR] x")
            self.assertFalse(views._has_incomplete_chapters(out_dir))

            # Removing one chapter's output makes it incomplete again.
            (chapter_dir_path(out_dir, 42, 100) / "annotated.txt").unlink()
            self.assertTrue(views._has_incomplete_chapters(out_dir))


class CompileStreamJobTest(TestCase):
    """compile_stream_view starts (or attaches to) a queued background job."""

    def setUp(self):
        # Unique per test: the job registry outlives a single test.
        self.hash = compute_hash(f"compile job {self._testMethodName}")
        ProcessedBook.objects.create(
            content_hash=self.hash, title="T", status="done", output_path="x",
        )

    def _get(self):
        response = self.client.get(reverse("reader:compile_stream", args=[self.hash]))
        return b"".join(response.streaming_content).decode()

    def _fake_compile(self, *args, **kwargs):
        return iter([sse("compile_progress 1 1"), sse("done")])

    def test_compile_stream_runs_as_job(self):
        with patch("reader.views.run_compile", side_effect=self._fake_compile):
            body = self._get()
        self.assertIn("data: compile_queued", body)
        self.assertIn("data: compile_progress 1 1", body)
        self.assertIn("data: done", body)
        self.assertIsNotNone(jobs.get(("compile", self.hash, None)))

    def test_recently_finished_compile_is_replayed_not_rerun(self):
        with patch("reader.views.run_compile", side_effect=self._fake_compile) as run:
            self._get()
            body = self._get()
        self.assertEqual(run.call_count, 1)
        self.assertIn("data: done", body)

    def test_compile_stream_requires_a_finished_book(self):
        ProcessedBook.objects.filter(content_hash=self.hash).update(status="pending")
        response = self.client.get(reverse("reader:compile_stream", args=[self.hash]))
        self.assertEqual(response.status_code, 404)


class CompileAllJobTest(TestCase):
    """Loading the compile-all page queues every missing chapter, so the work does not
    depend on the page staying open."""

    def setUp(self):
        import tempfile
        from reader.output import chapter_dir_path, write_chapters
        self.hash = compute_hash(f"compile all {self._testMethodName}")
        ProcessedBook.objects.create(
            content_hash=self.hash, title="T", status="done", output_path="x",
        )
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        override = self.settings(OUTPUTS_DIR=tmp.name)
        override.enable()
        self.addCleanup(override.disable)
        self.out_dir = Path(tmp.name) / self.hash
        self.out_dir.mkdir()
        self._chapter_dir_path = chapter_dir_path
        self.write_chapters = write_chapters

    def _make_chapters(self, count, compiled=()):
        self.write_chapters(self.out_dir, [{"index": i, "title": f"C{i}"} for i in range(1, count + 1)])
        for i in compiled:
            compiled_dir = self._chapter_dir_path(self.out_dir, i, count) / "compiled"
            compiled_dir.mkdir(parents=True)
            (compiled_dir / "full.mp3").write_bytes(b"x")

    def _load_page(self):
        return self.client.get(reverse("reader:compile_all", args=[self.hash]))

    def _fake(self, calls):
        def run(content_hash, chapter=None):
            calls.append(chapter)
            return iter([sse("done")])
        return run

    def test_compile_all_enqueues_missing_chapters_in_order(self):
        self._make_chapters(3, compiled=[2])
        calls = []
        with patch("reader.views.run_compile", side_effect=self._fake(calls)):
            self._load_page()
        self.assertEqual(calls, [1, 3])
        self.assertIsNotNone(jobs.get(("compile", self.hash, 1)))
        self.assertIsNone(jobs.get(("compile", self.hash, 2)))

    def test_compile_all_twice_does_not_duplicate(self):
        self._make_chapters(3, compiled=[2])
        calls = []
        with patch("reader.views.run_compile", side_effect=self._fake(calls)):
            self._load_page()
            self._load_page()
        self.assertEqual(calls, [1, 3])

    def test_compile_all_single_document_book_enqueues_one_job(self):
        calls = []
        with patch("reader.views.run_compile", side_effect=self._fake(calls)):
            self._load_page()
        self.assertEqual(calls, [None])
        self.assertIsNotNone(jobs.get(("compile", self.hash, None)))


class RunningJobsTest(TestCase):
    """Running jobs are listed on the upload page and protect their book from deletion."""

    def setUp(self):
        self.hash = compute_hash(f"running jobs {self._testMethodName}")
        self.book = ProcessedBook.objects.create(
            content_hash=self.hash, title="Running Book", status="processing", output_path="x",
        )
        self.gate = threading.Event()
        self.addCleanup(self.gate.set)  # never leave a job blocked behind a failed test
        override = self.settings(JOBS_INLINE=False)
        override.enable()
        self.addCleanup(override.disable)

    def _gated(self):
        def factory():
            yield sse("parsing")
            self.gate.wait(5)
            yield sse("done")
        return factory

    def _finish(self, job):
        import time
        self.gate.set()
        deadline = time.monotonic() + 5
        while not job.finished and time.monotonic() < deadline:
            time.sleep(0.01)
        self.assertTrue(job.finished)

    def test_upload_page_lists_running_jobs(self):
        process = jobs.start(("process", self.hash), self._gated())
        compile_job = jobs.start(("compile", self.hash, None), self._gated(), queued=True)
        running = self.client.get(reverse("reader:upload")).context["running"]
        self.assertCountEqual(
            [(r["kind"], r["title"], r["url"]) for r in running],
            [
                ("process", "Running Book", reverse("reader:progress", args=[self.hash])),
                ("compile", "Running Book", reverse("reader:compile", args=[self.hash])),
            ],
        )
        self._finish(process)
        self._finish(compile_job)
        self.assertEqual(self.client.get(reverse("reader:upload")).context["running"], [])

    def test_delete_is_refused_while_a_job_runs(self):
        job = jobs.start(("process", self.hash), self._gated())
        response = self.client.post(reverse("reader:delete", args=[self.hash]))
        self.assertEqual(response.status_code, 400)
        self.assertTrue(ProcessedBook.objects.filter(pk=self.book.pk).exists())
        self._finish(job)
        response = self.client.post(reverse("reader:delete", args=[self.hash]))
        self.assertEqual(response.status_code, 302)
        self.assertFalse(ProcessedBook.objects.filter(pk=self.book.pk).exists())


class M4bViewsTest(TestCase):
    """The M4B page, its build job, and the download."""

    def setUp(self):
        import tempfile
        from reader.output import chapter_dir_path, write_chapters
        self.hash = compute_hash(f"m4b views {self._testMethodName}")
        self.book = ProcessedBook.objects.create(
            content_hash=self.hash, title="My Book", status="done", output_path="x",
        )
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        override = self.settings(OUTPUTS_DIR=tmp.name)
        override.enable()
        self.addCleanup(override.disable)
        self.out_dir = Path(tmp.name) / self.hash
        self.out_dir.mkdir()
        self._chapter_dir_path = chapter_dir_path
        self._write_chapters = write_chapters

    def _chapters(self, count, compiled):
        self._write_chapters(self.out_dir, [{"index": i, "title": f"Chapter {i}"} for i in range(1, count + 1)])
        for i in compiled:
            d = self._chapter_dir_path(self.out_dir, i, count) / "compiled"
            d.mkdir(parents=True)
            (d / "full.mp3").write_bytes(b"x")

    def test_m4b_page_lists_missing_chapters(self):
        self._chapters(3, compiled=[1])
        response = self.client.get(reverse("reader:m4b", args=[self.hash]))
        body = response.content.decode()
        self.assertIn("Chapter 2", body)
        self.assertIn("Chapter 3", body)
        self.assertNotIn("Chapter 1<", body)
        self.assertIn(reverse("reader:compile_all", args=[self.hash]), body)
        self.assertNotIn("EventSource", body)

    def test_m4b_page_builds_when_everything_is_compiled(self):
        self._chapters(2, compiled=[1, 2])
        body = self.client.get(reverse("reader:m4b", args=[self.hash])).content.decode()
        self.assertIn(reverse("reader:m4b_stream", args=[self.hash]), body)

    def test_m4b_stream_runs_job(self):
        def fake(content_hash, title):
            return iter([sse("m4b_building"), sse("done")])
        with patch("reader.views.run_m4b", side_effect=fake) as run:
            response = self.client.get(reverse("reader:m4b_stream", args=[self.hash]))
            body = b"".join(response.streaming_content).decode()
        self.assertIn("data: m4b_building", body)
        self.assertIn("data: done", body)
        run.assert_called_once_with(self.hash, "My Book")
        self.assertIsNotNone(jobs.get(("m4b", self.hash)))

    def test_m4b_download_serves_attachment_named_after_book(self):
        (self.out_dir / "audiobook.m4b").write_bytes(b"m4b-bytes")
        response = self.client.get(reverse("reader:m4b_download", args=[self.hash]))
        self.assertEqual(response.status_code, 200)
        self.assertIn('attachment; filename="My Book.m4b"', response["Content-Disposition"])
        self.assertEqual(b"".join(response.streaming_content), b"m4b-bytes")

    def test_m4b_download_404_when_not_built(self):
        response = self.client.get(reverse("reader:m4b_download", args=[self.hash]))
        self.assertEqual(response.status_code, 404)

    def test_listen_page_links_to_m4b(self):
        (self.out_dir / "compiled").mkdir()
        (self.out_dir / "compiled" / "full.mp3").write_bytes(b"x")
        body = self.client.get(reverse("reader:listen_book", args=[self.hash])).content.decode()
        self.assertIn(reverse("reader:m4b", args=[self.hash]), body)


class UnfinishedBooksTest(TestCase):
    """Failed or never-started books are listed on the upload page so they can be resumed."""

    def _book(self, name, status, error=""):
        return ProcessedBook.objects.create(
            content_hash=compute_hash(f"unfinished {self._testMethodName} {name}"),
            title=name, status=status, error_message=error, output_path="x",
        )

    def _unfinished(self):
        return self.client.get(reverse("reader:upload")).context["unfinished"]

    def test_upload_page_lists_failed_and_pending_books_with_error(self):
        failed = self._book("Failed Book", "failed", error="OpenAI exploded")
        pending = self._book("Pending Book", "pending")
        self._book("Done Book", "done")
        listed = self._unfinished()
        self.assertCountEqual([b.pk for b in listed], [failed.pk, pending.pk])
        response = self.client.get(reverse("reader:upload"))
        self.assertContains(response, "OpenAI exploded")
        self.assertContains(response, reverse("reader:progress", args=[failed.content_hash]))

    def test_book_with_a_running_job_is_not_listed_as_unfinished(self):
        book = self._book("Busy Book", "processing")
        gate = threading.Event()
        self.addCleanup(gate.set)
        with self.settings(JOBS_INLINE=False):
            job = jobs.start(("process", book.content_hash), lambda: iter([gate.wait(5) and sse("done")]))
            self.assertEqual(self._unfinished(), [])
            gate.set()
            import time
            deadline = time.monotonic() + 5
            while not job.finished and time.monotonic() < deadline:
                time.sleep(0.01)

    def test_processing_book_with_no_job_is_listed(self):
        # The server restarted mid-run and startup has not (or could not) released the claim.
        book = self._book("Orphan Book", "processing")
        self.assertEqual([b.pk for b in self._unfinished()], [book.pk])

    def test_done_books_are_not_listed_as_unfinished(self):
        self._book("Done Book", "done")
        self.assertEqual(self._unfinished(), [])
