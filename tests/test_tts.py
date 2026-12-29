import re
import pytest
from reader.tts import slugify_name, build_instruct, _split_text, _MAX_CHARS


def test_slugify_spaces():
    assert slugify_name("Elizabeth Bennet") == "elizabeth_bennet"


def test_slugify_period_and_space():
    assert slugify_name("Mr. Darcy") == "mr_darcy"


def test_slugify_narrator():
    assert slugify_name("NARRATOR") == "narrator"


def test_slugify_hyphen():
    assert slugify_name("Jean-Luc") == "jean_luc"


def test_slugify_consecutive_underscores():
    assert slugify_name("A  B") == "a_b"


def test_build_instruct_narrator():
    result = build_instruct({"name": "NARRATOR", "sex": "unknown", "age": "unknown", "traits": ""})
    assert "narrator" in result.lower() or "neutral" in result.lower()
    assert "authoritative" in result.lower() or "clear" in result.lower()


def test_build_instruct_full_attributes():
    speaker = {"name": "Alice", "sex": "female", "age": "early 20s", "traits": "witty, independent"}
    result = build_instruct(speaker)
    assert "female" in result
    assert "early 20s" in result
    assert "witty" in result


def test_build_instruct_male():
    speaker = {"name": "Bob", "sex": "male", "age": "late 40s", "traits": "gruff, loyal"}
    result = build_instruct(speaker)
    assert "male" in result
    assert "late 40s" in result


def test_build_instruct_unknown_sex_and_age():
    speaker = {"name": "Ghost", "sex": "unknown", "age": "unknown", "traits": ""}
    result = build_instruct(speaker)
    assert len(result) > 0
    assert "Neutral" in result or "neutral" in result


def test_build_instruct_no_traits():
    speaker = {"name": "Guard", "sex": "male", "age": "30s", "traits": ""}
    result = build_instruct(speaker)
    assert "male" in result
    assert "30s" in result


import numpy as np
from unittest.mock import patch, MagicMock
from reader.tts import generate_voice_sample, get_tts_model


def _make_mock_model():
    mock_model = MagicMock()
    mock_model.generate_voice_design.return_value = (
        [np.zeros(12000, dtype=np.float32)],
        12000,
    )
    return mock_model


def test_generate_voice_sample_writes_wav(tmp_path, settings):
    settings.ELEVENLABS_API_KEY = ""  # force the local Qwen path (no real API call)
    speaker = {"name": "Alice", "sex": "female", "age": "30s", "traits": "brave"}
    with patch("reader.tts.get_tts_model", return_value=_make_mock_model()):
        result = generate_voice_sample(speaker, tmp_path)
    assert result == tmp_path / "alice.wav"
    assert result.exists()


def test_generate_voice_sample_slugifies_filename(tmp_path, settings):
    settings.ELEVENLABS_API_KEY = ""  # force the local Qwen path (no real API call)
    speaker = {"name": "Mr. Darcy", "sex": "male", "age": "late 20s", "traits": "proud"}
    with patch("reader.tts.get_tts_model", return_value=_make_mock_model()):
        result = generate_voice_sample(speaker, tmp_path)
    assert result.name == "mr_darcy.wav"


def test_generate_voice_sample_passes_instruct_to_model(tmp_path, settings):
    settings.ELEVENLABS_API_KEY = ""  # force the local Qwen path (no real API call)
    speaker = {"name": "Alice", "sex": "female", "age": "30s", "traits": "brave, kind"}
    mock_model = _make_mock_model()
    with patch("reader.tts.get_tts_model", return_value=mock_model):
        generate_voice_sample(speaker, tmp_path)
    call_kwargs = mock_model.generate_voice_design.call_args[1]
    assert "female" in call_kwargs["instruct"]
    assert "brave" in call_kwargs["instruct"]


def test_generate_voice_sample_uses_sample_text(tmp_path, settings):
    settings.ELEVENLABS_API_KEY = ""  # force the local Qwen path (no real API call)
    from reader.tts import SAMPLE_TEXT
    speaker = {"name": "Alice", "sex": "female", "age": "30s", "traits": "brave"}
    mock_model = _make_mock_model()
    with patch("reader.tts.get_tts_model", return_value=mock_model):
        generate_voice_sample(speaker, tmp_path)
    call_kwargs = mock_model.generate_voice_design.call_args[1]
    assert call_kwargs["text"] == SAMPLE_TEXT


def test_generate_voice_sample_narrator(tmp_path, settings):
    settings.ELEVENLABS_API_KEY = ""  # force the local Qwen path (no real API call)
    speaker = {"name": "NARRATOR", "sex": "unknown", "age": "unknown", "traits": ""}
    mock_model = _make_mock_model()
    with patch("reader.tts.get_tts_model", return_value=mock_model):
        result = generate_voice_sample(speaker, tmp_path)
    assert result.name == "narrator.wav"
    call_kwargs = mock_model.generate_voice_design.call_args[1]
    assert "narrator" in call_kwargs["instruct"].lower() or "neutral" in call_kwargs["instruct"].lower()


def test_get_tts_model_caches_instance():
    import reader.tts as tts_module
    mock_instance = MagicMock()
    original = tts_module._model
    tts_module._model = None
    try:
        with patch.dict("sys.modules", {
            "torch": MagicMock(),
            "qwen_tts": MagicMock(**{
                "Qwen3TTSModel.from_pretrained.return_value": mock_instance
            }),
        }):
            first = tts_module.get_tts_model()
            second = tts_module.get_tts_model()
        assert first is second
        assert first is mock_instance
    finally:
        tts_module._model = original


# --- Clone model functions ---

from reader.tts import synthesize_line, get_chatterbox_model


def test_split_text_short_text_unchanged():
    text = "Hello there."
    assert _split_text(text) == [text]


def test_split_text_splits_at_sentence_boundary():
    sentence = "A" * 200 + "."
    text = sentence + " " + sentence
    chunks = _split_text(text)
    assert len(chunks) == 2
    assert all(len(c) <= _MAX_CHARS for c in chunks)


def test_split_text_preserves_all_content():
    text = "First sentence. Second sentence. Third sentence."
    chunks = _split_text(text)
    assert " ".join(chunks) == text


def test_split_text_single_long_sentence_returned_as_is():
    long = "A" * 400
    assert _split_text(long) == [long]


def test_get_chatterbox_model_caches_instance():
    import reader.tts as tts_module
    mock_instance = MagicMock()
    original = tts_module._chatterbox_model
    tts_module._chatterbox_model = None
    try:
        with patch.dict("sys.modules", {
            "chatterbox": MagicMock(),
            "perth": MagicMock(),
            "chatterbox.tts": MagicMock(**{
                "ChatterboxTTS.from_pretrained.return_value": mock_instance
            }),
        }):
            first = tts_module.get_chatterbox_model()
            second = tts_module.get_chatterbox_model()
        assert first is second
        assert first is mock_instance
    finally:
        tts_module._chatterbox_model = original


@pytest.fixture
def _no_voice_loaded():
    """Reset the module-global 'which voice is prepared' marker around a test."""
    import reader.tts as tts_module
    original = tts_module._chatterbox_ref_wav
    tts_module._chatterbox_ref_wav = None
    try:
        yield
    finally:
        tts_module._chatterbox_ref_wav = original


def _mock_chatterbox(torch):
    mock_model = MagicMock()
    mock_model.sr = 24000
    mock_model.generate.return_value = torch.zeros(1, 24000)
    return mock_model


def test_synthesize_line_prepares_voice_then_generates(tmp_path, _no_voice_loaded):
    torch = pytest.importorskip("torch", reason="torch not installed")
    import soundfile as sf
    wav_file = tmp_path / "narrator.wav"
    sf.write(str(wav_file), np.zeros(12000, dtype=np.float32), 12000)

    mock_model = _mock_chatterbox(torch)

    with patch("reader.tts.get_chatterbox_model", return_value=mock_model):
        wav, sr = synthesize_line("Hello world.", wav_file, exaggeration=0.6)

    mock_model.prepare_conditionals.assert_called_once_with(str(wav_file.absolute()))
    # No audio_prompt_path: passing one would re-embed the reference clip per call.
    mock_model.generate.assert_called_once_with("Hello world.", exaggeration=0.6)
    assert sr == 24000
    assert len(wav) == 24000


def test_synthesize_line_reuses_prepared_voice_for_same_ref(tmp_path, _no_voice_loaded):
    torch = pytest.importorskip("torch", reason="torch not installed")
    import soundfile as sf
    wav_file = tmp_path / "narrator.wav"
    sf.write(str(wav_file), np.zeros(12000, dtype=np.float32), 12000)

    mock_model = _mock_chatterbox(torch)

    with patch("reader.tts.get_chatterbox_model", return_value=mock_model):
        synthesize_line("One.", wav_file)
        synthesize_line("Two.", wav_file, exaggeration=0.75)

    assert mock_model.prepare_conditionals.call_count == 1
    assert mock_model.generate.call_count == 2


def test_synthesize_line_reprepares_when_voice_changes(tmp_path, _no_voice_loaded):
    torch = pytest.importorskip("torch", reason="torch not installed")
    import soundfile as sf
    narrator = tmp_path / "narrator.wav"
    alice = tmp_path / "alice.wav"
    for path in (narrator, alice):
        sf.write(str(path), np.zeros(12000, dtype=np.float32), 12000)

    mock_model = _mock_chatterbox(torch)

    with patch("reader.tts.get_chatterbox_model", return_value=mock_model):
        synthesize_line("One.", narrator)
        synthesize_line("Two.", alice)
        synthesize_line("Three.", narrator)

    assert [c[0][0] for c in mock_model.prepare_conditionals.call_args_list] == [
        str(narrator.absolute()), str(alice.absolute()), str(narrator.absolute()),
    ]


def test_synthesize_line_failed_prepare_is_not_cached(tmp_path, _no_voice_loaded):
    import reader.tts as tts_module
    wav_file = tmp_path / "narrator.wav"
    wav_file.write_bytes(b"not audio")

    mock_model = MagicMock()
    mock_model.prepare_conditionals.side_effect = RuntimeError("bad reference clip")

    with patch("reader.tts.get_chatterbox_model", return_value=mock_model):
        with pytest.raises(RuntimeError, match="bad reference clip"):
            synthesize_line("Hello.", wav_file)

    # A half-loaded voice must not be reused by the next line of the same batch.
    assert tts_module._chatterbox_ref_wav is None


def test_synthesize_line_raises_on_empty_audio(tmp_path, _no_voice_loaded):
    import soundfile as sf
    wav_file = tmp_path / "narrator.wav"
    sf.write(str(wav_file), np.zeros(12000, dtype=np.float32), 12000)

    mock_model = MagicMock()
    mock_model.sr = 24000
    empty = MagicMock()
    empty.numel.return_value = 0
    mock_model.generate.return_value = empty

    with patch("reader.tts.get_chatterbox_model", return_value=mock_model):
        with pytest.raises(RuntimeError, match="empty audio"):
            synthesize_line("Hello.", wav_file)


# --- Thread-safe singleton initialization (FIX #13) ---

import threading


def _patched_loaders(qwen_loader, chatterbox_loader):
    """Build sys.modules patches whose from_pretrained call a counting loader."""
    qwen_cls = MagicMock()
    qwen_cls.from_pretrained.side_effect = qwen_loader
    chatterbox_cls = MagicMock()
    chatterbox_cls.from_pretrained.side_effect = chatterbox_loader
    return {
        "torch": MagicMock(),
        "qwen_tts": MagicMock(Qwen3TTSModel=qwen_cls),
        "chatterbox": MagicMock(),
        "perth": MagicMock(),
        "chatterbox.tts": MagicMock(ChatterboxTTS=chatterbox_cls),
    }


def test_get_tts_model_initializes_once_under_concurrency():
    import reader.tts as tts_module
    calls = []
    instance = MagicMock()

    def loader(*args, **kwargs):
        # Simulate slow CUDA load to widen the race window.
        calls.append(1)
        threading.Event().wait(0.01)
        return instance

    original = tts_module._model
    tts_module._model = None
    results = []
    try:
        with patch.dict("sys.modules", _patched_loaders(loader, MagicMock())):
            def worker():
                results.append(tts_module.get_tts_model())

            threads = [threading.Thread(target=worker) for _ in range(8)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
        assert len(calls) == 1
        assert all(r is instance for r in results)
        assert len(results) == 8
    finally:
        tts_module._model = original


def test_get_tts_model_repeated_calls_initialize_once():
    import reader.tts as tts_module
    calls = []
    instance = MagicMock()

    def loader(*args, **kwargs):
        calls.append(1)
        return instance

    original = tts_module._model
    tts_module._model = None
    try:
        with patch.dict("sys.modules", _patched_loaders(loader, MagicMock())):
            for _ in range(5):
                assert tts_module.get_tts_model() is instance
        assert len(calls) == 1
    finally:
        tts_module._model = original


def test_get_chatterbox_model_initializes_once_under_concurrency():
    import reader.tts as tts_module
    calls = []
    instance = MagicMock()

    def loader(*args, **kwargs):
        calls.append(1)
        threading.Event().wait(0.01)
        return instance

    original = tts_module._chatterbox_model
    tts_module._chatterbox_model = None
    results = []
    try:
        with patch.dict("sys.modules", _patched_loaders(MagicMock(), loader)):
            def worker():
                results.append(tts_module.get_chatterbox_model())

            threads = [threading.Thread(target=worker) for _ in range(8)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
        assert len(calls) == 1
        assert all(r is instance for r in results)
    finally:
        tts_module._chatterbox_model = original


def test_slugify_name_without_ascii_letters_is_unique_and_routable():
    # "Анна" used to slug to "", sharing ".wav" and producing an unroutable URL.
    a, b = slugify_name("Анна"), slugify_name("李明")
    assert a and b and a != b
    assert slugify_name("Анна") == a
    assert re.fullmatch(r"[a-z0-9_]+", a)


def test_build_instruct_accepts_numeric_age():
    # JSON mode can return {"age": 30}; that used to raise AttributeError on .strip().
    assert "adult" in build_instruct({"name": "Bob", "sex": "male", "age": 30})


def test_prepare_voice_reloads_when_the_reference_file_is_rewritten(tmp_path, _no_voice_loaded):
    import os
    import reader.tts as tts_module
    wav = tmp_path / "alice.wav"
    wav.write_bytes(b"v1")
    model = MagicMock()
    tts_module._prepare_voice(model, wav)
    tts_module._prepare_voice(model, wav)
    assert model.prepare_conditionals.call_count == 1
    # "Regenerate voice" overwrites the same path: that must not look cached.
    wav.write_bytes(b"v2")
    os.utime(wav, ns=(1, 1))
    tts_module._prepare_voice(model, wav)
    assert model.prepare_conditionals.call_count == 2


# --- Chatterbox Turbo vs original (CHATTERBOX_MODEL) ---

@pytest.fixture(autouse=True)
def _original_chatterbox(settings):
    """Existing tests exercise the original model; Turbo tests opt in explicitly."""
    settings.CHATTERBOX_MODEL = "original"


def _wav(path, seconds):
    import soundfile as sf
    sf.write(str(path), np.zeros(int(16000 * seconds), dtype=np.float32), 16000)
    return path


def test_get_chatterbox_model_loads_turbo_when_configured(settings):
    import reader.tts as tts_module
    settings.CHATTERBOX_MODEL = "turbo"
    mock_instance = MagicMock()
    original = tts_module._chatterbox_model
    tts_module._chatterbox_model = None
    perth = MagicMock()
    try:
        with patch.dict("sys.modules", {
            "chatterbox": MagicMock(),
            "perth": perth,
            "chatterbox.tts_turbo": MagicMock(**{
                "ChatterboxTurboTTS.from_pretrained.return_value": mock_instance
            }),
        }):
            assert tts_module.get_chatterbox_model() is mock_instance
            assert mock_instance.watermarker is perth.DummyWatermarker.return_value
    finally:
        tts_module._chatterbox_model = original


def test_get_chatterbox_model_rejects_unknown_setting(settings):
    import reader.tts as tts_module
    settings.CHATTERBOX_MODEL = "bogus"
    original = tts_module._chatterbox_model
    tts_module._chatterbox_model = None
    try:
        with pytest.raises(ValueError, match="CHATTERBOX_MODEL"):
            tts_module.get_chatterbox_model()
    finally:
        tts_module._chatterbox_model = original


def test_synthesize_line_omits_exaggeration_for_turbo(tmp_path, settings, _no_voice_loaded):
    torch = pytest.importorskip("torch", reason="torch not installed")
    settings.CHATTERBOX_MODEL = "turbo"
    mock_model = _mock_chatterbox(torch)
    with patch("reader.tts.get_chatterbox_model", return_value=mock_model):
        synthesize_line("Hello world.", _wav(tmp_path / "n.wav", 6), exaggeration=0.9)
    # Turbo ignores exaggeration and logs a warning when it is passed.
    mock_model.generate.assert_called_once_with("Hello world.")


def test_turbo_rejects_a_reference_clip_of_five_seconds_or_less(tmp_path, settings, _no_voice_loaded):
    import reader.tts as tts_module
    settings.CHATTERBOX_MODEL = "turbo"
    mock_model = MagicMock()
    with patch("reader.tts.get_chatterbox_model", return_value=mock_model):
        with pytest.raises(ValueError, match="longer than 5 seconds"):
            synthesize_line("Hi.", _wav(tmp_path / "short.wav", 3))
    mock_model.prepare_conditionals.assert_not_called()
    assert tts_module._chatterbox_ref_wav is None


def test_original_model_accepts_short_reference_clips(tmp_path, _no_voice_loaded):
    torch = pytest.importorskip("torch", reason="torch not installed")
    mock_model = _mock_chatterbox(torch)
    with patch("reader.tts.get_chatterbox_model", return_value=mock_model):
        synthesize_line("Hi.", _wav(tmp_path / "short.wav", 1))
    mock_model.prepare_conditionals.assert_called_once()


def test_synthesize_line_runs_without_gradient_tracking(tmp_path):
    """Gradient tracking otherwise leaks RAM per line and gets long compiles OOM-killed."""
    import torch
    from unittest.mock import MagicMock, patch
    from reader.tts import synthesize_line

    seen = []
    model = MagicMock()
    model.generate.side_effect = lambda *a, **k: seen.append(torch.is_inference_mode_enabled()) or torch.zeros(1, 10)
    with patch("reader.tts.get_chatterbox_model", return_value=model), patch("reader.tts._prepare_voice"):
        synthesize_line("Hello.", tmp_path / "voice.wav")

    assert seen == [True]


# --- VoxCPM2 (NARRATION_ENGINE) ---

def test_synthesize_line_voxcpm2_passes_mood_and_drops_brackets(tmp_path, settings):
    np = pytest.importorskip("numpy")
    pytest.importorskip("torch", reason="torch not installed")
    settings.NARRATION_ENGINE = "voxcpm2"
    model = MagicMock()
    model.tts_model.sample_rate = 48000
    model.generate.return_value = np.zeros(10, dtype="float32")
    ref = tmp_path / "voice.wav"
    with patch("reader.tts.get_voxcpm_model", return_value=model):
        _, sr = synthesize_line("Hello (there).", ref, mood="sad")
        synthesize_line("(Aside) Hi.", ref)
    assert sr == 48000
    assert [c.kwargs["text"] for c in model.generate.call_args_list] == ["(sad)Hello there.", "Aside Hi."]
    assert model.generate.call_args.kwargs["reference_wav_path"] == str(ref)


def test_load_narration_model_rejects_unknown_engine(settings):
    from reader.tts import load_narration_model
    settings.NARRATION_ENGINE = "bogus"
    with pytest.raises(ValueError, match="NARRATION_ENGINE"):
        load_narration_model()


def test_get_voxcpm_model_compiles_only_the_estimator():
    pytest.importorskip("torch", reason="torch not installed")
    import reader.tts as tts_module
    voxcpm = MagicMock()
    model = voxcpm.VoxCPM.from_pretrained.return_value
    estimator = model.tts_model.feat_decoder.estimator
    original = tts_module._voxcpm_model
    tts_module._voxcpm_model = None
    try:
        with patch.dict("sys.modules", {"voxcpm": voxcpm}), patch("torch.compile") as compile_:
            assert tts_module.get_voxcpm_model() is model
    finally:
        tts_module._voxcpm_model = original
    assert voxcpm.VoxCPM.from_pretrained.call_args.kwargs["optimize"] is False
    compile_.assert_called_once_with(estimator, fullgraph=True)
    assert model.tts_model.feat_decoder.estimator is compile_.return_value
