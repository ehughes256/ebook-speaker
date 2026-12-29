import hashlib
import logging
import re
import threading
from pathlib import Path

logger = logging.getLogger(__name__)


def _normalize_traits(traits) -> str:
    """Normalize traits to a plain comma-separated string regardless of how the LLM returned it."""
    if isinstance(traits, list):
        return ", ".join(str(t).strip() for t in traits)
    if isinstance(traits, str) and traits.startswith("[") and traits.endswith("]"):
        import ast
        try:
            parsed = ast.literal_eval(traits)
            if isinstance(parsed, list):
                return ", ".join(str(t).strip() for t in parsed)
        except (ValueError, SyntaxError):
            pass
    return traits or ""


def _normalize_age(age: str) -> str:
    """Convert a bare numeric age to a descriptive phrase. Never uses the word 'young'."""
    if not re.fullmatch(r"\d+", age.strip()):
        # Also sanitise non-numeric strings the LLM might return with "young" in them
        return _sanitise_age(age)
    n = int(age.strip())
    if n <= 4:
        return "small child"
    if n <= 12:
        return "child"
    if n <= 17:
        return "adolescent"
    if n <= 25:
        return "early 20s adult"
    if n <= 40:
        return "adult"
    if n <= 60:
        return "middle-aged"
    if n <= 75:
        return "older adult"
    return "elderly"


def _sanitise_age(age: str) -> str:
    """Remove or replace words rejected by voice generation APIs."""
    replacements = {
        "young child": "small child",
        "young adult": "early 20s adult",
        "young": "early",
    }
    result = age
    for bad, good in replacements.items():
        result = re.sub(rf"\b{bad}\b", good, result, flags=re.IGNORECASE)
    return result.strip()


_model = None
_chatterbox_model = None
_voxcpm_model = None
_model_lock = threading.Lock()
_chatterbox_model_lock = threading.Lock()
_voxcpm_model_lock = threading.Lock()

# (absolute path, mtime) of the reference WAV currently embedded in _chatterbox_model, or None.
# mtime is part of the key because regenerating a voice overwrites the same path.
_chatterbox_ref_wav = None
_synthesize_lock = threading.Lock()

SAMPLE_TEXT = (
    "That quick beige fox jumped in the air over each thin dog. Look out, I shout, for he's foiled you again, creating chaos."
)


def slugify_name(name: str) -> str:
    s = name.lower()
    s = re.sub(r"[\s\-]+", "_", s)
    s = re.sub(r"[^a-z0-9_]", "", s)
    s = re.sub(r"_+", "_", s)
    s = s.strip("_")
    # Names with no ASCII letters or digits (Анна, 李明) would all share ".wav" and give
    # an unroutable URL, so fall back to a stable hash of the name.
    return s or "speaker_" + hashlib.sha1(name.encode()).hexdigest()[:8]


def _speaker_attributes(speaker: dict):
    """Return (sex, age, nationality, traits) normalized exactly as the builders need."""
    sex = speaker.get("sex", "unknown")
    # str(): JSON mode can return a bare number, which has no .strip().
    age = str(speaker.get("age") or "unknown")
    if age != "unknown":
        age = _normalize_age(age)
    traits = _normalize_traits(speaker.get("traits", ""))
    nationality = speaker.get("nationality", "")
    return sex, age, nationality, traits


def build_instruct(speaker: dict) -> str:
    sex, age, nationality, traits = _speaker_attributes(speaker)

    has_attrs = any([
        sex and sex != "unknown",
        age and age != "unknown",
        nationality,
        traits,
    ])

    if not has_attrs:
        if speaker.get("name") == "NARRATOR":
            return "A neutral, clear, authoritative narrator. Measured pace, calm and composed delivery."
        return "A neutral voice with clear and measured tone."

    # Build a natural language voice description
    desc_parts = []
    if age and age != "unknown" and sex and sex != "unknown":
        desc_parts.append(f"A {age} {sex}")
    elif age and age != "unknown":
        desc_parts.append(f"A {age} person")
    elif sex and sex != "unknown":
        desc_parts.append(f"A {sex}")
    else:
        desc_parts.append("A person")

    if nationality:
        desc_parts.append(f"with a {nationality} accent")

    if traits:
        desc_parts.append(f"characterized by a {traits} demeanor")

    return ", ".join(desc_parts) + ". Speak naturally and conversationally."


def get_tts_model():
    global _model
    if _model is None:
        with _model_lock:
            if _model is None:
                import torch
                from qwen_tts import Qwen3TTSModel
                _model = Qwen3TTSModel.from_pretrained(
                    "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign",
                    device_map="cuda:0",
                    dtype=torch.bfloat16,
                    attn_implementation="eager",
                )
    return _model


_MAX_CHARS = 250


def _split_text(text: str) -> list[str]:
    """Split text into chunks under _MAX_CHARS at sentence boundaries."""
    if len(text) <= _MAX_CHARS:
        return [text]

    chunks = []
    current = ""
    for sentence in re.split(r'(?<=[.!?…])\s+', text):
        if not current:
            current = sentence
        elif len(current) + 1 + len(sentence) <= _MAX_CHARS:
            current += " " + sentence
        else:
            chunks.append(current)
            current = sentence
    if current:
        chunks.append(current)

    return chunks or [text]


def _chatterbox_variant() -> str:
    """The configured Chatterbox variant: "turbo" (default) or "original"."""
    from django.conf import settings as django_settings
    variant = django_settings.CHATTERBOX_MODEL
    if variant not in ("turbo", "original"):
        raise ValueError(f'CHATTERBOX_MODEL must be "turbo" or "original", not {variant!r}')
    return variant


def get_chatterbox_model():
    global _chatterbox_model
    if _chatterbox_model is None:
        with _chatterbox_model_lock:
            if _chatterbox_model is None:
                if _chatterbox_variant() == "turbo":
                    from chatterbox.tts_turbo import ChatterboxTurboTTS as Model
                else:
                    from chatterbox.tts import ChatterboxTTS as Model
                import perth
                model = Model.from_pretrained(device="cuda")
                # Watermarking deliberately off: output carries no AI-generated marker.
                model.watermarker = perth.DummyWatermarker()
                _chatterbox_model = model
    return _chatterbox_model


def _narration_engine() -> str:
    """The configured narration engine: "chatterbox" (default) or "voxcpm2"."""
    from django.conf import settings as django_settings
    engine = django_settings.NARRATION_ENGINE
    if engine not in ("chatterbox", "voxcpm2"):
        raise ValueError(f'NARRATION_ENGINE must be "chatterbox" or "voxcpm2", not {engine!r}')
    return engine


def get_voxcpm_model():
    global _voxcpm_model
    if _voxcpm_model is None:
        with _voxcpm_model_lock:
            if _voxcpm_model is None:
                import torch
                from voxcpm import VoxCPM
                model = VoxCPM.from_pretrained(
                    "openbmb/VoxCPM2", load_denoiser=False, optimize=False
                )
                # Only the estimator is compiled: VoxCPM's own `optimize` also compiles
                # base_lm, which made synthesis slower than no compiling on an RTX A2000.
                decoder = model.tts_model.feat_decoder
                # Not mode="reduce-overhead": faster, but the process segfaulted on exit
                # after two 60-line compiles on a worker thread.
                decoder.estimator = torch.compile(decoder.estimator, fullgraph=True)
                _voxcpm_model = model
    return _voxcpm_model


def load_narration_model():
    """Load the configured narration model, so a missing GPU or package fails early."""
    return get_voxcpm_model() if _narration_engine() == "voxcpm2" else get_chatterbox_model()


def _synthesize_voxcpm(text: str, ref_wav_path: Path, mood: str) -> tuple:
    import numpy as np
    import torch
    model = get_voxcpm_model()
    # VoxCPM2 takes a leading "(...)" as a delivery instruction, so brackets in the
    # book's own text are dropped to keep them from being read as one.
    mood = re.sub(r"[()]", "", mood).strip()
    prefix = f"({mood})" if mood else ""
    wavs = []
    with _synthesize_lock, torch.inference_mode():
        for chunk in _split_text(re.sub(r"[()]", "", text)):
            wav = model.generate(text=prefix + chunk, reference_wav_path=str(ref_wav_path))
            if wav is None or wav.size == 0:
                raise RuntimeError("VoxCPM2 returned empty audio")
            wavs.append(wav)
    return np.concatenate(wavs), model.tts_model.sample_rate


# Turbo asserts this itself, with a bare AssertionError that names no voice.
_TURBO_MIN_REFERENCE_SECONDS = 5.0


def _prepare_voice(model, ref_wav_path: Path) -> None:
    """Load `ref_wav_path` as the model's current voice, skipping it if already loaded.

    Chatterbox re-embeds the reference clip on every ``generate()`` call given an
    ``audio_prompt_path`` — measured at ~170ms on an RTX A2000, against ~2.3s to
    synthesize a short line. Preparing the conditionals once instead lets a run of
    consecutive lines in the same voice reuse them, trimming roughly that 170ms per
    segment; see the per-voice batching in `reader/compile.py`, which is what makes
    those runs long. Changing only `exaggeration` between calls is cheap: Chatterbox
    swaps the emotion vector and keeps the speaker embedding.
    """
    global _chatterbox_ref_wav
    path = Path(ref_wav_path).absolute()
    ref = (str(path), path.stat().st_mtime_ns)
    if ref == _chatterbox_ref_wav and model.conds is not None:
        return
    if _chatterbox_variant() == "turbo":
        import soundfile as sf
        seconds = sf.info(str(path)).duration
        if seconds <= _TURBO_MIN_REFERENCE_SECONDS:
            raise ValueError(
                f"Reference voice {path.name} is {seconds:.1f}s; Turbo needs a clip longer than "
                f"{_TURBO_MIN_REFERENCE_SECONDS:.0f} seconds. Regenerate the voice, or set "
                "CHATTERBOX_MODEL=original."
            )
    # Cleared first so a failed prepare can't leave a stale path looking cached.
    _chatterbox_ref_wav = None
    model.prepare_conditionals(str(path))
    _chatterbox_ref_wav = ref


def synthesize_line(
    text: str, ref_wav_path: Path, exaggeration: float = 0.5, mood: str = ""
) -> tuple:
    """Return (samples, sample_rate) for `text` in the voice of `ref_wav_path`.

    Chatterbox takes the mood as `exaggeration`; VoxCPM2 takes the `mood` words.
    """
    if _narration_engine() == "voxcpm2":
        return _synthesize_voxcpm(text, ref_wav_path, mood)
    import numpy as np
    import torch
    model = get_chatterbox_model()
    chunks = _split_text(text)
    wavs = []
    # Which voice is loaded is state on the one shared model, so synthesize a line at
    # a time: concurrent compiles would otherwise generate against whichever voice the
    # other one prepared last. They contend for a single GPU regardless.
    # inference_mode: without it, RAM piles up line after line on long compiles.
    with _synthesize_lock, torch.inference_mode():
        _prepare_voice(model, ref_wav_path)
        for chunk in chunks:
            # Turbo ignores exaggeration (mood) and warns each time it is passed.
            kwargs = {} if _chatterbox_variant() == "turbo" else {"exaggeration": exaggeration}
            wav = model.generate(chunk, **kwargs)
            if wav is None or wav.numel() == 0:
                raise RuntimeError("Chatterbox returned empty audio")
            wavs.append(wav.squeeze().cpu().numpy())
    return np.concatenate(wavs), model.sr


def build_elevenlabs_description(speaker: dict) -> str:
    """Build a voice description optimised for ElevenLabs Voice Design API."""
    if speaker.get("name") == "NARRATOR":
        return (
            "A neutral, clear, authoritative narrator. "
            "Measured pace, calm and composed. Clear diction, professional tone."
        )
    sex, age, nationality, traits = _speaker_attributes(speaker)

    if age != "unknown" and sex != "unknown":
        desc = f"A {age} {sex} voice"
    elif age != "unknown":
        desc = f"A {age} voice"
    elif sex != "unknown":
        desc = f"A {sex} voice"
    else:
        desc = "A voice"

    if nationality:
        desc += f" with a {nationality} accent"
    if traits:
        desc += f", {traits} in character"

    from reader.llm import generate_delivery_style
    delivery = generate_delivery_style(speaker)
    return f"{desc}. {delivery}."


def _generate_voice_elevenlabs(speaker: dict, voices_dir: Path) -> Path:
    import base64
    import os
    import subprocess
    import tempfile
    from django.conf import settings as django_settings
    from elevenlabs.client import ElevenLabs

    client = ElevenLabs(api_key=django_settings.ELEVENLABS_API_KEY)
    description = build_elevenlabs_description(speaker)
    slug = slugify_name(speaker["name"])
    logger.info("ElevenLabs voice design | slug=%s | description=%r", slug, description)

    response = client.text_to_voice.create_previews(
        voice_description=description,
        text=SAMPLE_TEXT,
        output_format="mp3_44100_128",
    )
    preview = response.previews[0]
    mp3_bytes = base64.b64decode(preview.audio_base_64)

    with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as f:
        f.write(mp3_bytes)
        tmp_mp3 = f.name

    out_path = voices_dir / f"{slug}.wav"
    try:
        subprocess.run(
            ["ffmpeg", "-y", "-i", tmp_mp3, str(out_path)],
            check=True,
            capture_output=True,
            timeout=120,
        )
    finally:
        os.unlink(tmp_mp3)

    logger.info("ElevenLabs voice written | path=%s", out_path)
    return out_path


def generate_voice_sample(speaker: dict, voices_dir: Path) -> Path:
    from django.conf import settings as django_settings
    if getattr(django_settings, "ELEVENLABS_API_KEY", ""):
        try:
            return _generate_voice_elevenlabs(speaker, voices_dir)
        except ImportError:
            logger.warning("elevenlabs package not installed, falling back to Qwen")
        except Exception as exc:
            logger.warning("ElevenLabs failed for %r (%s), falling back to Qwen", speaker.get("name"), exc)

    import soundfile as sf
    model = get_tts_model()
    instruct = build_instruct(speaker)
    slug = slugify_name(speaker["name"])
    logger.debug("generate_voice_design | slug=%s | instruct=%r", slug, instruct)
    wavs, sr = model.generate_voice_design(
        text=SAMPLE_TEXT,
        language="English",
        instruct=instruct,
    )
    logger.debug("generate_voice_design returned | slug=%s | wavs_len=%d | sr=%s", slug, len(wavs), sr)
    out_path = voices_dir / f"{slug}.wav"
    sf.write(str(out_path), wavs[0], sr)
    logger.debug("Wrote WAV | path=%s", out_path)
    return out_path
