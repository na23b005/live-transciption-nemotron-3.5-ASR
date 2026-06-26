"""
Nemotron 3.5 ASR — Local Inference
====================================
Mode 1: Transcribe an audio file  →  prints the full transcript when done.
Mode 2: Live microphone stream    →  transcribes in real time as you speak.

Install dependencies:
    pip install nemo-toolkit[asr] soundfile pyaudio scipy

Run:
    python nemotron_asr.py
"""

import os
import sys
import queue
import numpy as np
import torch
# Optimize thread count for CPU inference to prevent thermal throttling / thrashing
torch.set_num_threads(8) 
import soundfile as sf
import nemo.collections.asr as nemo_asr
from nemo.collections.asr.parts.utils.streaming_utils import CacheAwareStreamingAudioBuffer

import json
import time
import psutil  # pip install psutil

# ──────────────────────────────────────────────────────────────────────────────
# CONFIGURATION  ← edit these before running
# ──────────────────────────────────────────────────────────────────────────────

MODEL_PATH       = r"E:\nemo_cache\nemotron-3.5-asr-streaming-0.6b.nemo"
LANGUAGE         = "en-US"
ATT_CONTEXT_SIZE = [56, 13]          # [56,0]=fastest  [56,13]=most accurate
AUDIO_FILE       = r"E:\Nemo asr\audios\1.wav"
MIC_CHUNK_SECONDS = 0.56          # 2s chunks (matches Mode 1 stride) — CPU needs more audio per step
SAMPLE_RATE      = 16000            # rate the model expects
DEVICE           = "cuda" if torch.cuda.is_available() else "cpu"

# Auto-stop after this many seconds of silence (Mode 2)
# Must be significantly larger than MIC_CHUNK_SECONDS to prevent early cutoff
SILENCE_TIMEOUT  = 15.0

# Where to save the recorded audio after a mic session (set to None to skip)
SAVE_AUDIO_PATH  = r"E:\Nemo asr\audios\recorded_session.wav"

# PyTorch 2.6+ needs this to load .nemo checkpoints
os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")


# ══════════════════════════════════════════════════════════════════════════════
# MODEL LOADING
# ══════════════════════════════════════════════════════════════════════════════

def load_model():
    print(f"\n[INFO] Loading model from : {MODEL_PATH}")
    print(f"[INFO] Device             : {DEVICE}")

    if not os.path.exists(MODEL_PATH):
        print(f"\n[ERROR] File not found: {MODEL_PATH}")
        sys.exit(1)

    model = nemo_asr.models.ASRModel.restore_from(
        restore_path=MODEL_PATH,
        map_location=DEVICE,
    )
    model.eval()
    import gc
    gc.collect()
    torch.cuda.empty_cache() if torch.cuda.is_available() else None
    model.set_inference_prompt(LANGUAGE)
    model.encoder.set_default_att_context_size(ATT_CONTEXT_SIZE)
    print(f"[INFO] Language: {LANGUAGE}  |  Context: {ATT_CONTEXT_SIZE}")
    print("[INFO] Model ready.\n")
    return model


# ══════════════════════════════════════════════════════════════════════════════
# MODE 1 — FILE TRANSCRIPTION
# ══════════════════════════════════════════════════════════════════════════════

def transcribe_file(model):
    print(f"[INFO] Transcribing: {AUDIO_FILE}\n")

    if not os.path.exists(AUDIO_FILE):
        print(f"[ERROR] File not found: {AUDIO_FILE}")
        return

    audio, sr = sf.read(AUDIO_FILE, dtype="float32")
    if sr != SAMPLE_RATE:
        print(f"[WARNING] Audio is {sr} Hz, model expects {SAMPLE_RATE} Hz — accuracy may be lower.\n")

    buffer = CacheAwareStreamingAudioBuffer(model, online_normalization=False)
    buffer.append_audio(audio, stream_id=-1)

    cfg = model.encoder.streaming_cfg
    ch, t, ch_len = model.encoder.get_initial_cache_state(batch_size=1)
    hyps  = None
    final = ""

    print("─" * 60)
    for step, (chunk, chunk_len) in enumerate(buffer):
        _, _, ch, t, ch_len, hyps = model.conformer_stream_step(
            processed_signal=chunk,
            processed_signal_length=chunk_len,
            cache_last_channel=ch,
            cache_last_time=t,
            cache_last_channel_len=ch_len,
            previous_hypotheses=hyps,
            drop_extra_pre_encoded=cfg.drop_extra_pre_encoded if step else 0,
            keep_all_outputs=buffer.is_buffer_empty(),
            return_transcription=True,
        )
        partial = hyps[0].text
        print(f"\r{partial}   ", end="", flush=True)
        if buffer.is_buffer_empty():
            final = partial

    print(f"\n{'─' * 60}")
    print(f"\n✅  TRANSCRIPT:\n{final}\n")


# ══════════════════════════════════════════════════════════════════════════════
# MODE 2 — LIVE MICROPHONE STREAMING
# ══════════════════════════════════════════════════════════════════════════════

def probe_device_rate(pa, device_idx):
    """Return the best supported sample rate for this device."""
    import pyaudio
    for rate in [16000, 48000, 44100, 32000, 22050, 8000]:
        try:
            pa.is_format_supported(
                rate,
                input_device=device_idx,
                input_channels=1,
                input_format=pyaudio.paFloat32,
            )
            return rate
        except Exception:
            continue
    return None

  

def transcribe_microphone(model):
    session_start = time.time()
    inference_times = [] 
    try:
        import pyaudio
    except ImportError:
        print("\n[ERROR] PyAudio not installed. Run:  pip install pyaudio")
        print("        If that fails on Windows:  pip install pipwin && pipwin install pyaudio")
        return

    audio_queue = queue.Queue()

    def mic_callback(in_data, frame_count, time_info, status):
        audio_queue.put(in_data)
        return (None, pyaudio.paContinue)

    pa = pyaudio.PyAudio()

    # ── List input devices ──
    print("\n[INFO] Available input devices:")
    input_devices = []
    for i in range(pa.get_device_count()):
        info = pa.get_device_info_by_index(i)
        if info["maxInputChannels"] > 0:
            input_devices.append((i, info["name"]))
            print(f"  [{len(input_devices)-1}] {info['name']}  (device index {i})")

    if not input_devices:
        print("\n[ERROR] No input devices found. Check Windows Sound Settings → Recording.")
        pa.terminate()
        return

    if len(input_devices) == 1:
        chosen_idx, chosen_name = input_devices[0]
        print(f"\n[INFO] Auto-selected: {chosen_name}")
    else:
        print()
        sel = input(f"Select microphone [0-{len(input_devices)-1}]: ").strip()
        try:
            chosen_idx, chosen_name = input_devices[int(sel)]
        except (ValueError, IndexError):
            print("[ERROR] Invalid selection.")
            pa.terminate()
            return

    print(f"[INFO] Using: {chosen_name}")

    # ── Probe for a working sample rate ──
    ACTUAL_RATE = probe_device_rate(pa, chosen_idx)
    if ACTUAL_RATE is None:
        print("[ERROR] This device has no supported sample rate. Try a different mic.")
        pa.terminate()
        return

    if ACTUAL_RATE == SAMPLE_RATE:
        print(f"[INFO] Mic supports 16000 Hz natively — no resampling needed.")
    else:
        print(f"[INFO] Mic supports {ACTUAL_RATE} Hz — will resample to 16000 Hz on the fly.")

    CHUNK_SAMPLES = int(ACTUAL_RATE * MIC_CHUNK_SECONDS)

    try:
        stream = pa.open(
            format=pyaudio.paFloat32,
            channels=1,
            rate=ACTUAL_RATE,
            input=True,
            input_device_index=chosen_idx,
            frames_per_buffer=CHUNK_SAMPLES,
            stream_callback=mic_callback,
        )
    except Exception as e:
        print(f"\n[ERROR] Could not open microphone stream: {e}")
        pa.terminate()
        return

    # ── Encoder cache ──
    cfg = model.encoder.streaming_cfg
    ch, t, ch_len = model.encoder.get_initial_cache_state(batch_size=1)
    hyps = None

    # Buffer to accumulate audio before first decode (helps CPU warm-up)
    WARMUP_CHUNKS = 2   # collect 2 chunks (~3s) before first inference
    chunk_count   = 0

    print("\n🎙️  Listening… speak now.  Press Ctrl+C to stop.\n")
    print("─" * 60)

    import re

    # ANSI helpers
    UP  = "\033[1A"
    CLR = "\033[2K"

    # Audio recording buffer (stores all captured audio for saving)
    recorded_chunks = []

    # Silence tracking for auto-stop
    silence_since   = None   # timestamp when silence started
    speech_started  = False  # don't auto-stop before user has spoken at all

    transcript = ""

    # Reserve the two display lines
    print("  MIC [░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░] 🔇 silence ")
    print("📝 ", end="", flush=True)

    proc = psutil.Process()
    proc.cpu_percent(None)
    process_cpu_samples = []
    process_ram_samples = []

    stream.start_stream()

    def redraw(bar, mic_label, transcript):
        """Overwrite both display lines in place."""
        sys.stdout.write(f"\r{UP}{CLR}  MIC [{bar}] {mic_label}\n{CLR}📝 {transcript}")
        sys.stdout.flush()

    def save_audio(chunks, rate, path):
        """Write the recorded session to a WAV file."""
        if not chunks or path is None:
            return
        audio_out = np.concatenate(chunks).astype(np.float32)
        sf.write(path, audio_out, rate)
        print(f"\n💾 Audio saved to: {path}")

    def clean_text(text):
        import re
        text = re.sub(r"<[a-z]{2}-[A-Z]{2}>", "", text)   # remove <en-US> tags only
        return text.strip()

    try:
        while stream.is_active():
            try:
                raw = audio_queue.get(timeout=1.0)
            except queue.Empty:
                # Check silence timeout even when queue is empty
                if silence_since and speech_started:
                    if time.time() - silence_since >= SILENCE_TIMEOUT:
                        print()  # newline past transcript
                        print(f"\n[INFO] {SILENCE_TIMEOUT:.0f}s of silence — auto-stopping.")
                        break
                continue

            # Raw bytes → float32 numpy
            audio_np = np.frombuffer(raw, dtype=np.float32).copy()
            recorded_chunks.append(audio_np.copy())  # save for file export

            # ── Volume meter ──
            rms       = float(np.sqrt(np.mean(audio_np ** 2)))
            BAR_WIDTH = 30
            filled    = int(min(rms * 200, BAR_WIDTH))
            bar       = "█" * filled + "░" * (BAR_WIDTH - filled)

            is_speech = rms >= 0.008
            if is_speech:
                mic_label    = "🎤 speaking"
                silence_since = None
                speech_started = True
            elif rms >= 0.001:
                mic_label = "🎙️  quiet  "
                if silence_since is None and speech_started:
                    silence_since = time.time()
            else:
                mic_label = "🔇 silence "
                if silence_since is None and speech_started:
                    silence_since = time.time()

            # Silence countdown suffix
            if silence_since and speech_started:
                elapsed  = time.time() - silence_since
                remain   = max(0, SILENCE_TIMEOUT - elapsed)
                suf      = f"  ⏱ stopping in {remain:.1f}s"
                if elapsed >= SILENCE_TIMEOUT:
                    print()
                    print(f"\n[INFO] {SILENCE_TIMEOUT:.0f}s of silence — auto-stopping.")
                    break
            else:
                suf = ""

            chunk_count += 1
            if chunk_count == WARMUP_CHUNKS:
                silence_since = None
                speech_started = False  
            if chunk_count < WARMUP_CHUNKS:
                # Resample first if needed
                warmup_np = audio_np.copy()
                if ACTUAL_RATE != SAMPLE_RATE:
                    from scipy.signal import resample
                    target_len = int(len(warmup_np) * SAMPLE_RATE / ACTUAL_RATE)
                    warmup_np = resample(warmup_np, target_len).astype(np.float32)

                # Normalize audio gain for better ASR model response
                rms = float(np.sqrt(np.mean(warmup_np ** 2)))
                if rms > 0.001:
                    warmup_np = warmup_np * (0.05 / rms)

                # Run inference silently to warm up encoder cache
                wt = torch.tensor(warmup_np, dtype=torch.float32).unsqueeze(0).to(DEVICE)
                wl = torch.tensor([wt.shape[1]], dtype=torch.long).to(DEVICE)
                with torch.no_grad():
                    wp, wpl = model.preprocessor(input_signal=wt, length=wl)
                t0 = time.perf_counter()
                _, _, ch, t, ch_len, hyps = model.conformer_stream_step(
                    processed_signal=wp,
                    processed_signal_length=wpl,
                    cache_last_channel=ch,
                    cache_last_time=t,
                    cache_last_channel_len=ch_len,
                    previous_hypotheses=hyps,
                    drop_extra_pre_encoded=cfg.drop_extra_pre_encoded,
                    keep_all_outputs=False,   # don't emit tokens during warmup
                    return_transcription=True,
                )
                inference_times.append(time.perf_counter() - t0)
                sys.stdout.write(f"\r{UP}{CLR}  MIC [{bar}] {mic_label}  ⏳ warming up...\n{CLR}📝 ")
                sys.stdout.flush()
                process_cpu_samples.append(proc.cpu_percent(None))
                process_ram_samples.append(proc.memory_info().rss / 1e6)
                continue

            # Resample to 16kHz if needed
            if ACTUAL_RATE != SAMPLE_RATE:
                from scipy.signal import resample
                target_len = int(len(audio_np) * SAMPLE_RATE / ACTUAL_RATE)
                audio_np   = resample(audio_np, target_len).astype(np.float32)

            # Normalize audio gain for better ASR model response
            rms = float(np.sqrt(np.mean(audio_np ** 2)))
            if rms > 0.001:
                audio_np = audio_np * (0.05 / rms)

            audio_tensor = torch.tensor(audio_np, dtype=torch.float32).unsqueeze(0).to(DEVICE)
            audio_len    = torch.tensor([audio_tensor.shape[1]], dtype=torch.long).to(DEVICE)

            with torch.no_grad():
                processed, processed_len = model.preprocessor(
                    input_signal=audio_tensor,
                    length=audio_len,
                )
            t0 = time.perf_counter()
            _, _, ch, t, ch_len, hyps = model.conformer_stream_step(
                processed_signal=processed,
                processed_signal_length=processed_len,
                cache_last_channel=ch,
                cache_last_time=t,
                cache_last_channel_len=ch_len,
                previous_hypotheses=hyps,
                drop_extra_pre_encoded=cfg.drop_extra_pre_encoded,
                keep_all_outputs=False,
                return_transcription=True,
            )
            inference_times.append(time.perf_counter() - t0)

            raw_text = clean_text(hyps[0].text) if (hyps and hyps[0].text) else ""
            if raw_text:
                transcript = raw_text

            redraw(bar, mic_label + suf, transcript)
            process_cpu_samples.append(proc.cpu_percent(None))
            process_ram_samples.append(proc.memory_info().rss / 1e6)

    except KeyboardInterrupt:
        print("\n\n[INFO] Stopped by user.")

    finally:
        session_end = time.time()
        # ── FINALIZATION: pad + final decode to recover boundary words ──
        pad_ms = 320
        silence_np = np.zeros(int(SAMPLE_RATE * pad_ms / 1000), dtype=np.float32)
        silence_t  = torch.tensor(silence_np, dtype=torch.float32).unsqueeze(0).to(DEVICE)
        silence_l  = torch.tensor([silence_t.shape[1]], dtype=torch.long).to(DEVICE)

        with torch.no_grad():
            sil_processed, sil_len = model.preprocessor(input_signal=silence_t, length=silence_l)
            _, _, ch, t, ch_len, hyps = model.conformer_stream_step(
                processed_signal=sil_processed,
                processed_signal_length=sil_len,
                cache_last_channel=ch,
                cache_last_time=t,
                cache_last_channel_len=ch_len,
                previous_hypotheses=hyps,
                drop_extra_pre_encoded=cfg.drop_extra_pre_encoded,
                keep_all_outputs=True,   # ← THE KEY FIX
                return_transcription=True,
            )

        final = clean_text(hyps[0].text) if (hyps and hyps[0].text) else transcript

        # ── Build structured report ──
        proc = psutil.Process()
        mem  = psutil.virtual_memory()

        # Split transcript into sentences on '.', '?', '!'
        import re
        sentences = [s.strip() for s in re.split(r'(?<=[.?!])\s+', final) if s.strip()]

        # Compute process-specific metrics
        avg_proc_cpu = round(sum(process_cpu_samples) / len(process_cpu_samples), 2) if ('process_cpu_samples' in locals() and process_cpu_samples) else 0.0
        max_proc_cpu = round(max(process_cpu_samples), 2) if ('process_cpu_samples' in locals() and process_cpu_samples) else 0.0
        avg_proc_ram = round(sum(process_ram_samples) / len(process_ram_samples), 2) if ('process_ram_samples' in locals() and process_ram_samples) else 0.0
        max_proc_ram = round(max(process_ram_samples), 2) if ('process_ram_samples' in locals() and process_ram_samples) else 0.0

        report = {
            "session": {
                "start_time": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(session_start)),
                "end_time":   time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(session_end)),
                "duration_seconds": round(session_end - session_start, 2),
            },
            "transcript": {
                "full_text": final,
                "sentences": sentences,
                "word_count": len(final.split()),
                "sentence_count": len(sentences),
            },
            "inference": {
                "chunks_processed": len(inference_times),
                "avg_latency_sec":  round(sum(inference_times) / len(inference_times), 3) if inference_times else 0,
                "max_latency_sec":  round(max(inference_times), 3) if inference_times else 0,
                "min_latency_sec":  round(min(inference_times), 3) if inference_times else 0,
                "chunk_size_sec":   MIC_CHUNK_SECONDS,
                "att_context_size": ATT_CONTEXT_SIZE,
                "device":           DEVICE,
            },
            "project_performance": {
                "process_cpu_percent_avg": avg_proc_cpu,
                "process_cpu_percent_max": max_proc_cpu,
                "process_ram_mb_avg":      avg_proc_ram,
                "process_ram_mb_max":      max_proc_ram,
                "process_ram_mb_current":  round(proc.memory_info().rss / 1e6, 2)
            },
            "audio": {
                "sample_rate_hz":    ACTUAL_RATE,
                "resampled_to_hz":   SAMPLE_RATE if ACTUAL_RATE != SAMPLE_RATE else None,
                "saved_to":          SAVE_AUDIO_PATH,
            },
        }

        # Print to console
        print(f"\n✅  FINAL TRANSCRIPT:\n{final}\n")
        print("─" * 60)
        print(json.dumps(report, indent=2))

        # Save JSON to disk
        json_path = SAVE_AUDIO_PATH.replace(".wav", "_report.json") if SAVE_AUDIO_PATH else "session_report.json"
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        print(f"\n📄 Report saved to: {json_path}")

        save_audio(recorded_chunks, ACTUAL_RATE, SAVE_AUDIO_PATH)
        try:
            stream.stop_stream()
        except Exception:
            pass
        try:
            stream.close()
        except Exception:
            pass
        pa.terminate()


# ══════════════════════════════════════════════════════════════════════════════
# ENTRY POINT
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("╔══════════════════════════════════════╗")
    print("║   Nemotron 3.5 ASR — Local Runner   ║")
    print("╚══════════════════════════════════════╝")
    print()

    model = load_model()

    while True:
        print("\nReady for session:")
        print("  1. Transcribe an audio file")
        print("  2. Live microphone transcription")
        print("  3. Exit")
        print()

        choice = input("Enter 1, 2, or 3: ").strip()
        if choice == "3":
            print("[INFO] Exiting. Goodbye!")
            break
        elif choice == "1":
            transcribe_file(model)
        elif choice == "2":
            transcribe_microphone(model)
        else:
            print("[ERROR] Invalid choice. Enter 1, 2, or 3.")