import asyncio
import concurrent.futures
import logging
import math
import os
import re
import subprocess
import sys
import time
import unicodedata
import uuid
from dataclasses import dataclass, field
from typing import Any


MIN_AUDIO_SAMPLES = 400
MAX_CONTEXT_CHARS = 4096
SAMPLE_RATE = 16000
MAX_AUDIO_SAMPLES = 300 * SAMPLE_RATE
MAX_UPLOAD_BYTES = 32 * 1024 * 1024
LANGUAGES = dict(zip(
    ("zh", "en", "yue", "fr", "de", "it", "ja", "ko", "pt", "ru", "es"),
    ("Chinese", "English", "Cantonese", "French", "German", "Italian",
     "Japanese", "Korean", "Portuguese", "Russian", "Spanish"),
))
LANGUAGES.update({name.casefold(): name for name in list(LANGUAGES.values())})
SERVICE_REVISION = "2026-12-12-v2"
MAX_ALIGNMENT_END_OVERSHOOT_SECONDS = 0.08
ALIGNER_PRELOAD_TIMEOUT_SECONDS = 60
CJK_CHAR_RE = re.compile(r"[\u3400-\u9fff\U00020000-\U000323af]")


def configure_gpu_devices() -> None:
    # Keep the existing ASR on physical GPU 4; cuda:1 is physical GPU 5.
    # Set these before importing torch/vLLM. TP remains 1 for the ASR engine.
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = "4,5"
    os.environ["QWEN_ALIGNER_DEVICE"] = "cuda:1"


def load_forced_aligner() -> Any:
    import torch
    from qwen_asr import Qwen3ForcedAligner

    device = os.environ.get("QWEN_ALIGNER_DEVICE", "cuda:1")
    path = os.environ.get("QWEN_ALIGNER_PATH", "/data/model/asr/Qwen3-ForcedAligner-0.6B")
    return Qwen3ForcedAligner.from_pretrained(
        path, dtype=torch.float32 if device == "cpu" else torch.float16,
        device_map=device,
    )


def normalize_context(value: str | None) -> str:
    if value is None:
        return ""
    if not isinstance(value, str) or len(value) > MAX_CONTEXT_CHARS:
        raise ValueError(f"Context must be a string of at most {MAX_CONTEXT_CHARS} characters")
    return value.strip()


def enable_file_context(model_class: Any, tokenizer_factory: Any) -> None:
    original = model_class.get_generation_prompt

    @classmethod
    def get_generation_prompt(
        model_type, audio, model_config, stt_config, language,
        task_type, request_prompt, to_language,
    ):
        try:
            context = normalize_context(request_prompt)
        except ValueError as exc:
            from fastapi import HTTPException
            raise HTTPException(400, str(exc)) from None
        result = original(
            audio=audio, model_config=model_config, stt_config=stt_config,
            language=language, task_type=task_type,
            request_prompt=request_prompt, to_language=to_language,
        )
        if not context:
            return result
        tokenizer = tokenizer_factory(model_config)
        prefix = tokenizer.encode(
            f"<|im_start|>system\n{context}<|im_end|>\n", add_special_tokens=False
        )
        return {**result, "prompt_token_ids": prefix + result["prompt_token_ids"]}

    model_class.get_generation_prompt = get_generation_prompt


class SharedEngine:
    def __init__(self, engine: Any, loop: asyncio.AbstractEventLoop):
        self.engine = engine
        self.loop = loop

    async def _collect_one(self, prompt: Any, sampling_params: Any) -> Any:
        result = None
        async for output in self.engine.generate(
            prompt=prompt,
            sampling_params=sampling_params,
            request_id="qwen-stream-" + uuid.uuid4().hex,
        ):
            result = output
        if result is None or not result.finished or not result.outputs:
            raise RuntimeError("Engine did not return a completed result")
        return result

    async def collect(self, prompts: list, sampling_params: Any) -> list:
        if len(prompts) == 1:
            return [await self._collect_one(prompts[0], sampling_params)]
        return list(await asyncio.gather(
            *(self._collect_one(prompt, sampling_params) for prompt in prompts)
        ))

    def generate(self, prompts: list, sampling_params: Any, use_tqdm=False) -> list:
        try:
            running_loop = asyncio.get_running_loop()
        except RuntimeError:
            running_loop = None
        if running_loop is self.loop:
            raise RuntimeError("SDK must run in the stream worker, not the API loop")
        future = asyncio.run_coroutine_threadsafe(
            self.collect(prompts, sampling_params), self.loop
        )
        try:
            return future.result(timeout=180)
        except concurrent.futures.TimeoutError:
            future.cancel()
            raise TimeoutError("Streaming inference timed out") from None


@dataclass
class Session:
    state: Any
    last_seen: float = field(default_factory=time.monotonic)
    samples: int = 0
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)


@dataclass(eq=False)
class AlignmentJob:
    audio: Any
    text: str
    language: str
    request_id: str
    result: asyncio.Future
    queued: float = field(default_factory=time.monotonic)
    started: asyncio.Event = field(default_factory=asyncio.Event)
    queue_s: float = 0.0
    gather_s: float = 0.0
    batch_size: int = 0

    @property
    def duration(self):
        return len(self.audio) / SAMPLE_RATE

    @property
    def bucket(self):
        for limit in (15, 30, 60):
            if self.duration <= limit:
                return limit
        return None


class AlignmentBatcher:
    """One event-loop owner dispatches compatible jobs to a single GPU worker."""

    def __init__(self, infer, timeout, capacity, size, wait, seconds):
        self.infer = infer
        self.timeout = timeout
        self.capacity = capacity
        self.size = size
        self.wait = wait
        self.seconds = seconds
        self.pending = []
        self.changed = asyncio.Event()
        self.closed = False
        self.task = None
        self.logger = logging.getLogger("uvicorn.error")

    async def submit(self, job):
        from fastapi import HTTPException
        if self.closed:
            raise HTTPException(503, "Alignment scheduler closed")
        if len(self.pending) >= self.capacity:
            raise HTTPException(429, "Alignment queue full")
        self.pending.append(job)
        self.changed.set()
        if self.task is None or self.task.done():
            self.task = asyncio.create_task(self.run())
        try:
            try:
                await asyncio.wait_for(job.started.wait(), self.timeout - (time.monotonic() - job.queued))
            except asyncio.TimeoutError:
                if not job.started.is_set():
                    raise HTTPException(429, "File transcription queue wait timed out (align)") from None
            return await job.result
        finally:
            if job in self.pending:
                self.pending.remove(job)
                self.changed.set()
            if not job.result.done():
                job.result.cancel()

    def select(self):
        # Always dispatch the oldest job first. Bound padded audio and text as well as count.
        first = self.pending[0]
        batch = [first]
        bucket = first.bucket
        limit = min(self.size, 2) if bucket == 60 else self.size
        if bucket is None or first.duration * 2 > self.seconds or len(first.text) > 4096:
            return batch, True
        longest = first.duration
        longest_text = len(first.text)
        for job in self.pending[1:]:
            if len(batch) >= limit:
                break
            if job.bucket != bucket:
                continue
            count = len(batch) + 1
            if max(longest, job.duration) * count > self.seconds:
                continue
            if max(longest_text, len(job.text)) * count > 8192 or len(job.text) > 4096:
                continue
            batch.append(job)
            longest = max(longest, job.duration)
            longest_text = max(longest_text, len(job.text))
        return batch, len(batch) >= limit

    async def dispatch(self, batch):
        batch = [job for job in batch if not job.result.done()]
        if not batch:
            return
        try:
            outputs = await self.infer(batch)
            if len(outputs) != len(batch):
                raise ValueError("Wrong alignment result count")
        except Exception as exc:
            self.logger.warning("Alignment batch failed size=%d error_type=%s", len(batch), type(exc).__name__)
            if len(batch) == 1:
                if not batch[0].result.done():
                    batch[0].result.set_exception(RuntimeError("Alignment inference failed"))
                return
        else:
            for job, output in zip(batch, outputs):
                if not job.result.done():
                    job.batch_size = len(batch)
                    job.result.set_result(output)
            return
        # Leave the exception handler before retrying so GPU tensors in tracebacks can be freed.
        middle = len(batch) // 2
        await self.dispatch(batch[:middle])
        await self.dispatch(batch[middle:])

    async def run(self):
        active = []
        try:
            while self.pending and not self.closed:
                collecting = time.monotonic()
                while self.pending and not self.closed:
                    batch, full = self.select()
                    remaining = batch[0].queued + min(self.wait, self.timeout) - time.monotonic()
                    if full or remaining <= 0:
                        break
                    self.changed.clear()
                    try:
                        await asyncio.wait_for(self.changed.wait(), remaining)
                    except asyncio.TimeoutError:
                        pass
                if self.closed or not self.pending:
                    break
                now = time.monotonic()
                active = []
                for job in batch:
                    self.pending.remove(job)
                    job.started.set()
                    if now - job.queued >= self.timeout:
                        from fastapi import HTTPException
                        job.result.set_exception(HTTPException(429, "Alignment queue wait timed out"))
                        continue
                    job.queue_s = max(0.0, collecting - job.queued)
                    job.gather_s = now - max(job.queued, collecting)
                    active.append(job)
                await self.dispatch(active)
                active = []
                del batch, job
        finally:
            for job in active + self.pending:
                job.started.set()
                if not job.result.done():
                    job.result.cancel()
            self.pending.clear()

    async def close(self):
        self.closed = True
        self.changed.set()
        if self.task is not None:
            await self.task


def add_timestamp_routes(app: Any) -> None:
    import numpy as np
    from fastapi import HTTPException, Request, Response
    from starlette.datastructures import UploadFile
    from starlette.formparsers import MultiPartException, MultiPartParser
    from contextlib import asynccontextmanager
    from functools import partial

    logger = logging.getLogger("uvicorn.error")
    # Split GPU 4 (vLLM file ASR) and GPU 5 (PyTorch ForcedAligner) so they can pipeline
    # independently without serializing uploads/decoding or starving streaming routes.
    asr_concurrency = max(1, int(os.environ.get("QWEN_FILE_ASR_CONCURRENCY", "2")))
    max_inflight = max(asr_concurrency, int(os.environ.get("QWEN_FILE_MAX_INFLIGHT", "8")))
    queue_timeout = float(os.environ.get("QWEN_FILE_QUEUE_TIMEOUT_SECONDS", "60"))
    decode_workers = int(os.environ.get("QWEN_DECODE_WORKERS", "4"))
    batch_size = int(os.environ.get("QWEN_ALIGN_BATCH_SIZE", "4"))
    wait_ms = float(os.environ.get("QWEN_ALIGN_BATCH_WAIT_MS", "10"))
    seconds = float(os.environ.get("QWEN_ALIGN_BATCH_MAX_AUDIO_SECONDS", "120"))
    capacity = int(os.environ.get("QWEN_ALIGN_QUEUE_SIZE", "8"))
    if min(decode_workers, batch_size, capacity) < 1:
        raise ValueError("Decode workers, alignment batch size and queue size must be positive")
    if not all(math.isfinite(v) and v > 0 for v in (queue_timeout, seconds)):
        raise ValueError("Queue timeout and alignment audio budget must be positive and finite")
    if not math.isfinite(wait_ms) or not 0 <= wait_ms < queue_timeout * 1000:
        raise ValueError("Batch wait must be nonnegative and shorter than queue timeout")
    decode_worker = concurrent.futures.ThreadPoolExecutor(max_workers=decode_workers)
    asr_worker = concurrent.futures.ThreadPoolExecutor(max_workers=asr_concurrency)
    align_worker = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    asr_gate = asyncio.Semaphore(asr_concurrency)
    preload = None
    in_flight = 0
    aligner = None
    policy = os.environ.get("QWEN_ALIGNER_LANGUAGE_POLICY", "zh-en")
    if policy not in ("strict", "zh-en"):
        raise ValueError("QWEN_ALIGNER_LANGUAGE_POLICY must be strict or zh-en")

    async def run_in_worker(executor, function, *args, **kwargs):
        job = asyncio.get_running_loop().run_in_executor(executor, partial(function, *args, **kwargs))
        try:
            return await asyncio.shield(job)
        except asyncio.CancelledError:
            try:
                await asyncio.shield(job)
            except Exception:
                logger.error("Cancelled file operation failed")
            raise

    @asynccontextmanager
    async def acquire_gate(gate, stage: str, request_id: str):
        queued = time.monotonic()
        try:
            await asyncio.wait_for(gate.acquire(), timeout=queue_timeout)
        except asyncio.TimeoutError:
            logger.warning("File queue timeout request_id=%s stage=%s", request_id, stage)
            raise HTTPException(429, f"File transcription queue wait timed out ({stage})") from None
        try:
            yield time.monotonic() - queued
        finally:
            gate.release()

    async def read_form(request):
        class UploadTooLarge(MultiPartException):
            pass

        async def limited_stream():
            total = 0
            async for chunk in request.stream():
                total += len(chunk)
                if total > MAX_UPLOAD_BYTES + 1024 * 1024:
                    raise UploadTooLarge("Request exceeds upload limit")
                yield chunk

        if request.headers.get("content-type", "").split(";", 1)[0].strip().lower() != "multipart/form-data":
            raise HTTPException(400, "A multipart file upload is required")
        try:
            return await MultiPartParser(request.headers, limited_stream()).parse()
        except UploadTooLarge:
            raise HTTPException(413, "Request exceeds upload limit") from None
        except MultiPartException:
            raise HTTPException(400, "Invalid multipart upload") from None

    def decode_with_stats(data):
        result = subprocess.run(
            ["ffmpeg", "-nostdin", "-v", "error", "-protocol_whitelist", "pipe",
             "-i", "pipe:0", "-vn", "-ac", "1", "-ar", str(SAMPLE_RATE),
             "-t", "300.001", "-f", "f32le", "pipe:1"],
            input=data, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=60,
        )
        if result.returncode or not result.stdout or len(result.stdout) % 4:
            raise ValueError("Invalid or unsupported audio")
        audio = np.frombuffer(result.stdout, dtype="<f4").copy()
        if audio.size > MAX_AUDIO_SAMPLES:
            raise OverflowError("At most 300 seconds of audio")
        if not np.isfinite(audio).all():
            raise ValueError("Audio contains non-finite samples")
        duration = audio.size / SAMPLE_RATE
        tail = audio[max(0, audio.size - SAMPLE_RATE):]
        # Compute stats in the decode worker thread to avoid blocking the asyncio event loop.
        if audio.size:
            audio_f64 = audio.astype(np.float64)
            # Avoid BLAS here while other requests may be starting FFmpeg.
            rms = float(np.sqrt(
                np.einsum("i,i->", audio_f64, audio_f64, optimize=False) / audio.size
            ))
            peak = float(np.max(np.abs(audio)))
        else:
            rms = 0.0
            peak = 0.0
        if tail.size:
            tail_f64 = tail.astype(np.float64)
            tail_rms = float(np.sqrt(
                np.einsum("i,i->", tail_f64, tail_f64, optimize=False) / tail.size
            ))
            tail_peak = float(np.max(np.abs(tail)))
        else:
            tail_rms = 0.0
            tail_peak = 0.0
        stats = (audio.size, duration, rms, peak, tail.size / SAMPLE_RATE, tail_rms, tail_peak)
        if audio.size < MIN_AUDIO_SAMPLES:
            audio = np.pad(audio, (0, MIN_AUDIO_SAMPLES - audio.size))
        return audio, stats

    def ensure_aligner():
        nonlocal aligner
        if aligner is None:
            aligner = load_forced_aligner()
        return aligner

    def align_batch(batch):
        if len(batch) == 1:
            job = batch[0]
            results = ensure_aligner().align(audio=(job.audio, SAMPLE_RATE), text=job.text, language=job.language)
        else:
            results = ensure_aligner().align(
                audio=[(job.audio, SAMPLE_RATE) for job in batch],
                text=[job.text for job in batch],
                language=[job.language for job in batch],
            )
        return [[{"text": item.text, "start_time": float(item.start_time),
                  "end_time": float(item.end_time)} for item in result.items] for result in results]

    async def infer_batch(batch):
        return await run_in_worker(align_worker, align_batch, batch)

    batcher = AlignmentBatcher(infer_batch, queue_timeout, capacity, batch_size, wait_ms / 1000, seconds)

    def significant(text):
        return "".join(c for c in unicodedata.normalize("NFKC", text).casefold()
                       if c.isalnum())

    def log_zero_diagnostics(items, audio, duration, outcome, reason, request_id):
        # Local windows are diagnostic only, not a speech/silence classifier.
        limit, radius, threshold = 10, 0.1, 0.01
        zeros = [(i, item) for i, item in enumerate(items)
                 if math.isfinite(item["start_time"]) and item["start_time"] == item["end_time"]]
        logger.info("Alignment zero summary outcome=%s reason=%s items=%d zero_count=%d reported=%d window_radius_seconds=%.3f"
                    " near_silence_abs_threshold=%.3f request_id=%s",
                    outcome, reason or "none", len(items), len(zeros), min(limit, len(zeros)), radius, threshold, request_id)
        for i, item in zeros[:limit]:
            point = item["start_time"]
            previous = items[i - 1] if i else None
            following = items[i + 1] if i + 1 < len(items) else None
            prev_end = previous["end_time"] if previous else None
            next_start = following["start_time"] if following else None
            start, end = max(0.0, point - radius), min(duration, point + radius)
            # Use only the original clip, not padding supplied to the model.
            window = audio[int(start * SAMPLE_RATE):min(int(end * SAMPLE_RATE), round(duration * SAMPLE_RATE))] \
                if 0 <= point <= duration and end > start else audio[:0]
            if window.size and np.isfinite(window).all():
                rms = float(np.sqrt(np.mean(np.square(window.astype(np.float64)))))
                peak = float(np.max(np.abs(window)))
                near_silence = float(np.mean(np.abs(window) < threshold))
                window_status = "available"
            else:
                rms = peak = near_silence = None
                window_status = "unavailable"
            logger.info("Alignment zero index=%d position_seconds=%s previous_start=%s previous_end=%s next_start=%s "
                        "next_end=%s previous_gap=%s next_gap=%s clip_start=0 clip_end=%s window_start=%s window_end=%s "
                        "window_status=%s rms=%s peak=%s near_silence_fraction=%s request_id=%s",
                        i, point, previous["start_time"] if previous else None, prev_end,
                        next_start, following["end_time"] if following else None,
                        point - prev_end if prev_end is not None else None,
                        next_start - point if next_start is not None else None,
                        duration, start if window.size else None, end if window.size else None,
                        window_status, rms, peak, near_silence, request_id)

    def validate_items(items, audio, duration, text, request_id):
        original_items = items
        reason, index = None, None
        if not items:
            reason = "empty_alignment"
        else:
            for i, item in enumerate(items):
                if not isinstance(item["text"], str) or not item["text"].strip():
                    reason, index = "empty_item_text", i
                elif not math.isfinite(item["start_time"]) or not math.isfinite(item["end_time"]):
                    reason, index = "non_finite_timestamp", i
                elif not (0 <= item["start_time"] <= duration
                          and item["start_time"] <= item["end_time"]
                          and item["end_time"] <= duration + MAX_ALIGNMENT_END_OVERSHOOT_SECONDS + 1e-9):
                    reason, index = "invalid_interval", i
                elif i and (items[i - 1]["start_time"] > item["start_time"]
                            or items[i - 1]["end_time"] > item["end_time"]):
                    reason, index = "non_monotonic", i
                if reason:
                    break
        if reason is None and significant(text) != significant("".join(item["text"] for item in items)):
            reason = "text_mismatch"
        if reason is None:
            items = [{**item, "end_time": duration, "approximate": True}
                     if item["end_time"] > duration else dict(item)
                     for item in items]
            # Preserve text order when merging zero-duration units.
            merged = []
            pending = []
            for i, item in enumerate(items):
                if item["start_time"] == item["end_time"]:
                    pending.append((i, item))
                    continue
                if pending:
                    prefix = []
                    prefix_start = None
                    for zero_index, part in pending:
                        point = part["start_time"]
                        if not prefix and merged and merged[-1]["end_time"] == point:
                            merged[-1]["text"] += part["text"]
                            merged[-1]["approximate"] = True
                        elif item["start_time"] == point:
                            prefix.append(part["text"])
                            if prefix_start is None:
                                prefix_start = point
                        elif not merged and point <= item["start_time"]:
                            prefix.append(part["text"])
                            if prefix_start is None:
                                prefix_start = point
                        elif not prefix and merged and merged[-1]["end_time"] < point < item["start_time"]:
                            merged[-1]["end_time"] = point
                            merged[-1]["text"] += part["text"]
                            merged[-1]["approximate"] = True
                        else:
                            reason, index = "invalid_interval", zero_index
                            break
                    if reason:
                        break
                    if prefix:
                        item = {**item, "text": "".join(prefix) + item["text"],
                                "start_time": min(item["start_time"], prefix_start),
                                "approximate": True}
                    pending = []
                merged.append(dict(item))
            if reason is None and pending:
                point = pending[-1][1]["start_time"]
                if merged and merged[-1]["end_time"] <= pending[0][1]["start_time"]:
                    merged[-1]["text"] += "".join(part["text"] for _, part in pending)
                    merged[-1]["end_time"] = max(merged[-1]["end_time"], point)
                    merged[-1]["approximate"] = True
                elif not merged and duration > 0:
                    merged.append({"text": "".join(part["text"] for _, part in pending),
                                   "start_time": 0.0, "end_time": duration,
                                   "approximate": True})
                else:
                    reason, index = "invalid_interval", pending[0][0]
            if reason is None:
                for i, item in enumerate(merged):
                    if not 0 <= item["start_time"] < item["end_time"] <= duration:
                        reason = "invalid_interval"
                        break
                    if i and (merged[i - 1]["start_time"] > item["start_time"]
                              or merged[i - 1]["end_time"] > item["end_time"]):
                        reason = "non_monotonic"
                        break
            if reason is None and significant(text) != significant("".join(item["text"] for item in merged)):
                reason = "text_mismatch"
            if reason is None:
                items = merged
        try:
            log_zero_diagnostics(original_items, audio, duration, "failed" if reason else "ok", reason, request_id)
        except Exception as exc:
            logger.warning("Alignment zero diagnostics unavailable request_id=%s error_type=%s", request_id, type(exc).__name__)
        if reason:
            current = items[index] if index is not None else {}
            previous = items[index - 1] if index is not None and index > 0 else {}
            following = items[index + 1] if index is not None and index + 1 < len(items) else {}
            logger.warning(
                "Alignment validation failed reason=%s index=%s duration_seconds=%.3f items=%d "
                "transcript_chars=%d aligned_chars=%d start=%s end=%s "
                "previous_start=%s previous_end=%s next_start=%s next_end=%s request_id=%s",
                reason, index, duration, len(items), len(significant(text)),
                sum(len(significant(item["text"])) for item in items if isinstance(item.get("text"), str)),
                current.get("start_time"), current.get("end_time"),
                previous.get("start_time"), previous.get("end_time"),
                following.get("start_time"), following.get("end_time"), request_id,
            )
            return None
        return items

    @app.post("/api/transcribe_with_timestamps")
    async def transcribe_with_timestamps(request: Request, http_response: Response):
        return await process_file(request, http_response, alignment_only=False)

    @app.post("/api/align")
    async def align_existing_text(request: Request, http_response: Response):
        return await process_file(request, http_response, alignment_only=True)

    async def process_file(request: Request, http_response: Response, *, alignment_only: bool):
        nonlocal in_flight
        request_id = uuid.uuid4().hex
        http_response.headers["X-Qwen-Request-Id"] = request_id
        started = time.monotonic()
        logger.info("File request started request_id=%s", request_id)
        if in_flight >= max_inflight:
            logger.warning("File request busy request_id=%s in_flight=%d", request_id, in_flight)
            raise HTTPException(429, "Too many file transcriptions in progress",
                                headers={"X-Qwen-Request-Id": request_id})
        in_flight += 1
        form = None
        upload_s = decode_s = asr_s = align_s = 0.0
        asr_queue_s = align_queue_s = gather_s = post_s = 0.0
        actual_batch = 0
        try:
            def finish(status, payload):
                logger.info("File request result request_id=%s timestamp_status=%s duration_seconds=%.3f "
                            "elapsed_seconds=%.3f upload_seconds=%.3f decode_seconds=%.3f "
                            "asr_seconds=%.3f align_seconds=%.3f transcript_chars=%d "
                            "asr_queue_seconds=%.4f align_queue_seconds=%.4f align_batch_wait_seconds=%.4f "
                            "align_batch_size=%d postprocess_seconds=%.4f in_flight=%d",
                            request_id, status, duration, time.monotonic() - started,
                            upload_s, decode_s, asr_s, align_s, len(text),
                            asr_queue_s, align_queue_s, gather_s, actual_batch, post_s, in_flight)
                return {**payload, "timestamp_status": status}

            t_upload = time.monotonic()
            form = await read_form(request)
            upload = form.get("file")
            if not isinstance(upload, UploadFile):
                raise HTTPException(400, "A file upload is required")
            try:
                context = normalize_context(form.get("context"))
            except ValueError as exc:
                raise HTTPException(400, str(exc)) from None
            language = form.get("language")
            if language is not None and not isinstance(language, str):
                raise HTTPException(400, "Unsupported alignment language")
            key = (language or "").strip().casefold()
            language = LANGUAGES.get(key) if key not in ("", "auto") else None
            if key not in ("", "auto") and language is None:
                raise HTTPException(400, "Unsupported alignment language")
            supplied_text = form.get("text")
            if alignment_only:
                if not isinstance(supplied_text, str) or not supplied_text.strip() or len(supplied_text) > 65536:
                    raise HTTPException(400, "Alignment requires nonempty text of at most 65536 characters")
                if language is None:
                    raise HTTPException(400, "Alignment requires an explicit supported language")
            data = await upload.read(MAX_UPLOAD_BYTES + 1)
            if len(data) > MAX_UPLOAD_BYTES:
                raise HTTPException(413, "File exceeds upload limit")
            await form.close()
            form = None
            upload_s = time.monotonic() - t_upload

            t_decode = time.monotonic()
            try:
                audio, (orig_samples, duration, rms, peak, tail_window_s, tail_rms, tail_peak) = (
                    await run_in_worker(decode_worker, decode_with_stats, data)
                )
            except OverflowError as exc:
                raise HTTPException(413, str(exc)) from None
            except (ValueError, subprocess.TimeoutExpired):
                raise HTTPException(400, "Invalid audio or decoding timed out") from None
            except OSError:
                raise HTTPException(503, "Audio decoder unavailable") from None
            decode_s = time.monotonic() - t_decode

            logger.info("File audio request_id=%s upload_bytes=%d samples=%d sample_rate=%d duration_seconds=%.3f "
                        "rms=%.6f peak=%.6f tail_window_seconds=%.3f tail_rms=%.6f tail_peak=%.6f",
                        request_id, len(data), orig_samples, SAMPLE_RATE, duration, rms,
                        peak, tail_window_s, tail_rms, tail_peak)
            del data
            try:
                if alignment_only:
                    text, detected = supplied_text, language
                else:
                    async with acquire_gate(asr_gate, "asr", request_id) as asr_queue_s:
                        t_asr = time.monotonic()
                        result = await run_in_worker(
                            asr_worker, request.app.state.qwen_file_asr.transcribe,
                            audio=(audio, SAMPLE_RATE), context=context, language=language,
                        )
                        asr_s = time.monotonic() - t_asr
                    transcription = result[0]
                    text, detected = transcription.text or "", transcription.language or ""
            except HTTPException:
                raise
            except TimeoutError:
                raise HTTPException(504, "File ASR inference timed out") from None
            except Exception as exc:
                logger.error("File transcription failed request_id=%s error_type=%s",
                             request_id, type(exc).__name__)
                raise HTTPException(500, "File transcription failed") from None
            response = {"text": text, "language": detected, "timestamps": []}
            canonical = LANGUAGES.get(detected.strip().casefold())
            source = "detected" if canonical else "unsupported"
            if text.strip() and canonical is None and policy == "zh-en":
                parts = {LANGUAGES.get(part.strip().casefold()) for part in detected.split(",")}
                if parts == {"Chinese", "English"}:
                    canonical = "Chinese"
                    source = "mixed_zh_en"
                elif not detected.strip():
                    letters = [c for c in text if c.isalpha()]
                    chinese = sum(bool(CJK_CHAR_RE.match(c)) for c in letters)
                    canonical = "Chinese" if chinese * 2 > len(letters) else "English"
                    source = "text_heuristic"
            detected_safe = LANGUAGES.get(detected.strip().casefold()) or ("missing" if not detected.strip() else "unknown")
            mismatch = ("not_requested" if language is None else
                        "unknown" if detected_safe in ("missing", "unknown") else
                        str(language != detected_safe))
            # Only allowlisted language labels and fixed source/policy values enter logs.
            logger.info("ASR language detected=%s missing=%s requested=%s alignment=%s policy=%s source=%s mismatch=%s request_id=%s",
                        detected_safe, not bool(detected.strip()), language or "auto", (canonical or "none") if text.strip() else "none",
                        policy, source if text.strip() else "empty_text", mismatch, request_id)
            if not text.strip():
                return finish("empty", response)
            if canonical is None:
                return finish("unsupported_language", response)
            try:
                queued = time.monotonic()
                if preload is not None and not preload.done():
                    done, _ = await asyncio.wait({preload}, timeout=queue_timeout)
                    if not done:
                        raise HTTPException(429, "Alignment preload wait timed out")
                job = AlignmentJob(audio, text, canonical, request_id, asyncio.get_running_loop().create_future(), queued)
                try:
                    items = await batcher.submit(job)
                finally:
                    align_queue_s = job.queue_s
                    gather_s = job.gather_s
                    actual_batch = job.batch_size
                    align_s = time.monotonic() - queued - align_queue_s - gather_s
                t_post = time.monotonic()
                items = await run_in_worker(decode_worker, validate_items, items, audio, duration, text, request_id)
                post_s = time.monotonic() - t_post
                if items is None:
                    return finish("alignment_failed", response)
                return finish("ok", {**response, "timestamps": items})
            except HTTPException:
                raise
            except Exception as exc:
                logger.error("Forced alignment failed request_id=%s error_type=%s",
                             request_id, type(exc).__name__)
                return finish("alignment_failed", response)
        except HTTPException as exc:
            exc.headers = {**(exc.headers or {}), "X-Qwen-Request-Id": request_id}
            logger.warning("File request rejected request_id=%s status_code=%d elapsed_seconds=%.3f",
                           request_id, exc.status_code, time.monotonic() - started)
            raise
        finally:
            in_flight -= 1
            if form is not None:
                await form.close()

    original_lifespan = app.router.lifespan_context

    async def preload_aligner():
        try:
            await run_in_worker(align_worker, ensure_aligner)
            logger.info("Forced aligner ready device=%s physical_gpu=5",
                        os.environ.get("QWEN_ALIGNER_DEVICE", "cuda:1"))
        except Exception as exc:
            # Preserve native/streaming availability; a file request can retry.
            logger.error("Forced aligner preload failed error_type=%s; existing APIs remain available",
                         type(exc).__name__)

    @asynccontextmanager
    async def lifespan(application):
        nonlocal aligner, preload
        try:
            # Load only after vLLM startup, on the same worker used for alignment.
            async with original_lifespan(application) as state:
                preload = asyncio.create_task(preload_aligner())
                done, _ = await asyncio.wait({preload}, timeout=ALIGNER_PRELOAD_TIMEOUT_SECONDS)
                if not done:
                    # Do not cancel a CUDA model load or launch a duplicate one.
                    logger.warning("Forced aligner still loading in background; existing APIs remain available")
                yield state
        finally:
            try:
                await batcher.close()
                if preload is not None:
                    await asyncio.shield(preload)
            finally:
                decode_worker.shutdown(wait=True, cancel_futures=True)
                asr_worker.shutdown(wait=True, cancel_futures=True)
                align_worker.shutdown(wait=True, cancel_futures=True)
                aligner = None

    app.router.lifespan_context = lifespan


def add_stream_routes(app: Any) -> None:
    import numpy as np
    from fastapi import Body, HTTPException, Request
    from fastapi.responses import HTMLResponse
    from pydantic import BaseModel, Field

    class StartRequest(BaseModel):
        context: str | None = Field(default=None, max_length=MAX_CONTEXT_CHARS, strict=True)

    sessions: dict[str, Session] = {}
    worker = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    logger = logging.getLogger("qwen.unified")

    def prune() -> None:
        now = time.monotonic()
        for session_id, session in list(sessions.items()):
            if not session.lock.locked() and now - session.last_seen > 600:
                sessions.pop(session_id, None)

    def lookup(session_id: str) -> Session:
        prune()
        session = sessions.get(session_id)
        if session is None:
            raise HTTPException(400, "invalid session_id")
        return session

    def snapshot(session: Session) -> dict:
        return {
            "language": session.state.language or "",
            "text": session.state.text or "",
        }

    async def run_sdk(function: Any, *args: Any) -> None:
        job = asyncio.get_running_loop().run_in_executor(worker, function, *args)
        try:
            await asyncio.shield(job)
        except asyncio.CancelledError:
            try:
                await asyncio.shield(job)
            except Exception:
                logger.exception("Cancelled stream operation failed")
            raise

    @app.get("/", response_class=HTMLResponse)
    async def index():
        from qwen_asr.cli.demo_streaming import INDEX_HTML
        return INDEX_HTML

    @app.get("/api/health")
    async def stream_health(request: Request):
        await request.app.state.engine_client.check_health()
        prune()
        return {
            "status": "ok", "streaming": True, "shared_engine": True,
            "sample_rate": 16000, "channels": 1,
            "formats": ["float32", "pcm_s16le"], "sessions": len(sessions),
            "revision": SERVICE_REVISION, "optional_context": True, "file_prompt": True,
        }

    @app.post("/api/start")
    async def start(request: Request, body: StartRequest | None = Body(default=None)):
        prune()
        if len(sessions) >= 8:
            raise HTTPException(429, "Too many streaming sessions")
        state = request.app.state.qwen_asr.init_streaming_state(
            context=normalize_context(body.context if body else None),
            unfixed_chunk_num=2, unfixed_token_num=5, chunk_size_sec=2.0
        )
        session_id = uuid.uuid4().hex
        sessions[session_id] = Session(state)
        return {"session_id": session_id}

    @app.post("/api/chunk")
    async def chunk(
        request: Request, session_id: str = "", format: str = "float32",
        sample_rate: int = 16000, channels: int = 1,
    ):
        if sample_rate != 16000 or channels != 1:
            raise HTTPException(400, "Expect 16000 Hz mono audio")
        if format not in ("float32", "pcm_s16le"):
            raise HTTPException(400, "format must be float32 or pcm_s16le")
        if request.headers.get("content-type", "").split(";", 1)[0].strip() != "application/octet-stream":
            raise HTTPException(400, "Expect application/octet-stream")
        session = lookup(session_id)
        item_size = 2 if format == "pcm_s16le" else 4
        body = bytearray()
        async for part in request.stream():
            body.extend(part)
            if len(body) > 16000 * 5 * item_size:
                raise HTTPException(413, "At most 5 seconds per audio chunk")
        if len(body) % item_size:
            raise HTTPException(400, "Audio byte length does not match format")
        dtype = "<i2" if format == "pcm_s16le" else "<f4"
        audio = np.frombuffer(body, dtype=dtype).astype(np.float32)
        if format == "pcm_s16le":
            audio /= 32768.0
        if not np.isfinite(audio).all() or np.any(np.abs(audio) > 1):
            raise HTTPException(400, "Expect finite normalized audio in [-1, 1]")
        async with session.lock:
            if sessions.get(session_id) is not session:
                raise HTTPException(400, "invalid session_id")
            if session.samples + audio.size > 16000 * 300:
                raise HTTPException(413, "At most 300 seconds per session")
            session.last_seen = time.monotonic()
            try:
                await run_sdk(request.app.state.qwen_asr.streaming_transcribe, audio, session.state)
            except Exception:
                sessions.pop(session_id, None)
                logger.exception("Streaming chunk failed")
                raise HTTPException(500, "Streaming inference failed; create a new session") from None
            session.samples += audio.size
            session.last_seen = time.monotonic()
            return snapshot(session)

    @app.post("/api/finish")
    async def finish(request: Request, session_id: str = ""):
        session = lookup(session_id)
        async with session.lock:
            if sessions.get(session_id) is not session:
                raise HTTPException(400, "invalid session_id")
            try:
                total_samples = session.state.audio_accum.size + session.state.buffer.size
                if total_samples:
                    if total_samples < MIN_AUDIO_SAMPLES:
                        session.state.buffer = np.pad(
                            session.state.buffer, (0, MIN_AUDIO_SAMPLES - total_samples)
                        )
                    await run_sdk(request.app.state.qwen_asr.finish_streaming_transcribe, session.state)
                return snapshot(session)
            except Exception:
                logger.exception("Streaming finish failed")
                raise HTTPException(500, "Streaming finish failed") from None
            finally:
                sessions.pop(session_id, None)

    original_lifespan = app.router.lifespan_context
    from contextlib import asynccontextmanager

    @asynccontextmanager
    async def lifespan(application):
        try:
            async with original_lifespan(application) as state:
                yield state
        finally:
            sessions.clear()
            worker.shutdown(wait=True, cancel_futures=True)

    app.router.lifespan_context = lifespan


def main() -> None:
    # Configure OpenBLAS before dependencies load it.
    os.environ["OPENBLAS_NUM_THREADS"] = "1"

    os.environ.pop("PYTHONPATH", None)
    configure_gpu_devices()
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

    import vllm
    import uvloop
    from qwen_asr import Qwen3ASRModel
    from qwen_asr.core.transformers_backend import Qwen3ASRProcessor
    from vllm import ModelRegistry, SamplingParams
    from vllm.entrypoints.openai import api_server
    from vllm.entrypoints.utils import cli_env_setup
    from vllm.utils.argparse_utils import FlexibleArgumentParser

    if vllm.__version__ != "0.18.0":
        raise RuntimeError("This integration requires vllm==0.18.0")
    ModelRegistry.register_model(
        "Qwen3ASRForConditionalGeneration",
        "vllm.model_executor.models.qwen3_asr:Qwen3ASRForConditionalGeneration",
    )
    from vllm.model_executor.models.qwen3_asr import (
        Qwen3ASRForConditionalGeneration as NativeQwen3ASR,
        cached_tokenizer_from_config,
    )

    enable_file_context(NativeQwen3ASR, cached_tokenizer_from_config)
    original_build = api_server.build_app
    original_init = api_server.init_app_state

    def build_app(args, supported_tasks=None):
        app = original_build(args, supported_tasks)
        add_stream_routes(app)
        add_timestamp_routes(app)
        return app

    async def init_app_state(engine_client,
                             state,
                             args,
                             supported_tasks=None):
        await original_init(engine_client, state, args, supported_tasks)
        native_service = state.openai_serving_transcription
        if native_service is None or native_service.model_cls is not NativeQwen3ASR:
            raise RuntimeError("Native transcription service did not load the context-enabled model class")
        processor = Qwen3ASRProcessor.from_pretrained(args.model, fix_mistral_regex=True)
        state.qwen_asr = Qwen3ASRModel(
            backend="vllm",
            model=SharedEngine(engine_client, asyncio.get_running_loop()),
            processor=processor,
            sampling_params=SamplingParams(temperature=0.0, max_tokens=32),
            max_inference_batch_size=1,
        )
        file_asr_max_batch = max(1, int(os.environ.get("QWEN_FILE_ASR_MAX_BATCH_SIZE", "8")))
        state.qwen_file_asr = Qwen3ASRModel(
            backend="vllm",
            model=SharedEngine(engine_client, asyncio.get_running_loop()),
            processor=processor,
            sampling_params=SamplingParams(temperature=0.0, max_tokens=1024),
            max_inference_batch_size=file_asr_max_batch,
        )
        logging.getLogger("qwen.unified").info(
            "Streaming SDK shares the native API engine; no second model loaded (file_asr_max_batch=%d)",
            file_asr_max_batch,
        )

    api_server.build_app = build_app
    api_server.init_app_state = init_app_state
    cli_env_setup()
    parser = api_server.make_arg_parser(FlexibleArgumentParser())
    args = parser.parse_args([
        "--model", "/data/model/asr/qwen3asr/model",
        "--host", "0.0.0.0", "--port", "9098",
        "--served-model-name", "qwen3-asr", "--dtype", "float16",
        "--tensor-parallel-size", "1", "--gpu-memory-utilization", "0.8",
        "--max-model-len", "32768", "--limit-mm-per-prompt", '{"audio":1}',
        "--enforce-eager",
    ] + sys.argv[1:])
    if args.tensor_parallel_size != 1 or getattr(args, "pipeline_parallel_size", 1) != 1 or getattr(args, "data_parallel_size", 1) != 1:
        raise ValueError("Unified service requires single-GPU ASR; GPU 5 is reserved for forced alignment")
    api_server.validate_parsed_serve_args(args)
    uvloop.run(api_server.run_server(args))


if __name__ == "__main__":
    main()
