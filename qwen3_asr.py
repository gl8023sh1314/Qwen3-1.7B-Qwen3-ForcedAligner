import asyncio
import concurrent.futures
import logging
import math
import os
import sys
import time
import uuid
from dataclasses import dataclass, field
from typing import Any


MIN_AUDIO_SAMPLES = 400
MAX_CONTEXT_CHARS = 4096
SERVICE_REVISION = "2026-11-17.1"
ALIGN_SAMPLE_RATE = 16000
MAX_ALIGN_BYTES = 60 * ALIGN_SAMPLE_RATE * 4
MAX_ALIGN_TEXT_CHARS = 16384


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

    async def collect(self, prompts: list, sampling_params: Any) -> list:
        results = []
        for prompt in prompts:
            result = None
            async for output in self.engine.generate(
                prompt=prompt,
                sampling_params=sampling_params,
                request_id="qwen-stream-" + uuid.uuid4().hex,
            ):
                result = output
            if result is None or not result.finished or not result.outputs:
                raise RuntimeError("Engine did not return a completed result")
            results.append(result)
        return results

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


def add_alignment_route(app: Any) -> None:
    import numpy as np
    from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile
    from fastapi.routing import APIRoute
    from starlette.concurrency import run_in_threadpool

    logger = logging.getLogger("qwen.unified")
    busy = False
    inference: asyncio.Task | None = None

    class AlignmentRoute(APIRoute):
        def get_route_handler(self):
            handle = super().get_route_handler()

            async def bounded(request: Request):
                nonlocal busy
                if getattr(request.app.state, "qwen_aligner", None) is None:
                    raise HTTPException(503, "Alignment model unavailable")
                if busy or (inference is not None and not inference.done()):
                    raise HTTPException(503, "Alignment model busy", headers={"Retry-After": "1"})
                busy = True
                try:
                    body = bytearray()
                    async for chunk in request.stream():
                        if len(body) + len(chunk) > MAX_ALIGN_BYTES + 128 * 1024:
                            raise HTTPException(413, "Alignment request too large")
                        body.extend(chunk)

                    async def receive():
                        return {"type": "http.request", "body": bytes(body), "more_body": False}

                    return await handle(Request(request.scope, receive=receive))
                finally:
                    busy = False

            return bounded

    router = APIRouter(route_class=AlignmentRoute)

    def infer(aligner, samples, text, language):
        try:
            result, = aligner.align(audio=(samples, ALIGN_SAMPLE_RATE), text=text, language=language)
            return result
        except Exception:
            logger.exception("Single-segment forced alignment failed")
            return None

    @router.post("/v1/audio/alignments")
    async def align_file(
        request: Request,
        audio: UploadFile = File(...),
        text: str = Form(..., max_length=MAX_ALIGN_TEXT_CHARS),
        language: str = Form(..., max_length=64),
    ):
        nonlocal inference
        if not text.strip() or not language.strip():
            raise HTTPException(400, "Text and language must not be blank")

        pcm = await audio.read(MAX_ALIGN_BYTES + 1)
        if len(pcm) > MAX_ALIGN_BYTES:
            raise HTTPException(413, "Alignment input exceeds 60 seconds")
        if not pcm or len(pcm) % 4:
            raise HTTPException(400, "Expect 16 kHz mono float32 little-endian PCM")
        samples = np.frombuffer(pcm, dtype="<f4").astype(np.float32, copy=True)
        if not np.isfinite(samples).all() or np.abs(samples).max() > 1:
            raise HTTPException(400, "PCM samples must be finite and within [-1, 1]")

        aligner = request.app.state.qwen_aligner
        supported = request.app.state.qwen_alignment_languages
        language = language.strip().casefold()
        if supported and language not in supported:
            raise HTTPException(422, "Unsupported alignment language")
        language = supported.get(language, language.capitalize())

        duration = samples.size / ALIGN_SAMPLE_RATE
        if samples.size < ALIGN_SAMPLE_RATE // 2:
            samples = np.pad(samples, (0, ALIGN_SAMPLE_RATE // 2 - samples.size))

        inference = asyncio.create_task(run_in_threadpool(infer, aligner, samples, text, language))
        result = await asyncio.shield(inference)
        if result is None:
            raise HTTPException(503, "Alignment failed")

        items = []
        previous_end = 0.0
        for item in result.items:
            start, end = float(item.start_time), float(item.end_time)
            valid = math.isfinite(start) and math.isfinite(end) and previous_end <= start < end <= duration
            if valid:
                previous_end = end
            items.append({
                "text": item.text,
                "start_time": start if valid else None,
                "end_time": end if valid else None,
            })

        return {
            "text": text,
            "duration": duration,
            "status": "valid_spans" if items and all(item["start_time"] is not None for item in items) else "partial_alignment",
            "timing_source": "forced_aligner",
            "items": items,
        }

    app.include_router(router)


def main() -> None:
    aligner_path = os.environ.get("QWEN3_ALIGNER_MODEL", "/data/model/asr/Qwen3-ForcedAligner-0.6B")
    os.environ.pop("PYTHONPATH", None)
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = "4,5" if aligner_path else "4"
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
        if aligner_path:
            add_alignment_route(app)
        return app

    async def init_app_state(engine_client, state, args, supported_tasks=None):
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
        logging.getLogger("qwen.unified").info("Streaming SDK shares the native API engine; no second model loaded")
        if aligner_path:
            try:
                from qwen_asr import Qwen3ForcedAligner

                aligner = Qwen3ForcedAligner.from_pretrained(aligner_path, device_map="cuda:1")
                state.qwen_alignment_languages = {
                    name.casefold(): name for name in (aligner.get_supported_languages() or [])
                }
                state.qwen_aligner = aligner
            except Exception:
                logging.getLogger("qwen.unified").exception("Optional alignment model unavailable")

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
    api_server.validate_parsed_serve_args(args)
    uvloop.run(api_server.run_server(args))


if __name__ == "__main__":
    main()
