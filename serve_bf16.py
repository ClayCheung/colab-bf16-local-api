"""Run with colab exec in the same kernel as the model loader."""

import hmac
import os
import re
import socket
import threading
import time
import uuid
from contextlib import aclosing, asynccontextmanager
from copy import deepcopy
from pathlib import Path

import torch
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse
from transformers.cli.serving.chat_completion import ChatCompletionHandler
from transformers.cli.serving.model_manager import ModelManager, TimedModel
from transformers.cli.serving.response import ResponseHandler
from transformers.cli.serving.utils import GenerationState, get_response_template


def configure_turn_boundaries(loaded_model, loaded_tokenizer):
    # The pinned checkpoint declares only endoftext as EOS. ChatML also delimits turns.
    markers = ["<|endoftext|>", "<|im_end|>", "<|im_start|>"]
    loaded_model.generation_config.eos_token_id = loaded_tokenizer.convert_tokens_to_ids(markers)
    # Transformers parses the raw token stream for reasoning and tools. Consume the
    # boundary here as well so the final token stays out of streamed and JSON replies.
    template = deepcopy(get_response_template(loaded_tokenizer, loaded_model))
    fields = template["fields"]
    fields["content"]["close_pattern"] = r"\s*(?:" + "|".join(map(re.escape, markers)) + ")"
    fields["reasoning_content"]["close"] = ["</think>", *markers]
    loaded_tokenizer.response_template = template


def start_bf16_api(loaded_model, loaded_tokenizer):
    repo = "xtools-at/DeepSeek-V4-Pro-Qwen3.5-9B-UNCENSORED-heretic"
    revision = "fbccdc6adf70a1981e8f40e91a8370e428e4f998"
    snapshot = Path(loaded_model.name_or_path)
    if len(snapshot.parents) < 2 or snapshot.name != revision or snapshot.parents[1].name != "models--" + repo.replace("/", "--"):
        raise RuntimeError("Run load_bf16.py for the pinned checkpoint first.")
    if "colab_smoke_model_id" in globals() and colab_smoke_model_id != id(loaded_model):
        raise RuntimeError("The loader did not finish its smoke tests for this model. Inspect the load output.")
    precision = os.environ.get("MODEL_PRECISION", "bf16")
    if "check_loaded_precision" in globals():
        check_loaded_precision(loaded_model, precision)
    else:
        # A BF16 notebook loaded before this version already holds the model and tokenizer.
        parameters = list(loaded_model.parameters())
        if (precision != "bf16" or sum(p.numel() for p in parameters) != 9_409_813_744
                or any(p.dtype != torch.bfloat16 or p.device != torch.device("cuda:0") for p in parameters)):
            raise RuntimeError("Run the loader for the requested precision before starting the API.")

    # Full Claude Code prompts include tool schemas. Bound prefill activations on the 22 GiB L4.
    loaded_model.generation_config.prefill_chunk_size = 512
    configure_turn_boundaries(loaded_model, loaded_tokenizer)

    key_file = Path(os.environ["COLAB_REMOTE_KEY_FILE"])
    key_file.chmod(0o600)
    key = key_file.read_bytes().strip()
    if not key:
        raise RuntimeError("Missing API key.")
    manager = ModelManager(model_timeout=-1)
    manager.force_model = repo
    manager.loaded_models[manager.process_model_name(repo)] = TimedModel(
        loaded_model, timeout_seconds=-1, processor=loaded_tokenizer
    )
    generation = GenerationState()
    template = {"enable_thinking": False}
    chat = ChatCompletionHandler(manager, generation, chat_template_kwargs=template)
    responses = ResponseHandler(manager, generation, chat_template_kwargs=template)
    created = int(time.time())

    @asynccontextmanager
    async def lifespan(app):
        yield
        generation.shutdown()
        manager.shutdown()

    app = FastAPI(lifespan=lifespan)

    def authorize(request):
        if not hmac.compare_digest(request.headers.get("authorization", "").encode(), b"Bearer " + key):
            raise HTTPException(401, "Invalid API key", headers={"WWW-Authenticate": "Bearer"})

    @app.get("/v1/models")
    async def models(request: Request):
        authorize(request)
        return {"object": "list", "data": [
            {"id": repo, "object": "model", "created": created, "owned_by": "xtools-at"}
        ]}

    @app.post("/v1/chat/completions")
    async def complete(request: Request, body: dict):
        authorize(request)
        if "max_completion_tokens" in body:
            body["max_tokens"] = body.pop("max_completion_tokens")
        result = await chat.handle_request(body, uuid.uuid4().hex)
        if not isinstance(result, StreamingResponse):
            return result

        async def chat_events():
            # Transformers 5.22.1 emits the finish_reason chunk, then closes the stream.
            async with aclosing(result.body_iterator) as events:
                async for event in events:
                    yield event
            yield "data: [DONE]\n\n"

        return StreamingResponse(chat_events(), media_type="text/event-stream")

    @app.post("/v1/responses")
    async def respond(request: Request, body: dict):
        authorize(request)
        body.pop("client_metadata", None)  # Codex CLI transport metadata.
        body.setdefault("stream", False)
        return await responses.handle_request(body, uuid.uuid4().hex)

    @app.post("/v1/responses/input_tokens")
    async def input_tokens(request: Request, body: dict):
        authorize(request)
        if body.get("model", repo) != repo or "input" not in body:
            raise HTTPException(400, "Expected the served model and an input.")
        messages = responses._normalize_input(body)
        modality = manager.get_model_modality(loaded_model, processor=loaded_tokenizer)
        conversation = responses.get_processor_inputs_from_messages(messages, modality)
        encoded = loaded_tokenizer.apply_chat_template(
            conversation, tools=responses._normalize_tools(body.get("tools")),
            tokenize=True, return_dict=True, return_tensors="pt",
            add_generation_prompt=True, **template,
        )
        return {"object": "response.input_tokens", "input_tokens": encoded["input_ids"].shape[-1]}

    listener = socket.create_server(("127.0.0.1", int(os.environ.get("BF16_PORT", "8090"))))
    server = uvicorn.Server(uvicorn.Config(app, log_level="warning", access_log=False))
    thread = threading.Thread(target=server.run, kwargs={"sockets": [listener]}, daemon=True)
    thread.start()
    for _ in range(100):
        if server.started:
            return server, thread
        if not thread.is_alive():
            break
        time.sleep(0.05)
    server.should_exit = True
    listener.close()
    raise RuntimeError("The inference server did not start.")


if (("bf16_api_thread" in globals() and bf16_api_thread.is_alive())
        or (globals().get("gguf_process") is not None and gguf_process.poll() is None)):
    raise RuntimeError("This kernel already has a running API. Reuse its key and port.")
bf16_api_server, bf16_api_thread = start_bf16_api(model, tokenizer)
bf16_api_owner = (os.environ["COLAB_REMOTE_KEY_FILE"], os.environ.get("BF16_PORT", "8090"))
print("API ready on the Colab loopback interface. Precision:", os.environ.get("MODEL_PRECISION", "bf16"))
