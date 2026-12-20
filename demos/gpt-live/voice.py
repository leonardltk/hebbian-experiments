"""Local PCM bridge. Only the server sends credentials and executes tools."""

import asyncio, base64, json, sys
from pathlib import Path
from contextlib import suppress

ROOT = Path(__file__).resolve().parents[3]
# Use the sibling simulator's locked websocket package if absent in hackathon.
if not __import__("importlib.util").util.find_spec("websockets"):
    sys.path.append(str(ROOT / "rua/.venv/lib/python3.14/site-packages"))
from websockets.asyncio.client import connect
from websockets.asyncio.server import serve
from websockets.exceptions import ConnectionClosed

MODEL = "gpt-realtime-2.1"
import intent

import sweep

SWEEP = "--sweep" in sys.argv
PROMPT = (
    (sweep.PROMPT if SWEEP else intent.PROMPT)
    + """ Speak briefly. Announce a clear request aloud before acting. Use status for progress while moving. Use stop immediately to halt. Don't start another plan until the user asks."""
)


def config(tool):
    tools = [{k: v for k, v in tool.items() if k != "strict"}]
    for name, desc in [
        ("status", "Read current live motion and joint measurements"),
        ("stop", "Cancel current action immediately and hold"),
    ]:
        tools.append(
            dict(
                type="function",
                name=name,
                description=desc,
                parameters=dict(type="object", properties={}),
            )
        )
    return dict(
        type="realtime",
        instructions=PROMPT,
        tools=tools,
        audio=dict(
            input=dict(
                noise_reduction=dict(type="near_field"),
                transcription=dict(
                    model="gpt-4o-mini-transcribe",
                    prompt=(
                        "Pan, gripper, pill, teal cup, A to B, release, drop."
                        if SWEEP
                        else "Robot arm, gripper, pill, purple cap, cup, elbow, wrist, pan, bend."
                    ),
                ),
                turn_detection=dict(
                    type="server_vad",
                    threshold=0.78,
                    prefix_padding_ms=350,
                    silence_duration_ms=700,
                    interrupt_response=False,
                    create_response=False,
                ),
            )
        ),
    )


def speech(text):
    text = (text or "").strip()
    return text if any(c.isalnum() for c in text) else ""


async def bridge(browser, app):
    async def notice(text):
        await browser.send(json.dumps(dict(status=text)))

    try:
        async with connect(
            "wss://api.openai.com/v1/realtime?model=" + MODEL,
            additional_headers={"Authorization": "Bearer " + app.ai.api_key},
            proxy=None,
            open_timeout=12,
        ) as ws:

            async def send(kind, **args):
                await ws.send(json.dumps(dict(type=kind, **args)))

            await send("session.update", session=config(app.TOOL))
            pending = set()
            transcribing = set()
            speaking = responding = follow = False
            calls = 0
            planned = False

            async def respond():
                nonlocal responding, follow
                if follow and not responding and not speaking and not transcribing:
                    responding = True
                    follow = False
                    await send(
                        "response.create",
                        response=dict(
                            instructions=PROMPT
                            + " Current world: "
                            + json.dumps(app.world())
                        ),
                    )

            async def tool(item):
                nonlocal follow
                try:
                    args = json.loads(item["arguments"])
                    result = await app.voice_action(item["name"], args)
                except (TypeError, ValueError, KeyError):
                    result = dict(error="Invalid action or parameters")
                except Exception:
                    result = dict(error="Outcome unknown. Check simulator.")
                await send(
                    "conversation.item.create",
                    item=dict(
                        type="function_call_output",
                        call_id=item["call_id"],
                        output=json.dumps(result),
                    ),
                )
                # A spoken stop has its own tool result. Avoid speaking twice for
                # the cancelled move and the stop that cancelled it.
                if result.get("cancelled"):
                    return
                follow = True
                await respond()

            async def receive():
                nonlocal speaking, responding, follow, calls, planned
                async for raw in ws:
                    event = json.loads(raw)
                    kind = event["type"]
                    if kind == "session.updated":
                        await notice("Listening")
                    elif kind == "error":
                        code = event["error"].get("code")
                        if code in (
                            "conversation_already_has_active_response",
                            "response_cancel_not_active",
                        ):
                            continue
                        await notice("Voice error · " + str(code))
                        return
                    elif kind == "input_audio_buffer.speech_started":
                        speaking = True
                        await notice("Hearing you")
                    elif kind == "input_audio_buffer.speech_stopped":
                        speaking = False
                        transcribing.add(event["item_id"])
                        await notice("Checking speech")
                    elif kind == "response.created":
                        responding = True
                    elif kind == "response.output_audio.delta":
                        await browser.send(base64.b64decode(event["delta"]))
                    elif kind == "response.output_audio_transcript.done":
                        app.say("arm", event["transcript"])
                    elif kind in {
                        "conversation.item.input_audio_transcription.completed",
                        "conversation.item.input_audio_transcription.failed",
                    }:
                        # Noise can trigger VAD. It must not cancel speech or start a turn.
                        item_id = event["item_id"]
                        transcribing.discard(item_id)
                        text = speech(event.get("transcript"))
                        if not text:
                            await send("conversation.item.delete", item_id=item_id)
                            if not speaking:
                                await notice("Listening")
                        else:
                            calls = 0
                            planned = False
                            app.say("you", text)
                            await notice("Thinking")
                            if responding:
                                await send("response.cancel")
                            follow = True
                        await respond()
                    elif kind == "response.done":
                        responding = False
                        r = event["response"]
                        if r["status"] == "failed":
                            await notice("Voice response failed")
                            return
                        await notice("Hearing you" if speaking else "Listening")
                        if r["status"] == "completed":
                            for item in r["output"]:
                                if item["type"] != "function_call":
                                    continue
                                calls += 1
                                if calls > 6 and item["name"] != "stop":
                                    await notice("Voice action limit reached")
                                    return
                                if item["name"] == "simulate":
                                    if planned:
                                        await notice("Voice plan already processed")
                                        return
                                    planned = True
                                job = asyncio.create_task(tool(item))
                                pending.add(job)
                                job.add_done_callback(pending.discard)
                        await respond()

            async def microphone():
                async for data in browser:
                    if not isinstance(data, bytes) or len(data) % 2:
                        return
                    await send(
                        "input_audio_buffer.append",
                        audio=base64.b64encode(data).decode(),
                    )

            streams = [asyncio.create_task(f()) for f in (receive, microphone)]
            try:
                done, _ = await asyncio.wait(
                    streams, return_when=asyncio.FIRST_COMPLETED
                )
                for f in done:
                    f.result()
            finally:
                jobs = [*streams, *pending]
                for f in jobs:
                    f.cancel()
                await asyncio.gather(*jobs, return_exceptions=True)
    except ConnectionClosed:
        pass
    except Exception:
        with suppress(ConnectionClosed):
            await notice("Voice connection failed")


def listener(app):
    lock = asyncio.Lock()

    async def handle(browser):
        if (
            lock.locked()
            or browser.request.path != "/voice"
            or browser.request.headers.get("Host") != "127.0.0.1:18894"
        ):
            await browser.close(1008, "Voice unavailable")
            return
        async with lock:
            await bridge(browser, app)

    return serve(
        handle,
        "127.0.0.1",
        18894,
        origins=["http://" + app.HOST],
        max_size=16384,
        compression=None,
    )
