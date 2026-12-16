import asyncio
import json
import base64
from pathlib import Path
from dotenv import load_dotenv
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.adk.agents.live_request_queue import LiveRequestQueue
from google.adk.agents.run_config import RunConfig, StreamingMode
from google.genai import types
from backend.agent import dor_agent

load_dotenv()

app = FastAPI(title="Dør - Assistente Multimodal Acessível")
session_service = InMemorySessionService()
APP_NAME = "dor_challenge2"
CLIENT_DIR = Path(__file__).resolve().parent.parent / "client"

@app.get("/")
async def serve_ui():
    return FileResponse(CLIENT_DIR / "index.html")

@app.websocket("/ws/{user_id}")
async def websocket_endpoint(websocket: WebSocket, user_id: str):
    await websocket.accept()

    session = await session_service.create_session(app_name=APP_NAME, user_id=user_id)
    runner = Runner(agent=dor_agent, app_name=APP_NAME, session_service=session_service)
    live_request_queue = LiveRequestQueue()

    run_config = RunConfig(
        streaming_mode=StreamingMode.BIDI,
        response_modalities=[types.Modality.AUDIO],
        output_audio_transcription=types.AudioTranscriptionConfig(),
        input_audio_transcription=types.AudioTranscriptionConfig(),
    )

    async def upstream():
        try:
            while True:
                raw_msg = await websocket.receive_text()
                data = json.loads(raw_msg)

                if data.get("type") == "audio":
                    audio_bytes = base64.b64decode(data["data"])
                    live_request_queue.send_realtime(
                        types.Blob(data=audio_bytes, mime_type="audio/pcm;rate=16000")
                    )
                elif data.get("type") == "text":
                    live_request_queue.send_content(
                        types.Content(role="user", parts=[types.Part.from_text(text=data["data"])])
                    )
        except WebSocketDisconnect:
            live_request_queue.close()

    async def downstream():
        try:
            async for event in runner.run_live(
                session=session,
                live_request_queue=live_request_queue,
                run_config=run_config,
            ):
                if event.interrupted:
                    await websocket.send_json({"type": "interrupted"})
                if event.input_transcription and event.input_transcription.text:
                    await websocket.send_json({"type": "user_transcript", "text": event.input_transcription.text})
                if event.output_transcription and event.output_transcription.text:
                    await websocket.send_json({"type": "agent_transcript", "text": event.output_transcription.text})
                if event.content and event.content.parts:
                    for part in event.content.parts:
                        if part.inline_data and part.inline_data.data:
                            b64_audio = base64.b64encode(part.inline_data.data).decode("utf-8")
                            await websocket.send_json({"type": "audio", "data": b64_audio})
                        if part.function_response:
                            await websocket.send_json({
                                "type": "tool_action",
                                "payload": part.function_response.response,
                            })
        except Exception as e:
            print(f"Erro no loop downstream: {e}")

    await asyncio.gather(upstream(), downstream())
