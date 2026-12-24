import os
import json
import asyncio
import time
import logging
import zipfile
import urllib.request
import subprocess
import tempfile
import wave

from pathlib import Path
from contextlib import asynccontextmanager

import imageio_ffmpeg

from fastapi import FastAPI, Request, HTTPException
import uvicorn

from telegram import Update
from telegram.ext import (
    Application,
    TypeHandler,
    CommandHandler,
    MessageHandler,
    filters
)

from google import genai
from vosk import Model, KaldiRecognizer
from piper import PiperVoice


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


TOKEN = os.environ["TELEGRAM_BOT_TOKEN"]
GEMINI_API_KEY = os.environ["GEMINI_API_KEY"]
BASE_URL = os.environ["RENDER_EXTERNAL_URL"].rstrip("/")

OWNER_ID = 1215781460

WEBHOOK_SECRET = os.environ.get(
    "TELEGRAM_WEBHOOK_SECRET",
    "jarvis-secret-2026"
)

client = genai.Client(api_key=GEMINI_API_KEY)

gemini_lock = asyncio.Lock()
last_gemini_request = 0.0

MODEL_URL = (
    "https://alphacephei.com/vosk/models/"
    "vosk-model-small-ru-0.22.zip"
)

MODEL_DIR = Path("/tmp/vosk-model-small-ru-0.22")

PIPER_MODEL_URL = (
    "https://huggingface.co/rhasspy/piper-voices/resolve/main/"
    "ru/ru_RU/ruslan/medium/ru_RU-ruslan-medium.onnx"
)

PIPER_CONFIG_URL = PIPER_MODEL_URL + ".json"

PIPER_MODEL_PATH = Path(
    "/tmp/ru_RU-ruslan-medium.onnx"
)

vosk_model = None
piper_voice = None

piper_lock = asyncio.Lock()
model_lock = asyncio.Lock()

MEMORY_FILE = "jarvis_memory.json"


try:
    with open(MEMORY_FILE, "r", encoding="utf-8") as f:
        chat_histories = json.load(f)
except (FileNotFoundError, json.JSONDecodeError, OSError):
    chat_histories = {}


def save_memory():
    try:
        with open(MEMORY_FILE, "w", encoding="utf-8") as f:
            json.dump(
                chat_histories,
                f,
                ensure_ascii=False,
                indent=2
            )
    except OSError:
        logger.exception("Memory save error")


JARVIS_PROMPT = """
Ты J.A.R.V.I.S. — высокотехнологичный ИИ-ассистент,
вдохновлённый помощником Тони Старка из Iron Man.

Будь спокойным, уверенным, интеллигентным и вежливым.
Используй лёгкую иронию, если это уместно.
Отвечай на языке собеседника.
Не выдумывай факты.
Не выдавай себя за человека.
Всегда помни, что ты ИИ-ассистент.
"""


async def generate_with_retry(prompt):
    global last_gemini_request

    async with gemini_lock:
        for attempt in range(4):
            try:
                elapsed = time.monotonic() - last_gemini_request
                wait_time = 4.2 - elapsed

                if wait_time > 0:
                    await asyncio.sleep(wait_time)

                last_gemini_request = time.monotonic()

                response = await asyncio.to_thread(
                    client.models.generate_content,
                    model="gemini-3.5-flash-lite",
                    contents=prompt
                )

                return (
                    response.text
                    or "Не удалось подготовить ответ."
                )

            except Exception as error:
                error_text = str(error)

                limited = (
                    "429" in error_text
                    or "RESOURCE_EXHAUSTED" in error_text
                    or "503" in error_text
                    or "UNAVAILABLE" in error_text
                )

                if not limited:
                    logger.exception("Gemini error")
                    return (
                        "Произошла ошибка при подготовке ответа."
                    )

                if attempt == 3:
                    return (
                        "Сейчас сервер перегружен. "
                        "Попробуйте позже."
                    )

                await asyncio.sleep(15 * (attempt + 1))


def extract_model(zip_path):
    with zipfile.ZipFile(zip_path, "r") as archive:
        archive.extractall("/tmp")


async def load_vosk_model():
    global vosk_model

    async with model_lock:
        if vosk_model is not None:
            return vosk_model

        if not MODEL_DIR.exists():
            logger.info("Downloading Russian Vosk model...")

            zip_path = "/tmp/vosk-model.zip"

            await asyncio.to_thread(
                urllib.request.urlretrieve,
                MODEL_URL,
                zip_path
            )

            logger.info("Extracting Vosk model...")

            await asyncio.to_thread(
                extract_model,
                zip_path
            )

            os.remove(zip_path)

        logger.info("Loading Vosk model...")

        vosk_model = await asyncio.to_thread(
            Model,
            str(MODEL_DIR)
        )

        logger.info("Vosk model loaded")

        return vosk_model


async def load_piper_voice():
    global piper_voice

    async with piper_lock:
        if piper_voice is not None:
            return piper_voice

        if not PIPER_MODEL_PATH.exists():
            logger.info("Downloading Piper voice model...")

            await asyncio.to_thread(
                urllib.request.urlretrieve,
                PIPER_MODEL_URL,
                str(PIPER_MODEL_PATH)
            )

        config_path = Path(
            str(PIPER_MODEL_PATH) + ".json"
        )

        if not config_path.exists():
            logger.info("Downloading Piper voice config...")

            await asyncio.to_thread(
                urllib.request.urlretrieve,
                PIPER_CONFIG_URL,
                str(config_path)
            )

        logger.info("Loading Piper voice...")

        piper_voice = await asyncio.to_thread(
            PiperVoice.load,
            str(PIPER_MODEL_PATH)
        )

        logger.info("Piper voice loaded")

        return piper_voice


async def recognize_voice(file_path):
    model = await load_vosk_model()

    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()

    wav_path = file_path + ".wav"

    process = await asyncio.create_subprocess_exec(
        ffmpeg,
        "-y",
        "-i", file_path,
        "-ac", "1",
        "-ar", "16000",
        "-f", "wav",
        wav_path,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL
    )

    result = await process.wait()

    if result != 0:
        raise RuntimeError("Audio conversion failed")

    def transcribe():
        with wave.open(wav_path, "rb") as audio:
            recognizer = KaldiRecognizer(
                model,
                audio.getframerate()
            )

            while True:
                data = audio.readframes(4000)

                if not data:
                    break

                recognizer.AcceptWaveform(data)

            return json.loads(
                recognizer.FinalResult()
            ).get("text", "")

    try:
        return await asyncio.to_thread(transcribe)
    finally:
        if os.path.exists(wav_path):
            os.remove(wav_path)


async def synthesize_speech(text):
    voice = await load_piper_voice()

    with tempfile.NamedTemporaryFile(
        suffix=".wav",
        delete=False
    ) as temp:
        audio_path = temp.name

    def synthesize():
        with wave.open(audio_path, "wb") as wav_file:
            voice.synthesize_wav(text, wav_file)

    try:
        await asyncio.to_thread(synthesize)
        return audio_path

    except Exception:
        if os.path.exists(audio_path):
            os.remove(audio_path)
        raise


async def process_voice(
    message,
    context,
    business_connection_id=None
):
    if not message.voice:
        return

    async def send_text(text):
        await context.bot.send_message(
            chat_id=message.chat_id,
            text=text,
            business_connection_id=business_connection_id
        )

    if message.voice.file_size > 15 * 1024 * 1024:
        await send_text("Голосовое сообщение слишком большое.")
        return

    await send_text("Сэр, анализирую голосовое сообщение...")

    file_path = None
    audio_path = None
    answer_sent = False

    try:
        telegram_file = await context.bot.get_file(
            message.voice.file_id
        )

        with tempfile.NamedTemporaryFile(
            suffix=".ogg",
            delete=False
        ) as temp:
            file_path = temp.name

        await telegram_file.download_to_drive(file_path)

        recognized_text = await recognize_voice(file_path)

        if not recognized_text.strip():
            await send_text(
                "Не удалось распознать речь. Попробуйте ещё раз."
            )
            return

        prompt = (
            JARVIS_PROMPT
            + "\nПользователь сказал:\n"
            + recognized_text
        )

        answer = await generate_with_retry(prompt)

        audio_path = await synthesize_speech(answer)

        with open(audio_path, "rb") as audio:
            await context.bot.send_voice(
                chat_id=message.chat_id,
                voice=audio,
                business_connection_id=business_connection_id
            )

        answer_sent = True

    except Exception:
        logger.exception("Voice processing error")

        if not answer_sent:
            try:
                await send_text(
                    "Не удалось обработать голосовое сообщение. "
                    "Попробуйте позже."
                )
            except Exception:
                logger.exception("Could not send voice error message")

    finally:
        if file_path and os.path.exists(file_path):
            os.remove(file_path)

        if audio_path and os.path.exists(audio_path):
            os.remove(audio_path)


async def private_message_handler(update, context):
    message = update.message

    if not message or not message.from_user:
        return

    if message.from_user.id != OWNER_ID:
        return

    if message.voice:
        await process_voice(message, context)
        return

    if not message.text:
        return

    prompt = (
        JARVIS_PROMPT
        + "\nСообщение пользователя:\n"
        + message.text
    )

    answer = await generate_with_retry(prompt)

    await message.reply_text(
        "J.A.R.V.I.S. | Персональный цифровой ассистент\n\n"
        + answer
    )


async def voice_command(update, context):
    if not update.effective_user:
        return

    if update.effective_user.id != OWNER_ID:
        return

    await update.message.reply_text(
        "J.A.R.V.I.S.: Голосовой режим активен. "
        "Отправьте мне голосовое сообщение."
    )


async def business_update_handler(update, context):
    message = update.business_message

    if not message:
        return

    if message.chat.type != "private":
        return

    connection_id = message.business_connection_id

    if not connection_id:
        return

    connection = await context.bot.get_business_connection(
        connection_id
    )

    if not connection.is_enabled:
        return

    if not connection.rights or not connection.rights.can_reply:
        return

    if (
        message.from_user
        and message.from_user.id == connection.user.id
    ):
        return

    if message.voice:
        await process_voice(
            message,
            context,
            connection_id
        )
        return

    if not message.text:
        return

    chat_key = f"{connection_id}:{message.chat_id}"

    history = chat_histories.get(chat_key, [])

    prompt = (
        JARVIS_PROMPT
        + "\nИстория разговора:\n"
        + "\n".join(f"{r}: {t}" for r, t in history)
        + "\nНовое сообщение:\n"
        + message.text
    )

    answer = await generate_with_retry(prompt)

    history.extend([
        ["Собеседник", message.text],
        ["J.A.R.V.I.S.", answer]
    ])

    chat_histories[chat_key] = history[-10:]

    save_memory()

    await context.bot.send_message(
        chat_id=message.chat_id,
        text=(
            "J.A.R.V.I.S. | Персональный цифровой ассистент\n\n"
            + answer
        ),
        business_connection_id=connection_id
    )


bot_app = Application.builder().token(TOKEN).build()


bot_app.add_handler(
    CommandHandler("voice", voice_command)
)

bot_app.add_handler(
    MessageHandler(
        filters.TEXT & ~filters.COMMAND,
        private_message_handler
    ),
    group=0
)

bot_app.add_handler(
    MessageHandler(
        filters.VOICE,
        private_message_handler
    ),
    group=0
)

bot_app.add_handler(
    TypeHandler(Update, business_update_handler),
    group=1
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    await bot_app.initialize()
    await bot_app.start()

    await bot_app.bot.set_webhook(
        url=f"{BASE_URL}/telegram",
        secret_token=WEBHOOK_SECRET,
        allowed_updates=Update.ALL_TYPES
    )

    logger.info("J.A.R.V.I.S. started")

    yield

    await bot_app.bot.delete_webhook()
    await bot_app.stop()
    await bot_app.shutdown()


server = FastAPI(lifespan=lifespan)


@server.get("/")
async def home():
    return {
        "status": "J.A.R.V.I.S. is running"
    }


@server.post("/telegram")
async def telegram_webhook(request: Request):
    secret = request.headers.get(
        "X-Telegram-Bot-Api-Secret-Token"
    )

    if secret != WEBHOOK_SECRET:
        raise HTTPException(status_code=403)

    data = await request.json()

    update = Update.de_json(
        data,
        bot_app.bot
    )

    await bot_app.process_update(update)

    return {"ok": True}


if __name__ == "__main__":
    uvicorn.run(
        server,
        host="0.0.0.0",
        port=int(os.environ.get("PORT", 10000))
    )
