import os
import json
import asyncio
import logging
import tempfile
import zipfile
import urllib.request
import subprocess
import wave

from pathlib import Path
from contextlib import asynccontextmanager

import imageio_ffmpeg

from fastapi import FastAPI, Request, HTTPException
from fastapi.responses import JSONResponse
import uvicorn

from telegram import Update
from telegram.ext import (
    Application,
    TypeHandler,
    ContextTypes,
)

from google import genai
from vosk import Model, KaldiRecognizer
from piper_tts import PiperVoice


# =========================
# НАСТРОЙКИ
# =========================

TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

BASE_URL = os.getenv("RENDER_EXTERNAL_URL", "").rstrip("/")
WEBHOOK_SECRET = os.getenv("TELEGRAM_WEBHOOK_SECRET", "")

OWNER_ID = 1215781460

GEMINI_MODEL = "gemini-3.5-flash-lite"

SIGNATURE = "J.A.R.V.I.S. | Персональный цифровой ассистент"

MEMORY_FILE = "jarvis_memory.json"

if not TELEGRAM_BOT_TOKEN:
    raise RuntimeError("TELEGRAM_BOT_TOKEN is missing")

if not GEMINI_API_KEY:
    raise RuntimeError("GEMINI_API_KEY is missing")

if not BASE_URL:
    raise RuntimeError("RENDER_EXTERNAL_URL is missing")


# =========================
# ЛОГИ
# =========================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)

logger = logging.getLogger("JARVIS")

# Не показываем HTTP-запросы с секретным Telegram-токеном.
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)


# =========================
# GEMINI
# =========================

gemini_client = genai.Client(api_key=GEMINI_API_KEY)


async def generate_with_retry(prompt, attempts=3):
    for attempt in range(attempts):
        try:
            logger.info("Gemini request started")

            response = await asyncio.to_thread(
                gemini_client.models.generate_content,
                model=GEMINI_MODEL,
                contents=prompt,
            )

            answer = response.text

            if not answer:
                return "Не удалось сформировать ответ."

            logger.info("Gemini response received")

            return answer.strip()

        except Exception:
            logger.exception(
                "Gemini error, attempt %s",
                attempt + 1,
            )

            if attempt + 1 < attempts:
                await asyncio.sleep(2 * (attempt + 1))

    return "Сейчас не удалось получить ответ от Gemini. Попробуйте позже."


# =========================
# ПАМЯТЬ
# =========================

def load_memory():
    try:
        if os.path.exists(MEMORY_FILE):
            with open(MEMORY_FILE, "r", encoding="utf-8") as file:
                return json.load(file)
    except Exception:
        logger.exception("Memory loading error")

    return {}


def save_memory():
    try:
        with open(MEMORY_FILE, "w", encoding="utf-8") as file:
            json.dump(
                memory,
                file,
                ensure_ascii=False,
                indent=2,
            )
    except Exception:
        logger.exception("Memory saving error")


memory = load_memory()


def build_prompt(chat_id, user_text):
    history = memory.get(str(chat_id), [])

    history_text = ""

    for item in history[-10:]:
        history_text += (
            f"{item['role']}: {item['text']}\n"
        )

    return f"""
Ты — J.A.R.V.I.S., персональный цифровой ассистент.

Правила:
- Отвечай на русском языке, если пользователь не попросил другой язык.
- Будь вежливым, спокойным и полезным.
- Не выдавай себя за человека.
- Не утверждай, что выполняешь действия, которые не выполнял.
- Отвечай понятно и по существу.

История разговора:
{history_text}

Сообщение пользователя:
{user_text}
"""


async def get_ai_answer(chat_id, user_text):
    prompt = build_prompt(chat_id, user_text)

    answer = await generate_with_retry(prompt)

    history = memory.get(str(chat_id), [])

    history.append({
        "role": "Пользователь",
        "text": user_text,
    })

    history.append({
        "role": "J.A.R.V.I.S.",
        "text": answer,
    })

    memory[str(chat_id)] = history[-20:]

    save_memory()

    return answer


# =========================
# VOSK
# =========================

VOSK_MODEL_URL = (
    "https://alphacephei.com/vosk/models/"
    "vosk-model-small-ru-0.22.zip"
)

VOSK_MODEL_PATH = Path(
    "/tmp/vosk-model-small-ru-0.22"
)

vosk_model = None
vosk_lock = asyncio.Lock()


def download_file(url, destination):
    logger.info("Downloading file: %s", destination)

    urllib.request.urlretrieve(
        url,
        str(destination),
    )

    logger.info("Download completed: %s", destination)


def load_vosk_sync():
    global vosk_model

    if vosk_model is not None:
        return vosk_model

    logger.info("Vosk loading started")

    if not VOSK_MODEL_PATH.exists():
        archive_path = Path("/tmp/vosk-model.zip")

        download_file(
            VOSK_MODEL_URL,
            archive_path,
        )

        logger.info("Extracting Vosk model")

        with zipfile.ZipFile(archive_path, "r") as archive:
            archive.extractall("/tmp")

        archive_path.unlink(missing_ok=True)

    vosk_model = Model(str(VOSK_MODEL_PATH))

    logger.info("Vosk model loaded successfully")

    return vosk_model


def recognize_voice_sync(audio_path):
    logger.info("Voice recognition started")

    model = load_vosk_sync()

    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()

    wav_path = audio_path + ".wav"

    try:
        subprocess.run(
            [
                ffmpeg,
                "-y",
                "-i", audio_path,
                "-ar", "16000",
                "-ac", "1",
                "-f", "wav",
                wav_path,
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=True,
            timeout=90,
        )

        with wave.open(wav_path, "rb") as audio:
            recognizer = KaldiRecognizer(
                model,
                audio.getframerate(),
            )

            recognizer.SetWords(False)

            while True:
                data = audio.readframes(4000)

                if not data:
                    break

                recognizer.AcceptWaveform(data)

            result = json.loads(
                recognizer.FinalResult()
            )

        logger.info("Voice recognition completed")

        return result.get("text", "").strip()

    finally:
        if os.path.exists(wav_path):
            os.remove(wav_path)


# =========================
# PIPER
# =========================

PIPER_MODEL_URL = (
    "https://huggingface.co/rhasspy/piper-voices/"
    "resolve/main/ru/ru_RU/ruslan/medium/"
    "ru_RU-ruslan-medium.onnx"
)

PIPER_CONFIG_URL = PIPER_MODEL_URL + ".json"

PIPER_MODEL_PATH = Path(
    "/tmp/ru_RU-ruslan-medium.onnx"
)

PIPER_CONFIG_PATH = Path(
    "/tmp/ru_RU-ruslan-medium.onnx.json"
)

piper_voice = None
piper_lock = asyncio.Lock()


def load_piper_sync():
    global piper_voice

    if piper_voice is not None:
        return piper_voice

    logger.info("Piper loading started")

    if not PIPER_MODEL_PATH.exists():
        download_file(
            PIPER_MODEL_URL,
            PIPER_MODEL_PATH,
        )

    if not PIPER_CONFIG_PATH.exists():
        download_file(
            PIPER_CONFIG_URL,
            PIPER_CONFIG_PATH,
        )

    piper_voice = PiperVoice.load(
        str(PIPER_MODEL_PATH)
    )

    logger.info("Piper voice loaded successfully")

    return piper_voice


def synthesize_speech_sync(text):
    logger.info("Speech synthesis started")

    voice = load_piper_sync()

    wav_file = tempfile.NamedTemporaryFile(
        suffix=".wav",
        delete=False,
    )

    wav_path = wav_file.name
    wav_file.close()

    ogg_path = wav_path.replace(".wav", ".ogg")

    try:
        with wave.open(wav_path, "wb") as output:
            voice.synthesize_wav(
                text[:1500],
                output,
            )

        logger.info("Piper synthesis completed")

        ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()

        subprocess.run(
            [
                ffmpeg,
                "-y",
                "-i", wav_path,
                "-c:a", "libopus",
                "-b:a", "32k",
                "-vbr", "on",
                ogg_path,
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=True,
            timeout=90,
        )

        logger.info("OGG OPUS conversion completed")

        return ogg_path

    except Exception:
        if os.path.exists(ogg_path):
            os.remove(ogg_path)
        raise

    finally:
        if os.path.exists(wav_path):
            os.remove(wav_path)


# =========================
# ОТПРАВКА СООБЩЕНИЙ
# =========================

async def send_text(bot, chat_id, text, connection_id=None):
    kwargs = {}

    if connection_id:
        kwargs["business_connection_id"] = connection_id

    await bot.send_message(
        chat_id=chat_id,
        text=f"{SIGNATURE}\n\n{text}"[:4000],
        **kwargs,
    )


async def send_audio(
    bot,
    chat_id,
    audio_path,
    connection_id=None,
):
    kwargs = {}

    if connection_id:
        kwargs["business_connection_id"] = connection_id

    try:
        with open(audio_path, "rb") as audio:
            await bot.send_voice(
                chat_id=chat_id,
                voice=audio,
                caption=SIGNATURE,
                **kwargs,
            )

        logger.info("Voice message sent successfully")

    finally:
        if os.path.exists(audio_path):
            os.remove(audio_path)


# =========================
# ГОЛОСОВЫЕ СООБЩЕНИЯ
# =========================

async def process_voice(
    update,
    context,
    connection_id=None,
):
    message = (
        update.business_message
        if connection_id
        else update.message
    )

    if not message or not message.voice:
        logger.warning(
            "Voice processing called without a voice message"
        )
        return

    chat_id = message.chat_id
    audio_path = None
    generated_audio = None

    try:
        logger.info("Voice processing started")

        await send_text(
            context.bot,
            chat_id,
            "Сэр, анализирую голосовое сообщение...",
            connection_id,
        )

        telegram_file = await context.bot.get_file(
            message.voice.file_id
        )

        audio_temp = tempfile.NamedTemporaryFile(
            suffix=".ogg",
            delete=False,
        )

        audio_path = audio_temp.name
        audio_temp.close()

        await telegram_file.download_to_drive(
            custom_path=audio_path
        )

        logger.info("Telegram audio downloaded")

        async with vosk_lock:
            recognized_text = await asyncio.wait_for(
                asyncio.to_thread(
                    recognize_voice_sync,
                    audio_path,
                ),
                timeout=180,
            )

        if not recognized_text:
            await send_text(
                context.bot,
                chat_id,
                "Не удалось распознать речь. Попробуйте ещё раз.",
                connection_id,
            )
            return

        logger.info("Voice recognized successfully")

        answer = await get_ai_answer(
            chat_id,
            recognized_text,
        )

        async with piper_lock:
            generated_audio = await asyncio.wait_for(
                asyncio.to_thread(
                    synthesize_speech_sync,
                    answer,
                ),
                timeout=180,
            )

        await send_audio(
            context.bot,
            chat_id,
            generated_audio,
            connection_id,
        )

        generated_audio = None

        logger.info("Voice processing completed")

    except asyncio.TimeoutError:
        logger.exception("Voice processing timeout")

        await send_text(
            context.bot,
            chat_id,
            "Обработка заняла слишком много времени. Попробуйте короткое сообщение.",
            connection_id,
        )

    except Exception:
        logger.exception("Voice processing failed")

        await send_text(
            context.bot,
            chat_id,
            "Не удалось обработать голосовое сообщение. Попробуйте ещё раз.",
            connection_id,
        )

    finally:
        for path in (audio_path, generated_audio):
            if path and os.path.exists(path):
                os.remove(path)


# =========================
# ОБРАБОТКА ЛИЧНЫХ СООБЩЕНИЙ
# =========================

async def handle_private_message(
    update,
    context,
):
    message = update.message

    if not message:
        logger.warning("Private handler received no message")
        return

    logger.info(
        "PRIVATE CONTENT: update_id=%s text=%s voice=%s",
        update.update_id,
        bool(message.text),
        bool(message.voice),
    )

    user = message.from_user

    if not user or user.id != OWNER_ID:
        logger.info("Private message ignored: not owner")
        return

    if message.voice:
        logger.info("Private voice message detected")

        await process_voice(
            update,
            context,
        )
        return

    if message.text:
        logger.info("Private text message detected")

        if message.text.startswith("/voice"):
            await message.reply_text(
                f"{SIGNATURE}\n\nГолосовой режим активен. Отправьте голосовое сообщение."
            )
            return

        logger.info("Private text sent to Gemini")

        answer = await get_ai_answer(
            message.chat_id,
            message.text,
        )

        await send_text(
            context.bot,
            message.chat_id,
            answer,
        )

        logger.info("Private text response sent")
        return

    logger.info("Private message ignored: unsupported content")


# =========================
# ОБРАБОТКА BUSINESS
# =========================

async def handle_business_message(
    update,
    context,
):
    message = update.business_message

    if not message:
        logger.warning("Business handler received no message")
        return

    logger.info(
        "BUSINESS CONTENT: update_id=%s text=%s voice=%s",
        update.update_id,
        bool(message.text),
        bool(message.voice),
    )

    if message.chat.type != "private":
        return

    if not message.business_connection_id:
        return

    if message.from_user:
        if message.from_user.id == OWNER_ID:
            return

        if message.from_user.is_bot:
            return

    connection_id = message.business_connection_id
    chat_id = message.chat_id

    if message.voice:
        logger.info("Business voice message detected")

        await process_voice(
            update,
            context,
            connection_id,
        )
        return

    if message.text:
        logger.info("Business text message detected")

        answer = await get_ai_answer(
            chat_id,
            message.text,
        )

        await send_text(
            context.bot,
            chat_id,
            answer,
            connection_id,
        )

        return

    logger.info("Business message ignored: unsupported content")


# =========================
# ЕДИНЫЙ МАРШРУТИЗАТОР
# =========================

async def update_router(
    update: Update,
    context: ContextTypes.DEFAULT_TYPE,
):
    try:
        logger.info(
            "ROUTER RECEIVED: update_id=%s private=%s business=%s",
            update.update_id,
            bool(update.message),
            bool(update.business_message),
        )

        if update.business_message:
            logger.info("Update type: BUSINESS")

            await handle_business_message(
                update,
                context,
            )
            return

        if update.message:
            logger.info("Update type: PRIVATE")

            await handle_private_message(
                update,
                context,
            )
            return

        logger.info("Ignored update without supported message")

    except Exception:
        logger.exception("Update router error")


# =========================
# TELEGRAM APPLICATION
# =========================

bot_app = (
    Application.builder()
    .token(TELEGRAM_BOT_TOKEN)
    .build()
)

bot_app.add_handler(
    TypeHandler(
        Update,
        update_router,
    )
)


# =========================
# FASTAPI WEBHOOK
# =========================

@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Starting J.A.R.V.I.S.")

    await bot_app.initialize()
    await bot_app.start()

    webhook_url = BASE_URL + "/telegram"

    await bot_app.bot.set_webhook(
        url=webhook_url,
        secret_token=WEBHOOK_SECRET or None,
        allowed_updates=[
            "message",
            "business_message",
            "business_connection",
        ],
    )

    logger.info("Telegram webhook configured")
    logger.info("J.A.R.V.I.S. started")

    yield

    logger.info("Stopping J.A.R.V.I.S.")

    await bot_app.bot.delete_webhook()

    await bot_app.stop()
    await bot_app.shutdown()


app = FastAPI(
    lifespan=lifespan,
)


@app.get("/")
async def home():
    return {
        "status": "online",
        "assistant": "J.A.R.V.I.S.",
    }


@app.post("/telegram")
async def telegram_webhook(request: Request):
    if WEBHOOK_SECRET:
        received_secret = request.headers.get(
            "X-Telegram-Bot-Api-Secret-Token"
        )

        if received_secret != WEBHOOK_SECRET:
            raise HTTPException(
                status_code=403,
                detail="Invalid webhook secret",
            )

    try:
        data = await request.json()

        update = Update.de_json(
            data,
            bot_app.bot,
        )

        await bot_app.process_update(update)

        return JSONResponse({
            "ok": True,
        })

    except Exception:
        logger.exception("Webhook processing error")

        return JSONResponse(
            {"ok": False},
            status_code=500,
        )


# =========================
# ЗАПУСК
# =========================

if __name__ == "__main__":
    port = int(
        os.environ.get("PORT", 10000)
    )

    uvicorn.run(
        app,
        host="0.0.0.0",
        port=port,
    )
