import os
import asyncio
import logging

from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, HTTPException
import uvicorn

from telegram import Update
from telegram.ext import (
    Application,
    TypeHandler,
    ContextTypes,
)

from google import genai


# =========================
# НАСТРОЙКИ
# =========================

TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
BASE_URL = os.getenv("RENDER_EXTERNAL_URL", "").rstrip("/")
WEBHOOK_SECRET = os.getenv("TELEGRAM_WEBHOOK_SECRET", "")

OWNER_ID = 1215781460

MODEL_NAME = "gemini-3.5-flash-lite"

SIGNATURE = "J.A.R.V.I.S. | Персональный цифровой ассистент"


# =========================
# ЛОГИ
# =========================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s"
)

logger = logging.getLogger("JARVIS")

# Не показываем токены в HTTP-логах
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)


# =========================
# ПРОВЕРКА НАСТРОЕК
# =========================

if not TELEGRAM_BOT_TOKEN:
    raise RuntimeError("TELEGRAM_BOT_TOKEN не задан")

if not GEMINI_API_KEY:
    raise RuntimeError("GEMINI_API_KEY не задан")

if not BASE_URL:
    raise RuntimeError("RENDER_EXTERNAL_URL не задан")


# =========================
# GEMINI
# =========================

client = genai.Client(api_key=GEMINI_API_KEY)


async def ask_gemini(user_text: str) -> str:
    prompt = f"""
Ты — J.A.R.V.I.S., персональный цифровой ассистент.

Отвечай на русском языке, если пользователь не попросил другой язык.
Отвечай понятно, вежливо и по существу.
Не называй себя человеком.
Не используй слишком длинные ответы без необходимости.

Сообщение пользователя:
{user_text}
"""

    for attempt in range(3):
        try:
            response = await asyncio.to_thread(
                client.models.generate_content,
                model=MODEL_NAME,
                contents=prompt
            )

            answer = getattr(response, "text", None)

            if answer and answer.strip():
                return answer.strip()

            return "Не удалось сформировать ответ. Попробуйте ещё раз."

        except Exception:
            logger.exception(
                "Gemini request failed, attempt %s",
                attempt + 1
            )

            if attempt < 2:
                await asyncio.sleep(3 * (attempt + 1))

    return "Сейчас я не могу получить ответ от AI. Попробуйте немного позже."


# =========================
# ОТПРАВКА ТЕКСТА
# =========================

async def send_text(
    context,
    chat_id: int,
    text: str,
    business_connection_id=None
):
    full_text = f"{SIGNATURE}\n\n{text}"

    # Telegram ограничивает длину одного сообщения
    parts = [
        full_text[i:i + 4000]
        for i in range(0, len(full_text), 4000)
    ]

    for part in parts:
        if business_connection_id:
            await context.bot.send_message(
                chat_id=chat_id,
                text=part,
                business_connection_id=business_connection_id
            )
        else:
            await context.bot.send_message(
                chat_id=chat_id,
                text=part
            )


# =========================
# ОБРАБОТКА СООБЩЕНИЙ
# =========================

processed_updates = set()


async def update_router(
    update: Update,
    context: ContextTypes.DEFAULT_TYPE
):
    try:
        # Защита от повторной обработки одного Update
        if update.update_id in processed_updates:
            logger.info("Duplicate update ignored")
            return

        processed_updates.add(update.update_id)

        if len(processed_updates) > 5000:
            processed_updates.clear()
            processed_updates.add(update.update_id)

        # -------------------------
        # ЛИЧНЫЙ ЧАТ
        # -------------------------

        if update.message:
            message = update.message

            logger.info(
                "PRIVATE UPDATE: text=%s voice=%s",
                bool(message.text),
                bool(message.voice)
            )

            # Отвечаем только владельцу бота
            if not message.from_user:
                return

            if message.from_user.id != OWNER_ID:
                return

            # Работаем только с обычным текстом
            if not message.text:
                if message.voice:
                    await message.reply_text(
                        "Сейчас я работаю в текстовом режиме. "
                        "Отправьте обычное текстовое сообщение."
                    )
                return

            user_text = message.text.strip()

            if not user_text:
                return

            if user_text.startswith("/start"):
                await send_text(
                    context,
                    message.chat_id,
                    "Связь установлена. Я готов принимать текстовые команды."
                )
                return

            logger.info("Private text received")

            answer = await ask_gemini(user_text)

            await send_text(
                context,
                message.chat_id,
                answer
            )

            logger.info("Private text response sent")
            return

        # -------------------------
        # TELEGRAM BUSINESS
        # -------------------------

        if update.business_message:
            message = update.business_message

            logger.info(
                "BUSINESS UPDATE: text=%s voice=%s",
                bool(message.text),
                bool(message.voice)
            )

            connection_id = message.business_connection_id

            if not connection_id:
                logger.warning("Business connection ID missing")
                return

            # Не отвечаем на сообщения самого владельца
            if message.from_user and message.from_user.id == OWNER_ID:
                return

            # Не отвечаем на сообщения без текста
            if not message.text:
                return

            user_text = message.text.strip()

            if not user_text:
                return

            logger.info("Business text received")

            answer = await ask_gemini(user_text)

            await send_text(
                context,
                message.chat_id,
                answer,
                business_connection_id=connection_id
            )

            logger.info("Business text response sent")
            return

        logger.info("Unsupported update ignored")

    except Exception:
        logger.exception("Update processing failed")


# =========================
# TELEGRAM APPLICATION
# =========================

bot_app = (
    Application.builder()
    .token(TELEGRAM_BOT_TOKEN)
    .build()
)

bot_app.add_handler(
    TypeHandler(Update, update_router)
)


# =========================
# FASTAPI
# =========================

@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Starting J.A.R.V.I.S.")

    await bot_app.initialize()
    await bot_app.start()

    webhook_url = f"{BASE_URL}/telegram"

    await bot_app.bot.set_webhook(
        url=webhook_url,
        allowed_updates=[
            "message",
            "business_message",
            "business_connection"
        ],
        secret_token=WEBHOOK_SECRET if WEBHOOK_SECRET else None,
        drop_pending_updates=False
    )

    logger.info("Telegram webhook configured")

    yield

    logger.info("Stopping J.A.R.V.I.S.")

    await bot_app.stop()
    await bot_app.shutdown()


app = FastAPI(lifespan=lifespan)


@app.get("/")
async def home():
    return {
        "status": "online",
        "assistant": "J.A.R.V.I.S.",
        "mode": "text"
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
                detail="Invalid webhook secret"
            )

    try:
        data = await request.json()

        # Диагностика: записываем только названия полей,
        # не содержимое сообщений и не личные данные.
        message_data = (
            data.get("message")
            or data.get("business_message")
            or {}
        )

        logger.info(
            "Webhook received: update_id=%s fields=%s",
            data.get("update_id"),
            sorted(message_data.keys())
        )

        update = Update.de_json(
            data,
            bot_app.bot
        )

        # Быстро подтверждаем Telegram получение обновления.
        # Долгая обработка выполняется отдельно через очередь.
        await bot_app.update_queue.put(update)

        return {"ok": True}

    except Exception:
        logger.exception("Webhook error")
        raise HTTPException(
            status_code=500,
            detail="Webhook processing failed"
        )


# =========================
# ЗАПУСК
# =========================

if __name__ == "__main__":
    port = int(os.getenv("PORT", "10000"))

    uvicorn.run(
        app,
        host="0.0.0.0",
        port=port
    )
