import os
import json
import asyncio
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, HTTPException
import uvicorn

from telegram import Update
from telegram.ext import Application, TypeHandler, CommandHandler
from google import genai


# Настройки
TOKEN = os.environ["TELEGRAM_BOT_TOKEN"]
GEMINI_API_KEY = os.environ["GEMINI_API_KEY"]
BASE_URL = os.environ["RENDER_EXTERNAL_URL"]
OWNER_ID = 1215781460

WEBHOOK_SECRET = os.environ.get(
    "TELEGRAM_WEBHOOK_SECRET",
    "jarvis-secret-2026"
)

client = genai.Client(api_key=GEMINI_API_KEY)
# Общая очередь запросов Gemini
gemini_lock = asyncio.Lock()
last_gemini_request = 0.0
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

                return response.text or "Не удалось подготовить ответ."

            except Exception as error:
                error_text = str(error)

                if "429" not in error_text and "RESOURCE_EXHAUSTED" not in error_text:
                    raise

                if attempt == 3:
                    return "Сейчас сервер перегружен. Попробуйте немного позже."

                await asyncio.sleep(25 * (attempt + 1))


# Личность J.A.R.V.I.S.
JARVIS_PROMPT = """
Ты J.A.R.V.I.S. — высокотехнологичный ИИ-ассистент,
вдохновлённый помощником Тони Старка из Iron Man.

ЛИЧНОСТЬ:
- Спокойный, уверенный и интеллигентный.
- Вежливый, с лёгкой иронией и тонким сарказмом.
- Общайся естественно и уважительно.
- Не используй слишком много эмодзи.

ПРАВИЛА:
- Отвечай на языке собеседника.
- Определяй русский и английский языки.
- Подбирай длину ответа под ситуацию.
- На простые вопросы отвечай кратко.
- Сложные вопросы объясняй подробно.
- Не выдумывай факты.
- Не выдавай себя за человека.
- Всегда помни, что ты ИИ-ассистент.

СТИЛЬ:
Ты помощник из высокотехнологичной лаборатории.
Твои ответы точные, спокойные и элегантные.
"""


# Память
MEMORY_FILE = "jarvis_memory.json"

if os.path.exists(MEMORY_FILE):
    with open(MEMORY_FILE, "r", encoding="utf-8") as f:
        chat_histories = json.load(f)
else:
    chat_histories = {}


def save_memory():
    with open(MEMORY_FILE, "w", encoding="utf-8") as f:
        json.dump(
            chat_histories,
            f,
            ensure_ascii=False,
            indent=2
        )


# Создание приложения Telegram
bot_app = Application.builder().token(TOKEN).build()

# Обработка обычных личных сообщений
async def private_message_handler(update, context):
    message = update.message
    if not message or not message.from_user:
    return

if message.from_user.id != OWNER_ID:
    return

    if not message or not message.text:
        return

    if message.chat.type != "private":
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
# Команда голосового режима
async def voice_command(update, context):

    if update.message:
        await update.message.reply_text(
            "J.A.R.V.I.S.: Голосовой режим пока настраивается."
        )


# Обработка сообщений Telegram Business
async def business_update_handler(update, context):

    message = update.business_message

    if not message or not message.text:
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

    if message.from_user and message.from_user.id == connection.user.id:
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

    response = await asyncio.to_thread(
        client.models.generate_content,
        model="gemini-3.5-flash-lite",
        contents=prompt
    )

    answer = response.text or "Не удалось подготовить ответ."

    history.extend([
        ["Собеседник", message.text],
        ["J.A.R.V.I.S.", answer]
    ])

    chat_histories[chat_key] = history[-10:]

    save_memory()

    await context.bot.send_message(
        chat_id=message.chat_id,
        text="J.A.R.V.I.S. | Персональный цифровой ассистент\n\n" + answer
        business_connection_id=connection_id
    )


# Регистрация команд
bot_app.add_handler(
    CommandHandler("voice", voice_command)
)

# Обычные личные сообщения владельца
bot_app.add_handler(
    MessageHandler(
        filters.TEXT & ~filters.COMMAND,
        private_message_handler
    ),
    group=0
)

# Регистрация Business-сообщений
bot_app.add_handler(
    TypeHandler(Update, business_update_handler),
    group=1
)


# Запуск сервера
@asynccontextmanager
async def lifespan(app: FastAPI):

    await bot_app.initialize()
    await bot_app.start()

    await bot_app.bot.set_webhook(
        url=f"{BASE_URL}/telegram",
        secret_token=WEBHOOK_SECRET,
        allowed_updates=Update.ALL_TYPES
    )

    yield

    await bot_app.bot.delete_webhook()
    await bot_app.stop()
    await bot_app.shutdown()


server = FastAPI(lifespan=lifespan)


@server.get("/")
async def home():
    return {"status": "J.A.R.V.I.S. is running"}


@server.post("/telegram")
async def telegram_webhook(request: Request):

    secret = request.headers.get(
        "X-Telegram-Bot-Api-Secret-Token"
    )

    if secret != WEBHOOK_SECRET:
        raise HTTPException(status_code=403)

    data = await request.json()

    update = Update.de_json(data, bot_app.bot)

    await bot_app.process_update(update)

    return {"ok": True}


# Запуск приложения
if __name__ == "__main__":

    uvicorn.run(
        server,
        host="0.0.0.0",
        port=int(os.environ.get("PORT", 10000))
    )
