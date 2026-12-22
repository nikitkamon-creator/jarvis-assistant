import os
import json
from telegram import Update
from telegram.ext import Application, TypeHandler
from google import genai

TOKEN = os.environ["TELEGRAM_BOT_TOKEN"]
GEMINI_API_KEY = os.environ["GEMINI_API_KEY"]

client = genai.Client(api_key=GEMINI_API_KEY)

JARVIS_PROMPT = """
Ты J.A.R.V.I.S., ИИ-ассистент.
Не выдавай себя за человека.
Отвечай вежливо, кратко и понятно.
"""

MEMORY_FILE = "jarvis_memory.json"

if os.path.exists(MEMORY_FILE):
    with open(MEMORY_FILE, "r", encoding="utf-8") as f:
        chat_histories = json.load(f)
else:
    chat_histories = {}

def save_jarvis_memory():
    with open(MEMORY_FILE, "w", encoding="utf-8") as f:
        json.dump(chat_histories, f, ensure_ascii=False, indent=2)

async def business_update_handler(update, context):
    message = update.business_message

    if not message or not message.text:
        return

    if message.chat.type != "private":
        return

    connection_id = message.business_connection_id
    if not connection_id:
        return

    connection = await context.bot.get_business_connection(connection_id)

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

    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt
    )

    answer = response.text or "Не удалось подготовить ответ."

    history.extend([
        ["Собеседник", message.text],
        ["J.A.R.V.I.S.", answer]
    ])

    chat_histories[chat_key] = history[-10:]
    save_jarvis_memory()

    await context.bot.send_message(
        chat_id=message.chat_id,
        text="Ответ подготовлен ИИ-ассистентом:\n\n" + answer,
        business_connection_id=connection_id
    )

app = Application.builder().token(TOKEN).build()
app.add_handler(TypeHandler(Update, business_update_handler), group=1)

app.run_polling()
