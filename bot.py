import os
import re
import ast
import json
import html
import io
import base64
import asyncio
import logging
import operator
import ipaddress
import socket
import math

from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo
from urllib.parse import urlparse, quote

import httpx
import psycopg
from psycopg.rows import dict_row
from bs4 import BeautifulSoup
from ddgs import DDGS
from pypdf import PdfReader
from fastapi import FastAPI, Request, HTTPException
from contextlib import asynccontextmanager
from telegram import Update
from telegram.ext import Application, TypeHandler

# ============================================================
# CONFIGURATION
# ============================================================

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")
logger = logging.getLogger("JARVIS")

TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
TELEGRAM_WEBHOOK_URL = os.getenv("TELEGRAM_WEBHOOK_URL")
TELEGRAM_WEBHOOK_SECRET = os.getenv("TELEGRAM_WEBHOOK_SECRET")
OWNER_ID = int(os.getenv("OWNER_ID", "0"))
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.0-flash")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")
DATABASE_URL = os.getenv("DATABASE_URL")
CLOUDFLARE_API_TOKEN = os.getenv("CLOUDFLARE_API_TOKEN")
CLOUDFLARE_ACCOUNT_ID = os.getenv("CLOUDFLARE_ACCOUNT_ID")
CLOUDFLARE_MODEL = "@cf/black-forest-labs/flux-1-schnell"
TZ_NAME = os.getenv("TZ_NAME", "Europe/Brussels")

try:
    LOCAL_TZ = ZoneInfo(TZ_NAME)
except Exception:
    LOCAL_TZ = timezone.utc

for env_name, env_value in (
    ("TELEGRAM_BOT_TOKEN", TELEGRAM_BOT_TOKEN),
    ("DATABASE_URL", DATABASE_URL),
    ("GEMINI_API_KEY", GEMINI_API_KEY),
):
    if not env_value:
        raise RuntimeError(f"{env_name} не задан")
if not OWNER_ID:
    raise RuntimeError("OWNER_ID не задан")


# ============================================================
# DATABASE
# ============================================================

def db_connect():
    return psycopg.connect(DATABASE_URL, connect_timeout=15, row_factory=dict_row)


def db_query_sync(query, params=(), fetch=False):
    with db_connect() as conn:
        with conn.cursor() as cur:
            cur.execute(query, params)
            result = cur.fetchall() if fetch else cur.rowcount
        conn.commit()
        return result


async def db_query(query, params=(), fetch=False):
    return await asyncio.to_thread(db_query_sync, query, params, fetch)


def init_database_sync():
    statements = [
        """CREATE TABLE IF NOT EXISTS jarvis_memory (
            id SERIAL PRIMARY KEY, owner_id BIGINT NOT NULL, content TEXT NOT NULL,
            category TEXT DEFAULT 'general', created_at TIMESTAMPTZ DEFAULT NOW())""",
        """CREATE TABLE IF NOT EXISTS jarvis_memory_pending (
            id SERIAL PRIMARY KEY, owner_id BIGINT NOT NULL, content TEXT NOT NULL,
            category TEXT DEFAULT 'general', created_at TIMESTAMPTZ DEFAULT NOW())""",
        """CREATE TABLE IF NOT EXISTS jarvis_notes (
            id SERIAL PRIMARY KEY, owner_id BIGINT NOT NULL, content TEXT NOT NULL,
            created_at TIMESTAMPTZ DEFAULT NOW())""",
        """CREATE TABLE IF NOT EXISTS jarvis_tasks (
            id SERIAL PRIMARY KEY, owner_id BIGINT NOT NULL, content TEXT NOT NULL,
            completed BOOLEAN DEFAULT FALSE, created_at TIMESTAMPTZ DEFAULT NOW(),
            due_at TIMESTAMPTZ, priority TEXT DEFAULT 'medium', category TEXT DEFAULT 'general')""",
        """CREATE TABLE IF NOT EXISTS jarvis_reminders (
            id SERIAL PRIMARY KEY, owner_id BIGINT NOT NULL, chat_id BIGINT NOT NULL,
            content TEXT NOT NULL, remind_at TIMESTAMPTZ NOT NULL,
            sent BOOLEAN DEFAULT FALSE, created_at TIMESTAMPTZ DEFAULT NOW())""",
        """CREATE TABLE IF NOT EXISTS jarvis_history (
            id SERIAL PRIMARY KEY, owner_id BIGINT NOT NULL, role TEXT NOT NULL,
            content TEXT NOT NULL, created_at TIMESTAMPTZ DEFAULT NOW())""",
        """CREATE TABLE IF NOT EXISTS jarvis_settings (
            owner_id BIGINT PRIMARY KEY, learning_mode BOOLEAN DEFAULT TRUE)""",
        "ALTER TABLE jarvis_tasks ADD COLUMN IF NOT EXISTS due_at TIMESTAMPTZ",
        "ALTER TABLE jarvis_tasks ADD COLUMN IF NOT EXISTS priority TEXT DEFAULT 'medium'",
        "ALTER TABLE jarvis_tasks ADD COLUMN IF NOT EXISTS category TEXT DEFAULT 'general'",
        "ALTER TABLE jarvis_memory ADD COLUMN IF NOT EXISTS category TEXT DEFAULT 'general'",
        "ALTER TABLE jarvis_memory_pending ADD COLUMN IF NOT EXISTS category TEXT DEFAULT 'general'",
        "CREATE INDEX IF NOT EXISTS idx_jarvis_tasks_plan ON jarvis_tasks(owner_id, due_at)",
        "CREATE INDEX IF NOT EXISTS idx_jarvis_memory_pending ON jarvis_memory_pending(owner_id)",
        "CREATE INDEX IF NOT EXISTS idx_jarvis_history_owner_time ON jarvis_history(owner_id, created_at DESC, id DESC)",
                """CREATE TABLE IF NOT EXISTS jarvis_business_allowed (
            id SERIAL PRIMARY KEY,
            owner_id BIGINT NOT NULL,
            business_connection_id TEXT NOT NULL,
            chat_id BIGINT NOT NULL,
            created_at TIMESTAMPTZ DEFAULT NOW(),
            UNIQUE(owner_id, business_connection_id, chat_id)
        )""",
        """CREATE TABLE IF NOT EXISTS jarvis_business_history (
            id SERIAL PRIMARY KEY,
            owner_id BIGINT NOT NULL,
            business_connection_id TEXT NOT NULL,
            chat_id BIGINT NOT NULL,
            role TEXT NOT NULL,
            content TEXT NOT NULL,
            created_at TIMESTAMPTZ DEFAULT NOW()
        )""",
        """CREATE INDEX IF NOT EXISTS idx_jarvis_business_history
        ON jarvis_business_history
        (owner_id, business_connection_id, chat_id, created_at DESC, id DESC)""",
    ]
    with db_connect() as conn:
        with conn.cursor() as cur:
            for statement in statements:
                cur.execute(statement)
        conn.commit()


# ============================================================
# AI PROVIDERS
# ============================================================

class GeminiQuotaExceeded(Exception):
    pass


async def gemini_request(prompt=None, contents=None, system_instruction=None):
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_MODEL}:generateContent"
    headers = {"Content-Type": "application/json", "x-goog-api-key": GEMINI_API_KEY}
    payload = {
        "contents": contents or [{"role": "user", "parts": [{"text": prompt or ""}]}],
        "generationConfig": {"temperature": 0.7, "maxOutputTokens": 4096},
    }
    if system_instruction:
        payload["systemInstruction"] = {"parts": [{"text": system_instruction}]}

    async with httpx.AsyncClient(timeout=90) as client:
        for attempt in range(3):
            try:
                response = await client.post(url, headers=headers, json=payload)
                if response.status_code == 429:
                    try:
                        err = response.json().get("error", {})
                        details = json.dumps(err).lower()
                    except Exception:
                        details = response.text.lower()
                    quota_markers = (
                        "quota_exceeded", "quota exceeded", "free_tier_requests",
                        "daily limit", "resource_exhausted",
                    )
                    if any(marker in details for marker in quota_markers):
                        raise GeminiQuotaExceeded("Квота Gemini исчерпана")
                if response.status_code in (429, 500, 502, 503, 504):
                    if attempt < 2:
                        logger.warning("Gemini HTTP %s, повтор %s/3", response.status_code, attempt + 1)
                        await asyncio.sleep(2 ** attempt)
                        continue
                response.raise_for_status()
                data = response.json()
                try:
                    return data["candidates"][0]["content"]["parts"][0]["text"]
                except (KeyError, IndexError, TypeError):
                    block_reason = data.get("promptFeedback", {}).get("blockReason")
                    logger.error("Неожиданный ответ Gemini: %s", data)
                    return f"Gemini не вернул текстовый ответ. Причина: {block_reason or 'неизвестна'}"
            except GeminiQuotaExceeded:
                raise
            except (httpx.TimeoutException, httpx.TransportError):
                if attempt < 2:
                    await asyncio.sleep(2 ** attempt)
                    continue
                raise
    raise RuntimeError("Gemini временно недоступен")


async def groq_request(contents, system_instruction=None):
    if not GROQ_API_KEY:
        raise RuntimeError("GROQ_API_KEY не задан")
    messages = []
    if system_instruction:
        messages.append({"role": "system", "content": system_instruction})
    for item in contents:
        role = "assistant" if item.get("role") == "model" else item.get("role")
        if role not in ("user", "assistant"):
            continue
        text = "\n".join(part.get("text", "") for part in item.get("parts", []))
        if text:
            messages.append({"role": role, "content": text})
    if not messages:
        raise ValueError("Для Groq не сформировано сообщение")
    payload = {
        "model": GROQ_MODEL, "messages": messages,
        "temperature": 0.7, "max_tokens": 4096,
    }
    async with httpx.AsyncClient(timeout=90) as client:
        response = await client.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers={"Authorization": f"Bearer {GROQ_API_KEY}", "Content-Type": "application/json"},
            json=payload,
        )
        response.raise_for_status()
        data = response.json()
        return data["choices"][0]["message"]["content"]


async def ai_request_with_fallback(prompt=None, contents=None, system_instruction=None):
    try:
        return await gemini_request(prompt, contents, system_instruction)
    except GeminiQuotaExceeded:
        logger.warning("Квота Gemini исчерпана; переключаюсь на Groq")
        if not GROQ_API_KEY:
            raise RuntimeError("Квота Gemini исчерпана, а GROQ_API_KEY не настроен")
        if contents is None:
            contents = [{"role": "user", "parts": [{"text": prompt or ""}]}]
        return await groq_request(contents, system_instruction)


# ============================================================
# IMAGE GENERATION
# ============================================================

async def generate_image(prompt):
    if not CLOUDFLARE_API_TOKEN or not CLOUDFLARE_ACCOUNT_ID:
        return None, "Cloudflare не настроен."
    url = f"https://api.cloudflare.com/client/v4/accounts/{CLOUDFLARE_ACCOUNT_ID}/ai/run/{CLOUDFLARE_MODEL}"
    try:
        async with httpx.AsyncClient(timeout=120) as client:
            response = await client.post(
                url,
                headers={"Authorization": f"Bearer {CLOUDFLARE_API_TOKEN}", "Content-Type": "application/json"},
                json={"prompt": prompt},
            )
            if response.status_code != 200:
                logger.error("Cloudflare image error: %s %s", response.status_code, response.text[:500])
                return None, f"Ошибка Cloudflare: HTTP {response.status_code}"
            if "image" in response.headers.get("content-type", ""):
                return response.content, None
            data = response.json()
            image_value = data.get("result", {}).get("image")
            if image_value:
                return base64.b64decode(image_value), None
            return None, "Cloudflare не вернул изображение."
    except Exception as error:
        logger.exception("Ошибка генерации изображения")
        return None, str(error)


# ============================================================
# MEMORY
# ============================================================

SENSITIVE_MEMORY_PATTERNS = [
    r"password", r"парол", r"api[_ -]?key", r"token", r"секрет",
    r"secret", r"паспорт", r"номер карты", r"bank account",
]


def is_sensitive_memory(text):
    lowered = text.lower()
    return any(re.search(pattern, lowered) for pattern in SENSITIVE_MEMORY_PATTERNS)


async def remember_fact(content, category="general"):
    if is_sensitive_memory(content):
        return False
    await db_query(
        "INSERT INTO jarvis_memory(owner_id, content, category) VALUES(%s, %s, %s)",
        (OWNER_ID, content, category),
    )
    return True


async def propose_memory(content, category="general"):
    if is_sensitive_memory(content):
        return False
    await db_query(
        "INSERT INTO jarvis_memory_pending(owner_id, content, category) VALUES(%s, %s, %s)",
        (OWNER_ID, content, category),
    )
    return True


async def get_pending_memory():
    return await db_query(
        "SELECT * FROM jarvis_memory_pending WHERE owner_id=%s ORDER BY created_at DESC, id DESC",
        (OWNER_ID,), fetch=True,
    )


async def confirm_memory(memory_id=None):
    if memory_id is None:
        rows = await db_query(
            "SELECT * FROM jarvis_memory_pending WHERE owner_id=%s ORDER BY created_at DESC, id DESC LIMIT 1",
            (OWNER_ID,), fetch=True,
        )
    else:
        rows = await db_query(
            "SELECT * FROM jarvis_memory_pending WHERE owner_id=%s AND id=%s",
            (OWNER_ID, memory_id), fetch=True,
        )
    if not rows:
        return False
    item = rows[0]
    if not await remember_fact(item["content"], item["category"]):
        return False
    await db_query("DELETE FROM jarvis_memory_pending WHERE id=%s AND owner_id=%s", (item["id"], OWNER_ID))
    return True


async def reject_memory(memory_id=None):
    if memory_id is None:
        rows = await db_query(
            "SELECT id FROM jarvis_memory_pending WHERE owner_id=%s ORDER BY created_at DESC, id DESC LIMIT 1",
            (OWNER_ID,), fetch=True,
        )
        if not rows:
            return False
        memory_id = rows[0]["id"]
    return (await db_query(
        "DELETE FROM jarvis_memory_pending WHERE id=%s AND owner_id=%s",
        (memory_id, OWNER_ID),
    )) > 0


async def get_memory():
    return await db_query(
        "SELECT * FROM jarvis_memory WHERE owner_id=%s ORDER BY created_at DESC, id DESC LIMIT 100",
        (OWNER_ID,), fetch=True,
    )


async def search_memory(query):
    return await db_query(
        "SELECT * FROM jarvis_memory WHERE owner_id=%s AND content ILIKE %s ORDER BY created_at DESC, id DESC",
        (OWNER_ID, f"%{query}%"), fetch=True,
    )


async def forget_memory(memory_id):
    return await db_query("DELETE FROM jarvis_memory WHERE id=%s AND owner_id=%s", (memory_id, OWNER_ID))


async def extract_memory_candidate(user_text):
    prompt = f"""Ты анализируешь сообщение пользователя.
Определи, содержит ли оно обычный полезный факт, который пользователь может захотеть сохранить.
Не предлагай сохранять пароли, токены, медицинскую информацию, финансовые секреты,
личные документы, интимную информацию, религиозные и политические взгляды.
Верни только JSON: {{"save": true или false, "content": "...", "category": "..."}}
Сообщение:
{user_text}"""
    try:
        answer = await ai_request_with_fallback(prompt)
        match = re.search(r"\{.*\}", answer, re.S)
        if not match:
            return
        data = json.loads(match.group())
        if data.get("save") is not True:
            return
        content = str(data.get("content", "")).strip()
        category = str(data.get("category", "general"))[:80]
        if content and not is_sensitive_memory(content):
            await propose_memory(content, category)
    except Exception:
        logger.exception("Ошибка анализа памяти")


# ============================================================
# NOTES
# ============================================================

async def add_note(content):
    await db_query("INSERT INTO jarvis_notes(owner_id, content) VALUES(%s, %s)", (OWNER_ID, content))


async def get_notes():
    return await db_query(
        "SELECT * FROM jarvis_notes WHERE owner_id=%s ORDER BY created_at DESC, id DESC",
        (OWNER_ID,), fetch=True,
    )


async def delete_note(note_id):
    return await db_query("DELETE FROM jarvis_notes WHERE id=%s AND owner_id=%s", (note_id, OWNER_ID))


# ============================================================
# TASK PLANNER
# ============================================================

TASK_PRIORITIES = {"low": "Низкий", "medium": "Средний", "high": "Высокий"}


async def add_task(content, due_at=None, priority="medium", category="general"):
    if priority not in TASK_PRIORITIES:
        priority = "medium"
    await db_query(
        """INSERT INTO jarvis_tasks(owner_id, content, due_at, priority, category)
        VALUES(%s, %s, %s, %s, %s)""",
        (OWNER_ID, content, due_at, priority, category),
    )


async def get_tasks():
    return await db_query(
        """SELECT * FROM jarvis_tasks WHERE owner_id=%s
        ORDER BY completed ASC, due_at ASC NULLS LAST, created_at DESC, id DESC""",
        (OWNER_ID,), fetch=True,
    )


async def complete_task(task_id):
    return await db_query("UPDATE jarvis_tasks SET completed=TRUE WHERE id=%s AND owner_id=%s", (task_id, OWNER_ID))


async def delete_task(task_id):
    return await db_query("DELETE FROM jarvis_tasks WHERE id=%s AND owner_id=%s", (task_id, OWNER_ID))


async def get_today_tasks():
    start = datetime.now(LOCAL_TZ).replace(hour=0, minute=0, second=0, microsecond=0)
    return await db_query(
        """SELECT * FROM jarvis_tasks WHERE owner_id=%s AND due_at >= %s AND due_at < %s
        ORDER BY completed ASC, due_at ASC""",
        (OWNER_ID, start, start + timedelta(days=1)), fetch=True,
    )


async def get_week_tasks():
    start = datetime.now(LOCAL_TZ).replace(hour=0, minute=0, second=0, microsecond=0)
    return await db_query(
        """SELECT * FROM jarvis_tasks WHERE owner_id=%s AND due_at >= %s AND due_at < %s
        ORDER BY completed ASC, due_at ASC""",
        (OWNER_ID, start, start + timedelta(days=7)), fetch=True,
    )


async def get_overdue_tasks():
    return await db_query(
        """SELECT * FROM jarvis_tasks WHERE owner_id=%s AND due_at < %s AND completed=FALSE
        ORDER BY due_at ASC""",
        (OWNER_ID, datetime.now(LOCAL_TZ)), fetch=True,
    )


def parse_task_date(text):
    now = datetime.now(LOCAL_TZ)
    relative = re.search(r"через\s+(\d+)\s+(минут\w*|час\w*|дн\w*)", text.lower())
    if relative:
        amount, unit = int(relative.group(1)), relative.group(2)
        if unit.startswith("минут"):
            return now + timedelta(minutes=amount)
        if unit.startswith("час"):
            return now + timedelta(hours=amount)
        return now + timedelta(days=amount)
    match = re.search(r"(сегодня|завтра|послезавтра)\s+в\s+(\d{1,2}):(\d{2})", text.lower())
    if not match:
        return None
    day, hour, minute = match.group(1), int(match.group(2)), int(match.group(3))
    if hour > 23 or minute > 59:
        return None
    target = now + timedelta(days={"сегодня": 0, "завтра": 1, "послезавтра": 2}[day])
    target = target.replace(hour=hour, minute=minute, second=0, microsecond=0)
    return target if target > now else None


def format_task(task):
    status = "✅" if task["completed"] else "⬜"
    priority = TASK_PRIORITIES.get(task.get("priority", "medium"), "Средний")
    due = task.get("due_at")
    due_text = f" | 📅 {due.astimezone(LOCAL_TZ):%d.%m %H:%M}" if due else ""
    return f"{status} #{task['id']} — {task['content']}\n   Приоритет: {priority}{due_text}"


def format_task_list(rows, empty_text="Задач пока нет."):
    return "\n\n".join(format_task(row) for row in rows) if rows else empty_text


async def generate_plan_summary():
    tasks = await get_tasks()
    if not tasks:
        return "Пока нет задач для планирования."
    task_text = "\n".join(format_task(task) for task in tasks)
    return await ai_request_with_fallback(
        f"Составь понятный план выполнения задач. Учитывай сроки и приоритеты. Не придумывай новые задачи.\n\nЗадачи:\n{task_text}"
    )


# ============================================================
# REMINDERS
# ============================================================

def parse_reminder(text):
    return parse_task_date(text)


async def add_reminder(chat_id, content, remind_at):
    await db_query(
        """INSERT INTO jarvis_reminders(owner_id, chat_id, content, remind_at)
        VALUES(%s, %s, %s, %s)""",
        (OWNER_ID, chat_id, content, remind_at),
    )


async def get_reminders():
    return await db_query(
        "SELECT * FROM jarvis_reminders WHERE owner_id=%s AND sent=FALSE ORDER BY remind_at ASC",
        (OWNER_ID,), fetch=True,
    )


async def delete_reminder(reminder_id):
    return await db_query("DELETE FROM jarvis_reminders WHERE id=%s AND owner_id=%s", (reminder_id, OWNER_ID))


async def reminder_loop(application):
    while True:
        try:
            now = datetime.now(timezone.utc)
            reminders = await db_query(
                """SELECT * FROM jarvis_reminders WHERE owner_id=%s AND sent=FALSE
                AND remind_at <= %s ORDER BY remind_at ASC""",
                (OWNER_ID, now), fetch=True,
            )
            for reminder in reminders:
                try:
                    await application.bot.send_message(
                        chat_id=reminder["chat_id"],
                        text="⏰ Напоминание!\n\n" + reminder["content"],
                    )
                    await db_query(
                        "UPDATE jarvis_reminders SET sent=TRUE WHERE id=%s AND owner_id=%s",
                        (reminder["id"], OWNER_ID),
                    )
                except Exception:
                    logger.exception("Не удалось отправить напоминание #%s", reminder["id"])
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("Ошибка reminder_loop")
        await asyncio.sleep(30)


async def natural_reminder(update, context, text):
    lowered = text.lower()
    if not any(word in lowered for word in ("напомни", "напоминание", "напомнить")):
        return False
    remind_at = parse_reminder(text)
    if not remind_at:
        await update.effective_message.reply_text(
            "Не понял время. Например: «Напомни завтра в 09:00 проверить почту»."
        )
        return True
    content = re.sub(r"напомни|напомнить|напоминание", "", text, flags=re.I)
    content = re.sub(r"через\s+\d+\s+(минут\w*|час\w*|дн\w*)", "", content, flags=re.I)
    content = re.sub(r"(сегодня|завтра|послезавтра)\s+в\s+\d{1,2}:\d{2}", "", content, flags=re.I)
    content = content.strip(" ,.!?") or "Выполнить запланированное дело"
    await add_reminder(update.effective_chat.id, content, remind_at)
    await update.effective_message.reply_text(
        "✅ Напоминание создано на " + remind_at.astimezone(LOCAL_TZ).strftime("%d.%m.%Y %H:%M")
    )
    return True


# ============================================================
# CALCULATOR
# ============================================================

_ALLOWED_OPERATORS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod, ast.Pow: operator.pow, ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


def safe_calculate(expression):
    if len(expression) > 200:
        raise ValueError("Слишком длинное выражение")
    tree = ast.parse(expression, mode="eval")
    if sum(1 for _ in ast.walk(tree)) > 100:
        raise ValueError("Слишком сложное выражение")

    def checked(value):
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError("Результат не является конечным числом")
        if abs(value) > 10**100:
            raise ValueError("Слишком большое число")
        return value

    def evaluate(node):
        if isinstance(node, ast.Expression):
            return evaluate(node.body)
        if isinstance(node, ast.Constant):
            if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
                raise ValueError("Недопустимое значение")
            return checked(node.value)
        if isinstance(node, ast.BinOp):
            op_type = type(node.op)
            if op_type not in _ALLOWED_OPERATORS:
                raise ValueError("Операция запрещена")
            left, right = evaluate(node.left), evaluate(node.right)
            if op_type is ast.Pow and (abs(right) > 10 or abs(left) > 10**10):
                raise ValueError("Слишком большая степень")
            return checked(_ALLOWED_OPERATORS[op_type](left, right))
        if isinstance(node, ast.UnaryOp):
            op_type = type(node.op)
            if op_type not in _ALLOWED_OPERATORS:
                raise ValueError("Операция запрещена")
            return checked(_ALLOWED_OPERATORS[op_type](evaluate(node.operand)))
        raise ValueError("Недопустимое выражение")

    return evaluate(tree)


# ============================================================
# WEB SEARCH / WEBPAGE READER
# ============================================================

def web_search(query, max_results=5):
    with DDGS() as ddgs:
        return list(ddgs.text(query, max_results=max_results))


async def format_search_results(query):
    results = await asyncio.to_thread(web_search, query)
    if not results:
        return "Ничего не найдено."
    output = [f"🔎 Результаты поиска: {html.escape(query)}\n"]
    for item in results:
        title = html.escape(item.get("title", "Без названия"))
        body = html.escape(item.get("body", ""))
        link = item.get("href", "")
        parsed = urlparse(link)
        if parsed.scheme not in ("http", "https") or not parsed.netloc:
            output.append(f"<b>{title}</b>\n{body}")
            continue
        safe_link = html.escape(link, quote=True)
        output.append(f'<b>{title}</b>\n{body}\n<a href="{safe_link}">Открыть источник</a>')
    return "\n\n".join(output)


async def read_webpage(url):
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        return "Разрешены только корректные HTTP- и HTTPS-ссылки."
    if parsed.username or parsed.password:
        return "Ссылки с логином или паролем не поддерживаются."
    try:
        port = parsed.port or (443 if parsed.scheme == "https" else 80)
        addresses = await asyncio.to_thread(socket.getaddrinfo, parsed.hostname, port, 0, socket.SOCK_STREAM)
        if not addresses:
            return "Не удалось определить адрес сайта."
        for address in addresses:
            ip = ipaddress.ip_address(address[4][0])
            if not ip.is_global:
                return "Доступ к этому адресу запрещён."
        async with httpx.AsyncClient(
            timeout=20, follow_redirects=False,
            headers={"User-Agent": "JARVIS Assistant"},
        ) as client:
            response = await client.get(url)
            if response.is_redirect:
                return "Перенаправления не поддерживаются."
            response.raise_for_status()
            if len(response.content) > 3 * 1024 * 1024:
                return "Страница слишком большая."
        soup = BeautifulSoup(response.text, "html.parser")
        for element in soup(["script", "style", "nav", "footer", "header"]):
            element.decompose()
        return soup.get_text(separator=" ", strip=True)[:15000]
    except Exception as error:
        logger.exception("Ошибка чтения страницы")
        return f"Не удалось прочитать страницу: {error}"


# ============================================================
# WEATHER / TRANSLATION / PDF
# ============================================================

async def get_weather(city):
    try:
        url = f"https://wttr.in/{quote(city)}?format=j1"
        async with httpx.AsyncClient(timeout=20) as client:
            response = await client.get(url)
            response.raise_for_status()
            data = response.json()
        current = data["current_condition"][0]
        return (
            f"🌤 Погода: {city}\n\nТемпература: {current['temp_C']}°C\n"
            f"Ощущается как: {current['FeelsLikeC']}°C\n"
            f"Состояние: {current['weatherDesc'][0]['value']}\n"
            f"Влажность: {current['humidity']}%\nВетер: {current['windspeedKmph']} км/ч"
        )
    except Exception:
        logger.exception("Ошибка получения погоды")
        return "Не удалось получить погоду."


async def translate_text(text):
    prompt = f"""Переведи следующий текст на русский язык.
Если текст уже на русском, переведи его на английский.
Сохрани смысл и форматирование.

Текст:
{text}"""
    return await ai_request_with_fallback(prompt)


async def read_document(update, context):
    message = update.effective_message
    if not message or not message.document:
        return
    document = message.document
    if document.file_size and document.file_size > 10 * 1024 * 1024:
        await message.reply_text("Файл слишком большой. Максимальный размер — 10 МБ.")
        return
    if not (document.file_name or "").lower().endswith(".pdf"):
        await message.reply_text("Пока поддерживаются PDF-документы.")
        return
    try:
        file = await context.bot.get_file(document.file_id)
        file_bytes = await file.download_as_bytearray()
        reader = PdfReader(io.BytesIO(file_bytes))
        text = "\n".join((page.extract_text() or "") for page in reader.pages[:30])
        if not text.strip():
            await message.reply_text("Не удалось извлечь текст из PDF.")
            return
        answer = await ai_request_with_fallback(
            "Проанализируй документ и кратко объясни его содержание. "
            "Выдели главные мысли и важные детали.\n\n" + text[:20000]
        )
        await message.reply_text(answer[:4000])
    except Exception:
        logger.exception("Ошибка чтения документа")
        await message.reply_text("Не удалось обработать документ.")


# ============================================================
# CHAT HISTORY / LEARNING MODE
# ============================================================

async def get_history():
    rows = await db_query(
        """SELECT role, content FROM jarvis_history WHERE owner_id=%s
        ORDER BY created_at DESC, id DESC LIMIT 20""",
        (OWNER_ID,), fetch=True,
    )
    return rows


async def save_history(role, content):
    await db_query(
        "INSERT INTO jarvis_history(owner_id, role, content) VALUES(%s, %s, %s)",
        (OWNER_ID, role, content),
    )


async def clear_history():
    await db_query("DELETE FROM jarvis_history WHERE owner_id=%s", (OWNER_ID,))


async def get_learning_mode():
    rows = await db_query("SELECT learning_mode FROM jarvis_settings WHERE owner_id=%s", (OWNER_ID,), fetch=True)
    if not rows:
        await db_query(
            "INSERT INTO jarvis_settings(owner_id, learning_mode) VALUES(%s, TRUE) ON CONFLICT(owner_id) DO NOTHING",
            (OWNER_ID,),
        )
        return True
    return rows[0]["learning_mode"]


async def set_learning_mode(enabled):
    await db_query(
        """INSERT INTO jarvis_settings(owner_id, learning_mode) VALUES(%s, %s)
        ON CONFLICT(owner_id) DO UPDATE SET learning_mode=EXCLUDED.learning_mode""",
        (OWNER_ID, enabled),
    )


async def ask_gemini(user_text):
    history = await get_history()
    memory_rows = await get_memory()
    memory_text = "\n".join(row["content"] for row in memory_rows)
    system_instruction = f"""Ты — J.A.R.V.I.S., персональный цифровой ассистент.
Ты спокойный, умный и внимательный. Общайся естественно и уверенно.
Используй русский язык, если пользователь не просит другой.
Учитывай контекст предыдущих сообщений. Не заставляй повторять известную информацию.
Если не знаешь ответа, честно скажи. Не выдумывай факты.
Объясняй сложное понятным языком и разбивай сложные задачи на этапы.

Известная информация о владельце:
{memory_text}"""
    contents = []
    for row in reversed(history):
        if row["role"] in ("user", "assistant"):
            contents.append({
                "role": "model" if row["role"] == "assistant" else "user",
                "parts": [{"text": row["content"]}],
            })
    contents.append({"role": "user", "parts": [{"text": user_text}]})
    try:
        answer = await ai_request_with_fallback(contents=contents, system_instruction=system_instruction)
    except Exception:
        logger.exception("Обе модели не смогли обработать запрос")
        return "Сейчас ИИ временно недоступен. Попробуй немного позже."
    await save_history("user", user_text)
    await save_history("assistant", answer)
    return answer


# ============================================================
# MEMORY CONFIRMATION
# ============================================================

async def handle_memory_confirmation(update, text):
    lowered = text.lower().strip()
    if lowered in ("да", "подтверждаю", "сохрани", "запомни"):
        pending = await get_pending_memory()
        if not pending:
            return False
        result = await confirm_memory()
        await update.effective_message.reply_text(
            "✅ Информация сохранена в память." if result
            else "Не удалось сохранить это предложение."
        )
        return True
    if lowered in ("нет", "не сохраняй", "отмена", "отклонить"):
        pending = await get_pending_memory()
        if not pending:
            return False
        await reject_memory()
        await update.effective_message.reply_text("Хорошо, не буду сохранять эту информацию.")
        return True
    return False


# ============================================================
# HELP AND COMMANDS
# ============================================================

HELP_TEXT = """
🤖 <b>J.A.R.V.I.S. — команды</b>

<b>Основное</b>
/start — запуск
/help — помощь
/status — состояние
/clear — очистить историю

<b>Память</b>
/remember текст — сохранить факт
/memory — показать память
/memory_pending — ожидающие подтверждения
/memory_yes — подтвердить последнее предложение
/memory_no — отклонить последнее предложение
/memory_search текст — поиск по памяти
/forget ID — удалить факт

<b>Заметки</b>
/note текст — создать заметку
/notes — список заметок
/delnote ID — удалить заметку

<b>Задачи</b>
/task текст — создать задачу
/tasks — список задач
/today — задачи на сегодня
/week — задачи на неделю
/overdue — просроченные задачи
/plan — составить план
/done ID — завершить задачу
/deltask ID — удалить задачу

<b>Напоминания</b>
/remind время текст — создать напоминание
/reminders — список напоминаний
/delremind ID — удалить напоминание

<b>Инструменты</b>
/calc выражение — калькулятор
/search запрос — поиск в интернете
/weather город — погода
/translate текст — перевод
/image описание — генерация изображения

<b>Режим обучения</b>
/learn_on — включить предложения памяти
/learn_off — выключить предложения памяти

Также можно просто писать мне обычным сообщением.
"""


async def handle_command(update, context):
    message = update.effective_message
    if not message or not message.text:
        return False
    text = message.text.strip()
    command = text.split()[0].split("@")[0].lower()
    argument = text.partition(" ")[2].strip()

    if command == "/start":
        await message.reply_text(
            "🔷 J.A.R.V.I.S. ONLINE\n\nЗдравствуйте! Система успешно запущена.\n\n"
            "🧠 ИИ: Gemini с резервным Groq\n🗄 База данных: Neon PostgreSQL\n"
            "🎨 Генерация изображений: Cloudflare\n🟢 Статус: основные системы готовы.\n\n"
            "Чем могу помочь?\n\n" + HELP_TEXT, parse_mode="HTML",
        )
    elif command == "/help":
        await message.reply_text(HELP_TEXT, parse_mode="HTML")
    elif command == "/status":
        await message.reply_text(
            "🟢 J.A.R.V.I.S. работает.\n"
            f"Gemini: {'настроен' if GEMINI_API_KEY else 'не настроен'}\n"
            f"Groq: {'настроен' if GROQ_API_KEY else 'не настроен'}\n"
            f"Neon PostgreSQL: {'настроен' if DATABASE_URL else 'не настроен'}\n"
            f"Cloudflare: {'настроен' if CLOUDFLARE_API_TOKEN and CLOUDFLARE_ACCOUNT_ID else 'не настроен'}"
        )
    elif command == "/clear":
        await clear_history()
        await message.reply_text("История разговора очищена.")
    elif command == "/remember":
        if not argument:
            await message.reply_text("Использование: /remember текст")
        else:
            ok = await remember_fact(argument)
            await message.reply_text("✅ Сохранено в память." if ok else "Эту информацию нельзя сохранять в памяти.")
    elif command in ("/memory", "/memory_pending", "/notes", "/tasks", "/today", "/week", "/overdue", "/reminders"):
        if command == "/memory":
            rows = await get_memory()
            empty = "Память пока пуста."
            render = lambda r: f'#{r["id"]}: {r["content"]}'
        elif command == "/memory_pending":
            rows = await get_pending_memory()
            empty = "Нет предложений для сохранения."
            render = lambda r: f'#{r["id"]}: {r["content"]}'
        elif command == "/notes":
            rows = await get_notes()
            empty = "Заметок пока нет."
            render = lambda r: f'#{r["id"]}: {r["content"]}'
        elif command == "/tasks":
            rows = await get_tasks()
            await message.reply_text(format_task_list(rows))
            return True
        elif command == "/today":
            rows = await get_today_tasks()
            await message.reply_text(format_task_list(rows, "На сегодня задач нет."))
            return True
        elif command == "/week":
            rows = await get_week_tasks()
            await message.reply_text(format_task_list(rows, "На эту неделю задач нет."))
            return True
        elif command == "/overdue":
            rows = await get_overdue_tasks()
            await message.reply_text(format_task_list(rows, "Просроченных задач нет."))
            return True
        else:
            rows = await get_reminders()
            empty = "Напоминаний пока нет."
            render = lambda r: f'#{r["id"]}: {r["content"]}\nВремя: {r["remind_at"].astimezone(LOCAL_TZ):%d.%m.%Y %H:%M}'
        if not rows:
            await message.reply_text(empty)
        else:
            suffix = "\n\nПодтвердить: /memory_yes\nОтклонить: /memory_no" if command == "/memory_pending" else ""
            await message.reply_text("\n\n".join(render(row) for row in rows)[:3900] + suffix)
    elif command == "/memory_yes":
        result = await confirm_memory()
        await message.reply_text("Информация сохранена." if result else "Нет ожидающих предложений или сохранить их нельзя.")
    elif command == "/memory_no":
        result = await reject_memory()
        await message.reply_text("Предложение отклонено." if result else "Нет ожидающих предложений.")
    elif command == "/memory_search":
        if not argument:
            await message.reply_text("Использование: /memory_search текст")
        else:
            rows = await search_memory(argument)
            await message.reply_text("\n\n".join(f'#{r["id"]}: {r["content"]}' for r in rows)[:4000] if rows else "Ничего не найдено.")
    elif command in ("/forget", "/delnote", "/done", "/deltask", "/delremind"):
        try:
            item_id = int(argument)
            if command == "/forget":
                count, label = await forget_memory(item_id), "Факт"
            elif command == "/delnote":
                count, label = await delete_note(item_id), "Заметка"
            elif command == "/done":
                count, label = await complete_task(item_id), "Задача"
            elif command == "/deltask":
                count, label = await delete_task(item_id), "Задача"
            else:
                count, label = await delete_reminder(item_id), "Напоминание"
            action = "обновлён(а)" if command == "/done" else "удалён(а)"
            await message.reply_text(f"{label} {action}." if count else f"Не найдено: ID {item_id}.")
        except ValueError:
            await message.reply_text(f"Использование: {command} ID")
    elif command == "/note":
        if not argument:
            await message.reply_text("Использование: /note текст")
        else:
            await add_note(argument)
            await message.reply_text("📝 Заметка сохранена.")
    elif command == "/task":
        if not argument:
            await message.reply_text("Использование: /task текст")
        else:
            due_at = parse_task_date(argument)
            priority = "high" if "высокий приоритет" in argument.lower() else ("low" if "низкий приоритет" in argument.lower() else "medium")
            await add_task(argument, due_at=due_at, priority=priority)
            await message.reply_text("✅ Задача добавлена.")
    elif command == "/plan":
        await message.reply_text("Составляю план...")
        await message.reply_text((await generate_plan_summary())[:4000])
    elif command == "/remind":
        remind_at = parse_reminder(argument)
        if not remind_at:
            await message.reply_text("Пример: /remind завтра в 09:00 Проверить почту")
        else:
            content = re.sub(r"через\s+\d+\s+(минут\w*|час\w*|дн\w*)", "", argument, flags=re.I)
            content = re.sub(r"(сегодня|завтра|послезавтра)\s+в\s+\d{1,2}:\d{2}", "", content, flags=re.I).strip()
            await add_reminder(update.effective_chat.id, content or "Выполнить задачу", remind_at)
            await message.reply_text("⏰ Напоминание создано.")
    elif command == "/calc":
        try:
            if not argument:
                raise ValueError("Пример: /calc 15 * (4 + 2)")
            await message.reply_text(f"🧮 Результат: {safe_calculate(argument)}")
        except Exception as error:
            await message.reply_text(f"Ошибка вычисления: {error}")
    elif command == "/search":
        if not argument:
            await message.reply_text("Использование: /search запрос")
        else:
            result = await format_search_results(argument)
            await message.reply_text(result[:4000], parse_mode="HTML", disable_web_page_preview=True)
    elif command == "/weather":
        await message.reply_text(await get_weather(argument) if argument else "Использование: /weather город")
    elif command == "/translate":
        if not argument:
            await message.reply_text("Использование: /translate текст")
        else:
            await message.reply_text((await translate_text(argument))[:4000])
    elif command == "/image":
        if not argument:
            await message.reply_text("Использование: /image описание изображения")
        else:
            await message.reply_text("🎨 Создаю изображение...")
            image_data, error = await generate_image(argument)
            if error:
                await message.reply_text(error)
            else:
                from io import BytesIO
                image_file = BytesIO(image_data)
                image_file.name = "jarvis_image.png"
                await message.reply_photo(photo=image_file, caption="J.A.R.V.I.S. | Персональный цифровой ассистент")
    elif command == "/learn_on":
        await set_learning_mode(True)
        await message.reply_text("Режим предложений памяти включён.")
    elif command == "/learn_off":
        await set_learning_mode(False)
        await message.reply_text("Режим предложений памяти выключен.")
    else:
        return False
    return True


# ============================================================
# MESSAGE PROCESSING
# ============================================================

async def process_owner_text(update, context):
    message = update.effective_message
    if not message or not message.text:
        return
    text = message.text.strip()
    if await handle_command(update, context):
        return
    if await handle_memory_confirmation(update, text):
        return
    if await natural_reminder(update, context, text):
        return
    try:
        answer = await ask_gemini(text)
        await message.reply_text(answer[:4000])
        if await get_learning_mode():
            await extract_memory_candidate(text)
            pending = await get_pending_memory()
            if pending:
                latest = pending[0]
                await message.reply_text(
                    "🧠 Я заметил информацию, которую можно сохранить в память:\n\n"
                    f"«{latest['content']}»\n\nСохранить? Ответь «да» или «нет»."
                )
    except Exception:
        logger.exception("Ошибка обработки сообщения владельца")
        await message.reply_text("Произошла ошибка. Попробуй ещё раз позже.")

async def handle_business_access_command(update, context):
    message = update.effective_message
    if not message or not message.text:
        return False
    if not message.from_user or message.from_user.id != OWNER_ID:
        return False
    if not message.business_connection_id:
        return False
    command = message.text.strip().split()[0].split("@")[0].lower()
    if command not in ("/allow", "/deny", "/allowed"):
        return False
    connection_id = message.business_connection_id
    chat_id = message.chat_id
    try:
        with db_connect() as conn:
            with conn.cursor() as cur:
                if command == "/allow":
                    cur.execute(
                        """
                        INSERT INTO jarvis_business_allowed
                        (owner_id, business_connection_id, chat_id)
                        VALUES (%s, %s, %s)
                        ON CONFLICT (owner_id, business_connection_id, chat_id)
                        DO NOTHING
                        """,
                        (OWNER_ID, connection_id, chat_id),
                    )
                    reply = "✅ Этому собеседнику разрешено общение с J.A.R.V.I.S."
                elif command == "/deny":
                    cur.execute(
                        """
                        DELETE FROM jarvis_business_allowed
                        WHERE owner_id = %s
                        AND business_connection_id = %s
                        AND chat_id = %s
                        """,
                        (OWNER_ID, connection_id, chat_id),
                    )
                    reply = "🚫 Доступ этого собеседника закрыт."
                else:
                    cur.execute(
                        """
                        SELECT chat_id
                        FROM jarvis_business_allowed
                        WHERE owner_id = %s
                        AND business_connection_id = %s
                        ORDER BY created_at DESC
                        """,
                        (OWNER_ID, connection_id),
                    )
                    rows = cur.fetchall()
                    if rows:
                        reply = "✅ Разрешённые чаты:\n" + "\n".join(
                            str(row["chat_id"]) for row in rows
                        )
                    else:
                        reply = "Пока нет разрешённых чатов."
            conn.commit()
        await context.bot.send_message(
            chat_id=chat_id,
            text=reply,
            business_connection_id=connection_id,
        )
    except Exception:
        logger.exception("Ошибка управления Business-доступом")
        await message.reply_text("Не удалось изменить разрешения.")
    return True
async def process_business_text(update, context):
    message = update.effective_message
    if not message or not message.text:
        return
    if not message.business_connection_id:
        return
    if not message.from_user:
        return
    # Не отвечаем на собственные сообщения владельца
    if message.from_user.id == OWNER_ID:
        return
    owner_id = OWNER_ID
    connection_id = message.business_connection_id
    chat_id = message.chat_id
    user_text = message.text.strip()
    try:
        with db_connect() as conn:
            with conn.cursor() as cur:
                # Проверяем разрешение на общение
                cur.execute(
                    """
                    SELECT 1
                    FROM jarvis_business_allowed
                    WHERE owner_id = %s
                    AND business_connection_id = %s
                    AND chat_id = %s
                    LIMIT 1
                    """,
                    (owner_id, connection_id, chat_id),
                )
                allowed = cur.fetchone()
                if not allowed:
                    return
                # Получаем историю только этого собеседника
                cur.execute(
                    """
                    SELECT role, content
                    FROM jarvis_business_history
                    WHERE owner_id = %s
                    AND business_connection_id = %s
                    AND chat_id = %s
                    ORDER BY created_at DESC, id DESC
                    LIMIT 20
                    """,
                    (owner_id, connection_id, chat_id),
                )
                rows = cur.fetchall()
        history = [
    {
        "role": "model" if row["role"] == "assistant" else row["role"],
        "parts": [{"text": row["content"]}],
    }
    for row in reversed(rows)
]
        history.append({
            "role": "user",
            "parts": [{"text": user_text}],
        })
        system_instruction = """
Ты — J.A.R.V.I.S., цифровой ассистент владельца Telegram-аккаунта.
Общайся естественно, дружелюбно и грамотно.
Поддерживай контекст разговора с конкретным собеседником.
Не используй личную память владельца и сведения из других чатов.
Не выдавай себя за человека или за владельца аккаунта.
Если спрашивают, кто отвечает, честно скажи, что ты цифровой ассистент.
Не выдумывай личные сведения владельца, его решения,
цены, обещания, наличие товаров или условия услуг.
Если не знаешь ответа, честно сообщи об этом.
"""
        answer = await ai_request_with_fallback(
            contents=history,
            system_instruction=system_instruction,
        )
        with db_connect() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO jarvis_business_history
                    (owner_id, business_connection_id, chat_id, role, content)
                    VALUES (%s, %s, %s, %s, %s)
                    """,
                    (owner_id, connection_id, chat_id, "user", user_text),
                )
                cur.execute(
                    """
                    INSERT INTO jarvis_business_history
                    (owner_id, business_connection_id, chat_id, role, content)
                    VALUES (%s, %s, %s, %s, %s)
                    """,
                    (owner_id, connection_id, chat_id, "assistant", answer),
                )
            conn.commit()
        await context.bot.send_message(
            chat_id=chat_id,
            text=answer[:4000],
            business_connection_id=connection_id,
        )
    except Exception:
        logger.exception("Ошибка обработки Telegram Business сообщения")


async def update_router(update, context):
    message = update.effective_message

    if not message:
        return

    if message.document:
        if message.from_user and message.from_user.id == OWNER_ID:
            await read_document(update, context)
        return

    if not message.text:
        return

    # Telegram Business
    if message.business_connection_id:

        # Команды владельца для управления доступом
        if message.from_user and message.from_user.id == OWNER_ID:
            await handle_business_access_command(update, context)
            return

        # Не обрабатываем сообщения без отправителя
        if not message.from_user:
            return

        # Обрабатываем сообщения собеседников
        await process_business_text(update, context)
        return

    # Обычный личный чат с владельцем
    if message.from_user and message.from_user.id == OWNER_ID:
        await process_owner_text(update, context)


# ============================================================
# TELEGRAM / FASTAPI / RENDER
# ============================================================

telegram_application = Application.builder().token(TELEGRAM_BOT_TOKEN).build()
telegram_application.add_handler(TypeHandler(Update, update_router))
reminder_task = None


@asynccontextmanager
async def lifespan(app):
    global reminder_task
    logger.info("Запуск J.A.R.V.I.S.")
    await asyncio.to_thread(init_database_sync)
    await telegram_application.initialize()
    await telegram_application.start()
    if TELEGRAM_WEBHOOK_URL:
        webhook_kwargs = {
            "url": TELEGRAM_WEBHOOK_URL,
            "allowed_updates": Update.ALL_TYPES,
        }
        if TELEGRAM_WEBHOOK_SECRET:
            webhook_kwargs["secret_token"] = TELEGRAM_WEBHOOK_SECRET
        await telegram_application.bot.set_webhook(**webhook_kwargs)
    reminder_task = asyncio.create_task(reminder_loop(telegram_application))
    logger.info("J.A.R.V.I.S. запущен")
    try:
        yield
    finally:
        if reminder_task:
            reminder_task.cancel()
            try:
                await reminder_task
            except asyncio.CancelledError:
                pass
        await telegram_application.stop()
        await telegram_application.shutdown()
        logger.info("J.A.R.V.I.S. остановлен")


app = FastAPI(lifespan=lifespan)


@app.get("/")
async def home():
    return {"status": "online", "name": "J.A.R.V.I.S."}


@app.get("/health")
async def health():
    return {"status": "healthy"}


@app.post("/telegram")
async def telegram_webhook(request: Request):
    if TELEGRAM_WEBHOOK_SECRET:
        supplied = request.headers.get("X-Telegram-Bot-Api-Secret-Token", "")
        if supplied != TELEGRAM_WEBHOOK_SECRET:
            raise HTTPException(status_code=403, detail="Invalid webhook secret")
    try:
        data = await request.json()
        update = Update.de_json(data, telegram_application.bot)
        await telegram_application.process_update(update)
        return {"ok": True}
    except HTTPException:
        raise
    except Exception:
        logger.exception("Ошибка Telegram webhook")
        raise HTTPException(status_code=500, detail="Webhook processing failed")
