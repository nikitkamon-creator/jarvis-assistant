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

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s"
)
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

if not TELEGRAM_BOT_TOKEN:
    raise RuntimeError("TELEGRAM_BOT_TOKEN не задан")

if not DATABASE_URL:
    raise RuntimeError("DATABASE_URL не задан")

if not OWNER_ID:
    raise RuntimeError("OWNER_ID не задан")

if not GEMINI_API_KEY and not GROQ_API_KEY:
    raise RuntimeError(
        "Нужно задать хотя бы один ключ: "
        "GEMINI_API_KEY или GROQ_API_KEY"
    )


# ============================================================
# DATABASE
# ============================================================

def db_connect():
    return psycopg.connect(
        DATABASE_URL,
        connect_timeout=15,
        row_factory=dict_row
    )


def db_query_sync(query, params=(), fetch=False):
    with db_connect() as conn:
        with conn.cursor() as cur:
            cur.execute(query, params)
            result = cur.fetchall() if fetch else cur.rowcount
        conn.commit()
        return result


async def db_query(query, params=(), fetch=False):
    return await asyncio.to_thread(
        db_query_sync,
        query,
        params,
        fetch
    )


def init_database_sync():
    statements = [
        """CREATE TABLE IF NOT EXISTS jarvis_memory (
            id SERIAL PRIMARY KEY,
            owner_id BIGINT NOT NULL,
            content TEXT NOT NULL,
            category TEXT DEFAULT 'general',
            created_at TIMESTAMPTZ DEFAULT NOW()
        )""",

        """CREATE TABLE IF NOT EXISTS jarvis_memory_pending (
            id SERIAL PRIMARY KEY,
            owner_id BIGINT NOT NULL,
            content TEXT NOT NULL,
            category TEXT DEFAULT 'general',
            created_at TIMESTAMPTZ DEFAULT NOW()
        )""",

        """CREATE TABLE IF NOT EXISTS jarvis_notes (
            id SERIAL PRIMARY KEY,
            owner_id BIGINT NOT NULL,
            content TEXT NOT NULL,
            created_at TIMESTAMPTZ DEFAULT NOW()
        )""",

        """CREATE TABLE IF NOT EXISTS jarvis_tasks (
            id SERIAL PRIMARY KEY,
            owner_id BIGINT NOT NULL,
            content TEXT NOT NULL,
            completed BOOLEAN DEFAULT FALSE,
            created_at TIMESTAMPTZ DEFAULT NOW(),
            due_at TIMESTAMPTZ,
            priority TEXT DEFAULT 'medium',
            category TEXT DEFAULT 'general'
        )""",

        """CREATE TABLE IF NOT EXISTS jarvis_reminders (
            id SERIAL PRIMARY KEY,
            owner_id BIGINT NOT NULL,
            chat_id BIGINT NOT NULL,
            content TEXT NOT NULL,
            remind_at TIMESTAMPTZ NOT NULL,
            sent BOOLEAN DEFAULT FALSE,
            created_at TIMESTAMPTZ DEFAULT NOW()
        )""",

        """CREATE TABLE IF NOT EXISTS jarvis_history (
            id SERIAL PRIMARY KEY,
            owner_id BIGINT NOT NULL,
            role TEXT NOT NULL,
            content TEXT NOT NULL,
            created_at TIMESTAMPTZ DEFAULT NOW()
        )""",

        """CREATE TABLE IF NOT EXISTS jarvis_settings (
            owner_id BIGINT PRIMARY KEY,
            learning_mode BOOLEAN DEFAULT TRUE
        )""",

        "ALTER TABLE jarvis_tasks ADD COLUMN IF NOT EXISTS due_at TIMESTAMPTZ",
        "ALTER TABLE jarvis_tasks ADD COLUMN IF NOT EXISTS priority TEXT DEFAULT 'medium'",
        "ALTER TABLE jarvis_tasks ADD COLUMN IF NOT EXISTS category TEXT DEFAULT 'general'",
        "ALTER TABLE jarvis_memory ADD COLUMN IF NOT EXISTS category TEXT DEFAULT 'general'",
        "ALTER TABLE jarvis_memory_pending ADD COLUMN IF NOT EXISTS category TEXT DEFAULT 'general'",

        """CREATE INDEX IF NOT EXISTS idx_jarvis_tasks_plan
        ON jarvis_tasks(owner_id, due_at)""",

        """CREATE INDEX IF NOT EXISTS idx_jarvis_memory_pending
        ON jarvis_memory_pending(owner_id)""",

        """CREATE INDEX IF NOT EXISTS idx_jarvis_history_owner_time
        ON jarvis_history(owner_id, created_at DESC, id DESC)""",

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

        """CREATE TABLE IF NOT EXISTS jarvis_business_connections (
            business_connection_id TEXT PRIMARY KEY,
            owner_id BIGINT NOT NULL,
            business_user_id BIGINT NOT NULL,
            is_enabled BOOLEAN NOT NULL DEFAULT FALSE,
            can_reply BOOLEAN NOT NULL DEFAULT FALSE,
            updated_at TIMESTAMPTZ DEFAULT NOW()
        )""",

        """CREATE TABLE IF NOT EXISTS jarvis_processed_updates (
            update_id BIGINT PRIMARY KEY,
            processed_at TIMESTAMPTZ DEFAULT NOW()
        )""",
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


async def gemini_request(
    prompt=None,
    contents=None,
    system_instruction=None
):
    if not GEMINI_API_KEY:
        raise RuntimeError("GEMINI_API_KEY не задан")

    url = (
        f"https://generativelanguage.googleapis.com/v1beta/"
        f"models/{GEMINI_MODEL}:generateContent"
    )

    headers = {
        "Content-Type": "application/json",
        "x-goog-api-key": GEMINI_API_KEY
    }

    payload = {
        "contents": contents or [
            {"role": "user", "parts": [{"text": prompt or ""}]}
        ],
        "generationConfig": {
            "temperature": 0.7,
            "maxOutputTokens": 4096
        },
    }

    if system_instruction:
        payload["systemInstruction"] = {
            "parts": [{"text": system_instruction}]
        }

    async with httpx.AsyncClient(timeout=90) as client:
        for attempt in range(3):
            try:
                response = await client.post(
                    url,
                    headers=headers,
                    json=payload
                )

                if response.status_code == 429:
                    try:
                        err = response.json().get("error", {})
                        details = json.dumps(err).lower()
                    except Exception:
                        details = response.text.lower()

                    quota_markers = (
                        "quota_exceeded",
                        "quota exceeded",
                        "free_tier_requests",
                        "daily limit",
                        "resource_exhausted",
                    )

                    if any(marker in details for marker in quota_markers):
                        raise GeminiQuotaExceeded(
                            "Квота Gemini исчерпана"
                        )

                if response.status_code in (429, 500, 502, 503, 504):
                    if attempt < 2:
                        logger.warning(
                            "Gemini HTTP %s, повтор %s/3",
                            response.status_code,
                            attempt + 1
                        )
                        await asyncio.sleep(2 ** attempt)
                        continue

                response.raise_for_status()

                data = response.json()

                try:
                    return data["candidates"][0]["content"]["parts"][0]["text"]
                except (KeyError, IndexError, TypeError):
                    block_reason = data.get(
                        "promptFeedback", {}
                    ).get("blockReason")

                    logger.error(
                        "Неожиданный ответ Gemini: %s",
                        data
                    )

                    return (
                        "Gemini не вернул текстовый ответ. "
                        f"Причина: {block_reason or 'неизвестна'}"
                    )

            except GeminiQuotaExceeded:
                raise

            except asyncio.CancelledError:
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
        messages.append({
            "role": "system",
            "content": system_instruction
        })

    for item in contents:
        role = (
            "assistant"
            if item.get("role") == "model"
            else item.get("role")
        )

        if role not in ("user", "assistant"):
            continue

        text = "\n".join(
            part.get("text", "")
            for part in item.get("parts", [])
        )

        if text:
            messages.append({
                "role": role,
                "content": text
            })

    if not messages:
        raise ValueError("Для Groq не сформировано сообщение")

    payload = {
        "model": GROQ_MODEL,
        "messages": messages,
        "temperature": 0.7,
        "max_tokens": 4096,
    }

    async with httpx.AsyncClient(timeout=90) as client:
        response = await client.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {GROQ_API_KEY}",
                "Content-Type": "application/json"
            },
            json=payload,
        )

        response.raise_for_status()
        data = response.json()

        return data["choices"][0]["message"]["content"]


async def ai_request_with_fallback(
    prompt=None,
    contents=None,
    system_instruction=None
):
    if contents is None:
        contents = [
            {"role": "user", "parts": [{"text": prompt or ""}]}
        ]

    if GEMINI_API_KEY:
        try:
            return await gemini_request(
                prompt,
                contents,
                system_instruction
            )

        except asyncio.CancelledError:
            raise

        except Exception as gemini_error:
            if not GROQ_API_KEY:
                raise

            logger.warning(
                "Gemini недоступен, переключаюсь на Groq: %s",
                gemini_error
            )

    if GROQ_API_KEY:
        return await groq_request(
            contents,
            system_instruction
        )

    raise RuntimeError("Не настроен ни один ИИ-провайдер")
    # ============================================================
# IMAGE GENERATION
# ============================================================

async def generate_image(prompt):
    if not CLOUDFLARE_API_TOKEN or not CLOUDFLARE_ACCOUNT_ID:
        return None, "Cloudflare не настроен."

    url = (
        f"https://api.cloudflare.com/client/v4/accounts/"
        f"{CLOUDFLARE_ACCOUNT_ID}/ai/run/{CLOUDFLARE_MODEL}"
    )

    try:
        async with httpx.AsyncClient(timeout=120) as client:
            response = await client.post(
                url,
                headers={
                    "Authorization": f"Bearer {CLOUDFLARE_API_TOKEN}",
                    "Content-Type": "application/json"
                },
                json={"prompt": prompt},
            )

            if response.status_code != 200:
                logger.error(
                    "Cloudflare image error: %s %s",
                    response.status_code,
                    response.text[:500]
                )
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
    r"password",
    r"парол",
    r"api[_ -]?key",
    r"token",
    r"секрет",
    r"secret",
    r"паспорт",
    r"номер карты",
    r"bank account",
]


def is_sensitive_memory(text):
    lowered = text.lower()
    return any(
        re.search(pattern, lowered)
        for pattern in SENSITIVE_MEMORY_PATTERNS
    )


async def remember_fact(content, category="general"):
    if is_sensitive_memory(content):
        return False

    await db_query(
        """
        INSERT INTO jarvis_memory(owner_id, content, category)
        VALUES(%s, %s, %s)
        """,
        (OWNER_ID, content, category),
    )

    return True


async def propose_memory(content, category="general"):
    if is_sensitive_memory(content):
        return False

    await db_query(
        """
        INSERT INTO jarvis_memory_pending(owner_id, content, category)
        VALUES(%s, %s, %s)
        """,
        (OWNER_ID, content, category),
    )

    return True


async def get_pending_memory():
    return await db_query(
        """
        SELECT *
        FROM jarvis_memory_pending
        WHERE owner_id=%s
        ORDER BY created_at DESC, id DESC
        """,
        (OWNER_ID,),
        fetch=True,
    )


async def confirm_memory(memory_id=None):
    if memory_id is None:
        rows = await db_query(
            """
            SELECT *
            FROM jarvis_memory_pending
            WHERE owner_id=%s
            ORDER BY created_at DESC, id DESC
            LIMIT 1
            """,
            (OWNER_ID,),
            fetch=True,
        )
    else:
        rows = await db_query(
            """
            SELECT *
            FROM jarvis_memory_pending
            WHERE owner_id=%s AND id=%s
            """,
            (OWNER_ID, memory_id),
            fetch=True,
        )

    if not rows:
        return False

    item = rows[0]

    if not await remember_fact(item["content"], item["category"]):
        return False

    await db_query(
        """
        DELETE FROM jarvis_memory_pending
        WHERE id=%s AND owner_id=%s
        """,
        (item["id"], OWNER_ID),
    )

    return True


async def reject_memory(memory_id=None):
    if memory_id is None:
        rows = await db_query(
            """
            SELECT id
            FROM jarvis_memory_pending
            WHERE owner_id=%s
            ORDER BY created_at DESC, id DESC
            LIMIT 1
            """,
            (OWNER_ID,),
            fetch=True,
        )

        if not rows:
            return False

        memory_id = rows[0]["id"]

    return (
        await db_query(
            """
            DELETE FROM jarvis_memory_pending
            WHERE id=%s AND owner_id=%s
            """,
            (memory_id, OWNER_ID),
        )
    ) > 0


async def get_memory():
    return await db_query(
        """
        SELECT *
        FROM jarvis_memory
        WHERE owner_id=%s
        ORDER BY created_at DESC, id DESC
        LIMIT 100
        """,
        (OWNER_ID,),
        fetch=True,
    )


async def search_memory(query):
    return await db_query(
        """
        SELECT *
        FROM jarvis_memory
        WHERE owner_id=%s AND content ILIKE %s
        ORDER BY created_at DESC, id DESC
        """,
        (OWNER_ID, f"%{query}%"),
        fetch=True,
    )


async def forget_memory(memory_id):
    return await db_query(
        """
        DELETE FROM jarvis_memory
        WHERE id=%s AND owner_id=%s
        """,
        (memory_id, OWNER_ID),
    )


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
    await db_query(
        """
        INSERT INTO jarvis_notes(owner_id, content)
        VALUES(%s, %s)
        """,
        (OWNER_ID, content),
    )


async def get_notes():
    return await db_query(
        """
        SELECT *
        FROM jarvis_notes
        WHERE owner_id=%s
        ORDER BY created_at DESC, id DESC
        """,
        (OWNER_ID,),
        fetch=True,
    )


async def delete_note(note_id):
    return await db_query(
        """
        DELETE FROM jarvis_notes
        WHERE id=%s AND owner_id=%s
        """,
        (note_id, OWNER_ID),
    )


# ============================================================
# TASK PLANNER
# ============================================================

TASK_PRIORITIES = {
    "low": "Низкий",
    "medium": "Средний",
    "high": "Высокий"
}


async def add_task(
    content,
    due_at=None,
    priority="medium",
    category="general"
):
    if priority not in TASK_PRIORITIES:
        priority = "medium"

    await db_query(
        """
        INSERT INTO jarvis_tasks(
            owner_id, content, due_at, priority, category
        )
        VALUES(%s, %s, %s, %s, %s)
        """,
        (OWNER_ID, content, due_at, priority, category),
    )


async def get_tasks():
    return await db_query(
        """
        SELECT *
        FROM jarvis_tasks
        WHERE owner_id=%s
        ORDER BY completed ASC, due_at ASC NULLS LAST,
                 created_at DESC, id DESC
        """,
        (OWNER_ID,),
        fetch=True,
    )


async def complete_task(task_id):
    return await db_query(
        """
        UPDATE jarvis_tasks
        SET completed=TRUE
        WHERE id=%s AND owner_id=%s
        """,
        (task_id, OWNER_ID),
    )


async def delete_task(task_id):
    return await db_query(
        """
        DELETE FROM jarvis_tasks
        WHERE id=%s AND owner_id=%s
        """,
        (task_id, OWNER_ID),
    )


async def get_today_tasks():
    start = datetime.now(LOCAL_TZ).replace(
        hour=0,
        minute=0,
        second=0,
        microsecond=0
    )

    return await db_query(
        """
        SELECT *
        FROM jarvis_tasks
        WHERE owner_id=%s AND due_at >= %s AND due_at < %s
        ORDER BY completed ASC, due_at ASC
        """,
        (OWNER_ID, start, start + timedelta(days=1)),
        fetch=True,
    )


async def get_week_tasks():
    start = datetime.now(LOCAL_TZ).replace(
        hour=0,
        minute=0,
        second=0,
        microsecond=0
    )

    return await db_query(
        """
        SELECT *
        FROM jarvis_tasks
        WHERE owner_id=%s AND due_at >= %s AND due_at < %s
        ORDER BY completed ASC, due_at ASC
        """,
        (OWNER_ID, start, start + timedelta(days=7)),
        fetch=True,
    )


async def get_overdue_tasks():
    return await db_query(
        """
        SELECT *
        FROM jarvis_tasks
        WHERE owner_id=%s AND due_at < %s AND completed=FALSE
        ORDER BY due_at ASC
        """,
        (OWNER_ID, datetime.now(LOCAL_TZ)),
        fetch=True,
    )


def parse_task_date(text):
    now = datetime.now(LOCAL_TZ)

    relative = re.search(
        r"через\s+(\d+)\s+(минут\w*|час\w*|дн\w*)",
        text.lower()
    )

    if relative:
        amount = int(relative.group(1))
        unit = relative.group(2)

        if unit.startswith("минут"):
            return now + timedelta(minutes=amount)

        if unit.startswith("час"):
            return now + timedelta(hours=amount)

        return now + timedelta(days=amount)

    match = re.search(
        r"(сегодня|завтра|послезавтра)\s+в\s+(\d{1,2}):(\d{2})",
        text.lower()
    )

    if not match:
        return None

    day = match.group(1)
    hour = int(match.group(2))
    minute = int(match.group(3))

    if hour > 23 or minute > 59:
        return None

    target = now + timedelta(
        days={
            "сегодня": 0,
            "завтра": 1,
            "послезавтра": 2
        }[day]
    )

    target = target.replace(
        hour=hour,
        minute=minute,
        second=0,
        microsecond=0
    )

    return target if target > now else None


def format_task(task):
    status = "✅" if task["completed"] else "⬜"

    priority = TASK_PRIORITIES.get(
        task.get("priority", "medium"),
        "Средний"
    )

    due = task.get("due_at")

    due_text = (
        f" | 📅 {due.astimezone(LOCAL_TZ):%d.%m %H:%M}"
        if due else ""
    )

    return (
        f"{status} #{task['id']} — {task['content']}\n"
        f"   Приоритет: {priority}{due_text}"
    )


def format_task_list(rows, empty_text="Задач пока нет."):
    return (
        "\n\n".join(format_task(row) for row in rows)
        if rows else empty_text
    )


async def generate_plan_summary():
    tasks = await get_tasks()

    if not tasks:
        return "Пока нет задач для планирования."

    task_text = "\n".join(
        format_task(task)
        for task in tasks
    )

    return await ai_request_with_fallback(
        f"""Составь понятный план выполнения задач.
Учитывай сроки и приоритеты.
Не придумывай новые задачи.

Задачи:
{task_text}"""
    )


# ============================================================
# REMINDERS
# ============================================================

def parse_reminder(text):
    return parse_task_date(text)


async def add_reminder(chat_id, content, remind_at):
    await db_query(
        """
        INSERT INTO jarvis_reminders(
            owner_id, chat_id, content, remind_at
        )
        VALUES(%s, %s, %s, %s)
        """,
        (OWNER_ID, chat_id, content, remind_at),
    )


async def get_reminders():
    return await db_query(
        """
        SELECT *
        FROM jarvis_reminders
        WHERE owner_id=%s AND sent=FALSE
        ORDER BY remind_at ASC
        """,
        (OWNER_ID,),
        fetch=True,
    )


async def delete_reminder(reminder_id):
    return await db_query(
        """
        DELETE FROM jarvis_reminders
        WHERE id=%s AND owner_id=%s
        """,
        (reminder_id, OWNER_ID),
    )


async def reminder_loop(application):
    while True:
        try:
            now = datetime.now(timezone.utc)

            reminders = await db_query(
                """
                SELECT *
                FROM jarvis_reminders
                WHERE owner_id=%s AND sent=FALSE
                AND remind_at <= %s
                ORDER BY remind_at ASC
                """,
                (OWNER_ID, now),
                fetch=True,
            )

            for reminder in reminders:
                try:
                    await application.bot.send_message(
                        chat_id=reminder["chat_id"],
                        text="⏰ Напоминание!\n\n" + reminder["content"],
                    )

                    await db_query(
                        """
                        UPDATE jarvis_reminders
                        SET sent=TRUE
                        WHERE id=%s AND owner_id=%s
                        """,
                        (reminder["id"], OWNER_ID),
                    )

                except Exception:
                    logger.exception(
                        "Не удалось отправить напоминание #%s",
                        reminder["id"]
                    )

        except asyncio.CancelledError:
            raise

        except Exception:
            logger.exception("Ошибка reminder_loop")

        await asyncio.sleep(30)


async def natural_reminder(update, context, text):
    lowered = text.lower()

    if not any(
        word in lowered
        for word in ("напомни", "напоминание", "напомнить")
    ):
        return False

    remind_at = parse_reminder(text)

    if not remind_at:
        await update.effective_message.reply_text(
            "Не понял время. Например: "
            "«Напомни завтра в 09:00 проверить почту»."
        )
        return True

    content = re.sub(
        r"напомни|напомнить|напоминание",
        "",
        text,
        flags=re.I
    )

    content = re.sub(
        r"через\s+\d+\s+(минут\w*|час\w*|дн\w*)",
        "",
        content,
        flags=re.I
    )

    content = re.sub(
        r"(сегодня|завтра|послезавтра)\s+в\s+\d{1,2}:\d{2}",
        "",
        content,
        flags=re.I
    )

    content = content.strip(" ,.!?")

    if not content:
        content = "Выполнить запланированное дело"

    await add_reminder(
        update.effective_chat.id,
        content,
        remind_at
    )

    await update.effective_message.reply_text(
        "✅ Напоминание создано на "
        + remind_at.astimezone(LOCAL_TZ).strftime("%d.%m.%Y %H:%M")
    )

    return True
    # ============================================================
# CALCULATOR
# ============================================================

_ALLOWED_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


def safe_calculate(expression: str):
    tree = ast.parse(expression, mode="eval")

    def evaluate(node):
        if isinstance(node, ast.Expression):
            return evaluate(node.body)

        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value

        if isinstance(node, ast.BinOp) and type(node.op) in _ALLOWED_OPERATORS:
            left = evaluate(node.left)
            right = evaluate(node.right)

            if isinstance(node.op, ast.Pow) and abs(right) > 100:
                raise ValueError("Слишком большая степень")

            result = _ALLOWED_OPERATORS[type(node.op)](left, right)

            if isinstance(result, (int, float)) and abs(result) > 1e100:
                raise ValueError("Слишком большое число")

            return result

        if isinstance(node, ast.UnaryOp) and type(node.op) in _ALLOWED_OPERATORS:
            return _ALLOWED_OPERATORS[type(node.op)](evaluate(node.operand))

        raise ValueError("Недопустимое выражение")

    return evaluate(tree)


# ============================================================
# WEB SEARCH
# ============================================================

async def web_search(query: str, max_results: int = 5):
    def search_sync():
        results = []
        with DDGS() as ddgs:
            for item in ddgs.text(query, max_results=max_results):
                results.append({
                    "title": item.get("title", ""),
                    "url": item.get("href", ""),
                    "body": item.get("body", ""),
                })
        return results

    return await asyncio.to_thread(search_sync)


async def read_webpage(url: str):
    parsed = urllib.parse.urlparse(url)

    if parsed.scheme not in ("http", "https"):
        raise ValueError("Разрешены только HTTP и HTTPS")

    if not parsed.hostname:
        raise ValueError("Некорректный адрес")

    def check_address():
        addresses = socket.getaddrinfo(
            parsed.hostname,
            parsed.port or (443 if parsed.scheme == "https" else 80),
            type=socket.SOCK_STREAM,
        )

        for address in addresses:
            ip = ipaddress.ip_address(address[4][0])
            if not ip.is_global:
                raise ValueError("Этот адрес недоступен")

    await asyncio.to_thread(check_address)

    async with httpx.AsyncClient(
        timeout=20,
        follow_redirects=False,
        headers={"User-Agent": "JARVIS/1.0"},
    ) as client:
        response = await client.get(url)
        response.raise_for_status()

    content_type = response.headers.get("content-type", "")
    if "text/html" not in content_type and "text/plain" not in content_type:
        raise ValueError("Поддерживаются только HTML и обычный текст")

    if len(response.content) > 2_000_000:
        raise ValueError("Страница слишком большая")

    soup = BeautifulSoup(response.text, "html.parser")

    for tag in soup(["script", "style", "noscript", "svg"]):
        tag.decompose()

    text_content = soup.get_text(" ", strip=True)
    return text_content[:12000]


# ============================================================
# WEATHER
# ============================================================

async def get_weather(city: str):
    url = "https://wttr.in/" + urllib.parse.quote(city)

    async with httpx.AsyncClient(timeout=20) as client:
        response = await client.get(
            url,
            params={"format": "j1"},
        )
        response.raise_for_status()
        data = response.json()

    current = data.get("current_condition", [{}])[0]
    description = current.get("weatherDesc", [{}])[0].get("value", "")

    return (
        f"Погода в {city}:\n"
        f"Температура: {current.get('temp_C', '?')} °C\n"
        f"Ощущается как: {current.get('FeelsLikeC', '?')} °C\n"
        f"Влажность: {current.get('humidity', '?')}%\n"
        f"Ветер: {current.get('windspeedKmph', '?')} км/ч\n"
        f"Описание: {description}"
    )


# ============================================================
# TRANSLATION
# ============================================================

async def translate_text(text: str, target_language: str = "русский"):
    prompt = (
        "Переведи следующий текст на язык "
        f"{target_language}. Сохрани смысл и форматирование.\n\n"
        f"Текст:\n{text}"
    )
    return await ai_request_with_fallback(prompt)


# ============================================================
# PDF
# ============================================================

async def extract_pdf_text(file_bytes: bytes):
    def extract():
        reader = PdfReader(io.BytesIO(file_bytes))
        pages = []

        for page in reader.pages[:30]:
            pages.append(page.extract_text() or "")

        return "\n\n".join(pages)[:20000]

    return await asyncio.to_thread(extract)


# ============================================================
# CHAT HISTORY
# ============================================================

async def save_chat_history(user_id: int, role: str, content: str):
    await db_query(
        """
        INSERT INTO jarvis_history (user_id, role, content)
        VALUES (%s, %s, %s)
        """,
        (user_id, role, content),
        fetch=False,
    )


async def get_chat_history(user_id: int, limit: int = 20):
    rows = await db_query(
        """
        SELECT role, content
        FROM jarvis_history
        WHERE user_id = %s
        ORDER BY id DESC
        LIMIT %s
        """,
        (user_id, limit),
        fetch=True,
    )

    return list(reversed(rows or []))


async def clear_chat_history(user_id: int):
    await db_query(
        "DELETE FROM jarvis_history WHERE user_id = %s",
        (user_id,),
        fetch=False,
    )


# ============================================================
# LEARNING MODE
# ============================================================

async def set_learning_mode(user_id: int, enabled: bool):
    await db_query(
        """
        INSERT INTO jarvis_settings (user_id, key, value)
        VALUES (%s, 'learning_mode', %s)
        ON CONFLICT (user_id, key)
        DO UPDATE SET value = EXCLUDED.value
        """,
        (user_id, "true" if enabled else "false"),
        fetch=False,
    )


async def get_learning_mode(user_id: int):
    rows = await db_query(
        """
        SELECT value
        FROM jarvis_settings
        WHERE user_id = %s AND key = 'learning_mode'
        LIMIT 1
        """,
        (user_id,),
        fetch=True,
    )

    return bool(rows and rows[0]["value"] == "true")


# ============================================================
# MEMORY CONFIRMATION
# ============================================================

async def handle_memory_confirmation(update: Update, context):
    message = update.effective_message
    user = update.effective_user

    if not message or not user:
        return

    text = (message.text or "").strip().lower()

    if text in ("да", "подтверждаю", "сохрани"):
        result = await confirm_pending_memory(user.id, True)
        await message.reply_text(result)
        return

    if text in ("нет", "отмена", "не сохраняй"):
        result = await confirm_pending_memory(user.id, False)
        await message.reply_text(result)
        return


# ============================================================
# HELP
# ============================================================

HELP_TEXT = """
🤖 J.A.R.V.I.S. — личный ИИ-ассистент

Основные команды:

/start — запуск
/help — помощь
/status — состояние бота
/clear — очистить историю диалога

Память:
/remember текст — предложить сохранить факт
/memory — показать память
/memory_pending — ожидающие подтверждения
/memory_yes — подтвердить сохранение
/memory_no — отклонить сохранение
/memory_search текст — поиск по памяти
/forget текст — удалить факт из памяти

Заметки:
/note текст — создать заметку
/notes — список заметок
/delnote номер — удалить заметку

Задачи:
/task текст — создать задачу
/tasks — список задач
/today — задачи на сегодня
/week — задачи на неделю
/overdue — просроченные задачи
/plan — план
/done номер — завершить задачу
/deltask номер — удалить задачу

Напоминания:
/remind текст — создать напоминание
/reminders — список напоминаний
/delremind номер — удалить напоминание

Инструменты:
/calc выражение — калькулятор
/search запрос — поиск в интернете
/weather город — погода
/translate текст — перевод
/image описание — создание изображения

Обучение:
/learn_on — включить режим обучения
/learn_off — выключить режим обучения

Также можно просто написать сообщение обычным текстом.
"""


# ============================================================
# COMMAND HANDLER
# ============================================================

async def handle_command(update: Update, context):
    message = update.effective_message
    user = update.effective_user

    if not message or not user:
        return

    text = (message.text or "").strip()
    if not text:
        return

    command = text.split()[0].split("@")[0].lower()
    args = text.split(maxsplit=1)
    argument = args[1].strip() if len(args) > 1 else ""

    if command == "/start":
        await message.reply_text(
            "Привет! Я J.A.R.V.I.S. 🤖\n"
            "Готов помогать с вопросами, задачами и заметками.\n"
            "Напиши /help, чтобы увидеть команды."
        )

    elif command == "/help":
        await message.reply_text(HELP_TEXT)

    elif command == "/status":
        await message.reply_text(
            "✅ J.A.R.V.I.S. работает.\n"
            f"Время сервера: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"
        )

    elif command == "/clear":
        await clear_chat_history(user.id)
        await message.reply_text("История диалога очищена.")

    elif command == "/remember":
        if not argument:
            await message.reply_text("Напиши: /remember факт")
        else:
            result = await remember_fact(user.id, argument)
            await message.reply_text(result)

    elif command == "/memory":
        result = await get_memory(user.id)
        await message.reply_text(result or "Память пока пуста.")

    elif command == "/memory_pending":
        result = await get_pending_memory(user.id)
        await message.reply_text(result or "Нет ожидающих подтверждения.")

    elif command == "/memory_yes":
        result = await confirm_pending_memory(user.id, True)
        await message.reply_text(result)

    elif command == "/memory_no":
        result = await confirm_pending_memory(user.id, False)
        await message.reply_text(result)

    elif command == "/memory_search":
        if not argument:
            await message.reply_text("Напиши: /memory_search запрос")
        else:
            result = await search_memory(user.id, argument)
            await message.reply_text(result or "Ничего не найдено.")

    elif command == "/forget":
        if not argument:
            await message.reply_text("Напиши: /forget текст")
        else:
            result = await forget_memory(user.id, argument)
            await message.reply_text(result)

    elif command == "/note":
        if not argument:
            await message.reply_text("Напиши: /note текст")
        else:
            result = await create_note(user.id, argument)
            await message.reply_text(result)

    elif command == "/notes":
        result = await list_notes(user.id)
        await message.reply_text(result or "Заметок пока нет.")

    elif command == "/delnote":
        if not argument:
            await message.reply_text("Напиши: /delnote номер")
        else:
            result = await delete_note(user.id, argument)
            await message.reply_text(result)

    elif command == "/task":
        if not argument:
            await message.reply_text("Напиши: /task описание задачи")
        else:
            result = await create_task(user.id, argument)
            await message.reply_text(result)

    elif command == "/tasks":
        result = await list_tasks(user.id)
        await message.reply_text(result or "Задач пока нет.")

    elif command == "/today":
        result = await get_tasks_period(user.id, "today")
        await message.reply_text(result or "На сегодня задач нет.")

    elif command == "/week":
        result = await get_tasks_period(user.id, "week")
        await message.reply_text(result or "На неделю задач нет.")

    elif command == "/overdue":
        result = await get_overdue_tasks(user.id)
        await message.reply_text(result or "Просроченных задач нет.")

    elif command == "/plan":
        result = await get_plan(user.id)
        await message.reply_text(result or "План пока пуст.")

    elif command == "/done":
        if not argument:
            await message.reply_text("Напиши: /done номер")
        else:
            result = await complete_task(user.id, argument)
            await message.reply_text(result)

    elif command == "/deltask":
        if not argument:
            await message.reply_text("Напиши: /deltask номер")
        else:
            result = await delete_task(user.id, argument)
            await message.reply_text(result)

    elif command == "/remind":
        if not argument:
            await message.reply_text("Напиши: /remind текст")
        else:
            result = await create_reminder(user.id, argument)
            await message.reply_text(result)

    elif command == "/reminders":
        result = await list_reminders(user.id)
        await message.reply_text(result or "Напоминаний пока нет.")

    elif command == "/delremind":
        if not argument:
            await message.reply_text("Напиши: /delremind номер")
        else:
            result = await delete_reminder(user.id, argument)
            await message.reply_text(result)

    elif command == "/calc":
        if not argument:
            await message.reply_text("Напиши: /calc 2 + 2")
        else:
            try:
                result = safe_calculate(argument)
                await message.reply_text(f"Ответ: {result}")
            except Exception as error:
                await message.reply_text(f"Не удалось вычислить: {error}")

    elif command == "/search":
        if not argument:
            await message.reply_text("Напиши: /search запрос")
        else:
            try:
                results = await web_search(argument)
                if not results:
                    await message.reply_text("Ничего не найдено.")
                else:
                    output = []
                    for item in results:
                        output.append(
                            f"🔹 {item['title']}\n"
                            f"{item['body']}\n"
                            f"{item['url']}"
                        )
                    await message.reply_text("\n\n".join(output)[:4000])
            except Exception as error:
                await message.reply_text(f"Ошибка поиска: {error}")

    elif command == "/weather":
        if not argument:
            await message.reply_text("Напиши: /weather город")
        else:
            try:
                result = await get_weather(argument)
                await message.reply_text(result)
            except Exception as error:
                await message.reply_text(f"Не удалось получить погоду: {error}")

    elif command == "/translate":
        if not argument:
            await message.reply_text(
                "Напиши: /translate текст\n"
                "Для другого языка: /translate на английский: текст"
            )
        else:
            target = "русский"
            source_text = argument

            if argument.lower().startswith("на английский:"):
                target = "английский"
                source_text = argument.split(":", 1)[1].strip()
            elif argument.lower().startswith("на русский:"):
                target = "русский"
                source_text = argument.split(":", 1)[1].strip()

            try:
                result = await translate_text(source_text, target)
                await message.reply_text(result[:4000])
            except Exception as error:
                await message.reply_text(f"Ошибка перевода: {error}")

    elif command == "/image":
        if not argument:
            await message.reply_text("Напиши: /image описание изображения")
        else:
            await message.reply_text("Генерирую изображение...")
            try:
                image_bytes = await generate_image(argument)
                if image_bytes:
                    await message.reply_photo(
                        photo=io.BytesIO(image_bytes),
                        caption="Готово!"
                    )
                else:
                    await message.reply_text("Не удалось создать изображение.")
            except Exception as error:
                await message.reply_text(f"Ошибка генерации: {error}")

    elif command == "/learn_on":
        await set_learning_mode(user.id, True)
        await message.reply_text("Режим обучения включён.")

    elif command == "/learn_off":
        await set_learning_mode(user.id, False)
        await message.reply_text("Режим обучения выключен.")

    else:
        await message.reply_text("Неизвестная команда. Напиши /help.")
        # ============================================================
# MESSAGE PROCESSING
# ============================================================

async def process_owner_message(update: Update, context):
    message = update.effective_message
    user = update.effective_user

    if not message or not user or user.id != OWNER_ID:
        return

    if message.text is None:
        if message.document and message.document.mime_type == "application/pdf":
            try:
                file = await context.bot.get_file(message.document.file_id)
                file_bytes = await file.download_as_bytearray()
                extracted = await extract_pdf_text(bytes(file_bytes))

                if not extracted.strip():
                    await message.reply_text("Не удалось извлечь текст из PDF.")
                    return

                answer = await ai_request_with_fallback(
                    "Проанализируй содержимое PDF и ответь кратко:\n\n"
                    + extracted
                )
                await message.reply_text(answer[:4000])

            except Exception as error:
                logger.exception("PDF processing error")
                await message.reply_text(f"Ошибка обработки PDF: {error}")

        return

    text = message.text.strip()

    if not text or text.startswith("/"):
        return

    await message.chat.send_action("typing")

    try:
        history = await get_chat_history(user.id)

        learning_mode = await get_learning_mode(user.id)

        system_prompt = (
            "Ты J.A.R.V.I.S. — личный ИИ-ассистент владельца Telegram-бота. "
            "Отвечай естественно, дружелюбно и понятно. "
            "Не выдумывай факты. Если не знаешь ответ, скажи об этом. "
            "Не выдумывай личные сведения владельца, его решения, "
            "обещания, цены или договорённости. "
            "Не утверждай, что выполнил действие, если не выполнил его. "
        )

        if learning_mode:
            system_prompt += (
                "Режим обучения включён: объясняй сложные темы "
                "понятно и поэтапно."
            )

        prompt_messages = [
            {"role": "system", "content": system_prompt}
        ]

        for item in history:
            prompt_messages.append({
                "role": item["role"],
                "content": item["content"],
            })

        prompt_messages.append({
            "role": "user",
            "content": text,
        })

        answer = await ai_request_with_fallback(prompt_messages)

        await save_chat_history(user.id, "user", text)
        await save_chat_history(user.id, "assistant", answer)

        await message.reply_text(answer[:4000])

    except Exception:
        logger.exception("Owner message processing error")
        await message.reply_text(
            "Произошла ошибка при обработке сообщения. "
            "Попробуй ещё раз немного позже."
        )


# ============================================================
# TELEGRAM BUSINESS CONNECTION
# ============================================================

async def handle_business_connection_update(update: Update, context):
    connection = update.business_connection

    if not connection:
        return

    if connection.user.id != OWNER_ID:
        logger.warning("Business connection from unknown owner")
        return

    await db_query(
        """
        INSERT INTO jarvis_business_connections
            (owner_id, connection_id, is_enabled, can_reply, updated_at)
        VALUES (%s, %s, %s, %s, NOW())
        ON CONFLICT (connection_id)
        DO UPDATE SET
            is_enabled = EXCLUDED.is_enabled,
            can_reply = EXCLUDED.can_reply,
            updated_at = NOW()
        """,
        (
            OWNER_ID,
            connection.id,
            connection.is_enabled,
            bool(connection.rights and connection.rights.can_reply),
        ),
        fetch=False,
    )

    logger.info(
        "Business connection updated: enabled=%s",
        connection.is_enabled,
    )


# ============================================================
# TELEGRAM BUSINESS MESSAGE PROCESSING
# ============================================================

async def process_business_text(update: Update, context):
    message = update.business_message

    if not message or not message.text:
        return

    if not message.business_connection_id:
        return

    if not message.from_user:
        return

    sender = message.from_user

    # Не отвечаем владельцу, ботам и Business-ботам.
    if sender.id == OWNER_ID or sender.is_bot:
        return

    connection_id = message.business_connection_id
    chat_id = message.chat_id
    sender_id = sender.id
    text = message.text.strip()

    if not text or text.startswith("/"):
        return

    try:
        connection = await context.bot.get_business_connection(
            connection_id
        )

        if connection.user.id != OWNER_ID:
            return

        if not connection.is_enabled:
            return

        if not connection.rights or not connection.rights.can_reply:
            return

        # Telegram Business самостоятельно определяет,
        # в каких чатах разрешены ответы бота.
        # jarvis_business_allowed не используется.

        rows = await db_query(
            """
            SELECT role, content
            FROM jarvis_business_history
            WHERE owner_id = %s
              AND connection_id = %s
              AND chat_id = %s
            ORDER BY id DESC
            LIMIT 20
            """,
            (OWNER_ID, connection_id, chat_id),
            fetch=True,
        )

        history = list(reversed(rows or []))

        system_prompt = (
            "Ты J.A.R.V.I.S. — ИИ-ассистент владельца аккаунта Telegram. "
            "Ты общаешься с человеком от имени ассистента владельца. "
            "Отвечай естественно, вежливо и поддерживай разговор. "
            "Можешь отвечать на общие вопросы, объяснять факты "
            "и поддерживать обычную беседу. "
            "Если спрашивают, кто ты, честно объясни, что ты ИИ-ассистент. "
            "Не выдавай себя за человека. "
            "Не выдумывай личные сведения владельца, его решения, "
            "обещания, цены, договорённости или планы. "
            "Если не знаешь личную информацию, честно скажи об этом. "
            "Не используй память владельца и сведения из других чатов. "
            "История ниже относится только к этому собеседнику. "
            "Не отвечай сам себе и не повторяй сообщения бесконечно."
        )

        prompt_messages = [
            {"role": "system", "content": system_prompt}
        ]

        for item in history:
            prompt_messages.append({
                "role": item["role"],
                "content": item["content"],
            })

        prompt_messages.append({
            "role": "user",
            "content": text,
        })

        answer = await ai_request_with_fallback(prompt_messages)

        # Повторно проверяем разрешение перед отправкой.
        connection = await context.bot.get_business_connection(
            connection_id
        )

        if (
            connection.user.id != OWNER_ID
            or not connection.is_enabled
            or not connection.rights
            or not connection.rights.can_reply
        ):
            return

        await context.bot.send_message(
            chat_id=chat_id,
            text=answer[:4000],
            business_connection_id=connection_id,
        )

        # История сохраняется отдельно для каждого чата.
        await db_query(
            """
            INSERT INTO jarvis_business_history
                (owner_id, connection_id, chat_id, role, content)
            VALUES
                (%s, %s, %s, 'user', %s),
                (%s, %s, %s, 'assistant', %s)
            """,
            (
                OWNER_ID, connection_id, chat_id, text,
                OWNER_ID, connection_id, chat_id, answer,
            ),
            fetch=False,
        )

    except Exception:
        logger.exception("Business message processing error")


# ============================================================
# UPDATE ROUTER
# ============================================================

async def update_router(update: Update, context):
    if update.business_connection:
        await handle_business_connection_update(update, context)
        return

    if update.business_message:
        await process_business_text(update, context)
        return

    message = update.effective_message
    user = update.effective_user

    if not message or not user:
        return

    if user.id != OWNER_ID:
        return

    if message.text and message.text.startswith("/"):
        await handle_command(update, context)
        return

    await process_owner_message(update, context)


# ============================================================
# TELEGRAM APPLICATION
# ============================================================

telegram_app = None
reminder_task = None


async def reminder_loop():
    while True:
        try:
            await process_due_reminders()
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("Reminder loop error")

        await asyncio.sleep(30)


# ============================================================
# FASTAPI LIFESPAN
# ============================================================

from contextlib import asynccontextmanager


@asynccontextmanager
async def lifespan(app: FastAPI):
    global telegram_app, reminder_task

    logger.info("Starting J.A.R.V.I.S.")

    await init_db()

    telegram_app = (
        Application.builder()
        .token(TELEGRAM_BOT_TOKEN)
        .build()
    )

    telegram_app.add_handler(
        TypeHandler(Update, update_router)
    )

    await telegram_app.initialize()
    await telegram_app.start()

    await telegram_app.bot.set_webhook(
        url=TELEGRAM_WEBHOOK_URL,
        secret_token=TELEGRAM_WEBHOOK_SECRET,
        allowed_updates=Update.ALL_TYPES,
    )

    reminder_task = asyncio.create_task(reminder_loop())

    logger.info("J.A.R.V.I.S. started")

    yield

    logger.info("Stopping J.A.R.V.I.S.")

    if reminder_task:
        reminder_task.cancel()
        try:
            await reminder_task
        except asyncio.CancelledError:
            pass

    if telegram_app:
        await telegram_app.bot.delete_webhook()
        await telegram_app.stop()
        await telegram_app.shutdown()


# ============================================================
# FASTAPI
# ============================================================

app = FastAPI(lifespan=lifespan)


@app.get("/")
async def root():
    return {
        "status": "online",
        "name": "J.A.R.V.I.S.",
    }


@app.get("/health")
async def health():
    return {
        "status": "ok",
    }


@app.post("/telegram")
async def telegram_webhook(
    request: Request,
    x_telegram_bot_api_secret_token: str = Header(default=None),
):
    if not secrets.compare_digest(
        x_telegram_bot_api_secret_token or "",
        TELEGRAM_WEBHOOK_SECRET,
    ):
        raise HTTPException(
            status_code=403,
            detail="Forbidden",
        )

    if telegram_app is None:
        raise HTTPException(
            status_code=503,
            detail="Bot is starting",
        )

    try:
        data = await request.json()
        update = Update.de_json(
            data,
            telegram_app.bot,
        )

        await telegram_app.process_update(update)

        return {"ok": True}

    except Exception:
        logger.exception("Webhook processing error")
        raise HTTPException(
            status_code=500,
            detail="Webhook processing error",
        )
    
