import os
import re
import ast
import json
import html
import asyncio
import logging
import operator
import ipaddress
import socket

from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo
from urllib.parse import urlparse

import httpx
import psycopg

from psycopg.rows import dict_row
from bs4 import BeautifulSoup

from ddgs import DDGS
from pypdf import PdfReader

from fastapi import FastAPI, Request, HTTPException
from contextlib import asynccontextmanager

from telegram import Update
from telegram.ext import (
    Application,
    TypeHandler,
    ContextTypes,
)


# ============================================================
# CONFIGURATION
# ============================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)

logger = logging.getLogger("JARVIS")

TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
TELEGRAM_WEBHOOK_URL = os.getenv("TELEGRAM_WEBHOOK_URL")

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

if not GEMINI_API_KEY:
    raise RuntimeError("GEMINI_API_KEY не задан")

if not OWNER_ID:
    raise RuntimeError("OWNER_ID не задан")


# ============================================================
# DATABASE
# ============================================================

def db_connect():
    return psycopg.connect(
        DATABASE_URL,
        connect_timeout=15,
        row_factory=dict_row,
    )


def db_query_sync(query, params=(), fetch=False):
    with db_connect() as conn:
        with conn.cursor() as cur:
            cur.execute(query, params)

            if fetch:
                return cur.fetchall()

            count = cur.rowcount

        conn.commit()
        return count


async def db_query(query, params=(), fetch=False):
    return await asyncio.to_thread(
        db_query_sync,
        query,
        params,
        fetch,
    )


def init_database_sync():
    with db_connect() as conn:
        with conn.cursor() as cur:

            cur.execute("""
                CREATE TABLE IF NOT EXISTS jarvis_memory (
                    id SERIAL PRIMARY KEY,
                    owner_id BIGINT NOT NULL,
                    content TEXT NOT NULL,
                    category TEXT DEFAULT 'general',
                    created_at TIMESTAMPTZ DEFAULT NOW()
                )
            """)

            cur.execute("""
                CREATE TABLE IF NOT EXISTS jarvis_memory_pending (
                    id SERIAL PRIMARY KEY,
                    owner_id BIGINT NOT NULL,
                    content TEXT NOT NULL,
                    category TEXT DEFAULT 'general',
                    created_at TIMESTAMPTZ DEFAULT NOW()
                )
            """)

            cur.execute("""
                CREATE TABLE IF NOT EXISTS jarvis_notes (
                    id SERIAL PRIMARY KEY,
                    owner_id BIGINT NOT NULL,
                    content TEXT NOT NULL,
                    created_at TIMESTAMPTZ DEFAULT NOW()
                )
            """)

            cur.execute("""
                CREATE TABLE IF NOT EXISTS jarvis_tasks (
                    id SERIAL PRIMARY KEY,
                    owner_id BIGINT NOT NULL,
                    content TEXT NOT NULL,
                    completed BOOLEAN DEFAULT FALSE,
                    created_at TIMESTAMPTZ DEFAULT NOW()
                )
            """)

            cur.execute("""
                ALTER TABLE jarvis_tasks
                ADD COLUMN IF NOT EXISTS due_at TIMESTAMPTZ
            """)

            cur.execute("""
                ALTER TABLE jarvis_tasks
                ADD COLUMN IF NOT EXISTS priority TEXT DEFAULT 'medium'
            """)

            cur.execute("""
                ALTER TABLE jarvis_tasks
                ADD COLUMN IF NOT EXISTS category TEXT DEFAULT 'general'
            """)

            cur.execute("""
                CREATE TABLE IF NOT EXISTS jarvis_reminders (
                    id SERIAL PRIMARY KEY,
                    owner_id BIGINT NOT NULL,
                    chat_id BIGINT NOT NULL,
                    content TEXT NOT NULL,
                    remind_at TIMESTAMPTZ NOT NULL,
                    sent BOOLEAN DEFAULT FALSE,
                    created_at TIMESTAMPTZ DEFAULT NOW()
                )
            """)

            cur.execute("""
                CREATE TABLE IF NOT EXISTS jarvis_history (
                    id SERIAL PRIMARY KEY,
                    owner_id BIGINT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    created_at TIMESTAMPTZ DEFAULT NOW()
                )
            """)

            cur.execute("""
                CREATE TABLE IF NOT EXISTS jarvis_settings (
                    owner_id BIGINT PRIMARY KEY,
                    learning_mode BOOLEAN DEFAULT TRUE
                )
            """)
            cur.execute("""
                ALTER TABLE jarvis_memory
                ADD COLUMN IF NOT EXISTS category TEXT DEFAULT 'general'
            """)

            cur.execute("""
                ALTER TABLE jarvis_memory_pending
                ADD COLUMN IF NOT EXISTS category TEXT DEFAULT 'general'
            """)

            cur.execute("""
                CREATE INDEX IF NOT EXISTS idx_jarvis_tasks_plan
                ON jarvis_tasks(owner_id, due_at)
            """)

            cur.execute("""
                CREATE INDEX IF NOT EXISTS idx_jarvis_memory_pending
                ON jarvis_memory_pending(owner_id)
            """)

        conn.commit()


# ============================================================
# GEMINI
# ============================================================
class GeminiQuotaExceeded(Exception):
    pass
async def gemini_request(
    prompt=None,
    contents=None,
    system_instruction=None,
):
    url = (
        "https://generativelanguage.googleapis.com/"
        f"v1beta/models/{GEMINI_MODEL}:generateContent"
    )

    headers = {
        "Content-Type": "application/json",
        "x-goog-api-key": GEMINI_API_KEY,
    }

    payload = {
        "contents": contents or [
            {
                "role": "user",
                "parts": [{"text": prompt}],
            }
        ],
        "generationConfig": {
            "temperature": 0.7,
            "maxOutputTokens": 4096,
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
                    json=payload,
                )

                if response.status_code == 429:
                    error_text = response.text.lower()

                    quota_exhausted = any(
                        marker in error_text
                        for marker in (
                            "quota exceeded",
                            "free_tier_requests",
                            "daily limit",
                            "resource_exhausted",
                    ))

                    if quota_exhausted:
                        logger.warning(
                            "Закончилась квота Gemini: %s",
                            response.text[:500],
                        )
                        raise GeminiQuotaExceeded(
    "Квота Gemini исчерпана"
)

                if response.status_code in (
                    429, 500, 502, 503, 504
                ):
                    logger.warning(
                        "Gemini временно недоступен. "
                        "Попытка %s из 3. Код: %s",
                        attempt + 1,
                        response.status_code,
                    )

                    if attempt < 2:
                        await asyncio.sleep(2 ** attempt)
                        continue

                response.raise_for_status()
                data = response.json()
                break

            except (
                httpx.TimeoutException,
                httpx.TransportError,
            ) as error:
                logger.warning(
                    "Ошибка соединения с Gemini: %s",
                    error,
                )

                if attempt < 2:
                    await asyncio.sleep(2 ** attempt)
                    continue

                raise

        try:
            return data["candidates"][0]["content"]["parts"][0]["text"]
        except (KeyError, IndexError, TypeError):
            logger.error(
                "Неожиданный ответ Gemini: %s",
                data,
            )
            return "Не удалось получить ответ от Gemini."
            # ============================================================
# GROQ FALLBACK
# ============================================================

async def groq_request(contents, system_instruction=None):
    if not GROQ_API_KEY:
        raise RuntimeError("GROQ_API_KEY не задан")

    url = "https://api.groq.com/openai/v1/chat/completions"

    headers = {
        "Authorization": f"Bearer {GROQ_API_KEY}",
        "Content-Type": "application/json",
    }

    messages = []

    if system_instruction:
        messages.append({
            "role": "system",
            "content": system_instruction,
        })

    for item in contents:
        role = item.get("role")

        if role == "model":
            role = "assistant"

        if role not in ("user", "assistant"):
            continue

        text = "\n".join(
            part.get("text", "")
            for part in item.get("parts", [])
        )

        messages.append({
            "role": role,
            "content": text,
        })

    payload = {
        "model": GROQ_MODEL,
        "messages": messages,
        "temperature": 0.7,
        "max_tokens": 4096,
    }

    async with httpx.AsyncClient(timeout=90) as client:
        response = await client.post(
            url,
            headers=headers,
            json=payload,
        )

        response.raise_for_status()

        data = response.json()

        return data["choices"][0]["message"]["content"]


# ============================================================
# CLOUDFLARE IMAGE GENERATION
# ============================================================

async def generate_image(prompt):
    if not CLOUDFLARE_API_TOKEN or not CLOUDFLARE_ACCOUNT_ID:
        return None, "Cloudflare не настроен."

    url = (
        "https://api.cloudflare.com/client/v4/accounts/"
        f"{CLOUDFLARE_ACCOUNT_ID}/ai/run/{CLOUDFLARE_MODEL}"
    )

    headers = {
        "Authorization": f"Bearer {CLOUDFLARE_API_TOKEN}",
        "Content-Type": "application/json",
    }

    payload = {
        "prompt": prompt,
    }

    try:
        async with httpx.AsyncClient(timeout=120) as client:
            response = await client.post(
                url,
                headers=headers,
                json=payload,
            )

            if response.status_code != 200:
                logger.error(
                    "Cloudflare image error: %s %s",
                    response.status_code,
                    response.text[:500],
                )

                return None, (
                    f"Ошибка Cloudflare: HTTP {response.status_code}"
                )

            content_type = response.headers.get("content-type", "")

            if "image" in content_type:
                return response.content, None

            data = response.json()

            if "result" in data and "image" in data["result"]:
                import base64

                image_data = base64.b64decode(
                    data["result"]["image"]
                )

                return image_data, None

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
        WHERE owner_id = %s
        ORDER BY created_at DESC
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
            WHERE owner_id = %s
            ORDER BY created_at DESC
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
            WHERE owner_id = %s AND id = %s
            """,
            (OWNER_ID, memory_id),
            fetch=True,
        )

    if not rows:
        return False

    item = rows[0]

    await remember_fact(
        item["content"],
        item["category"],
    )

    await db_query(
        """
        DELETE FROM jarvis_memory_pending
        WHERE id = %s AND owner_id = %s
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
            WHERE owner_id = %s
            ORDER BY created_at DESC
            LIMIT 1
            """,
            (OWNER_ID,),
            fetch=True,
        )

        if not rows:
            return False

        memory_id = rows[0]["id"]

    count = await db_query(
        """
        DELETE FROM jarvis_memory_pending
        WHERE id = %s AND owner_id = %s
        """,
        (memory_id, OWNER_ID),
    )

    return count > 0


async def get_memory():
    return await db_query(
        """
        SELECT *
        FROM jarvis_memory
        WHERE owner_id = %s
        ORDER BY created_at DESC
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
        WHERE owner_id = %s
        AND content ILIKE %s
        ORDER BY created_at DESC
        """,
        (OWNER_ID, f"%{query}%"),
        fetch=True,
    )


async def forget_memory(memory_id):
    return await db_query(
        """
        DELETE FROM jarvis_memory
        WHERE id = %s AND owner_id = %s
        """,
        (memory_id, OWNER_ID),
    )


async def extract_memory_candidate(user_text):
    prompt = f"""
Ты анализируешь сообщение пользователя.

Определи, содержит ли оно обычный полезный факт,
который пользователь может захотеть сохранить в памяти.

Не предлагай сохранять:
- пароли и токены;
- медицинскую информацию;
- финансовые секреты;
- личные документы;
- интимную информацию;
- религиозные и политические взгляды.

Верни только JSON:
{{"save": true или false, "content": "...", "category": "..."}}

Сообщение:
{user_text}
"""

    try:
        answer = await gemini_request(prompt)

        match = re.search(r"\{.*\}", answer, re.S)

        if not match:
            return

        data = json.loads(match.group())

        if data.get("save") is not True:
            return

        content = str(data.get("content", "")).strip()
        category = str(data.get("category", "general"))

        if not content or is_sensitive_memory(content):
            return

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
        WHERE owner_id = %s
        ORDER BY created_at DESC
        """,
        (OWNER_ID,),
        fetch=True,
    )


async def delete_note(note_id):
    return await db_query(
        """
        DELETE FROM jarvis_notes
        WHERE id = %s AND owner_id = %s
        """,
        (note_id, OWNER_ID),
    )


# ============================================================
# TASK PLANNER
# ============================================================

TASK_PRIORITIES = {
    "low": "Низкий",
    "medium": "Средний",
    "high": "Высокий",
}


async def add_task(
    content,
    due_at=None,
    priority="medium",
    category="general",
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
        WHERE owner_id = %s
        ORDER BY completed ASC, due_at ASC NULLS LAST, created_at DESC
        """,
        (OWNER_ID,),
        fetch=True,
    )


async def complete_task(task_id):
    return await db_query(
        """
        UPDATE jarvis_tasks
        SET completed = TRUE
        WHERE id = %s AND owner_id = %s
        """,
        (task_id, OWNER_ID),
    )


async def delete_task(task_id):
    return await db_query(
        """
        DELETE FROM jarvis_tasks
        WHERE id = %s AND owner_id = %s
        """,
        (task_id, OWNER_ID),
    )


async def get_today_tasks():
    now = datetime.now(LOCAL_TZ)
    start = now.replace(hour=0, minute=0, second=0, microsecond=0)
    end = start + timedelta(days=1)

    return await db_query(
        """
        SELECT *
        FROM jarvis_tasks
        WHERE owner_id = %s
        AND due_at >= %s
        AND due_at < %s
        ORDER BY completed ASC, due_at ASC
        """,
        (OWNER_ID, start, end),
        fetch=True,
    )


async def get_week_tasks():
    now = datetime.now(LOCAL_TZ)
    start = now.replace(hour=0, minute=0, second=0, microsecond=0)
    end = start + timedelta(days=7)

    return await db_query(
        """
        SELECT *
        FROM jarvis_tasks
        WHERE owner_id = %s
        AND due_at >= %s
        AND due_at < %s
        ORDER BY completed ASC, due_at ASC
        """,
        (OWNER_ID, start, end),
        fetch=True,
    )


async def get_overdue_tasks():
    now = datetime.now(LOCAL_TZ)

    return await db_query(
        """
        SELECT *
        FROM jarvis_tasks
        WHERE owner_id = %s
        AND due_at < %s
        AND completed = FALSE
        ORDER BY due_at ASC
        """,
        (OWNER_ID, now),
        fetch=True,
    )


def parse_task_date(text):
    now = datetime.now(LOCAL_TZ)

    relative = re.search(
        r"через\s+(\d+)\s+(минут\w*|час\w*|дн\w*)",
        text.lower(),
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
        text.lower(),
    )

    if match:
        day = match.group(1)
        hour = int(match.group(2))
        minute = int(match.group(3))

        if hour > 23 or minute > 59:
            return None

        offset = {
            "сегодня": 0,
            "завтра": 1,
            "послезавтра": 2,
        }[day]

        target = now + timedelta(days=offset)

        return target.replace(
            hour=hour,
            minute=minute,
            second=0,
            microsecond=0,
        )

    return None


def format_task(task):
    status = "✅" if task["completed"] else "⬜"

    priority = TASK_PRIORITIES.get(
        task.get("priority", "medium"),
        "Средний",
    )

    due = task.get("due_at")

    due_text = ""

    if due:
        due_text = f" | 📅 {due.astimezone(LOCAL_TZ):%d.%m %H:%M}"

    return (
        f"{status} #{task['id']} — {task['content']}"
        f"\n   Приоритет: {priority}{due_text}"
    )


def format_task_list(rows, empty_text="Задач пока нет."):
    if not rows:
        return empty_text

    return "\n\n".join(format_task(row) for row in rows)


async def generate_plan_summary():
    tasks = await get_tasks()

    if not tasks:
        return "Пока нет задач для планирования."

    task_text = "\n".join(
        format_task(task)
        for task in tasks
    )

    prompt = f"""
Составь понятный план выполнения задач.

Учитывай сроки и приоритеты.
Не придумывай новые задачи.

Задачи:
{task_text}
"""

    return await gemini_request(prompt)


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
        WHERE owner_id = %s
        ORDER BY remind_at ASC
        """,
        (OWNER_ID,),
        fetch=True,
    )


async def delete_reminder(reminder_id):
    return await db_query(
        """
        DELETE FROM jarvis_reminders
        WHERE id = %s AND owner_id = %s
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
                WHERE owner_id = %s
                AND sent = FALSE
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
                        text=(
                            "⏰ Напоминание!\n\n"
                            + reminder["content"]
                        ),
                    )

                    await db_query(
                        """
                        UPDATE jarvis_reminders
                        SET sent = TRUE
                        WHERE id = %s AND owner_id = %s
                        """,
                        (reminder["id"], OWNER_ID),
                    )

                except Exception:
                    logger.exception(
                        "Не удалось отправить напоминание"
                    )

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
        await update.message.reply_text(
            "Не понял время. Например: "
            "«Напомни завтра в 09:00 проверить почту»."
        )
        return True

    content = re.sub(
        r"напомни|напомнить|напоминание",
        "",
        text,
        flags=re.I,
    )

    content = re.sub(
        r"через\s+\d+\s+(минут\w*|час\w*|дн\w*)",
        "",
        content,
        flags=re.I,
    )

    content = re.sub(
        r"(сегодня|завтра|послезавтра)\s+в\s+\d{1,2}:\d{2}",
        "",
        content,
        flags=re.I,
    )

    content = content.strip(" ,.!?")

    if not content:
        content = "Выполнить запланированное дело"

    await add_reminder(
        update.effective_chat.id,
        content,
        remind_at,
    )

    await update.message.reply_text(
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


def safe_calculate(expression):
    tree = ast.parse(expression, mode="eval")

    def evaluate(node):
        if isinstance(node, ast.Expression):
            return evaluate(node.body)

        if isinstance(node, ast.Constant):
            if isinstance(node.value, bool):
                raise ValueError("Недопустимое значение")

            if isinstance(node.value, (int, float)):
                return node.value

            raise ValueError("Недопустимое значение")

        if isinstance(node, ast.BinOp):
            op_type = type(node.op)

            if op_type not in _ALLOWED_OPERATORS:
                raise ValueError("Операция запрещена")

            left = evaluate(node.left)
            right = evaluate(node.right)

            if op_type is ast.Pow:
                if abs(right) > 10:
                    raise ValueError("Слишком большая степень")

            result = _ALLOWED_OPERATORS[op_type](left, right)

            if abs(result) > 10**100:
                raise ValueError("Слишком большое число")

            return result

        if isinstance(node, ast.UnaryOp):
            op_type = type(node.op)

            if op_type not in _ALLOWED_OPERATORS:
                raise ValueError("Операция запрещена")

            return _ALLOWED_OPERATORS[op_type](
                evaluate(node.operand)
            )

        raise ValueError("Недопустимое выражение")

    return evaluate(tree)


# ============================================================
# WEB SEARCH
# ============================================================

def web_search(query, max_results=5):
    with DDGS() as ddgs:
        return list(
            ddgs.text(
                query,
                max_results=max_results,
            )
        )


async def format_search_results(query):
    results = await asyncio.to_thread(
        web_search,
        query,
    )

    if not results:
        return "Ничего не найдено."

    output = [f"🔎 Результаты поиска: {html.escape(query)}\n"]

    for item in results:
        title = html.escape(item.get("title", "Без названия"))
        body = html.escape(item.get("body", ""))
        link = item.get("href", "")

        safe_link = html.escape(link, quote=True)

        output.append(
            f'<b>{title}</b>\n{body}\n'
            f'<a href="{safe_link}">Открыть источник</a>'
        )

    return "\n\n".join(output)


# ============================================================
# WEBPAGE READER
# ============================================================

async def read_webpage(url):
    parsed = urlparse(url)

    if parsed.scheme not in ("http", "https"):
        return "Разрешены только HTTP и HTTPS."

    if not parsed.hostname:
        return "Некорректная ссылка."

    try:
        addresses = await asyncio.to_thread(
            socket.getaddrinfo,
            parsed.hostname,
            None,
        )

        for address in addresses:
            ip = ipaddress.ip_address(address[4][0])

            if (
                ip.is_private
                or ip.is_loopback
                or ip.is_link_local
                or ip.is_reserved
            ):
                return "Доступ к этому адресу запрещён."

        async with httpx.AsyncClient(
            timeout=20,
            follow_redirects=False,
            headers={
                "User-Agent": "JARVIS Assistant",
            },
        ) as client:
            response = await client.get(url)

            if response.is_redirect:
                return "Перенаправления не поддерживаются."

            response.raise_for_status()

        soup = BeautifulSoup(
            response.text,
            "html.parser",
        )

        for element in soup(
            ["script", "style", "nav", "footer", "header"]
        ):
            element.decompose()

        text = soup.get_text(
            separator=" ",
            strip=True,
        )

        return text[:15000]

    except Exception as error:
        logger.exception("Ошибка чтения страницы")
        return f"Не удалось прочитать страницу: {error}"


# ============================================================
# WEATHER
# ============================================================

async def get_weather(city):
    try:
        url = (
            "https://wttr.in/"
            + httpx.QueryParams({"": city}).get("")
            + "?format=j1"
        )

        async with httpx.AsyncClient(timeout=20) as client:
            response = await client.get(url)
            response.raise_for_status()
            data = response.json()

        current = data["current_condition"][0]

        temperature = current["temp_C"]
        feels_like = current["FeelsLikeC"]
        humidity = current["humidity"]
        description = current["weatherDesc"][0]["value"]
        wind = current["windspeedKmph"]

        return (
            f"🌤 Погода: {city}\n\n"
            f"Температура: {temperature}°C\n"
            f"Ощущается как: {feels_like}°C\n"
            f"Состояние: {description}\n"
            f"Влажность: {humidity}%\n"
            f"Ветер: {wind} км/ч"
        )

    except Exception:
        logger.exception("Ошибка получения погоды")
        return "Не удалось получить погоду."


# ============================================================
# TRANSLATION
# ============================================================

async def translate_text(text):
    prompt = f"""
Переведи следующий текст на русский язык.
Если текст уже на русском, переведи его на английский.
Сохрани смысл и форматирование.

Текст:
{text}
"""

    return await gemini_request(prompt)


# ============================================================
# DOCUMENT READING
# ============================================================

async def read_document(update, context):
    message = update.effective_message

    if not message or not message.document:
        return

    document = message.document

    if document.file_size and document.file_size > 10 * 1024 * 1024:
        await message.reply_text(
            "Файл слишком большой. Максимальный размер — 10 МБ."
        )
        return

    filename = document.file_name or ""

    if not filename.lower().endswith(".pdf"):
        await message.reply_text(
            "Пока поддерживаются PDF-документы."
        )
        return

    try:
        file = await context.bot.get_file(document.file_id)

        file_bytes = await file.download_as_bytearray()

        import io

        reader = PdfReader(io.BytesIO(file_bytes))

        pages = []

        for page in reader.pages[:30]:
            pages.append(page.extract_text() or "")

        text = "\n".join(pages)

        if not text.strip():
            await message.reply_text(
                "Не удалось извлечь текст из PDF."
            )
            return

        prompt = (
            "Проанализируй документ и кратко объясни его содержание. "
            "Выдели главные мысли и важные детали.\n\n"
            + text[:20000]
        )

        answer = await gemini_request(prompt)

        await message.reply_text(answer[:4000])

    except Exception:
        logger.exception("Ошибка чтения документа")

        await message.reply_text(
            "Не удалось обработать документ."
        )


# ============================================================
# HISTORY
# ============================================================

async def get_history():
    return await db_query(
        """
        SELECT role, content
        FROM jarvis_history
        WHERE owner_id = %s
        ORDER BY created_at DESC
        LIMIT 20
        """,
        (OWNER_ID,),
        fetch=True,
    )


async def save_history(role, content):
    await db_query(
        """
        INSERT INTO jarvis_history(owner_id, role, content)
        VALUES(%s, %s, %s)
        """,
        (OWNER_ID, role, content),
    )


async def clear_history():
    await db_query(
        """
        DELETE FROM jarvis_history
        WHERE owner_id = %s
        """,
        (OWNER_ID,),
    )


# ============================================================
# LEARNING MODE
# ============================================================

async def get_learning_mode():
    rows = await db_query(
        """
        SELECT learning_mode
        FROM jarvis_settings
        WHERE owner_id = %s
        """,
        (OWNER_ID,),
        fetch=True,
    )

    if not rows:
        await db_query(
            """
            INSERT INTO jarvis_settings(owner_id, learning_mode)
            VALUES(%s, TRUE)
            ON CONFLICT(owner_id) DO NOTHING
            """,
            (OWNER_ID,),
        )

        return True

    return rows[0]["learning_mode"]


async def set_learning_mode(enabled):
    await db_query(
        """
        INSERT INTO jarvis_settings(owner_id, learning_mode)
        VALUES(%s, %s)
        ON CONFLICT(owner_id)
        DO UPDATE SET learning_mode = EXCLUDED.learning_mode
        """,
        (OWNER_ID, enabled),
    )


# ============================================================
# GEMINI CHAT
# ============================================================

async def ask_gemini(user_text):
history = await get_history()
memory_rows = await get_memory()

memory_text = "\n".join(
    row["content"]
    for row in memory_rows
)
system_instruction = f"""

Ты — J.A.R.V.I.S., персональный цифровой ассистент.

ТВОЯ ЛИЧНОСТЬ:

* Ты спокойный, умный и внимательный ассистент.
* Общайся естественно и уверенно.
* Не будь чрезмерно формальным.
* Используй русский язык, если пользователь не просит другой.

ПРАВИЛА:

* Учитывай контекст предыдущих сообщений.
* Понимай продолжение разговора.
* Не заставляй пользователя повторять известную информацию.
* Если не знаешь ответа, честно скажи об этом.
* Не выдумывай факты.
* Объясняй сложные вещи понятным языком.
* При сложных задачах разбивай решение на этапы.

ИЗВЕСТНАЯ ИНФОРМАЦИЯ О ВЛАДЕЛЬЦЕ:
{memory_text}
“””

contents = []
for row in reversed(history):
    role = row["role"]
    if role not in ("user", "assistant"):
        continue
    contents.append({
        "role": "model" if role == "assistant" else "user",
        "parts": [
            {"text": row["content"]}
        ],
    })
contents.append({
    "role": "user",
    "parts": [
        {"text": user_text}
    ],
})
try:
    answer = await gemini_request(
        contents=contents,
        system_instruction=system_instruction,
    )
except GeminiQuotaExceeded:
    logger.warning(
        "Gemini: квота исчерпана. Переключение на Groq."
    )
    try:
        answer = await groq_request(
            contents=contents,
            system_instruction=system_instruction,
        )
    except Exception:
        logger.exception("Ошибка резервной модели Groq")
        answer = (
            "Gemini исчерпал дневную квоту, "
            "а резервная модель Groq сейчас недоступна. "
            "Попробуй позже."
        )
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

        if result:
            await update.message.reply_text(
                "✅ Информация сохранена в память."
            )

        return True

    if lowered in ("нет", "не сохраняй", "отмена", "отклонить"):
        pending = await get_pending_memory()

        if not pending:
            return False

        await reject_memory()

        await update.message.reply_text(
            "Хорошо, не буду сохранять эту информацию."
        )

        return True

    return False


# ============================================================
# HELP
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


# ============================================================
# COMMAND HANDLER
# ============================================================

async def handle_command(update, context):
    message = update.effective_message

    if not message or not message.text:
        return False

    text = message.text.strip()
    command = text.split()[0].split("@")[0].lower()
    argument = text.partition(" ")[2].strip()

    if command == "/start":
        await message.reply_text(
            "🔷 J.A.R.V.I.S. ONLINE\n\n"
            "Здравствуйте! Система успешно запущена.\n\n"
            "🧠 Искусственный интеллект: Gemini\n"
            "🗄 База данных: Neon PostgreSQL\n"
            "🎨 Генерация изображений: Cloudflare\n"
            "🟢 Статус: основные системы готовы.\n\n"
            "Чем могу помочь?\n\n"
            + HELP_TEXT,
            parse_mode="HTML",
        )
        return True

    if command == "/help":
        await message.reply_text(
            HELP_TEXT,
            parse_mode="HTML",
        )
        return True

    if command == "/status":
        await message.reply_text(
            "🟢 J.A.R.V.I.S. работает.\n"
            "Gemini: настроен\n"
            "Neon PostgreSQL: настроен\n"
            "Cloudflare: "
            + ("настроен" if CLOUDFLARE_API_TOKEN else "не настроен")
        )
        return True

    if command == "/clear":
        await clear_history()
        await message.reply_text("История разговора очищена.")
        return True

    if command == "/remember":
        if not argument:
            await message.reply_text(
                "Использование: /remember текст"
            )
            return True

        if await remember_fact(argument):
            await message.reply_text("✅ Сохранено в память.")
        else:
            await message.reply_text(
                "Эту информацию нельзя сохранять в памяти."
            )

        return True

    if command == "/memory":
        rows = await get_memory()

        if not rows:
            await message.reply_text("Память пока пуста.")
            return True

        output = "\n\n".join(
            f'#{row["id"]}: {row["content"]}'
            for row in rows
        )

        await message.reply_text(output[:4000])
        return True

    if command == "/memory_pending":
        rows = await get_pending_memory()

        if not rows:
            await message.reply_text(
                "Нет предложений для сохранения."
            )
            return True

        output = "\n\n".join(
            f'#{row["id"]}: {row["content"]}'
            for row in rows
        )

        await message.reply_text(
            output[:3500]
            + "\n\nПодтвердить: /memory_yes\nОтклонить: /memory_no"
        )

        return True

    if command == "/memory_yes":
        result = await confirm_memory()

        await message.reply_text(
            "Информация сохранена."
            if result
            else "Нет ожидающих предложений."
        )

        return True

    if command == "/memory_no":
        result = await reject_memory()

        await message.reply_text(
            "Предложение отклонено."
            if result
            else "Нет ожидающих предложений."
        )

        return True

    if command == "/memory_search":
        if not argument:
            await message.reply_text(
                "Использование: /memory_search текст"
            )
            return True

        rows = await search_memory(argument)

        if not rows:
            await message.reply_text("Ничего не найдено.")
            return True

        output = "\n\n".join(
            f'#{row["id"]}: {row["content"]}'
            for row in rows
        )

        await message.reply_text(output[:4000])
        return True

    if command == "/forget":
        try:
            memory_id = int(argument)
            await forget_memory(memory_id)

            await message.reply_text("Готово.")
        except ValueError:
            await message.reply_text(
                "Использование: /forget ID"
            )

        return True

    if command == "/note":
        if not argument:
            await message.reply_text(
                "Использование: /note текст"
            )
            return True

        await add_note(argument)
        await message.reply_text("📝 Заметка сохранена.")
        return True

    if command == "/notes":
        rows = await get_notes()

        if not rows:
            await message.reply_text("Заметок пока нет.")
            return True

        output = "\n\n".join(
            f'#{row["id"]}: {row["content"]}'
            for row in rows
        )

        await message.reply_text(output[:4000])
        return True

    if command == "/delnote":
        try:
            await delete_note(int(argument))
            await message.reply_text("Заметка удалена.")
        except ValueError:
            await message.reply_text(
                "Использование: /delnote ID"
            )

        return True

    if command == "/task":
        if not argument:
            await message.reply_text(
                "Использование: /task текст"
            )
            return True

        due_at = parse_task_date(argument)

        priority = "medium"

        if "высокий приоритет" in argument.lower():
            priority = "high"
        elif "низкий приоритет" in argument.lower():
            priority = "low"

        await add_task(
            argument,
            due_at=due_at,
            priority=priority,
        )

        await message.reply_text("✅ Задача добавлена.")
        return True

    if command == "/tasks":
        rows = await get_tasks()

        await message.reply_text(
            format_task_list(rows)
        )

        return True

    if command == "/today":
        rows = await get_today_tasks()

        await message.reply_text(
            format_task_list(
                rows,
                "На сегодня задач нет.",
            )
        )

        return True

    if command == "/week":
        rows = await get_week_tasks()

        await message.reply_text(
            format_task_list(
                rows,
                "На эту неделю задач нет.",
            )
        )

        return True

    if command == "/overdue":
        rows = await get_overdue_tasks()

        await message.reply_text(
            format_task_list(
                rows,
                "Просроченных задач нет.",
            )
        )

        return True

    if command == "/plan":
        await message.reply_text(
            "Составляю план..."
        )

        answer = await generate_plan_summary()

        await message.reply_text(answer[:4000])
        return True

    if command == "/done":
        try:
            await complete_task(int(argument))
            await message.reply_text("Задача завершена.")
        except ValueError:
            await message.reply_text(
                "Использование: /done ID"
            )

        return True

    if command == "/deltask":
        try:
            await delete_task(int(argument))
            await message.reply_text("Задача удалена.")
        except ValueError:
            await message.reply_text(
                "Использование: /deltask ID"
            )

        return True

    if command == "/remind":
        remind_at = parse_reminder(argument)

        if not remind_at:
            await message.reply_text(
                "Пример: /remind завтра в 09:00 Проверить почту"
            )
            return True

        content = re.sub(
            r"через\s+\d+\s+(минут\w*|час\w*|дн\w*)",
            "",
            argument,
            flags=re.I,
        )

        content = re.sub(
            r"(сегодня|завтра|послезавтра)\s+в\s+\d{1,2}:\d{2}",
            "",
            content,
            flags=re.I,
        ).strip()

        await add_reminder(
            update.effective_chat.id,
            content or "Выполнить задачу",
            remind_at,
        )

        await message.reply_text("⏰ Напоминание создано.")
        return True

    if command == "/reminders":
        rows = await get_reminders()

        if not rows:
            await message.reply_text(
                "Напоминаний пока нет."
            )
            return True

        output = "\n\n".join(
            (
                f'#{row["id"]}: {row["content"]}\n'
                f'Время: {row["remind_at"].astimezone(LOCAL_TZ):%d.%m.%Y %H:%M}'
            )
            for row in rows
        )

        await message.reply_text(output[:4000])
        return True

    if command == "/delremind":
        try:
            await delete_reminder(int(argument))
            await message.reply_text(
                "Напоминание удалено."
            )
        except ValueError:
            await message.reply_text(
                "Использование: /delremind ID"
            )

        return True

    if command == "/calc":
        if not argument:
            await message.reply_text(
                "Пример: /calc 15 * (4 + 2)"
            )
            return True

        try:
            result = safe_calculate(argument)

            await message.reply_text(
                f"🧮 Результат: {result}"
            )

        except Exception as error:
            await message.reply_text(
                f"Ошибка вычисления: {error}"
            )

        return True

    if command == "/search":
        if not argument:
            await message.reply_text(
                "Использование: /search запрос"
            )
            return True

        result = await format_search_results(argument)

        await message.reply_text(
            result[:4000],
            parse_mode="HTML",
            disable_web_page_preview=True,
        )

        return True

    if command == "/weather":
        if not argument:
            await message.reply_text(
                "Использование: /weather город"
            )
            return True

        result = await get_weather(argument)

        await message.reply_text(result)
        return True

    if command == "/translate":
        if not argument:
            await message.reply_text(
                "Использование: /translate текст"
            )
            return True

        result = await translate_text(argument)

        await message.reply_text(result[:4000])
        return True

    if command == "/image":
        if not argument:
            await message.reply_text(
                "Использование: /image описание изображения"
            )
            return True

        await message.reply_text(
            "🎨 Создаю изображение..."
        )

        image_data, error = await generate_image(argument)

        if error:
            await message.reply_text(error)
            return True

        from io import BytesIO

        image_file = BytesIO(image_data)
        image_file.name = "jarvis_image.png"

        await message.reply_photo(
            photo=image_file,
            caption="J.A.R.V.I.S. | Персональный цифровой ассистент",
        )

        return True

    if command == "/learn_on":
        await set_learning_mode(True)

        await message.reply_text(
            "Режим предложений памяти включён."
        )

        return True

    if command == "/learn_off":
        await set_learning_mode(False)

        await message.reply_text(
            "Режим предложений памяти выключен."
        )

        return True

    return False


# ============================================================
# OWNER MESSAGE PROCESSING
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
                    "🧠 Я заметил информацию, которую можно "
                    "сохранить в память:\n\n"
                    f"«{latest['content']}»\n\n"
                    "Сохранить? Ответь «да» или «нет»."
                )

    except Exception:
        logger.exception("Ошибка обработки сообщения владельца")

        await message.reply_text(
            "Произошла ошибка. Попробуй ещё раз позже."
        )


# ============================================================
# BUSINESS MESSAGE PROCESSING
# ============================================================

async def process_business_text(update, context):
    message = update.effective_message

    if not message or not message.text:
        return

    text = message.text.strip()

    try:
        answer = await gemini_request(
            f"""
Ты — J.A.R.V.I.S., персональный цифровой ассистент.

Отвечай понятно и вежливо.
Не используй личную память владельца.

Сообщение:
{text}
"""
        )

        await context.bot.send_message(
            chat_id=message.chat_id,
            text=answer[:4000],
            business_connection_id=message.business_connection_id,
        )

    except Exception:
        logger.exception(
            "Ошибка обработки Telegram Business сообщения"
        )


# ============================================================
# TELEGRAM UPDATE ROUTER
# ============================================================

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

    if message.business_connection_id:
        await process_business_text(update, context)
        return

    if message.from_user and message.from_user.id == OWNER_ID:
        await process_owner_text(update, context)


# ============================================================
# TELEGRAM APPLICATION
# ============================================================

telegram_application = (
    Application.builder()
    .token(TELEGRAM_BOT_TOKEN)
    .build()
)

telegram_application.add_handler(
    TypeHandler(Update, update_router)
)


# ============================================================
# FASTAPI / RENDER WEBHOOK
# ============================================================

reminder_task = None


@asynccontextmanager
async def lifespan(app):
    global reminder_task

    logger.info("Запуск J.A.R.V.I.S.")

    await asyncio.to_thread(init_database_sync)

    await telegram_application.initialize()
    await telegram_application.start()

    if TELEGRAM_WEBHOOK_URL:
        await telegram_application.bot.set_webhook(
            url=TELEGRAM_WEBHOOK_URL,
            allowed_updates=Update.ALL_TYPES,
        )

    reminder_task = asyncio.create_task(
        reminder_loop(telegram_application)
    )

    logger.info("J.A.R.V.I.S. запущен")

    yield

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
    return {
        "status": "online",
        "name": "J.A.R.V.I.S.",
    }


@app.get("/health")
async def health():
    return {
        "status": "healthy",
    }


@app.post("/telegram")
async def telegram_webhook(request: Request):
    try:
        data = await request.json()

        update = Update.de_json(
            data,
            telegram_application.bot,
        )

        await telegram_application.process_update(update)

        return {
            "ok": True,
        }

    except Exception:
        logger.exception("Ошибка Telegram webhook")

        raise HTTPException(
            status_code=500,
            detail="Webhook processing failed",
        )
