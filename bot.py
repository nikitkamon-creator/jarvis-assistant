import os
import asyncio
import logging
import re
import time
from contextlib import asynccontextmanager
import httpx
from fastapi import FastAPI, Request, HTTPException
import uvicorn
from telegram import Update
from telegram.ext import Application, TypeHandler, ContextTypes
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
GEOCODING_URL = "https://geocoding-api.open-meteo.com/v1/search"
WEATHER_URL = "https://api.open-meteo.com/v1/forecast"
CACHE_SECONDS = 600
# =========================
# ЛОГИ
# =========================
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s"
)
logger = logging.getLogger("JARVIS")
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
            return "Не удалось сформировать ответ."
        except Exception:
            logger.exception(
                "Gemini request failed, attempt %s",
                attempt + 1
            )
            if attempt < 2:
                await asyncio.sleep(3 * (attempt + 1))
    return "Сейчас AI временно недоступен. Попробуйте позже."
# =========================
# ГОРОДА
# =========================
CITY_FORMS = {
    "минске": "Минск",
    "минска": "Минск",
    "могилёве": "Могилёв",
    "могилеве": "Могилёв",
    "могилёва": "Могилёв",
    "могилева": "Могилёв",
    "варшаве": "Варшава",
    "варшавы": "Варшава",
    "москве": "Москва",
    "москвы": "Москва",
    "брюсселе": "Брюссель",
    "брюсселя": "Брюссель",
    "берлине": "Берлин",
    "берлина": "Берлин",
    "париже": "Париж",
    "парижа": "Париж",
    "лондоне": "Лондон",
    "лондона": "Лондон",
    "киеве": "Киев",
    "киевa": "Киев",
    "риме": "Рим",
    "римa": "Рим",
    "стамбуле": "Стамбул",
    "стамбула": "Стамбул",
    "нью-йорке": "Нью-Йорк",
}
WEATHER_KEYWORDS = (
    "погод",
    "температур",
    "дожд",
    "снег",
    "ветер",
    "осадки",
)
def is_weather_request(text: str) -> bool:
    lowered = text.lower()
    return any(
        keyword in lowered
        for keyword in WEATHER_KEYWORDS
    )
def extract_city(text: str):
    lowered = text.lower().strip()
    for form, city in CITY_FORMS.items():
        pattern = (
            r"(?<!\w)"
            + re.escape(form)
            + r"(?!\w)"
        )
        if re.search(pattern, lowered):
            return city
    match = re.search(
        r"\b(?:в|для|по)\s+"
        r"([a-zа-яё][a-zа-яё\- ]{1,40})",
        lowered,
        re.IGNORECASE
    )
    if match:
        city = match.group(1).strip()
        city = re.split(
            r"\s+(?:сегодня|завтра|сейчас|послезавтра)\b",
            city
        )[0]
        return city.strip(" .,!?")
    return None
# =========================
# КЭШ И ОЧЕРЕДЬ ПОГОДЫ
# =========================
weather_cache = {}
weather_lock = asyncio.Lock()
# =========================
# ОПИСАНИЕ ПОГОДЫ
# =========================
def weather_description(code: int) -> str:
    descriptions = {
        0: "Ясно",
        1: "Преимущественно ясно",
        2: "Переменная облачность",
        3: "Пасмурно",
        45: "Туман",
        48: "Изморозевый туман",
        51: "Слабая морось",
        53: "Умеренная морось",
        55: "Сильная морось",
        61: "Небольшой дождь",
        63: "Умеренный дождь",
        65: "Сильный дождь",
        71: "Небольшой снег",
        73: "Умеренный снег",
        75: "Сильный снег",
        80: "Ливень",
        81: "Умеренный ливень",
        82: "Сильный ливень",
        95: "Гроза",
        96: "Гроза с градом",
        99: "Сильная гроза с градом",
    }
    return descriptions.get(code, "Переменная погода")
# =========================
# HTTP-ЗАПРОС С ПОВТОРАМИ
# =========================
async def request_json(http, url, params):
    for attempt in range(4):
        try:
            response = await http.get(
                url,
                params=params
            )
            if response.status_code == 429:
                if attempt < 3:
                    delay = 3 * (2 ** attempt)
                    logger.warning(
                        "Weather API rate limited. Waiting %s seconds",
                        delay
                    )
                    await asyncio.sleep(delay)
                    continue
                raise RuntimeError(
                    "Погодный сервис временно ограничил запросы."
                )
            response.raise_for_status()
            return response.json()
        except httpx.HTTPStatusError:
            raise
        except httpx.RequestError:
            if attempt < 3:
                await asyncio.sleep(2 * (attempt + 1))
                continue
            raise
    raise RuntimeError("Не удалось получить данные.")
# =========================
# ПОЛУЧЕНИЕ ПОГОДЫ
# =========================
async def get_weather(city: str) -> str:
    cache_key = city.lower()
    async with weather_lock:
        cached = weather_cache.get(cache_key)
        if cached:
            saved_time, saved_result = cached
            if time.monotonic() - saved_time < CACHE_SECONDS:
                logger.info("Weather cache hit")
                return saved_result
        timeout = httpx.Timeout(25.0)
        async with httpx.AsyncClient(
            timeout=timeout
        ) as http:
            geo_data = await request_json(
                http,
                GEOCODING_URL,
                {
                    "name": city,
                    "count": 1,
                    "language": "ru",
                    "format": "json",
                }
            )
            results = geo_data.get("results", [])
            if not results:
                return (
                    f"Не удалось найти город «{city}». "
                    "Проверьте название."
                )
            location = results[0]
            latitude = location["latitude"]
            longitude = location["longitude"]
            city_name = location.get("name", city)
            country = location.get("country", "")
            weather_data = await request_json(
                http,
                WEATHER_URL,
                {
                    "latitude": latitude,
                    "longitude": longitude,
                    "current": (
                        "temperature_2m,"
                        "apparent_temperature,"
                        "relative_humidity_2m,"
                        "precipitation,"
                        "weather_code,"
                        "wind_speed_10m"
                    ),
                    "daily": (
                        "weather_code,"
                        "temperature_2m_max,"
                        "temperature_2m_min,"
                        "precipitation_probability_max"
                    ),
                    "timezone": "auto",
                    "forecast_days": 2,
                }
            )
        current = weather_data.get("current", {})
        daily = weather_data.get("daily", {})
        temperature = current.get("temperature_2m")
        if temperature is None:
            raise RuntimeError("Нет данных о температуре.")
        description = weather_description(
            int(current.get("weather_code", 0))
        )
        result = [
            f"🌍 Погода: {city_name}, {country}",
            "",
            f"🌤️ Сейчас: {description}",
            f"🌡️ Температура: {temperature} °C",
            f"🤔 Ощущается как: {current.get('apparent_temperature')} °C",
            f"💧 Влажность: {current.get('relative_humidity_2m')}%",
            f"🌧️ Осадки: {current.get('precipitation')} мм",
            f"💨 Ветер: {current.get('wind_speed_10m')} км/ч",
            "",
            "📅 ПРОГНОЗ НА ЗАВТРА",
        ]
        if len(daily.get("time", [])) > 1:
            tomorrow_code = daily["weather_code"][1]
            result.extend([
                weather_description(int(tomorrow_code)),
                (
                    f"🌡️ Температура: "
                    f"{daily['temperature_2m_min'][1]}..."
                    f"{daily['temperature_2m_max'][1]} °C"
                ),
                (
                    f"🌧️ Вероятность осадков: "
                    f"{daily['precipitation_probability_max'][1]}%"
                ),
            ])
        result.extend([
            "",
            "Источник: Open-Meteo",
        ])
        answer = "\n".join(result)
        weather_cache[cache_key] = (
            time.monotonic(),
            answer
        )
        return answer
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
# ОБЩАЯ ОБРАБОТКА ТЕКСТА
# =========================
async def process_text(
    user_text,
    context,
    chat_id,
    business_connection_id=None
):
    if is_weather_request(user_text):
        city = extract_city(user_text)
        if not city:
            answer = (
                "Укажите город. Например: "
                "«Какая погода в Минске?»"
            )
        else:
            try:
                logger.info("Weather request started")
                answer = await get_weather(city)
            except Exception:
                logger.exception("Weather request failed")
                answer = (
                    "Погодный сервис временно недоступен "
                    "или ограничил запросы. "
                    "Попробуйте немного позже."
                )
    else:
        answer = await ask_gemini(user_text)
    await send_text(
        context,
        chat_id,
        answer,
        business_connection_id=business_connection_id
    )
# =========================
# ОБРАБОТКА TELEGRAM
# =========================
processed_updates = set()
async def update_router(
    update: Update,
    context: ContextTypes.DEFAULT_TYPE
):
    try:
        if update.update_id in processed_updates:
            return
        processed_updates.add(update.update_id)
        if len(processed_updates) > 5000:
            processed_updates.clear()
            processed_updates.add(update.update_id)
        # ЛИЧНЫЙ ЧАТ
        if update.message:
            message = update.message
            if not message.from_user:
                return
            if message.from_user.id != OWNER_ID:
                return
            if not message.text:
                if message.voice:
                    await message.reply_text(
                        "Сейчас я работаю в текстовом режиме."
                    )
                return
            user_text = message.text.strip()
            if not user_text:
                return
            if user_text.startswith("/start"):
                await send_text(
                    context,
                    message.chat_id,
                    "Связь установлена. Все системы работают."
                )
                return
            await process_text(
                user_text,
                context,
                message.chat_id
            )
            return
        # TELEGRAM BUSINESS
        if update.business_message:
            message = update.business_message
            connection_id = message.business_connection_id
            if not connection_id:
                return
            if message.from_user and message.from_user.id == OWNER_ID:
                return
            if not message.text:
                return
            user_text = message.text.strip()
            if not user_text:
                return
            await process_text(
                user_text,
                context,
                message.chat_id,
                business_connection_id=connection_id
            )
            return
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
    await bot_app.bot.set_webhook(
        url=f"{BASE_URL}/telegram",
        allowed_updates=[
            "message",
            "business_message",
            "business_connection",
        ],
        secret_token=WEBHOOK_SECRET if WEBHOOK_SECRET else None,
        drop_pending_updates=False
    )
    logger.info("Telegram webhook configured")
    yield
    await bot_app.stop()
    await bot_app.shutdown()
app = FastAPI(lifespan=lifespan)
@app.get("/")
async def home():
    return {
        "status": "online",
        "assistant": "J.A.R.V.I.S.",
        "mode": "text",
        "weather": "enabled",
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
