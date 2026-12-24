import os
import asyncio
import logging
import re
from contextlib import asynccontextmanager
import httpx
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
WEATHER_GEOCODING_URL = (
    "https://geocoding-api.open-meteo.com/v1/search"
)
WEATHER_API_URL = (
    "https://api.open-meteo.com/v1/forecast"
)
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
# ОПРЕДЕЛЕНИЕ ПОГОДНЫХ ЗАПРОСОВ
# =========================
WEATHER_KEYWORDS = (
    "погод",
    "температур",
    "дожд",
    "снег",
    "ветер",
    "прогноз погоды",
    "осадки"
)
CITY_FORMS = {
    "минске": "Минск",
    "минска": "Минск",
    "москве": "Москва",
    "москвы": "Москва",
    "варшаве": "Варшава",
    "варшавы": "Варшава",
    "лондоне": "Лондон",
    "лондона": "Лондон",
    "берлине": "Берлин",
    "берлина": "Берлин",
    "париже": "Париж",
    "парижа": "Париж",
    "брюсселе": "Брюссель",
    "брюсселя": "Брюссель",
    "киеве": "Киев",
    "киевa": "Киев",
    "риме": "Рим",
    "римa": "Рим",
    "стамбуле": "Стамбул",
    "стамбула": "Стамбул",
    "нью-йорке": "Нью-Йорк",
    "нью-йорка": "Нью-Йорк"
}
def is_weather_request(text: str) -> bool:
    lowered = text.lower()
    return any(
        keyword in lowered
        for keyword in WEATHER_KEYWORDS
    )
def extract_city(text: str):
    lowered = text.lower().strip()
    # Сначала проверяем известные формы городов
    for form, city in CITY_FORMS.items():
        if re.search(
            r"(?<!\w)" + re.escape(form) + r"(?!\w)",
            lowered
        ):
            return city
    # Ищем конструкцию: погода в Минске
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
        city = city.strip(" .,!?")
        if city:
            return city
    return None
# =========================
# ПОГОДА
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
        99: "Сильная гроза с градом"
    }
    return descriptions.get(
        code,
        "Переменная погода"
    )
async def get_weather(city: str) -> str:
    timeout = httpx.Timeout(20.0)
    async with httpx.AsyncClient(
        timeout=timeout
    ) as http:
        # Получаем координаты города
        geo_response = await http.get(
            WEATHER_GEOCODING_URL,
            params={
                "name": city,
                "count": 1,
                "language": "ru",
                "format": "json"
            }
        )
        geo_response.raise_for_status()
        geo_data = geo_response.json()
        results = geo_data.get("results", [])
        if not results:
            return (
                f"Не удалось найти город «{city}». "
                "Проверьте название и попробуйте ещё раз."
            )
        location = results[0]
        latitude = location["latitude"]
        longitude = location["longitude"]
        city_name = location.get("name", city)
        country = location.get("country", "")
        # Получаем погоду и прогноз
        weather_response = await http.get(
            WEATHER_API_URL,
            params={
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
                "forecast_days": 2
            }
        )
        weather_response.raise_for_status()
        data = weather_response.json()
        current = data.get("current", {})
        daily = data.get("daily", {})
        current_temp = current.get("temperature_2m")
        feels_like = current.get("apparent_temperature")
        humidity = current.get("relative_humidity_2m")
        precipitation = current.get("precipitation")
        wind = current.get("wind_speed_10m")
        code = current.get("weather_code")
        if current_temp is None:
            return "Не удалось получить текущую погоду."
        description = weather_description(
            int(code)
        )
        result = [
            f"🌍 Погода в городе: {city_name}, {country}",
            "",
            f"🌤️ Сейчас: {description}",
            f"🌡️ Температура: {current_temp} °C",
            f"🤔 Ощущается как: {feels_like} °C",
            f"💧 Влажность: {humidity}%",
            f"🌧️ Осадки: {precipitation} мм",
            f"💨 Ветер: {wind} км/ч",
            "",
            "📅 ПРОГНОЗ НА ЗАВТРА"
        ]
        if daily.get("time") and len(daily["time"]) > 1:
            tomorrow_code = daily["weather_code"][1]
            tomorrow_description = weather_description(
                int(tomorrow_code)
            )
            tomorrow_min = daily["temperature_2m_min"][1]
            tomorrow_max = daily["temperature_2m_max"][1]
            tomorrow_rain = daily[
                "precipitation_probability_max"
            ][1]
            result.extend([
                f"🌤️ {tomorrow_description}",
                f"🌡️ Температура: {tomorrow_min}...{tomorrow_max} °C",
                f"🌧️ Вероятность осадков: {tomorrow_rain}%"
            ])
        result.extend([
            "",
            "Источник: Open-Meteo"
        ])
        return "\n".join(result)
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
    user_text: str,
    context,
    chat_id: int,
    business_connection_id=None
):
    # Если запрос связан с погодой
    if is_weather_request(user_text):
        city = extract_city(user_text)
        if not city:
            answer = (
                "Укажите город, для которого нужна погода. "
                "Например: «Какая погода в Минске?»"
            )
        else:
            try:
                logger.info("Weather request: city=%s", city)
                answer = await get_weather(city)
            except Exception:
                logger.exception("Weather request failed")
                answer = (
                    "Не удалось получить данные о погоде. "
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
# ОБРАБОТКА СООБЩЕНИЙ
# =========================
processed_updates = set()
async def update_router(
    update: Update,
    context: ContextTypes.DEFAULT_TYPE
):
    try:
        if update.update_id in processed_updates:
            logger.info("Duplicate update ignored")
            return
        processed_updates.add(update.update_id)
        if len(processed_updates) > 5000:
            processed_updates.clear()
            processed_updates.add(update.update_id)
        # ЛИЧНЫЙ ЧАТ
        if update.message:
            message = update.message
            logger.info(
                "PRIVATE UPDATE: text=%s voice=%s",
                bool(message.text),
                bool(message.voice)
            )
            if not message.from_user:
                return
            if message.from_user.id != OWNER_ID:
                return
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
            await process_text(
                user_text,
                context,
                message.chat_id
            )
            return
        # TELEGRAM BUSINESS
        if update.business_message:
            message = update.business_message
            logger.info(
                "BUSINESS UPDATE: text=%s voice=%s",
                bool(message.text),
                bool(message.voice)
            )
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
        "mode": "text",
        "weather": "enabled"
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
