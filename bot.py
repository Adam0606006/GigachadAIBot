import os
import logging
import asyncio
import uuid
import time
from typing import Dict, Optional

from aiogram import Bot, Dispatcher, types, F
from aiogram.filters import Command
from aiogram.fsm.context import FSMContext
from aiogram.fsm.storage.memory import MemoryStorage
from aiogram.types import (
    InlineKeyboardMarkup, InlineKeyboardButton,
    BufferedInputFile
)
from dotenv import load_dotenv
from gigachat import GigaChat
from gigachat.models import Chat, Messages
import requests

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

TELEGRAM_TOKEN = os.getenv("TELEGRAM_TOKEN")
GIGACHAT_CREDENTIALS = os.getenv("GIGACHAT_CREDENTIALS")
GIGACHAT_SCOPE = os.getenv("GIGACHAT_SCOPE")
SALUTESPEECH_AUTH_KEY = os.getenv("SALUTESPEECH_AUTH_KEY")

if not TELEGRAM_TOKEN:
    raise ValueError("TELEGRAM_TOKEN не найден")
if not GIGACHAT_CREDENTIALS:
    raise ValueError("GIGACHAT_CREDENTIALS не найден")

user_histories: Dict[int, list] = {}

bot = Bot(token=TELEGRAM_TOKEN)
storage = MemoryStorage()
dp = Dispatcher(storage=storage)

giga = GigaChat(
    credentials=GIGACHAT_CREDENTIALS,
    scope=GIGACHAT_SCOPE,
    verify_ssl_certs=False,
    timeout=120
)

token_cache = {"token": None, "expires_at": 0}

def get_main_keyboard() -> InlineKeyboardMarkup:
    buttons = [
        [
            InlineKeyboardButton(text="💬 Текстовый чат", callback_data="text_chat"),
            InlineKeyboardButton(text="🎤 Голосовой чат", callback_data="voice_chat")
        ],
        [
            InlineKeyboardButton(text="🔄 Очистить историю", callback_data="clear_history")
        ]
    ]
    return InlineKeyboardMarkup(inline_keyboard=buttons)

def get_back_keyboard() -> InlineKeyboardMarkup:
    buttons = [[InlineKeyboardButton(text="◀️ На главную", callback_data="back_to_main")]]
    return InlineKeyboardMarkup(inline_keyboard=buttons)

def get_user_history(user_id: int) -> list:
    if user_id not in user_histories:
        user_histories[user_id] = [
            {"role": "system", "content": "Ты — дружелюбный AI-ассистент. Отвечай на русском языке кратко и по делу. Максимум 2-3 предложения."}
        ]
    return user_histories[user_id]

def clear_user_history(user_id: int) -> None:
    user_histories[user_id] = [
        {"role": "system", "content": "Ты — дружелюбный AI-ассистент. Отвечай на русском языке кратко и по делу. Максимум 2-3 предложения."}
    ]

async def get_gigachat_response(user_id: int, user_message: str) -> str:
    try:
        history = get_user_history(user_id)
        history.append({"role": "user", "content": user_message})
        
        messages = [Messages(role=m["role"], content=m["content"]) for m in history[-10:]]
        
        request = Chat(messages=messages, temperature=0.7, max_tokens=500)
        response = giga.chat(request)
        assistant_message = response.choices[0].message.content
        
        history.append({"role": "assistant", "content": assistant_message})
        
        if len(history) > 20:
            user_histories[user_id] = [history[0]] + history[-19:]
        
        return assistant_message
    except Exception as e:
        logger.error(f"GigaChat ошибка: {e}")
        return f"Извините, произошла ошибка"

async def get_salutespeech_token() -> Optional[str]:
    if token_cache["token"] and time.time() < token_cache["expires_at"]:
        return token_cache["token"]
    
    try:
        url = "https://ngw.devices.sberbank.ru:9443/api/v2/oauth"
        headers = {
            "Authorization": f"Basic {SALUTESPEECH_AUTH_KEY}",
            "RqUID": str(uuid.uuid4()),
            "Content-Type": "application/x-www-form-urlencoded"
        }
        data = {"scope": "SALUTE_SPEECH_PERS"}
        
        response = requests.post(url, headers=headers, data=data, verify=False, timeout=30)
        
        if response.status_code == 200:
            token_data = response.json()
            token_cache["token"] = token_data.get("access_token")
            token_cache["expires_at"] = time.time() + 1700
            logger.info("Токен SaluteSpeech получен")
            return token_cache["token"]
        
        logger.error(f"Ошибка получения токена: {response.status_code}")
        return None
    except Exception as e:
        logger.error(f"Token error: {e}")
        return None


async def recognize_speech(audio_bytes: bytes) -> Optional[str]:
    try:
        token = await get_salutespeech_token()
        if not token:
            return None
        
        url = "https://smartspeech.sber.ru/rest/v1/speech:recognize"
        headers = {
            "Authorization": f"Bearer {token}",
            "Content-Type": "audio/ogg;codecs=opus",
            "Accept": "application/json"
        }
        
        response = requests.post(url, headers=headers, data=audio_bytes, verify=False, timeout=60)
        
        if response.status_code == 200:
            result = response.json()
            if "result" in result and isinstance(result["result"], list) and len(result["result"]) > 0:
                return result["result"][0]
            return None
        else:
            logger.error(f"Ошибка распознавания: {response.status_code}")
            return None
            
    except Exception as e:
        logger.error(f"Ошибка распознавания: {e}")
        return None


async def synthesize_speech(text: str) -> Optional[bytes]:
    try:
        token = await get_salutespeech_token()
        if not token:
            return None
        
        url = "https://smartspeech.sber.ru/rest/v1/text:synthesize"
        
        headers = {
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/ssml",
            "Accept": "audio/x-pcm;bit=16;rate=16000"
        }

        ssml_text = f'<speak>{text}</speak>'
        
        logger.info(f"Синтез: {text[:50]}...")
        response = requests.post(
            url, 
            headers=headers, 
            data=ssml_text.encode('utf-8'),
            verify=False, 
            timeout=60
        )
        
        if response.status_code == 200:
            audio_data = response.content
            logger.info(f"Синтез успешен, размер: {len(audio_data)} байт")
            
            if len(audio_data) < 1000:
                logger.warning("Аудио слишком маленькое, пробуем MP3 формат...")

                headers["Accept"] = "audio/mpeg"
                response2 = requests.post(
                    url, 
                    headers=headers, 
                    data=ssml_text.encode('utf-8'),
                    verify=False, 
                    timeout=60
                )
                if response2.status_code == 200 and len(response2.content) > 1000:
                    return response2.content
            
            return audio_data
        else:
            logger.error(f"Ошибка синтеза: {response.status_code} - {response.text}")
            return None
            
    except Exception as e:
        logger.error(f"Ошибка синтеза: {e}")
        return None

@dp.message(Command("start"))
async def cmd_start(message: types.Message):
    welcome_text = f"""✨ *Главное меню*"""
    
    await message.answer(welcome_text, parse_mode="Markdown", reply_markup=get_main_keyboard())

@dp.callback_query(F.data == "back_to_main")
async def back_to_main(callback: types.CallbackQuery, state: FSMContext):
    await state.clear()
    await callback.message.delete()
    await callback.message.answer("✨ *Главное меню*", parse_mode="Markdown", reply_markup=get_main_keyboard())
    await callback.answer()

@dp.callback_query(F.data == "text_chat")
async def text_chat(callback: types.CallbackQuery):
    await callback.message.delete()
    await callback.message.answer(
        "💬 *Текстовый чат*\n\nОтправь текстовое сообщение, я отвечу текстом.",
        parse_mode="Markdown",
        reply_markup=get_back_keyboard()
    )
    await callback.answer()

@dp.callback_query(F.data == "voice_chat")
async def voice_chat(callback: types.CallbackQuery):
    await callback.message.delete()
    await callback.message.answer(
        "🎤 *Голосовой чат*\n\nОтправь голосовое сообщение, я отвечу голосом.",
        parse_mode="Markdown",
        reply_markup=get_back_keyboard()
    )
    await callback.answer()

@dp.message(F.text & ~F.text.startswith('/'))
async def handle_text_message(message: types.Message):
    await bot.send_chat_action(message.chat.id, "typing")
    response = await get_gigachat_response(message.from_user.id, message.text)
    await message.answer(response, parse_mode="Markdown")

@dp.message(F.voice)
async def handle_voice_message(message: types.Message):
    try:
        await bot.send_chat_action(message.chat.id, "record_voice")

        file = await bot.get_file(message.voice.file_id)
        voice_data = await bot.download_file(file.file_path)
        voice_bytes = voice_data.getvalue()

        recognized_text = await recognize_speech(voice_bytes)
        
        if not recognized_text:
            await message.answer("❌ Не удалось распознать")
            return

        response_text = await get_gigachat_response(message.from_user.id, recognized_text)

        audio_response = await synthesize_speech(response_text)
        
        if audio_response and len(audio_response) > 1000:
            duration_seconds = len(audio_response) / 32000
            
            await message.answer_voice(
                BufferedInputFile(audio_response, filename="response.ogg"),
                duration=int(duration_seconds)
            )
        else:
            await message.answer(response_text, parse_mode="Markdown")
        
    except Exception as e:
        logger.error(f"Голосовая ошибка: {e}")
        await message.answer("❌ Ошибка")

@dp.callback_query(F.data == "clear_history")
async def clear_history(callback: types.CallbackQuery):
    clear_user_history(callback.from_user.id)
    await callback.answer("✅ История очищена!", show_alert=True)
    await callback.message.delete()
    await callback.message.answer("✅ *История очищена*", parse_mode="Markdown", reply_markup=get_main_keyboard())

async def main():
    logger.info("🚀 Бот запущен!")
    await bot.delete_webhook(drop_pending_updates=True)
    await dp.start_polling(bot)

if __name__ == "__main__":
    asyncio.run(main())