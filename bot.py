import os
import logging
import asyncio
from io import BytesIO
from dotenv import load_dotenv
from openai import OpenAI


from telegram import Update
from telegram.ext import (
    Application,
    CommandHandler,
    MessageHandler,
    ContextTypes,
    filters
)
from telegram.error import NetworkError
from telegram.request import HTTPXRequest

from PIL import Image

# Gemini
import google.generativeai as genai

# Groq
from groq import Groq

# OpenAI
from openai import AsyncOpenAI

# DeepSeek
import openai as deepseek


# -------------------------------------------------------------
# Load environment variables
# -------------------------------------------------------------
load_dotenv()

TELEGRAM_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY")

# Configure APIs
genai.configure(api_key=GOOGLE_API_KEY)
groq_client = Groq(api_key=GROQ_API_KEY)
openai_client = AsyncOpenAI(api_key=OPENAI_API_KEY)
deepseek.api_key = DEEPSEEK_API_KEY

# Logging
logging.basicConfig(
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    level=logging.INFO
)
logger = logging.getLogger(__name__)

deepseek_client = OpenAI(api_key=DEEPSEEK_API_KEY, base_url="https://api.deepseek.com")



# -------------------------------------------------------------
# Helper Functions
# -------------------------------------------------------------
def prepare_image(image_bytes: bytes):
    """Resize & convert image for AI."""
    image = Image.open(BytesIO(image_bytes))
    if image.mode in ("RGBA", "LA", "P"):
        image = image.convert("RGB")

    max_size = 1024
    if max(image.size) > max_size:
        ratio = max_size / max(image.size)
        new_size = (int(image.size[0] * ratio), int(image.size[1] * ratio))
        image = image.resize(new_size, Image.Resampling.LANCZOS)

    return image


async def safe_reply(message, text):
    try:
        return await message.reply_text(text, disable_web_page_preview=True)
    except NetworkError:
        pass


# -------------------------------------------------------------
# 1️⃣ GEMINI — Extract Text + Solve Question
# -------------------------------------------------------------
async def gemini_extract_and_answer(image_bytes: bytes):
    """
    Gemini extracts ONLY question text + options
    and gives ONLY the correct MCQ option.
    """

    try:
        image = prepare_image(image_bytes)
        model = genai.GenerativeModel("gemini-2.5-flash")

        prompt = """
Extract ONLY the question and the answer options from the image.
Do NOT include extra text.

Then give ONLY the final answer option (a/b/c/d).

FORMAT STRICTLY:

EXTRACTED_TEXT:
<question and options>

GEMINI_ANSWER:
<option letter only>

Rules:
- Do NOT explain
- Do NOT show steps
- Be FAST
"""

        result = await asyncio.to_thread(
            model.generate_content,
            [prompt, image]
        )

        return result.text.strip()

    except Exception as e:
        return f"Gemini Error: {e}"


# -------------------------------------------------------------
# 2️⃣ GROQ — Only MCQ Answer Using Extracted Text
# -------------------------------------------------------------
async def groq_answer(text: str):
    try:
        response = groq_client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[
                {
                    "role": "system",
                    "content": "Give ONLY the correct option (a/b/c/d). No explanation."
                },
                {"role": "user", "content": text}
            ],
            max_tokens=20,
            temperature=0
        )
        return response.choices[0].message.content.strip()

    except Exception as e:
        return f"Groq Error: {e}"


# -------------------------------------------------------------
# 3️⃣ OPENAI — Only MCQ Answer Using Extracted Text
# -------------------------------------------------------------
async def openai_answer(text: str):
    try:
        response = await openai_client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": "Give ONLY the correct option (a/b/c/d). No explanation."},
                {"role": "user", "content": text}
            ],
            max_tokens=20,
            temperature=0
        )
        return response.choices[0].message.content.strip()

    except Exception as e:
        return f"OpenAI Error: {e}"


# -------------------------------------------------------------
# 4️⃣ DEEPSEEK — Only MCQ Answer Using Extracted Text
# -------------------------------------------------------------
async def deepseek_answer(text: str):
    try:
        if not text:
            return "DeepSeek Error: No text."

        response = deepseek_client.chat.completions.create(
            model="deepseek-chat",
            messages=[
                {
                    "role": "system",
                    "content": "Give ONLY the correct option letter (a, b, c, or d). Output only one letter. No explanation."
                },
                {
                    "role": "user",
                    "content": f"{text}\n\nReturn ONLY the letter (a/b/c/d)."
                }
            ],
            max_tokens=10,
            temperature=0
        )

        return response.choices[0].message["content"].strip()

    except Exception as e:
        return f"DeepSeek Error: {e}"





# -------------------------------------------------------------
# PROCESS IMAGE — Gemini + Groq + OpenAI + DeepSeek
# -------------------------------------------------------------
async def process_image(update: Update, context, image_bytes: bytes):
    wait = await safe_reply(update.message, "🔄 Processing with Gemini + Groq + OpenAI + DeepSeek...")

    # Step 1: GEMINI extract text + answer
    gemini_output = await gemini_extract_and_answer(image_bytes)

    # Parse extracted question text + Gemini answer
    try:
        extracted_text = gemini_output.split("EXTRACTED_TEXT:")[1].split("GEMINI_ANSWER:")[0].strip()
        gemini_answer = gemini_output.split("GEMINI_ANSWER:")[1].strip()
    except:
        extracted_text = gemini_output
        gemini_answer = "Could not parse."

    # Step 2: Run Groq + OpenAI + DeepSeek in parallel
    groq_task = asyncio.create_task(groq_answer(extracted_text))
    openai_task = asyncio.create_task(openai_answer(extracted_text))
    deepseek_task = asyncio.create_task(deepseek_answer(extracted_text))

    groq_answer_result, openai_answer_result, deepseek_answer_result = await asyncio.gather(
        groq_task, openai_task, deepseek_task
    )

    final_msg = f"""
📝 *Extracted Question (Gemini):*

🔷 *Gemini Answer:* {gemini_answer}
🟠 *Groq Answer:* {groq_answer_result}
🔵 *OpenAI Answer:* {openai_answer_result}
🟣 *DeepSeek Answer:* {deepseek_answer_result}
"""

    if wait:
        try:
            await wait.delete()
        except:
            pass

    await safe_reply(update.message, final_msg)


# -------------------------------------------------------------
# Telegram Handlers
# -------------------------------------------------------------
async def start(update: Update, context):
    await safe_reply(
        update.message,
        "👋 Send an image containing a question.\n\n"
        "🟦 Gemini → Extract text + answer\n"
        "🟧 Groq → Answer based on extracted text\n"
        "🟩 OpenAI → Answer based on extracted text\n"
        "🟪 DeepSeek → Answer based on extracted text"
    )


async def handle_image(update: Update, context):
    await safe_reply(update.message, "📸 Received! Processing...")

    try:
        file = await context.bot.get_file(update.message.photo[-1].file_id)
        image_bytes = await file.download_as_bytearray()
        asyncio.create_task(process_image(update, context, bytes(image_bytes)))
    except Exception as e:
        logger.error(e)
        await safe_reply(update.message, "❌ Error processing image.")


async def error_handler(update, context):
    logger.error(context.error)


# -------------------------------------------------------------
# Start Bot
# -------------------------------------------------------------
def main():
    request = HTTPXRequest(connect_timeout=30, read_timeout=60, write_timeout=60)

    app = (
        Application.builder()
        .token(TELEGRAM_TOKEN)
        .request(request)
        .build()
    )

    app.add_handler(CommandHandler("start", start))
    app.add_handler(MessageHandler(filters.PHOTO, handle_image))
    app.add_error_handler(error_handler)

    logger.info("🚀 Bot started successfully!")
    app.run_polling()


if __name__ == "__main__":
    main()
