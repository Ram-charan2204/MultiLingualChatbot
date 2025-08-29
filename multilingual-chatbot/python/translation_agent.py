import httpx

GOOGLE_TRANSLATE_URL = "https://translate.googleapis.com/translate_a/single"


async def translation_agent_to_en(text: str):
    """
    Translate text to English and return (english_text, detected_language).
    """
    async with httpx.AsyncClient() as client:
        resp = await client.get(
            GOOGLE_TRANSLATE_URL,
            params={
                "client": "gtx",
                "sl": "auto",
                "tl": "en",
                "dt": "t",
                "q": text,
            },
        )
        data = resp.json()
        translated_text = "".join([chunk[0] for chunk in data[0]])
        detected_lang = data[2]
        return translated_text, detected_lang


async def translation_agent_from_en(text: str, target_lang: str):
    """
    Translate English text into target language.
    """
    async with httpx.AsyncClient() as client:
        resp = await client.get(
            GOOGLE_TRANSLATE_URL,
            params={
                "client": "gtx",
                "sl": "en",
                "tl": target_lang,
                "dt": "t",
                "q": text,
            },
        )
        data = resp.json()
        translated_text = "".join([chunk[0] for chunk in data[0]])
        return translated_text


async def transliterate_hi_to_latn(text: str) -> str:
    """
    Transliterate Hindi (Devanagari script) to Romanized Hindi (Latin letters).
    Example: 'नमस्ते' -> 'namaste'
    """
    url = "https://inputtools.google.com/request?itc=hi-t-i0-und&num=1&cp=0&cs=1&ie=utf-8&oe=utf-8"

    async with httpx.AsyncClient() as client:
        resp = await client.post(url, json=[text])
        data = resp.json()
        try:
            if data[0] == "SUCCESS":
                return data[1][0][1][0]  # first suggestion
        except Exception:
            pass

    return text  # fallback if transliteration fails
