"""UI strings. Default language: British English (en-GB).

The model itself answers in any language the user writes in; these strings
only cover the application's own messages. Missing keys fall back to en-GB.
"""
from typing import Dict

DEFAULT_LANG = "en-GB"
RTL_LANGS = {"ar", "fa", "he", "ur"}

LANG_ALIASES = {
    "en": "en-GB", "en-gb": "en-GB", "english": "en-GB", "british": "en-GB",
    "en-us": "en-US", "american": "en-US",
    "ar": "ar", "arabic": "ar", "عربي": "ar", "العربية": "ar",
    "fa": "fa", "persian": "fa", "farsi": "fa", "فارسی": "fa",
    "fr": "fr", "french": "fr", "de": "de", "german": "de",
    "es": "es", "spanish": "es", "tr": "tr", "turkish": "tr",
    "zh": "zh", "chinese": "zh", "ru": "ru", "russian": "ru",
}

SUPPORTED_UI = ["en-GB", "en-US", "ar", "fa", "fr", "de", "es", "tr", "zh", "ru"]

STRINGS: Dict[str, Dict[str, str]] = {
    "en-GB": {
        "welcome": "NEXORA Assistant. Ask me anything: fashion, colours for your skin tone, "
                   "garment photos, this project, or any other topic. Type /help for commands.",
        "help": "Commands:\n  /lang <code|name>   change reply language (e.g. /lang ar)\n"
                "  /skin <1-6> <warm|cool|neutral>   set your skin profile\n"
                "  /image <path> [question]   attach a photo\n"
                "  /classify <path>   classify a garment photo locally\n"
                "  /new   start a new conversation\n  /quit   exit",
        "you": "You", "bot": "Assistant", "bye": "Goodbye!", "new_chat": "New conversation started.",
        "lang_set": "Language set to: {lang}",
        "skin_set": "Skin profile saved: depth {depth}/6, undertone {under}.",
        "skin_usage": "Usage: /skin <1-6> <warm|cool|neutral>   (1 = very light, 6 = deep)",
        "image_usage": "Usage: /image <path> [your question]",
        "image_missing": "File not found: {path}",
        "image_attached": "Image attached.",
        "image_offline": "Photo chat requires an API key. Use /classify <path> to run the local garment classifier.",
        "classify_usage": "Usage: /classify <path>",
        "classification": "Garment condition: {label} (confidence: {confidence:.1%})",
        "crop_status": "Garment framing: {label}",
        "saved": "Image saved: {path}",
        "no_key": "No ANTHROPIC_API_KEY found, so I am running in limited offline mode "
                  "(colour advice, garment drawings and local garment classification). Set the key for full conversation.",
        "err_auth": "The API key was rejected. Check ANTHROPIC_API_KEY.",
        "err_rate": "Rate limit reached. Please wait a moment and try again.",
        "err_conn": "Could not reach the service. Check your internet connection.",
        "err_generic": "Something went wrong: {err}",
        "off_need_skin": "Set your skin profile first, e.g. /skin 3 warm.",
        "off_need_garment": "Which garment? (t-shirt, shirt, hoodie, dress, trousers, skirt, jacket)",
        "off_pick": "Best {garment} colours for you: {list}.",
        "off_result": "{garment} in {color}: {score}% match ({verdict}).",
        "off_better": "Stronger options: {list}.",
        "v_great": "excellent", "v_good": "good", "v_ok": "acceptable", "v_low": "low match",
    },
    "en-US": {
        "welcome": "NEXORA Assistant. Ask me anything: fashion, colors for your skin tone, "
                   "garment photos, this project, or any other topic. Type /help for commands.",
        "lang_set": "Language set to: {lang}",
        "no_key": "No ANTHROPIC_API_KEY found, so I'm running in limited offline mode "
                  "(color advice, garment drawings and local garment classification). Set the key for full conversation.",
        "off_pick": "Best {garment} colors for you: {list}.",
    },
    "ar": {
        "welcome": "مساعد NEXORA. اسألني عن أي شيء: الموضة، الألوان المناسبة للون بشرتك، "
                   "صور الملابس، هذا المشروع، أو أي موضوع آخر. اكتب /help لعرض الأوامر.",
        "help": "الأوامر:\n  /lang <رمز|اسم>   تغيير لغة الرد\n"
                "  /skin <1-6> <warm|cool|neutral>   تحديد لون البشرة\n"
                "  /image <مسار> [سؤال]   إرفاق صورة\n  /classify <مسار>   تصنيف صورة لباس محلياً\n"
                "  /new   محادثة جديدة\n  /quit   خروج",
        "you": "أنت", "bot": "المساعد", "bye": "إلى اللقاء!", "new_chat": "بدأت محادثة جديدة.",
        "lang_set": "تم ضبط اللغة: {lang}",
        "skin_set": "تم حفظ ملف البشرة: الدرجة {depth}/6، النغمة {under}.",
        "skin_usage": "الاستخدام: /skin <1-6> <warm|cool|neutral>   (1 فاتح جدًا، 6 داكن)",
        "image_usage": "الاستخدام: /image <مسار> [سؤالك]",
        "image_missing": "الملف غير موجود: {path}",
        "image_attached": "تم إرفاق الصورة.",
        "image_offline": "تتطلب المحادثة بالصور مفتاح API. استخدم /classify <مسار> لتصنيف صورة الملابس محلياً.",
        "classify_usage": "الاستخدام: /classify <مسار>",
        "classification": "حالة الملابس: {label} (الثقة: {confidence:.1%})",
        "crop_status": "حالة الإطار: {label}",
        "saved": "تم حفظ الصورة: {path}",
        "no_key": "لم يتم العثور على ANTHROPIC_API_KEY، لذلك أعمل بوضع محدود دون اتصال "
                  "(نصائح الألوان ورسم الملابس وتصنيفها محلياً).",
        "err_auth": "تم رفض مفتاح API. تحقق من ANTHROPIC_API_KEY.",
        "err_rate": "تم بلوغ حد الطلبات. انتظر قليلًا ثم أعد المحاولة.",
        "err_conn": "تعذر الاتصال بالخدمة. تحقق من الإنترنت.",
        "err_generic": "حدث خطأ: {err}",
        "off_need_skin": "حدد لون بشرتك أولًا، مثال: /skin 3 warm",
        "off_need_garment": "أي قطعة؟ (تيشيرت، قميص، هودي، فستان، بنطال، تنورة، جاكيت)",
        "off_pick": "أفضل ألوان {garment} لك: {list}.",
        "off_result": "{garment} باللون {color}: نسبة الملاءمة {score}% ({verdict}).",
        "off_better": "خيارات أفضل: {list}.",
        "v_great": "ممتاز", "v_good": "جيد", "v_ok": "مقبول", "v_low": "ملاءمة منخفضة",
    },
    "fa": {
        "welcome": "دستیار NEXORA. هر چیزی بپرسید: مد، رنگ مناسب پوست، عکس لباس، همین پروژه یا هر موضوع دیگر. "
                   "برای دستورها /help را بنویسید.",
        "help": "دستورها:\n  /lang <کد|نام>   تغییر زبان پاسخ\n  /skin <1-6> <warm|cool|neutral>   تنظیم پوست\n"
                "  /image <مسیر> [پرسش]   پیوست عکس\n  /classify <مسیر>   دسته‌بندی محلی عکس لباس\n"
                "  /new   گفتگوی جدید\n  /quit   خروج",
        "you": "شما", "bot": "دستیار", "bye": "خداحافظ!", "new_chat": "گفتگوی جدید شروع شد.",
        "lang_set": "زبان تنظیم شد: {lang}",
        "skin_set": "پروفایل پوست ذخیره شد: درجه {depth}/6، زیرتن {under}.",
        "skin_usage": "استفاده: /skin <1-6> <warm|cool|neutral>   (۱ خیلی روشن، ۶ تیره)",
        "image_usage": "استفاده: /image <مسیر> [پرسش]",
        "image_missing": "فایل پیدا نشد: {path}",
        "image_attached": "عکس پیوست شد.",
        "image_offline": "گفتگو دربارهٔ عکس به کلید API نیاز دارد. برای دسته‌بندی محلی عکس لباس، از /classify <مسیر> استفاده کنید.",
        "classify_usage": "استفاده: /classify <مسیر>",
        "classification": "وضعیت لباس: {label} (اطمینان: {confidence:.1%})",
        "crop_status": "وضعیت کادر لباس: {label}",
        "saved": "تصویر ذخیره شد: {path}",
        "no_key": "کلید ANTHROPIC_API_KEY پیدا نشد. مشاورهٔ رنگ، ترسیم لباس و دسته‌بندی محلی عکس فعال‌اند.",
        "err_auth": "کلید API پذیرفته نشد. ANTHROPIC_API_KEY را بررسی کنید.",
        "err_rate": "محدودیت درخواست پر شد. کمی صبر کنید و دوباره تلاش کنید.",
        "err_conn": "اتصال به سرویس ممکن نیست. اینترنت را بررسی کنید.",
        "err_generic": "خطایی رخ داد: {err}",
        "off_need_skin": "اول پوستتان را تنظیم کنید، مثلاً: /skin 3 warm",
        "off_need_garment": "کدام لباس؟ (تی‌شرت، پیراهن، هودی، لباس زنانه، شلوار، دامن، کت)",
        "off_pick": "بهترین رنگ‌های {garment} برای شما: {list}.",
        "off_result": "{garment} به رنگ {color}: تناسب {score}% ({verdict}).",
        "off_better": "گزینه‌های بهتر: {list}.",
        "v_great": "عالی", "v_good": "خوب", "v_ok": "قابل قبول", "v_low": "کم‌تناسب",
    },
    "fr": {
        "welcome": "Assistant NEXORA. Posez-moi n'importe quelle question : mode, couleurs adaptées à votre teint, "
                   "photos de vêtements, ce projet ou tout autre sujet. Tapez /help pour les commandes.",
        "you": "Vous", "bot": "Assistant", "bye": "Au revoir !", "new_chat": "Nouvelle conversation.",
        "err_auth": "Clé API refusée. Vérifiez ANTHROPIC_API_KEY.",
        "err_rate": "Limite de requêtes atteinte. Réessayez dans un instant.",
        "err_conn": "Service injoignable. Vérifiez votre connexion.",
    },
    "de": {
        "welcome": "NEXORA-Assistent. Fragen Sie mich alles: Mode, passende Farben zum Hautton, Kleidungsfotos, "
                   "dieses Projekt oder jedes andere Thema. /help zeigt die Befehle.",
        "you": "Sie", "bot": "Assistent", "bye": "Auf Wiedersehen!", "new_chat": "Neues Gespräch gestartet.",
        "err_auth": "API-Schlüssel abgelehnt. Prüfen Sie ANTHROPIC_API_KEY.",
        "err_rate": "Anfragelimit erreicht. Bitte kurz warten.",
        "err_conn": "Dienst nicht erreichbar. Prüfen Sie die Verbindung.",
    },
    "es": {
        "welcome": "Asistente NEXORA. Pregúntame lo que quieras: moda, colores para tu tono de piel, fotos de prendas, "
                   "este proyecto u otro tema. Escribe /help para ver los comandos.",
        "you": "Tú", "bot": "Asistente", "bye": "¡Hasta luego!", "new_chat": "Nueva conversación.",
        "err_auth": "Clave API rechazada. Revisa ANTHROPIC_API_KEY.",
        "err_rate": "Límite de solicitudes alcanzado. Espera un momento.",
        "err_conn": "No se pudo conectar. Revisa tu conexión.",
    },
    "tr": {
        "welcome": "NEXORA Asistan. Bana her şeyi sorun: moda, ten rengine uygun renkler, kıyafet fotoğrafları, "
                   "bu proje veya başka konular. Komutlar için /help yazın.",
        "you": "Siz", "bot": "Asistan", "bye": "Hoşça kalın!", "new_chat": "Yeni sohbet başladı.",
        "err_auth": "API anahtarı reddedildi. ANTHROPIC_API_KEY değerini kontrol edin.",
        "err_rate": "İstek sınırına ulaşıldı. Biraz bekleyin.",
        "err_conn": "Servise ulaşılamadı. Bağlantınızı kontrol edin.",
    },
    "zh": {
        "welcome": "NEXORA 助手。可以问我任何问题：时尚、适合肤色的颜色、服装照片、本项目或其他话题。输入 /help 查看命令。",
        "you": "你", "bot": "助手", "bye": "再见！", "new_chat": "已开始新对话。",
        "err_auth": "API 密钥被拒绝，请检查 ANTHROPIC_API_KEY。",
        "err_rate": "已达到请求上限，请稍后再试。",
        "err_conn": "无法连接服务，请检查网络。",
    },
    "ru": {
        "welcome": "Ассистент NEXORA. Спрашивайте о чём угодно: мода, цвета под ваш тон кожи, фото одежды, "
                   "этот проект и другое. Введите /help для списка команд.",
        "you": "Вы", "bot": "Ассистент", "bye": "До свидания!", "new_chat": "Новый разговор начат.",
        "err_auth": "Ключ API отклонён. Проверьте ANTHROPIC_API_KEY.",
        "err_rate": "Достигнут лимит запросов. Подождите немного.",
        "err_conn": "Нет связи со службой. Проверьте интернет.",
    },
}


def norm_lang(value: str) -> str:
    """Map a user-supplied language code/name to a canonical code (unknown values pass through)."""
    v = (value or "").strip()
    return LANG_ALIASES.get(v.lower(), LANG_ALIASES.get(v, v or DEFAULT_LANG))


def t(lang: str, key: str, /, **kw) -> str:
    table = STRINGS.get(lang) or STRINGS.get(lang.split("-")[0]) or {}
    text = table.get(key) or STRINGS[DEFAULT_LANG].get(key, key)
    return text.format(**kw) if kw else text


def is_rtl(lang: str) -> bool:
    return lang.split("-")[0].lower() in RTL_LANGS
