"""Off-domain vocabulary shared by the conversation classifier and the draft
intent detector.

Both used to keep their own food/chit-chat word lists, so a word added to one
(e.g. "pasta") was silently missing from the other: the classifier knew it was
off-topic, but the drafting detector -- which runs first for any message with
a verb like "make" -- still offered the template catalogue.

Two tiers on purpose. `OFF_DOMAIN_PATTERN` is strict enough to run on every
message. `NON_LEGAL_DELIVERABLE_PATTERN` adds broad words ("code", "script",
"story") that are only safe to apply to a message that already carries a
drafting verb and matches no template; on a general question they would
misfire on "Code of Criminal Procedure" or "script of a will".
"""

import re

# Exact spelling targets for the shared conservative typo normalizer.
CASUAL_WORDS = frozenset(
    {
        "pizza",
        "burger",
        "biryani",
        "pasta",
        "noodles",
        "sandwich",
        "samosa",
        "coffee",
        "recipe",
        "weather",
        "cricket",
        "coding",
    }
)

# Food and entertainment chit-chat. Single source for both tiers.
CHITCHAT_TERMS = (
    r"pi+z+a+|pizaa|burger|biryani|pasta|noodles|maggi|sandwich|samosa|momos?|chai|coffee|"
    r"ice\s*cream|omelette|pancakes?|soup|salad|cooking|cook|baking|bake"
)

# The same chit-chat topics (weather, pizza, burger) in the other supported
# scripts. Plain substrings rather than `\b`: Python's `\b`/`\w` treat Indic
# vowel signs as non-word characters, so a boundary can fall mid-word. Each is
# a long, distinctive stem, and the classifier still lets a standalone legal
# signal in the same message win.
NATIVE_SCRIPT_CHITCHAT = (
    "मौसम",
    "हवामान",
    "पिज़्ज़ा",
    "पिज्जा",
    "पिज़ा",
    "बर्गर",  # Devanagari
    "रेसिपी",
    "बिरयानी",
    "चुटकुला",
    "क्रिकेट",
    "আবহাওয়া",
    "পিজ্জা",
    "পিৎজা",  # Bengali / Assamese
    "வானிலை",
    "பீட்சா",
    "பிஸ்ஸா",  # Tamil
    "వాతావరణం",
    "పిజ్జా",  # Telugu
    "હવામાન",
    "પિઝા",
    "પીત્ઝા",  # Gujarati
    "ಹವಾಮಾನ",
    "ಪಿಜ್ಜಾ",  # Kannada
    "കാലാവസ്ഥ",
    "പിസ്സ",  # Malayalam
    "ਮੌਸਮ",
    "ਪਿਜ਼ਾ",
    "ਪੀਜ਼ਾ",  # Gurmukhi
    "ପାଣିପାଗ",
    "ପିଜା",  # Odia
    "موسم",
    "پیزا",  # Urdu
)
_NATIVE_CHITCHAT = "|".join(re.escape(term) for term in NATIVE_SCRIPT_CHITCHAT)

OFF_DOMAIN_PATTERN = re.compile(
    rf"{_NATIVE_CHITCHAT}"
    r"|\bweather\b|\bmausam\b|\btemperature\b|\brain(?:y|fall)?\s+(today|kal|forecast)"
    r"|\bpython\b|\bjavascript\b|\bjava\b|\bcoding\b|\bprogramming\b|\balgorithm\b|\bsource\s*code\b"
    r"|\b(horror|funny|love|bedtime)\s+story\b|\btell\s+me\s+a\s+story\b|\bkahani\s+sunao\b"
    r"|\bjoke\s+sunao\b|\btell\s+me\s+a\s+(?:funny\s+)?joke\b|\bsunao\s+ek\s+joke\b|\bek\s+joke\b"
    r"|\bcricket\s+(?:score|match)\b|\bmatch\s+score\b|\bipl\b|\brecipe\b|\bmovie\s+recommend"
    r"|\b(horoscope|astrology|rashifal|kundali)\b|\b(play\s+game|video\s+games?|minecraft|pubg|freefire|bgmi)\b"
    r"|\b(weight\s+loss|lose\s+weight|gym\s+diet|calorie\s+deficit|bodybuilding)\b"
    r"|\b(best\s+smartphone|best\s+laptop|phone\s+under\s+\d+|buy\s+a\s+phone)\b"
    r"|\b(essay\s+on|write\s+an?\s+essay|solve\s+this\s+math|math\s+problem|solve\s+\d+\s*[\+\*\-\/]\s*\d+)\b"
    r"|\b(quantum\s+physics|photosynthesis|solar\s+system|black\s+hole|speed\s+of\s+light)\b"
    r"|\b(stock\s+tips|crypto\s+trading|buy\s+bitcoin|multibagger\s+stocks?)\b"
    rf"|\b({CHITCHAT_TERMS})\b"
    r"|\b(khana|khaana|peena|khelna|gaana|gana)\s+(hai|chahiye|hain)\b"
    r"|\b(song|gaana)\s+(sunao|suna\s+do|play)\b|\bbored\b|\bmovie\s+(dekhni|dekhna|suggest)",
    re.IGNORECASE,
)

NON_LEGAL_DELIVERABLE_PATTERN = re.compile(
    r"\b(code|program(?:me|ming)?|script|algorithm|function|recipe|dish|"
    r"poem|poetry|song|lyrics|joke|riddle|quiz|essay|story|"
    r"painting|drawing|sketch|rangoli|cake|"
    r"workout|diet\s*plan)\b"
    rf"|\b({CHITCHAT_TERMS})\b",
    re.IGNORECASE,
)
