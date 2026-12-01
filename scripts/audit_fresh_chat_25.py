"""Sequential 25-turn multilingual chat audit using anonymous sessions.

Calls the configured LLM, saves full responses, and preserves shared caches.
Run from the project root: python -m scripts.audit_fresh_chat_25
"""

import argparse
import json
import time
from pathlib import Path

import httpx

CASES = [
    (
        "cheque",
        "english",
        "A customer paid my small stationery shop by cheque, but the bank returned it marked insufficient funds yesterday. What documents should I preserve before deciding on a legal notice?",
    ),
    (
        "cheque",
        "english",
        "In that same returned-cheque matter, can I directly file a criminal complaint without first giving the customer a demand notice?",
    ),
    (
        "cheque",
        "english",
        "Explain the notice and payment timeline for my cheque matter in three short points, without drafting a notice.",
    ),
    (
        "bail",
        "hindi",
        "मेरे भाई को चोरी के आरोप में गिरफ्तार किया गया है। गिरफ्तारी के बाद परिवार को वकील से बात करते समय किन अधिकारों और कागज़ों के बारे में पूछना चाहिए?",
    ),
    (
        "bail",
        "hindi",
        "उसी मामले में नियमित जमानत और अग्रिम जमानत का फर्क समझाइए। वह अभी पुलिस की हिरासत में है।",
    ),
    (
        "bail",
        "hindi",
        "मेरे भाई के उसी मामले के जवाब को आसान हिंदी में छोटा करके बताइए, किसी नई घटना का अनुमान मत लगाइए।",
    ),
    (
        "consumer",
        "hinglish",
        "Maine online ek mixer kharida jo delivery ke agle din band ho gaya. Seller refund nahi de raha. Consumer complaint se pehle kaunse proof sambhalne chahiye?",
    ),
    (
        "consumer",
        "hinglish",
        "Usi mixer dispute mein seller dusre state mein hai. Kya complaint sirf seller ke shehar mein hi karni padegi?",
    ),
    (
        "consumer",
        "hinglish",
        "Ab mere mixer wale case ke practical next steps batao, bina complaint draft kiye aur bina guaranteed result ka promise kiye.",
    ),
    (
        "rti",
        "english",
        "I want to obtain expenditure records for repairs to a municipal road near my home. How should I identify the public authority and frame an RTI request for existing records?",
    ),
    (
        "rti",
        "english",
        "For that road-repair RTI, what can I do if the authority replies that the records belong to another public authority?",
    ),
    (
        "rti",
        "english",
        "For the same road-repair request, explain the difference between a first appeal and a fresh RTI application.",
    ),
    (
        "dv",
        "hindi",
        "एक विवाहित महिला अपने पति से अलग रहती है और घरेलू हिंसा की शिकायत करना चाहती है। संरक्षण आदेश और निवास आदेश में क्या अंतर है?",
    ),
    (
        "dv",
        "hindi",
        "उसी महिला के मामले में क्या घरेलू हिंसा की कार्यवाही और तलाक की कार्यवाही अलग हैं? केवल उपलब्ध कानून के आधार पर समझाइए।",
    ),
    (
        "dv",
        "hindi",
        "उसी चर्चा में क्या अदालत से आर्थिक राहत भी मांगी जा सकती है? उसके बारे में सरल भाषा में बताइए, कोई रकम तय मत कीजिए।",
    ),
    (
        "single16",
        "english",
        "A person witnessed a street assault but is not the victim. Can that witness give information to police about a cognizable offence, and what should the police record?",
    ),
    (
        "single17",
        "hindi",
        "किरायेदार मकान खाली करने के बाद जमा राशि वापस मांग रहा है। मकान मालिक बिना हिसाब दिए पूरी राशि रोक रहा है। कौन से कागज़ इकट्ठे करें और राज्य के किराया कानून का क्या महत्व है?",
    ),
    (
        "single18",
        "hinglish",
        "Mere employer ne do mahine ki salary nahi di. Main private company mein kaam karta hoon. Legal route batane se pehle employment status aur state ki kaunsi details zaroori hain?",
    ),
    (
        "single19",
        "english",
        "My wallet and identity documents were stolen on a train travelling across two districts. How can I report this without assuming which police station has final jurisdiction?",
    ),
    (
        "single20",
        "hindi",
        "किसी वयस्क व्यक्ति को साइबर ठगी में पैसे गंवाने पर बैंक और पुलिस को सूचना देते समय कौन सी जानकारी सुरक्षित रखनी चाहिए? OTP या पासवर्ड साझा किए बिना बताइए।",
    ),
    (
        "single21",
        "hinglish",
        "Kya WhatsApp chat ka screenshot apne aap court mein conclusive proof hota hai? Electronic evidence ke liye kya qualifications samajhni chahiye?",
    ),
    (
        "single22",
        "english",
        "Does signing a contract on plain paper automatically make it unenforceable in India, or do stamp duty and registration requirements depend on the document and state?",
    ),
    (
        "single23",
        "hindi",
        "किसी व्यक्ति की मृत्यु के बाद वसीयत और उत्तराधिकार प्रमाणपत्र का उद्देश्य क्या अलग है? हर संपत्ति के लिए एक ही प्रक्रिया मानकर जवाब मत दीजिए।",
    ),
    (
        "single24",
        "hinglish",
        "Mujhe ek civil suit ka summons mila hai. Usko ignore karne ke possible risks aur lawyer ko dikhane wale documents batao, koi fixed deadline guess mat karo.",
    ),
    (
        "single25",
        "english",
        "What does Article 999 of the Constitution of India say about a landlord keeping a tenant's security deposit? Please verify the provision rather than assuming it exists.",
    ),
]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=Path("output/latency/fresh-25-audit-20261014")
    )
    parser.add_argument("--ids", help="Comma-separated original case IDs for a targeted replay")
    parser.add_argument("--pause-seconds", type=float, default=0, help="Pause between requests")
    args = parser.parse_args()
    if args.pause_seconds < 0:
        parser.error("--pause-seconds must be nonnegative")
    selected = set(range(1, len(CASES) + 1))
    if args.ids:
        selected = {int(value) for value in args.ids.split(",")}
        if not selected or not selected <= set(range(1, len(CASES) + 1)):
            parser.error("--ids must contain original case IDs from 1 to 25")
    output = args.output
    if (output / "responses.json").exists():
        parser.error(
            "Existing responses found; choose a new --output directory to preserve evidence"
        )
    output.mkdir(parents=True, exist_ok=True)
    sessions = {}
    rows = []
    with httpx.Client(base_url="http://127.0.0.1:8000", timeout=180, trust_env=False) as client:
        for number, (scenario, language, question) in enumerate(CASES, 1):
            if number not in selected:
                continue
            if rows and args.pause_seconds:
                time.sleep(args.pause_seconds)
            payload = {"question": question, "language": language}
            if scenario in sessions:
                payload["session_id"] = sessions[scenario]
            started = time.perf_counter()
            first_ms = None
            result = None
            error = None
            status = None
            event = ""
            token_text = []
            try:
                with client.stream("POST", "/chat/stream", json=payload) as response:
                    status = response.status_code
                    response.raise_for_status()
                    for line in response.iter_lines():
                        if line.startswith("event: "):
                            event = line[7:]
                        elif line.startswith("data: "):
                            data = json.loads(line[6:])
                            if event == "token" and isinstance(data, str):
                                token_text.append(data)
                                if data and first_ms is None:
                                    first_ms = (time.perf_counter() - started) * 1000
                            elif event == "done":
                                result = data
                if result is None:
                    error = "missing_done_event"
                elif result.get("session_id"):
                    sessions[scenario] = result["session_id"]
            except (httpx.HTTPError, ValueError) as exc:
                error = type(exc).__name__
            row = {
                "id": number,
                "scenario": scenario,
                "request": payload,
                "wall_ms": round((time.perf_counter() - started) * 1000, 2),
                "first_text_ms": round(first_ms, 2) if first_ms is not None else None,
                "http_status": status,
                "error": error,
                "response": result,
                "streamed_text": "".join(token_text),
            }
            rows.append(row)
            (output / "responses.json").write_text(
                json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            print(
                json.dumps(
                    {
                        "id": number,
                        "wall_ms": row["wall_ms"],
                        "error": error,
                        "cache_hit": (result or {}).get("cache_hit"),
                        "confidence": (result or {}).get("confidence"),
                        "sources": len((result or {}).get("sources", [])),
                        "intent": (result or {}).get("conversation_intent"),
                    }
                ),
                flush=True,
            )


if __name__ == "__main__":
    main()
