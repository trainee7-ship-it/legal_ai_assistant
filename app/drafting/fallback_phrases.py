"""Part 53 "Fallback Draft Localization": translations for the fixed
boilerplate/connective phrases, field labels, and per-template addressee
lines used by `LegalDraftEngine`'s deterministic (non-LLM) fallback section
builders (`_deterministic_notice_sections` etc., in `app/drafting/engine.py`).

Why these were hardcoded English: the deterministic builders were written in
Part 42, before multilingual drafting (Part 52) existed at all -- they take
a `DraftGenerateRequest` but never looked at `request.language`, so the
LLM-only path was multilingual while the fallback path silently always
produced English regardless of what the user asked for.

The deterministic fallback exists for exactly one reason: the LLM call
failed or returned unusable output. By definition there is no LLM available
in this path, so the user's own free-typed field values (facts, witness
details, the relief they're asking for, etc.) CANNOT be translated here --
they are rendered exactly as the user typed them, same as before this
change. What this module localizes is the fallback's OWN scaffolding:
salutations, connective sentences, the standard non-compliance/consequence
paragraph, structural field labels ("Police Station:"/"Mobile:"), and each
template's fixed addressee line ("To,\nThe Station House Officer,") -- the
same kind of small, closed, legally standard vocabulary
`heading_translations.py` already covers for section headings.
"""

_PHRASES: dict[str, dict[str, str]] = {
    "prayer_default_notice_demand": {
        "hindi": "अतः आपसे इस विधिक नोटिस में उल्लिखित मांग का अनुपालन कर अपेक्षित अनुतोष प्रदान करने की अपेक्षा की जाती है।",
    },
    "office_acknowledgement_header": {
        "english": "FOR POLICE STATION / OFFICE USE ONLY (ACKNOWLEDGEMENT)",
        "hindi": "केवल पुलिस थाना / कार्यालय उपयोग हेतु (पावती / ACKNOWLEDGEMENT)",
        "marathi": "केवळ पोलीस ठाणे / कार्यालयीन वापरासाठी (पोचपावती)",
        "gujarati": "માત્ર પોલીસ સ્ટેશન / કચેરીના ઉપયોગ માટે (પહોંચ)",
        "bengali": "শুধুমাত্র থানা / অফিস ব্যবহারের জন্য (প্রাপ্তি স্বীকার)",
        "tamil": "காவல் நிலையம் / அலுவலக பயன்பாட்டிற்கு மட்டும் (ஒப்புதல்)",
        "telugu": "పోలీస్ స్టేషన్ / కార్యాలయ ఉపయోగం కోసం మాత్రమే (రసీదు)",
        "kannada": "ಪೊಲೀಸ್ ಠಾಣೆ / ಕಚೇರಿ ಬಳಕೆಗೆ ಮಾತ್ರ (ಸ್ವೀಕೃತಿ)",
        "malayalam": "പോലീസ് സ്റ്റേഷൻ / ഓഫീസ് ഉപയോഗത്തിന് മാത്രം (രസീത്)",
        "punjabi": "ਸਿਰਫ਼ ਪੁਲਿਸ ਸਟੇਸ਼ਨ / ਦਫ਼ਤਰੀ ਵਰਤੋਂ ਲਈ (ਰਸੀਦ)",
        "odia": "କେବଳ ପୋଲିସ ଷ୍ଟେସନ / କାର୍ଯ୍ୟାଳୟ ବ୍ୟବହାର ପାଇଁ (ପାଉତି)",
        "urdu": "صرف تھانہ / دفتری استعمال کے لیے (رسید اعتراف)",
    },
    "ack_date_receipt": {
        "english": "Date of Receipt",
        "hindi": "प्राप्ति की तारीख",
        "marathi": "मिळाल्याची तारीख",
        "gujarati": "મળ્યાની તારીખ",
        "bengali": "প্রাপ্তির তারিখ",
        "tamil": "பெறப்பட்ட தேதி",
        "telugu": "స్వీకరించిన తేదీ",
        "kannada": "ಸ್ವೀಕರಿಸಿದ ದಿನಾಂಕ",
        "malayalam": "ലഭിച്ച തീയതി",
        "punjabi": "ਪ੍ਰਾਪਤੀ ਦੀ ਮਿਤੀ",
        "odia": "ପ୍ରାପ୍ତି ତାରିଖ",
        "urdu": "وصولی کی تاریخ",
    },
    "ack_time": {
        "english": "Time",
        "hindi": "समय",
        "marathi": "वेळ",
        "gujarati": "સમય",
        "bengali": "সময়",
        "tamil": "நேரம்",
        "telugu": "సమయం",
        "kannada": "ಸಮಯ",
        "malayalam": "സമയം",
        "punjabi": "ਸਮਾਂ",
        "odia": "ସମୟ",
        "urdu": "وقت",
    },
    "ack_gd_entry": {
        "english": "GD / Daily Diary (DD) Entry No.",
        "hindi": "जीडी / रोजनामचा (DD) प्रविष्टि संख्या",
        "marathi": "जीडी / दैनंदिन नोंद (DD) क्रमांक",
        "gujarati": "જીડી / દૈનિક નોંધ (DD) નંબર",
        "bengali": "জিডি / দৈনিক ডায়েরি (DD) নম্বর",
        "tamil": "ஜிடி / தினசரி நாட்குறிப்பு (DD) எண்",
        "telugu": "జిడి / డైలీ డైరీ (DD) నమోదు సంఖ్య",
        "kannada": "ಜಿಡಿ / ದೈನಂದಿನ ದಿನಚರಿ (DD) ಸಂಖ್ಯೆ",
        "malayalam": "ജിഡി / ഡെയ്‌ലി ഡയറി (DD) നമ്പർ",
        "punjabi": "ਜੀਡੀ / ਡੇਲੀ ਡਾਇਰੀ (DD) ਨੰਬਰ",
        "odia": "ଜିଡି / ଦୈନିକ ଡାଏରୀ (DD) ନମ୍ବର",
        "urdu": "جی ڈی / روزنامچہ اندراج نمبر",
    },
    "ack_fir_no": {
        "english": "FIR No. (if registered)",
        "hindi": "प्राथमिकी (FIR) सं. (यदि दर्ज की गई हो)",
        "marathi": "एफआयआर क्र. (नोंदवला असल्यास)",
        "gujarati": "એફઆઈઆર નં. (જો નોંધાઈ હોય)",
        "bengali": "এফআইআর নং (যদি দায়ের করা হয়)",
        "tamil": "எஃப்ஐஆர் எண் (பதிவு செய்யப்பட்டிருந்தால்)",
        "telugu": "ఎఫ్ఐఆర్ సంఖ్య (నమోదైతే)",
        "kannada": "ಎಫ್‌ಐಆರ್ ಸಂಖ್ಯೆ (ದಾಖಲಾಗಿದ್ದರೆ)",
        "malayalam": "എഫ്‌ഐആർ നമ്പർ (രജിസ്റ്റർ ചെയ്തിട്ടുണ്ടെങ്കിൽ)",
        "punjabi": "ਐਫਆਈਆਰ ਨੰ. (ਜੇਕਰ ਦਰਜ ਹੈ)",
        "odia": "ଏଫଆଇଆର ନଂ (ଯଦି ପଞ୍ଜୀକୃତ ହୋଇଥାଏ)",
        "urdu": "ایف آئی آر نمبر (अगर درج ہو)",
    },
    "ack_officer_rank": {
        "english": "Name & Rank of Receiving Officer",
        "hindi": "प्राप्तकर्ता अधिकारी का नाम एवं पद",
        "marathi": "स्वीकारणाऱ्या अधिकाऱ्याचे नाव व पद",
        "gujarati": "સ્વીકારનાર અધિકારીનું નામ અને હોદ્દો",
        "bengali": "গ্রহণকারী কর্মকর্তার নাম ও পদবী",
        "tamil": "பெறும் அதிகாரியின் பெயர் மற்றும் பதவி",
        "telugu": "స్వీకరించే అధికారి పేరు మరియు హోదా",
        "kannada": "ಸ್ವೀಕರಿಸುವ ಅಧಿಕಾರಿಯ ಹೆಸರು ಮತ್ತು ಹುದ್ದೆ",
        "malayalam": "സ്വീകരിക്കുന്ന ഉദ്യോഗസ്ഥന്റെ പേരും തസ്തികയും",
        "punjabi": "ਪ੍ਰਾਪਤ ਕਰਨ ਵਾਲੇ ਅਧਿਕਾਰੀ ਦਾ ਨਾਮ ਅਤੇ ਅਹੁਦਾ",
        "odia": "ଗ୍ରହଣକାରୀ ଅଧିକାରୀଙ୍କ ନାମ ଏବଂ ପଦବୀ",
        "urdu": "وصول کنندہ افسر کا نام اور عہدہ",
    },
    "ack_officer_sign_seal": {
        "english": "Signature of Receiving Officer & Police Station Seal",
        "hindi": "प्राप्तकर्ता अधिकारी के हस्ताक्षर एवं थाना मुहर",
        "marathi": "स्वीकारणाऱ्या अधिकाऱ्याची स्वाक्षरी व ठाणे शिक्का",
        "gujarati": "સ્વીકારનાર અધિકારીની સહી અને પોલીસ સ્ટેશનનો સિક્કો",
        "bengali": "গ্রহণকারী কর্মকর্তার স্বাক্ষর ও থানার সিল",
        "tamil": "பெறும் அதிகாரியின் கையொப்பம் மற்றும் காவல் நிலைய முத்திரை",
        "telugu": "స్వీకరించే అధికారి సంతకం మరియు పోలీస్ స్టేషన్ ముద్ర",
        "kannada": "ಸ್ವೀಕರಿಸುವ ಅಧಿಕಾರಿಯ ಸಹಿ ಮತ್ತು ಪೊಲೀಸ್ ಠಾಣೆಯ ಮೊಹರು",
        "malayalam": "സ്വീകരിക്കുന്ന ഉദ്യോഗസ്ഥന്റെ ഒപ്പും പോലീസ് സ്റ്റേഷൻ സീലും",
        "punjabi": "ਪ੍ਰਾਪਤ ਕਰਨ ਵਾਲੇ ਅਧਿਕਾਰੀ ਦੇ ਦਸਤਖਤ ਅਤੇ ਥਾਣਾ ਮੋਹਰ",
        "odia": "ଗ୍ରହଣକାରୀ ଅଧିକାରୀଙ୍କ ଦସ୍ତଖତ ଏବଂ ଥାନା ସିଲ୍",
        "urdu": "وصول کنندہ افسر کے دستخط اور تھانہ مہر",
    },
    "enclosures_header": {
        "english": "Enclosures / List of Supporting Documents Attached:",
        "hindi": "संलग्नक / संलग्न दस्तावेजों की सूची:",
        "marathi": "सोबत जोडलेली कागदपत्रे / संलग्नकांची यादी:",
        "gujarati": "સામેલ દસ્તાવેજો / બિડાણની યાદી:",
        "bengali": "সংযুক্ত নথিপত্রের তালিকা:",
        "tamil": "இணைப்புகள் / இணைக்கப்பட்ட ஆவணங்களின் பட்டியல்:",
        "telugu": "జతపరచబడిన పత్రాల జాబితా:",
        "kannada": "ಲಗತ್ತಿಸಲಾದ ದಾಖಲೆಗಳ ಪಟ್ಟಿ:",
        "malayalam": "ഉള്ളടക്കം / ഒപ്പം ചേർത്ത രേഖകളുടെ പട്ടിക:",
        "punjabi": "ਨੱਥੀ ਦਸਤਾਵੇਜ਼ਾਂ ਦੀ ਸੂਚੀ:",
        "odia": "ସଂଲଗ୍ନ ଦସ୍ତାବିଜ ତାଲିକା:",
        "urdu": "منسلکات / منسلک دستاویزات کی فہرست:",
    },
    "particulars_table_header": {
        "english": "Particulars of Stolen Property / Incident Details:",
        "hindi": "चोरी हुई संपत्ति / घटना का विवरण:",
        "marathi": "चोरीस गेलेल्या मालमत्तेचा / घटनेचा तपशील:",
        "gujarati": "ચોરાયેલી મિલકત / ઘટનાની વિગતો:",
        "bengali": "চুরি হওয়া সম্পত্তির বিবরণ / ঘটনার বিবরণ:",
        "tamil": "திருடப்பட்ட சொத்தின் விவரங்கள் / நிகழ்வு விவரங்கள்:",
        "telugu": "దొంగిలించబడిన ఆస్తి / సంఘటన వివరాలు:",
        "kannada": "ಕಳುವಾದ ಆಸ್ತಿಯ ವಿವರಗಳು / ಘಟನೆಯ ವಿವರಗಳು:",
        "malayalam": "മോഷ്ടിക്കപ്പെട്ട വസ്തുക്കളുടെ വിവരം / സംഭവത്തിന്റെ വിശദാംശങ്ങൾ:",
        "punjabi": "ਚੋਰੀ ਹੋਈ ਜਾਇਦਾਦ / ਘਟਨਾ ਦਾ ਵੇਰਵਾ:",
        "odia": "ଚୋରି ହୋଇଥିବା ସମ୍ପତ୍ତି / ଘଟଣା ବିବରଣୀ:",
        "urdu": "چوری شدہ جائیداد کی تفصیلات / واقعہ کی تفصیل:",
    },
    "salutation": {
        "hindi": "महोदय/महोदया,",
        "tamil": "மதிப்பிற்குரிய ஐயா/அம்மா,",
        "telugu": "గౌరవనీయులైన సర్/మేడమ్,",
        "kannada": "ಗೌರವಾನ್ವಿತ ಸರ್/ಮೇಡಂ,",
        "bengali": "মহোদয়/মহোদয়া,",
        "malayalam": "ബഹുമാനപ്പെട്ട സർ/മാഡം,",
        "marathi": "माननीय महोदय/महोदया,",
        "gujarati": "માનનીય સર/મેડમ,",
        "punjabi": "ਸਤਿਕਾਰਯੋਗ ਸਰ/ਮੈਡਮ,",
        "odia": "ମାନ୍ୟବର ମହୋଦୟ/ମହୋଦୟା,",
        "urdu": "محترم جناب/محترمہ،",
    },
    "called_upon": {
        "hindi": "अतः आपसे {relief} करने का अनुरोध किया जाता है।",
        "tamil": "எனவே, {relief} செய்யுமாறு உங்களை இதன் மூலம் கேட்டுக் கொள்கிறோம்.",
        "telugu": "కావున, {relief} చేయవలసిందిగా మిమ్మల్ని ఇందుమూలంగా కోరుతున్నాము.",
        "kannada": "ಆದ್ದರಿಂದ, {relief} ಮಾಡುವಂತೆ ಈ ಮೂಲಕ ನಿಮ್ಮನ್ನು ಕೋರಲಾಗಿದೆ.",
        "bengali": "অতএব, {relief} করার জন্য আপনাকে এতদ্দ্বারা অনুরোধ করা হলো।",
        "malayalam": "അതിനാൽ {relief} ചെയ്യാൻ താങ്കളോട് ഇതിനാൽ ആവശ്യപ്പെടുന്നു.",
        "marathi": "त्यामुळे, आपणास {relief} करण्याची विनंती करण्यात येते.",
        "gujarati": "તેથી, તમને {relief} કરવા વિનંતી કરવામાં આવે છે.",
        "punjabi": "ਇਸ ਲਈ, ਤੁਹਾਨੂੰ {relief} ਕਰਨ ਦੀ ਬੇਨਤੀ ਕੀਤੀ ਜਾਂਦੀ ਹੈ।",
        "odia": "ତେଣୁ, ଆପଣଙ୍କୁ {relief} କରିବାକୁ ଅନୁରୋଧ କରାଯାଉଛି।",
        "urdu": "لہٰذا، آپ سے {relief} کرنے کی درخواست کی جاتی ہے۔",
    },
    "consequence": {
        "hindi": (
            "यदि उपरोक्त का पालन इस सूचना की प्राप्ति के {deadline} दिनों के भीतर नहीं किया जाता है, "
            "तो मैं/हम आपके विरुद्ध उपयुक्त कानूनी कार्यवाही आरंभ करने का अधिकार सुरक्षित रखते हैं, "
            "जिसकी लागत और परिणाम पूर्णतः आपके अपने जोखिम पर होंगे।"
        ),
        "tamil": (
            "மேற்கூறியவை இந்த அறிவிப்பு கிடைத்த {deadline} நாட்களுக்குள் நிறைவேற்றப்படாவிட்டால், "
            "உங்களுக்கு எதிராக பொருத்தமான சட்ட நடவடிக்கை எடுக்கும் உரிமையை நான்/நாங்கள் "
            "தக்கவைத்துக் கொள்கிறோம், அதன் செலவு மற்றும் விளைவுகளுக்கு நீங்களே முழுப் பொறுப்பாவீர்கள்."
        ),
        "telugu": (
            "పైన పేర్కొన్నది ఈ నోటీసు అందిన {deadline} రోజుల్లోపు నెరవేర్చకపోతే, మీపై తగిన చట్టపరమైన "
            "చర్యలు ప్రారంభించే హక్కును నేను/మేము కలిగి ఉంటాము, దాని ఖర్చులు మరియు పరిణామాలకు "
            "మీరే పూర్తి బాధ్యులు."
        ),
        "kannada": (
            "ಮೇಲಿನದನ್ನು ಈ ನೋಟಿಸ್ ಸ್ವೀಕರಿಸಿದ {deadline} ದಿನಗಳೊಳಗೆ ಪಾಲಿಸದಿದ್ದಲ್ಲಿ, ನಿಮ್ಮ ವಿರುದ್ಧ ಸೂಕ್ತ "
            "ಕಾನೂನು ಕ್ರಮ ಕೈಗೊಳ್ಳುವ ಹಕ್ಕನ್ನು ನಾನು/ನಾವು ಕಾಯ್ದಿರಿಸಿಕೊಳ್ಳುತ್ತೇವೆ, ಅದರ ವೆಚ್ಚ ಮತ್ತು "
            "ಪರಿಣಾಮಗಳಿಗೆ ನೀವೇ ಸಂಪೂರ್ಣ ಹೊಣೆಗಾರರಾಗಿರುತ್ತೀರಿ."
        ),
        "bengali": (
            "উপরোক্ত বিষয়টি এই নোটিশ প্রাপ্তির {deadline} দিনের মধ্যে পালন করা না হলে, আপনার বিরুদ্ধে "
            "উপযুক্ত আইনি ব্যবস্থা গ্রহণের অধিকার আমি/আমরা সংরক্ষণ করি, যার খরচ ও পরিণতি সম্পূর্ণরূপে "
            "আপনার নিজ দায়িত্বে বর্তাবে।"
        ),
        "malayalam": "മേൽപ്പറഞ്ഞവ ഈ അറിയിപ്പ് ലഭിച്ച് {deadline} ദിവസത്തിനകം പാലിക്കപ്പെടുന്നില്ലെങ്കിൽ, നിങ്ങൾക്കെതിരെ ഉചിതമായ നിയമ നടപടികൾ ആരംഭിക്കാനുള്ള അവകാശം ഞാൻ/ഞങ്ങൾ നിക്ഷിപ്തമാക്കുന്നു, അതിന്റെ ചെലവും അനന്തരഫലങ്ങളും പൂർണ്ണമായും നിങ്ങളുടെ സ്വന്തം ഉത്തരവാദിത്തത്തിലായിരിക്കും.",
        "marathi": "वरील गोष्टीचे या सूचनेच्या प्राप्तीपासून {deadline} दिवसांच्या आत पालन न केल्यास, मी/आम्ही आपल्याविरुद्ध योग्य कायदेशीर कारवाई सुरू करण्याचा हक्क राखून ठेवतो, ज्याचा खर्च व परिणाम पूर्णतः आपल्या स्वतःच्या जोखमीवर असतील.",
        "gujarati": "જો ઉપરોક્તનું પાલન આ સૂચના મળ્યાના {deadline} દિવસની અંદર નહીં થાય, તો હું/અમે તમારી વિરુદ્ધ યોગ્ય કાનૂની કાર્યવાહી શરૂ કરવાનો અધિકાર અનામત રાખીએ છીએ, જેનો ખર્ચ અને પરિણામો સંપૂર્ણપણે તમારા પોતાના જોખમે રહેશે.",
        "punjabi": "ਜੇ ਉਪਰੋਕਤ ਦੀ ਪਾਲਣਾ ਇਸ ਨੋਟਿਸ ਦੀ ਪ੍ਰਾਪਤੀ ਦੇ {deadline} ਦਿਨਾਂ ਦੇ ਅੰਦਰ ਨਹੀਂ ਕੀਤੀ ਜਾਂਦੀ, ਤਾਂ ਮੈਂ/ਅਸੀਂ ਤੁਹਾਡੇ ਵਿਰੁੱਧ ਢੁਕਵੀਂ ਕਾਨੂੰਨੀ ਕਾਰਵਾਈ ਸ਼ੁਰੂ ਕਰਨ ਦਾ ਅਧਿਕਾਰ ਰਾਖਵਾਂ ਰੱਖਦੇ ਹਾਂ, ਜਿਸ ਦੀ ਲਾਗਤ ਅਤੇ ਨਤੀਜੇ ਪੂਰੀ ਤਰ੍ਹਾਂ ਤੁਹਾਡੇ ਆਪਣੇ ਜੋਖਮ 'ਤੇ ਹੋਣਗੇ।",
        "odia": "ଉପରୋକ୍ତ ଏହି ବିଜ୍ଞପ୍ତି ପ୍ରାପ୍ତିର {deadline} ଦିନ ମଧ୍ୟରେ ପାଳନ କରାଯାଇ ନ ପାରିଲେ, ମୁଁ/ଆମେ ଆପଣଙ୍କ ବିରୁଦ୍ଧରେ ଉପଯୁକ୍ତ ଆଇନଗତ କାର୍ଯ୍ୟାନୁଷ୍ଠାନ ଆରମ୍ଭ କରିବାର ଅଧିକାର ସଂରକ୍ଷଣ କରୁ, ଯାହାର ଖର୍ଚ୍ଚ ଏବଂ ପରିଣାମ ସମ୍ପୂର୍ଣ୍ଣ ଆପଣଙ୍କ ନିଜ ଝୁଙ୍କିରେ ରହିବ।",
        "urdu": "اگر مذکورہ بالا پر اس نوٹس کی وصولی کے {deadline} دنوں کے اندر عمل نہیں کیا جاتا، تو میں/ہم آپ کے خلاف مناسب قانونی کارروائی شروع کرنے کا حق محفوظ رکھتے ہیں، جس کے اخراجات اور نتائج مکمل طور پر آپ کی اپنی ذمہ داری پر ہوں گے۔",
    },
    "police_station_label": {
        "hindi": "थाना",
        "tamil": "காவல் நிலையம்",
        "telugu": "పోలీసు స్టేషన్",
        "kannada": "ಪೊಲೀಸ್ ಠಾಣೆ",
        "bengali": "থানা",
        "malayalam": "പോലീസ് സ്റ്റേഷൻ",
        "marathi": "पोलीस स्टेशन",
        "gujarati": "પોલીસ સ્ટેશન",
        "punjabi": "ਪੁਲਿਸ ਸਟੇਸ਼ਨ",
        "odia": "ପୋଲିସ୍ ଷ୍ଟେସନ୍",
        "urdu": "پولیس اسٹیشن",
    },
    "incident_location_label": {
        "hindi": "घटना का स्थान",
        "tamil": "சம்பவ இடம்",
        "telugu": "సంఘటన స్థలం",
        "kannada": "ಘಟನೆಯ ಸ್ಥಳ",
        "bengali": "ঘটনার স্থান",
        "malayalam": "സംഭവ സ്ഥലം",
        "marathi": "घटनास्थळ",
        "gujarati": "ઘટનાનું સ્થળ",
        "punjabi": "ਘਟਨਾ ਦਾ ਸਥਾਨ",
        "odia": "ଘଟଣା ସ୍ଥଳ",
        "urdu": "واقعے کی جگہ",
    },
    "incident_date_label": {
        "hindi": "घटना की तारीख",
        "tamil": "சம்பவ தேதி",
        "telugu": "సంఘటన తేదీ",
        "kannada": "ಘಟನೆಯ ದಿನಾಂಕ",
        "bengali": "ঘটনার তারিখ",
        "malayalam": "സംഭവ തീയതി",
        "marathi": "घटनेची तारीख",
        "gujarati": "ઘટનાની તારીખ",
        "punjabi": "ਘਟਨਾ ਦੀ ਮਿਤੀ",
        "odia": "ଘଟଣା ତାରିଖ",
        "urdu": "واقعے کی تاریخ",
    },
    "accused_details_label": {
        "hindi": "आरोपी / प्रतिपक्षी का विवरण",
        "tamil": "குற்றம் சாட்டப்பட்டவர் / எதிர் தரப்பினர் விவரங்கள்",
        "telugu": "నిందితుడు / ప్రత్యర్థి వివరాలు",
        "kannada": "ಆರೋಪಿ / ಪ್ರತಿವಾದಿಯ ವಿವರಗಳು",
        "bengali": "অভিযুক্ত / বিপরীত পক্ষের বিবরণ",
        "malayalam": "പ്രതി / എതിർകക്ഷിയുടെ വിവരങ്ങൾ",
        "marathi": "आरोपी / प्रतिपक्षाचा तपशील",
        "gujarati": "આરોપી / પ્રતિપક્ષની વિગતો",
        "punjabi": "ਦੋਸ਼ੀ / ਵਿਰੋਧੀ ਧਿਰ ਦਾ ਵੇਰਵਾ",
        "odia": "ଅଭିଯୁକ୍ତ / ବିପକ୍ଷଙ୍କ ବିବରଣୀ",
        "urdu": "ملزم / مخالف فریق کی تفصیلات",
    },
    "witnesses_label": {
        "hindi": "गवाह",
        "tamil": "சாட்சிகள்",
        "telugu": "సాక్షులు",
        "kannada": "ಸಾಕ್ಷಿಗಳು",
        "bengali": "সাক্ষী",
        "malayalam": "സാക്ഷികൾ",
        "marathi": "साक्षीदार",
        "gujarati": "સાક્ષીઓ",
        "punjabi": "ਗਵਾਹ",
        "odia": "ସାକ୍ଷୀ",
        "urdu": "گواہ",
    },
    "mobile_label": {
        "hindi": "मोबाइल",
        "tamil": "மொபைல்",
        "telugu": "మొబైల్",
        "kannada": "ಮೊಬೈಲ್",
        "bengali": "মোবাইল",
        "malayalam": "മൊബൈൽ",
        "marathi": "मोबाईल",
        "gujarati": "મોબાઇલ",
        "punjabi": "ਮੋਬਾਈਲ",
        "odia": "ମୋବାଇଲ୍",
        "urdu": "موبائل",
    },
    "email_label": {
        "hindi": "ईमेल",
        "tamil": "மின்னஞ்சல்",
        "telugu": "ఇమెయిల్",
        "kannada": "ಇಮೇಲ್",
        "bengali": "ইমেইল",
        "malayalam": "ഇമെയിൽ",
        "marathi": "ईमेल",
        "gujarati": "ઇમેઇલ",
        "punjabi": "ਈਮੇਲ",
        "odia": "ଇମେଲ୍",
        "urdu": "ای میل",
    },
    # ---------------------------------------------------------------------
    # Prayer defaults (draft-officialness pass)
    #
    # Used when the user supplied no explicit relief. Previously the Prayer --
    # the operative paragraph of the whole document -- fell back to
    # `not_provided`, so a real Hindi recovery notice went out with its entire
    # प्रार्थना section reading "उपलब्ध नहीं कराया गया।". These replace that
    # with a properly-worded demand, inventing no fact: the amount is the
    # user's own figure and the general form asks only for such relief as the
    # case warrants.
    #
    # TRANSLATION PROVENANCE: hindi is authored here in standard legal-notice
    # register; the remaining languages fall through to the English `default`
    # rather than receiving an unreviewed machine rendering of operative
    # legal wording.
    "prayer_default_payment_demand": {
        "hindi": (
            "अतः आपसे अनुरोध है कि आप प्रार्थी को ₹{amount} की राशि, तथा उस पर विधितः देय ब्याज एवं "
            "व्यय सहित, अविलंब अदा करें।"
        ),
        "tamil": "எனவே, விண்ணப்பதாரருக்கு ரூ.{amount} தொகையையும் சட்டப்படி செலுத்த வேண்டிய வட்டி மற்றும் செலவுகளையும் உடனடியாகச் செலுத்துமாறு கேட்டுக்கொள்ளப்படுகிறது.",
        "telugu": "కావున, దరఖాస్తుదారునికి రూ.{amount} మొత్తాన్ని, దానిపై చట్టబద్ధంగా చెల్లించవలసిన వడ్డీ మరియు ఖర్చులతో సహా, వెంటనే చెల్లించవలసిందిగా కోరుతున్నాము.",
        "bengali": "অতএব, আবেদনকারীকে ₹{amount} এবং তার উপর আইনত প্রদেয় সুদ ও খরচসহ অবিলম্বে পরিশোধ করার জন্য আপনাকে অনুরোধ করা হচ্ছে।",
        "marathi": "त्यामुळे अर्जदारास ₹{amount} रक्कम तसेच त्यावरील कायदेशीररीत्या देय व्याज व खर्च त्वरित अदा करण्याची आपणास विनंती करण्यात येते.",
        "gujarati": "આથી તમને અરજદારને ₹{amount}ની રકમ તથા તેના પર કાયદેસર ચૂકવવાપાત્ર વ્યાજ અને ખર્ચ સહિત તાત્કાલિક ચૂકવવા વિનંતી કરવામાં આવે છે.",
        "kannada": "ಆದ್ದರಿಂದ ಅರ್ಜಿದಾರರಿಗೆ ₹{amount} ಮೊತ್ತವನ್ನು, ಅದರ ಮೇಲೆ ಕಾನೂನುಬದ್ಧವಾಗಿ ಪಾವತಿಸಬೇಕಾದ ಬಡ್ಡಿ ಮತ್ತು ವೆಚ್ಚಗಳೊಂದಿಗೆ, ತಕ್ಷಣ ಪಾವತಿಸುವಂತೆ ಕೋರಲಾಗಿದೆ.",
        "malayalam": "അതിനാൽ അപേക്ഷകന് ₹{amount} തുകയും നിയമപ്രകാരം നൽകേണ്ട പലിശയും ചെലവുകളും സഹിതം ഉടൻ നൽകണമെന്ന് ആവശ്യപ്പെടുന്നു.",
        "punjabi": "ਇਸ ਲਈ ਤੁਹਾਨੂੰ ਬਿਨੈਕਾਰ ਨੂੰ ₹{amount} ਦੀ ਰਕਮ ਅਤੇ ਉਸ ਉੱਤੇ ਕਾਨੂੰਨੀ ਤੌਰ ਤੇ ਦੇਣਯੋਗ ਵਿਆਜ ਤੇ ਖਰਚਿਆਂ ਸਮੇਤ ਤੁਰੰਤ ਅਦਾ ਕਰਨ ਦੀ ਬੇਨਤੀ ਕੀਤੀ ਜਾਂਦੀ ਹੈ।",
        "odia": "ତେଣୁ ଆବେଦନକାରୀଙ୍କୁ ₹{amount} ରାଶି ସହିତ ଆଇନଗତ ଭାବେ ଦେୟ ସୁଧ ଓ ଖର୍ଚ୍ଚ ତୁରନ୍ତ ପ୍ରଦାନ କରିବାକୁ ଆପଣଙ୍କୁ ଅନୁରୋଧ କରାଯାଉଛି।",
        "urdu": "لہٰذا آپ سے درخواست ہے کہ درخواست گزار کو ₹{amount} کی رقم، نیز اس پر قانوناً واجب الادا سود اور اخراجات سمیت، فوراً ادا کریں۔",
    },
    "prayer_default_generic": {
        "hindi": (
            "अतः प्रार्थी सविनय प्रार्थना करता/करती है कि उपरोक्त वर्णित विषय पर सम्यक् विचार किया जाए "
            "तथा मामले के तथ्यों एवं परिस्थितियों के अनुसार जो अनुतोष उचित हो, वह प्रदान किया जाए।"
        ),
        "tamil": "எனவே, மேலே கூறப்பட்ட விவகாரத்தைப் பரிசீலித்து, வழக்கின் உண்மைகள் மற்றும் சூழ்நிலைகளுக்கு ஏற்ற நிவாரணத்தை வழங்குமாறு விண்ணப்பதாரர் பணிவுடன் கோருகிறார்.",
        "telugu": "కావున, పైన పేర్కొన్న విషయాన్ని పరిశీలించి, కేసు వాస్తవాలు మరియు పరిస్థితులకు తగిన ఉపశమనం మంజూరు చేయవలసిందిగా దరఖాస్తుదారు వినమ్రంగా ప్రార్థిస్తున్నాడు/ప్రార్థిస్తున్నది.",
        "bengali": "অতএব, উপরোক্ত বিষয়টি বিবেচনা করে মামলার ঘটনা ও পরিস্থিতি অনুযায়ী উপযুক্ত প্রতিকার প্রদানের জন্য আবেদনকারী বিনীতভাবে প্রার্থনা করছেন।",
        "marathi": "त्यामुळे वरील बाबीचा विचार करून प्रकरणातील तथ्ये व परिस्थितीनुसार योग्य तो दिलासा देण्यात यावा, अशी अर्जदार नम्र विनंती करतो/करते.",
        "gujarati": "આથી અરજદાર વિનમ્ર પ્રાર્થના કરે છે કે ઉપરોક્ત વિષય પર વિચાર કરી કેસની હકીકતો અને સંજોગો અનુસાર યોગ્ય રાહત આપવામાં આવે.",
        "kannada": "ಆದ್ದರಿಂದ ಮೇಲಿನ ವಿಷಯವನ್ನು ಪರಿಗಣಿಸಿ ಪ್ರಕರಣದ ಸಂಗತಿಗಳು ಮತ್ತು ಸಂದರ್ಭಗಳಿಗೆ ತಕ್ಕ ಪರಿಹಾರವನ್ನು ನೀಡಬೇಕೆಂದು ಅರ್ಜಿದಾರರು ವಿನಯಪೂರ್ವಕವಾಗಿ ಕೋರುತ್ತಾರೆ.",
        "malayalam": "അതിനാൽ മുകളിൽ വിവരിച്ച വിഷയം പരിഗണിച്ച് കേസിന്റെ വസ്തുതകൾക്കും സാഹചര്യങ്ങൾക്കും അനുയോജ്യമായ ആശ്വാസം നൽകണമെന്ന് അപേക്ഷകൻ വിനീതമായി അഭ്യർത്ഥിക്കുന്നു.",
        "punjabi": "ਇਸ ਲਈ ਬਿਨੈਕਾਰ ਨਿਮਰਤਾ ਨਾਲ ਬੇਨਤੀ ਕਰਦਾ/ਕਰਦੀ ਹੈ ਕਿ ਉਪਰੋਕਤ ਮਾਮਲੇ ਨੂੰ ਵਿਚਾਰ ਕੇ ਕੇਸ ਦੇ ਤੱਥਾਂ ਅਤੇ ਹਾਲਾਤਾਂ ਅਨੁਸਾਰ ਯੋਗ ਰਾਹਤ ਦਿੱਤੀ ਜਾਵੇ।",
        "odia": "ତେଣୁ ଉପରୋକ୍ତ ବିଷୟକୁ ବିଚାର କରି ମାମଲାର ତଥ୍ୟ ଓ ପରିସ୍ଥିତି ଅନୁଯାୟୀ ଉପଯୁକ୍ତ ପ୍ରତିକାର ପ୍ରଦାନ କରିବାକୁ ଆବେଦନକାରୀ ବିନମ୍ର ପ୍ରାର୍ଥନା କରୁଛନ୍ତି।",
        "urdu": "لہٰذا درخواست گزار مؤدبانہ استدعا کرتا/کرتی ہے کہ مذکورہ معاملے پر غور کرکے مقدمے کے حقائق و حالات کے مطابق مناسب ریلیف دیا جائے۔",
    },
    "not_provided": {
        "hindi": "उपलब्ध नहीं कराया गया।",
        "tamil": "வழங்கப்படவில்லை.",
        "telugu": "అందించబడలేదు.",
        "kannada": "ಒದಗಿಸಲಾಗಿಲ್ಲ.",
        "bengali": "প্রদান করা হয়নি।",
        "malayalam": "നൽകിയിട്ടില്ല.",
        "marathi": "प्रदान केलेले नाही.",
        "gujarati": "પ્રદાન કરવામાં આવ્યું નથી.",
        "punjabi": "ਪ੍ਰਦਾਨ ਨਹੀਂ ਕੀਤਾ ਗਿਆ।",
        "odia": "ପ୍ରଦାନ କରାଯାଇ ନାହିଁ।",
        "urdu": "فراہم نہیں کیا گیا۔",
    },
    "signed": {
        "hindi": "हस्ता./-",
        "tamil": "கை.ஒப்./-",
        "telugu": "సం./-",
        "kannada": "ಸಹಿ/-",
        "bengali": "স্বাঃ/-",
        "malayalam": "ഒപ്പ്/-",
        "marathi": "स्वा./-",
        "gujarati": "સહી/-",
        "punjabi": "ਦਸਤਖਤ/-",
        "odia": "ହସ୍ତାକ୍ଷର/-",
        "urdu": "دستخط/-",
    },
    # Part 51 "Draft Generation Quality Pass": the complementary close every
    # professional letter (Notice/Complaint/Application, not an Affidavit's
    # sworn "Deponent" block) ends with, immediately before the signature --
    # missing entirely before this, so every generated draft's "Signature"
    # section jumped straight from the request/body text to "Sd/-" with no
    # closing line, unlike a real legal letter. Injected once in
    # `LegalDraftEngine._render_sections` regardless of whether the section
    # came from the LLM or the deterministic fallback, so chat preview and
    # every export format always show the same closing (Part 51 item 8,
    # chat/download parity).
    "closing_salutation": {
        "hindi": "भवदीय,",
        "tamil": "தங்கள் உண்மையுள்ள,",
        "telugu": "మీ విధేయుడు,",
        "kannada": "ತಮ್ಮ ವಿಧೇಯ,",
        "bengali": "আপনার বিশ্বস্ত,",
        "malayalam": "വിശ്വസ്തതയോടെ,",
        "marathi": "आपला विश्वासू,",
        "gujarati": "આપનો વિશ્વાસુ,",
        "punjabi": "ਤੁਹਾਡਾ ਵਫ਼ਾਦਾਰ,",
        "odia": "ଆପଣଙ୍କ ବିଶ୍ୱସ୍ତ,",
        "urdu": "مخلص،",
    },
    "deponent_label": {
        "hindi": "शपथकर्ता",
        "tamil": "சத்தியக்கடதாசி அளிப்பவர்",
        "telugu": "డిపొనెంట్",
        "kannada": "ಪ್ರಮಾಣಪತ್ರದಾರ",
        "bengali": "হলফকারী",
        "malayalam": "സത്യപ്രസ്താവന നൽകുന്നയാൾ",
        "marathi": "शपथकर्ता",
        "gujarati": "સોગંદનામું આપનાર",
        "punjabi": "ਹਲਫ਼ਨਾਮਾ ਦੇਣ ਵਾਲਾ",
        "odia": "ଶପଥକାରୀ",
        "urdu": "بیان حلفی دینے والا",
    },
    "son_daughter_wife_of": {
        "hindi": "पुत्र/पुत्री/पत्नी - {name}",
        "tamil": "மகன்/மகள்/மனைவி - {name}",
        "telugu": "కుమారుడు/కుమార్తె/భార్య - {name}",
        "kannada": "ಮಗ/ಮಗಳು/ಪತ್ನಿ - {name}",
        "bengali": "পুত্র/কন্যা/স্ত্রী - {name}",
        "malayalam": "മകൻ/മകൾ/ഭാര്യ - {name}",
        "marathi": "मुलगा/मुलगी/पत्नी - {name}",
        "gujarati": "પુત્ર/પુત્રી/પત્ની - {name}",
        "punjabi": "ਪੁੱਤਰ/ਧੀ/ਪਤਨੀ - {name}",
        "odia": "ପୁତ୍ର/କନ୍ୟା/ପତ୍ନୀ - {name}",
        "urdu": "بیٹا/بیٹی/بیوی - {name}",
    },
    "age_label": {
        "hindi": "आयु",
        "tamil": "வயது",
        "telugu": "వయస్సు",
        "kannada": "ವಯಸ್ಸು",
        "bengali": "বয়স",
        "malayalam": "വയസ്സ്",
        "marathi": "वय",
        "gujarati": "ઉંમર",
        "punjabi": "ਉਮਰ",
        "odia": "ବୟସ",
        "urdu": "عمر",
    },
    "affidavit_purpose_statement": {
        "hindi": "यह शपथपत्र {purpose} के प्रयोजन हेतु लिया जा रहा है।",
        "tamil": "இந்த சத்தியக்கடதாசி {purpose} என்ற நோக்கத்திற்காக அளிக்கப்படுகிறது.",
        "telugu": "ఈ అఫిడవిట్ {purpose} అనే ప్రయోజనం కోసం ఇవ్వబడుతోంది.",
        "kannada": "ಈ ಪ್ರಮಾಣಪತ್ರವನ್ನು {purpose} ಉದ್ದೇಶಕ್ಕಾಗಿ ನೀಡಲಾಗುತ್ತಿದೆ.",
        "bengali": "এই হলফনামা {purpose} উদ্দেশ্যে করা হচ্ছে।",
        "malayalam": "ഈ സത്യപ്രസ്താവന {purpose} എന്ന ആവശ്യത്തിനായി നൽകുന്നു.",
        "marathi": "हे प्रतिज्ञापत्र {purpose} या उद्देशाने दिले जात आहे.",
        "gujarati": "આ સોગંદનામું {purpose} ના હેતુ માટે આપવામાં આવે છે.",
        "punjabi": "ਇਹ ਹਲਫ਼ਨਾਮਾ {purpose} ਦੇ ਮਕਸਦ ਲਈ ਦਿੱਤਾ ਜਾ ਰਿਹਾ ਹੈ।",
        "odia": "ଏହି ଶପଥପତ୍ର {purpose} ଉଦ୍ଦେଶ୍ୟରେ ଦିଆଯାଉଛି।",
        "urdu": "یہ حلف نامہ {purpose} کے مقصد کے لیے دیا جا رہا ہے۔",
    },
    "affidavit_statement_line": {
        "hindi": "कि {line}",
        "tamil": "{line}",
        "telugu": "{line}",
        "kannada": "{line}",
        "bengali": "যে {line}",
        "malayalam": "അതായത് {line}",
        "marathi": "की {line}",
        "gujarati": "કે {line}",
        "punjabi": "ਕਿ {line}",
        "odia": "ଯେ {line}",
        "urdu": "کہ {line}",
    },
    # Part 56 "Advocate-Style Draft Redesign": used only by the deterministic
    # (non-LLM) fallback's "Legal Position"/"Consequences" sections -- the
    # LLM path composes these itself via `legal_drafting_prompt.md`'s
    # `narrative_guidance`. "Consequences" here is the harm/impact suffered
    # BY THE APPLICANT, not a threat to the recipient (that stays in
    # "Prayer", via the existing "consequence" key above).
    "legal_position_statement": {
        "hindi": "यह मामला, अन्य बातों के साथ, {acts} द्वारा शासित है।",
        "tamil": "இந்த விவகாரம், மற்றவற்றுடன், {acts} சட்டத்தால் நிர்வகிக்கப்படுகிறது.",
        "telugu": "ఈ విషయం, ఇతర అంశాలతో పాటు, {acts} ద్వారా నియంత్రించబడుతుంది.",
        "kannada": "ಈ ವಿಷಯವು, ಇತರ ಸಂಗತಿಗಳ ಜೊತೆಗೆ, {acts} ಮೂಲಕ ನಿಯಂತ್ರಿಸಲ್ಪಡುತ್ತದೆ.",
        "bengali": "এই বিষয়টি, অন্যান্য বিষয়ের পাশাপাশি, {acts} দ্বারা পরিচালিত হয়।",
        "malayalam": "ഈ വിഷയം, മറ്റ് കാര്യങ്ങൾക്കൊപ്പം, {acts} പ്രകാരം നിയന്ത്രിക്കപ്പെടുന്നു.",
        "marathi": "हे प्रकरण, इतर बाबींसह, {acts} द्वारे नियंत्रित आहे.",
        "gujarati": "આ બાબત, અન્ય બાબતોની સાથે, {acts} દ્વારા સંચાલિત છે.",
        "punjabi": "ਇਹ ਮਾਮਲਾ, ਹੋਰ ਗੱਲਾਂ ਦੇ ਨਾਲ, {acts} ਦੁਆਰਾ ਨਿਯੰਤ੍ਰਿਤ ਹੈ।",
        "odia": "ଏହି ବିଷୟ, ଅନ୍ୟାନ୍ୟ ବିଷୟ ସହିତ, {acts} ଦ୍ୱାରା ପରିଚାଳିତ।",
        "urdu": "یہ معاملہ، دیگر امور کے ساتھ، {acts} کے تحت آتا ہے۔",
    },
    "consequences_statement": {
        "hindi": "उपरोक्त के प्रत्यक्ष परिणामस्वरूप, आवेदक को हानि, असुविधा और कठिनाई का सामना करना पड़ा है।",
        "tamil": "மேற்கூறியவற்றின் நேரடி விளைவாக, விண்ணப்பதாரர் இழப்பு, சிரமம் மற்றும் மனத்தளர்ச்சியை எதிர்கொண்டுள்ளார்.",
        "telugu": "పైన పేర్కొన్న వాటి ప్రత్యక్ష ఫలితంగా, దరఖాస్తుదారు నష్టం, అసౌకర్యం మరియు ఇబ్బందిని ఎదుర్కొన్నారు.",
        "kannada": "ಮೇಲಿನದರ ನೇರ ಪರಿಣಾಮವಾಗಿ, ಅರ್ಜಿದಾರರು ನಷ್ಟ, ಅನಾನುಕೂಲತೆ ಮತ್ತು ತೊಂದರೆಯನ್ನು ಎದುರಿಸಿದ್ದಾರೆ.",
        "bengali": "উপরোক্তের প্রত্যক্ষ ফলস্বরূপ, আবেদনকারী ক্ষতি, অসুবিধা ও কষ্টের সম্মুখীন হয়েছেন।",
        "malayalam": "മേൽപ്പറഞ്ഞവയുടെ നേരിട്ടുള്ള ഫലമായി, അപേക്ഷകന് നഷ്ടം, അസൗകര്യം, ബുദ്ധിമുട്ട് എന്നിവ നേരിടേണ്ടി വന്നിട്ടുണ്ട്.",
        "marathi": "वरील गोष्टींचा थेट परिणाम म्हणून, अर्जदाराला नुकसान, गैरसोय आणि त्रास सहन करावा लागला आहे.",
        "gujarati": "ઉપરોક્તના સીધા પરિણામ સ્વરૂપે, અરજદારને નુકસાન, અસુવિધા અને મુશ્કેલીનો સામનો કરવો પડ્યો છે.",
        "punjabi": "ਉਪਰੋਕਤ ਦੇ ਸਿੱਧੇ ਨਤੀਜੇ ਵਜੋਂ, ਬਿਨੈਕਾਰ ਨੂੰ ਨੁਕਸਾਨ, ਅਸੁਵਿਧਾ ਅਤੇ ਮੁਸ਼ਕਲ ਦਾ ਸਾਹਮਣਾ ਕਰਨਾ ਪਿਆ ਹੈ।",
        "odia": "ଉପରୋକ୍ତର ପ୍ରତ୍ୟକ୍ଷ ପରିଣାମ ସ୍ୱରୂପ, ଆବେଦନକାରୀ କ୍ଷତି, ଅସୁବିଧା ଏବଂ କଷ୍ଟର ସମ୍ମୁଖୀନ ହୋଇଛନ୍ତି।",
        "urdu": "مذکورہ بالا کے براہ راست نتیجے کے طور پر، درخواست گزار کو نقصان، تکلیف اور مشکلات کا سامنا کرنا پڑا ہے۔",
    },
    # Part 57 "Drafting Lifecycle Redesign": the two-signatory closing block
    # for Contract-category documents (`LegalDraftEngine._contract_signatures_
    # block`) -- standard Indian contract-drafting convention for naming the
    # parties in the signature block.
    "party_of_first_part": {
        "hindi": "प्रथम पक्ष",
        "tamil": "முதல் தரப்பினர்",
        "telugu": "మొదటి పక్షం",
        "kannada": "ಮೊದಲ ಪಕ್ಷ",
        "bengali": "প্রথম পক্ষ",
        "malayalam": "ഒന്നാം കക്ഷി",
        "marathi": "प्रथम पक्ष",
        "gujarati": "પ્રથમ પક્ષ",
        "punjabi": "ਪਹਿਲੀ ਧਿਰ",
        "odia": "ପ୍ରଥମ ପକ୍ଷ",
        "urdu": "پہلا فریق",
    },
    "party_of_second_part": {
        "hindi": "द्वितीय पक्ष",
        "tamil": "இரண்டாம் தரப்பினர்",
        "telugu": "రెండవ పక్షం",
        "kannada": "ಎರಡನೇ ಪಕ್ಷ",
        "bengali": "দ্বিতীয় পক্ষ",
        "malayalam": "രണ്ടാം കക്ഷി",
        "marathi": "द्वितीय पक्ष",
        "gujarati": "બીજો પક્ષ",
        "punjabi": "ਦੂਜੀ ਧਿਰ",
        "odia": "ଦ୍ୱିତୀୟ ପକ୍ଷ",
        "urdu": "دوسرا فریق",
    },
    # ------------------------------------------------------------------
    # Draft-quality pass (Sept 2026). The deterministic fallback used to
    # emit one flat sentence per section -- "This matter is governed by
    # <Act>.", "As a direct result of the above, the applicant has suffered
    # loss, inconvenience, and hardship." -- which is how a real user ended
    # up with a one-page document that read like a filled-in form rather
    # than an advocate's draft. These keys give that path the same
    # structural vocabulary a drafted document actually uses: a proper
    # opening submission, a facts lead-in, numbered pleading paragraphs, a
    # HEDGED legal position (never "is governed by"), an evidence
    # paragraph, an enumerated prayer, and an acknowledgement request.
    #
    # `prayer_intro` exists to fix a specific grammatical break: the
    # existing "called_upon" template wraps the relief as
    # "<relief> करने का अनुरोध किया जाता है", which produces
    # "...दर्ज की जाए। करने का अनुरोध किया जाता है।" -- two half-sentences
    # welded together -- whenever the user typed their relief as a complete
    # sentence, which they usually do. `prayer_intro` INTRODUCES a complete
    # sentence instead of trying to inflect it.
    # ------------------------------------------------------------------
    # ---------------------------------------------------------------------
    # Notice-category variants of the three shared body phrases below.
    #
    # A demand notice goes from one private party to another. The shared
    # wording calls the document "यह आवेदन" ("this application"), addresses
    # the reader as a forum being petitioned, and (in `legal_position_hedged`)
    # says the facts are "subject to verification and investigation by the
    # competent authority" -- none of which is true of a notice served on an
    # individual demanding repayment. A real Hindi recovery notice therefore
    # described itself as an application three separate times.
    #
    # `_body_phrase` in `engine.py` prefers these for `category == "Notice"`
    # and silently falls back to the shared key for every other category and
    # for any language not authored here.
    # Post-Phase-3 hardening (Phase 2, milestone C). This key used to read
    # "the sender has suffered financial loss, inconvenience and mental
    # distress, for which you are held responsible", and `_mentions_impact`
    # selected it whenever ANY money field was filled in. So a rent/security-
    # deposit notice, whose deposit amount is simply the sum being claimed,
    # asserted mental distress the user had never mentioned and pinned
    # responsibility for it on the recipient -- a fabricated head of damage in
    # a document the user may serve on a real person. The amount outstanding
    # is a fact the user supplied; distress, inconvenience and fault are not.
    "consequences_statement_notice": {
        "hindi": (
            "उपरोक्त कथित राशि आज तक प्रेषक को प्राप्त नहीं हुई है। इस सूचना में, प्रेषक द्वारा ऊपर स्वयं वर्णित "
            "प्रभाव के अतिरिक्त, किसी अन्य हानि, असुविधा अथवा क्षति का दावा नहीं किया जा रहा है।"
        ),
        "english": (
            "The amount stated above remains outstanding to the sender as of the date of this notice. Beyond the "
            "effect the sender has expressly described above, no further loss, inconvenience or damage is claimed "
            "in this notice."
        ),
    },
    "no_consequence_stated_notice": {
        "hindi": (
            "प्रेषक द्वारा ऊपर स्पष्टतः वर्णित प्रभाव के अतिरिक्त इस सूचना में किसी अन्य हानि अथवा क्षति का दावा "
            "नहीं किया जा रहा है।"
        ),
        "english": (
            "Beyond the effect expressly described by the sender above, no further loss or damage is claimed in "
            "this notice."
        ),
    },
    "opening_submission_notice": {
        "hindi": (
            "प्रेषक की ओर से आपको सूचित किया जाता है कि नीचे वर्णित तथ्यों एवं परिस्थितियों के संबंध में यह "
            "सूचना आपको प्रेषित की जा रही है, तथा प्रेषक निम्नानुसार कथन करता/करती है:"
        ),
        "english": (
            "You are hereby put to notice in respect of the facts and circumstances set out below, in respect "
            "of which the sender states as follows:"
        ),
    },
    "facts_lead_in_notice": {
        "hindi": "इस सूचना को जन्म देने वाले तथ्य एवं परिस्थितियाँ निम्नानुसार हैं:",
        "english": "The facts and circumstances giving rise to this notice are as follows:",
    },
    "legal_position_hedged_notice": {
        "hindi": (
            "प्रेषक द्वारा कथित उपरोक्त तथ्य, प्रथम दृष्टया {acts} के प्रावधानों को आकर्षित करते प्रतीत होते हैं। "
            "वस्तुतः कोई दायित्व बनता है या नहीं, इसका निर्धारण सक्षम न्यायालय/मंच द्वारा उसके समक्ष प्रस्तुत "
            "साक्ष्य के आधार पर ही किया जाएगा; इस सूचना में ऐसा कोई अंतिम निष्कर्ष प्रतिपादित नहीं किया जा रहा है।"
        ),
        "english": (
            "The facts stated above, as asserted by the sender, prima facie appear to attract the provisions of "
            "{acts}. Whether any liability is in fact made out is a determination for a competent court or forum "
            "on the evidence placed before it; no such conclusion is asserted in this notice."
        ),
    },
    "opening_submission": {
        "hindi": "प्रार्थी आपके समक्ष सविनय निवेदन करता/करती है कि नीचे वर्णित तथ्यों एवं परिस्थितियों के संबंध में यह आवेदन प्रस्तुत किया जा रहा है, तथा प्रार्थी निम्नानुसार कथन करता/करती है:",
        "tamil": "கீழே விவரிக்கப்பட்டுள்ள உண்மைகள் மற்றும் சூழ்நிலைகள் தொடர்பாக மனுதாரர் இந்த மனுவைத் தாக்கல் செய்கிறார், மேலும் பின்வருமாறு தாழ்மையுடன் தெரிவித்துக் கொள்கிறார்:",
        "telugu": "క్రింద పేర్కొన్న వాస్తవాలు మరియు పరిస్థితులకు సంబంధించి దరఖాస్తుదారు ఈ దరఖాస్తును సమర్పిస్తూ, ఈ క్రింది విధంగా సవినయంగా విన్నవించుకుంటున్నారు:",
        "kannada": "ಕೆಳಗೆ ವಿವರಿಸಿರುವ ಸಂಗತಿಗಳು ಮತ್ತು ಸಂದರ್ಭಗಳಿಗೆ ಸಂಬಂಧಿಸಿದಂತೆ ಅರ್ಜಿದಾರರು ಈ ಅರ್ಜಿಯನ್ನು ಸಲ್ಲಿಸುತ್ತಾ, ಈ ಕೆಳಗಿನಂತೆ ವಿನಮ್ರವಾಗಿ ಅರಿಕೆ ಮಾಡಿಕೊಳ್ಳುತ್ತಾರೆ:",
        "bengali": "নিম্নে বর্ণিত ঘটনা ও পরিস্থিতি সম্পর্কে আবেদনকারী এই আবেদনটি দাখিল করছেন এবং সবিনয়ে নিম্নরূপ নিবেদন করছেন:",
        "malayalam": "താഴെ വിവരിക്കുന്ന വസ്തുതകളും സാഹചര്യങ്ങളും സംബന്ധിച്ച് അപേക്ഷകൻ ഈ അപേക്ഷ സമർപ്പിക്കുകയും, താഴെപ്പറയും വിധം വിനീതമായി ബോധിപ്പിക്കുകയും ചെയ്യുന്നു:",
        "marathi": "खाली नमूद केलेल्या तथ्यांच्या व परिस्थितीच्या संदर्भात अर्जदार हा अर्ज सादर करीत असून, पुढीलप्रमाणे सविनय निवेदन करीत आहे:",
        "gujarati": "નીચે વર્ણવેલ હકીકતો અને સંજોગોના સંદર્ભમાં અરજદાર આ અરજી રજૂ કરે છે, અને નીચે મુજબ સવિનય નિવેદન કરે છે:",
        "punjabi": "ਹੇਠਾਂ ਦਰਜ ਤੱਥਾਂ ਅਤੇ ਹਾਲਾਤਾਂ ਦੇ ਸਬੰਧ ਵਿੱਚ ਬਿਨੈਕਾਰ ਇਹ ਬਿਨੈ-ਪੱਤਰ ਪੇਸ਼ ਕਰਦਾ ਹੈ, ਅਤੇ ਹੇਠ ਲਿਖੇ ਅਨੁਸਾਰ ਸਨਿਮਰ ਬੇਨਤੀ ਕਰਦਾ ਹੈ:",
        "odia": "ନିମ୍ନରେ ବର୍ଣ୍ଣିତ ତଥ୍ୟ ଏବଂ ପରିସ୍ଥିତି ସମ୍ପର୍କରେ ଆବେଦନକାରୀ ଏହି ଆବେଦନ ଦାଖଲ କରୁଛନ୍ତି, ଏବଂ ନିମ୍ନମତେ ସବିନୟ ନିବେଦନ କରୁଛନ୍ତି:",
        "urdu": "ذیل میں بیان کردہ حقائق و حالات کے سلسلے میں درخواست گزار یہ درخواست پیش کرتا/کرتی ہے، اور مندرجہ ذیل گزارش کرتا/کرتی ہے:",
    },
    "facts_lead_in": {
        "hindi": "इस आवेदन को जन्म देने वाले तथ्य एवं परिस्थितियाँ निम्नानुसार हैं:",
        "tamil": "இந்த மனுவிற்கு வழிவகுத்த உண்மைகள் மற்றும் சூழ்நிலைகள் பின்வருமாறு:",
        "telugu": "ఈ దరఖాస్తుకు దారితీసిన వాస్తవాలు మరియు పరిస్థితులు ఈ క్రింది విధంగా ఉన్నాయి:",
        "kannada": "ಈ ಅರ್ಜಿಗೆ ಕಾರಣವಾದ ಸಂಗತಿಗಳು ಮತ್ತು ಸಂದರ್ಭಗಳು ಈ ಕೆಳಗಿನಂತಿವೆ:",
        "bengali": "এই আবেদনের কারণ হিসেবে যে ঘটনা ও পরিস্থিতি রয়েছে তা নিম্নরূপ:",
        "malayalam": "ഈ അപേക്ഷയ്ക്ക് കാരണമായ വസ്തുതകളും സാഹചര്യങ്ങളും താഴെപ്പറയുന്നവയാണ്:",
        "marathi": "या अर्जास कारणीभूत ठरलेली तथ्ये व परिस्थिती पुढीलप्रमाणे आहे:",
        "gujarati": "આ અરજીને જન્મ આપનાર હકીકતો અને સંજોગો નીચે મુજબ છે:",
        "punjabi": "ਇਸ ਬਿਨੈ-ਪੱਤਰ ਦਾ ਕਾਰਨ ਬਣੇ ਤੱਥ ਅਤੇ ਹਾਲਾਤ ਹੇਠ ਲਿਖੇ ਅਨੁਸਾਰ ਹਨ:",
        "odia": "ଏହି ଆବେଦନର କାରଣ ହୋଇଥିବା ତଥ୍ୟ ଏବଂ ପରିସ୍ଥିତି ନିମ୍ନମତେ ଅଟେ:",
        "urdu": "اس درخواست کا سبب بننے والے حقائق و حالات درج ذیل ہیں:",
    },
    "matter_particulars": {
        "hindi": "प्रकरण का विवरण",
        "tamil": "வழக்கின் விவரங்கள்",
        "telugu": "కేసు వివరాలు",
        "kannada": "ಪ್ರಕರಣದ ವಿವರಗಳು",
        "bengali": "বিষয়ের বিবরণ",
        "malayalam": "കേസിന്റെ വിശദാംശങ്ങൾ",
        "marathi": "प्रकरणाचा तपशील",
        "gujarati": "કેસની વિગતો",
        "punjabi": "ਮਾਮਲੇ ਦਾ ਵੇਰਵਾ",
        "odia": "ମାମଲାର ବିବରଣୀ",
        "urdu": "معاملے کی تفصیلات",
    },
    "legal_position_hedged": {
        "hindi": "प्रार्थी द्वारा कथित उपरोक्त तथ्य, सक्षम प्राधिकारी द्वारा सत्यापन एवं अन्वेषण के अधीन रहते हुए, प्रथम दृष्टया {acts} के प्रावधानों को आकर्षित करते प्रतीत होते हैं। वस्तुतः कोई अपराध अथवा दायित्व बनता है या नहीं, यह निर्धारण साक्ष्य के आधार पर सक्षम प्राधिकारी का है; इस आवेदन में ऐसा कोई निष्कर्ष प्रतिपादित नहीं किया जा रहा है।",
        "tamil": "மனுதாரரால் கூறப்பட்ட மேற்கண்ட உண்மைகள், தகுதிவாய்ந்த அதிகாரியின் சரிபார்ப்பு மற்றும் விசாரணைக்கு உட்பட்டு, முதற்பார்வையில் {acts} சட்டத்தின் விதிகளை ஈர்ப்பதாகத் தோன்றுகிறது. உண்மையில் ஏதேனும் குற்றம் அல்லது பொறுப்பு நிலைநாட்டப்படுகிறதா என்பது, சான்றுகளின் அடிப்படையில் தகுதிவாய்ந்த அதிகாரியே தீர்மானிக்க வேண்டியது; இம்மனுவில் அத்தகைய முடிவு எதுவும் கூறப்படவில்லை.",
        "telugu": "దరఖాస్తుదారు పేర్కొన్న పై వాస్తవాలు, సమర్థ అధికారి యొక్క ధృవీకరణ మరియు దర్యాప్తుకు లోబడి, ప్రథమ దృష్టిలో {acts} నిబంధనలను ఆకర్షిస్తున్నట్లు కనిపిస్తున్నాయి. వాస్తవానికి ఏదైనా నేరం లేదా బాధ్యత ఏర్పడుతుందా అనేది సాక్ష్యాధారాల ఆధారంగా సమర్థ అధికారి నిర్ణయించవలసిన విషయం; ఈ దరఖాస్తులో అటువంటి నిర్ణయం ఏదీ ప్రతిపాదించబడలేదు.",
        "kannada": "ಅರ್ಜಿದಾರರು ಪ್ರತಿಪಾದಿಸಿರುವ ಮೇಲಿನ ಸಂಗತಿಗಳು, ಸಕ್ಷಮ ಪ್ರಾಧಿಕಾರದ ಪರಿಶೀಲನೆ ಮತ್ತು ತನಿಖೆಗೆ ಒಳಪಟ್ಟು, ಪ್ರಥಮ ದೃಷ್ಟಿಯಲ್ಲಿ {acts} ಉಪಬಂಧಗಳನ್ನು ಆಕರ್ಷಿಸುವಂತೆ ಕಾಣುತ್ತವೆ. ವಾಸ್ತವವಾಗಿ ಯಾವುದೇ ಅಪರಾಧ ಅಥವಾ ಹೊಣೆಗಾರಿಕೆ ಸಾಬೀತಾಗುತ್ತದೆಯೇ ಎಂಬುದು ಸಾಕ್ಷ್ಯದ ಆಧಾರದ ಮೇಲೆ ಸಕ್ಷಮ ಪ್ರಾಧಿಕಾರ ನಿರ್ಧರಿಸಬೇಕಾದ ವಿಷಯ; ಈ ಅರ್ಜಿಯಲ್ಲಿ ಅಂತಹ ಯಾವುದೇ ತೀರ್ಮಾನವನ್ನು ಪ್ರತಿಪಾದಿಸಲಾಗಿಲ್ಲ.",
        "bengali": "আবেদনকারীর বক্তব্য অনুযায়ী উপরোক্ত ঘটনাগুলি, উপযুক্ত কর্তৃপক্ষের যাচাই ও তদন্ত সাপেক্ষে, প্রাথমিকভাবে {acts}-এর বিধানসমূহ আকর্ষণ করে বলে প্রতীয়মান হয়। প্রকৃতপক্ষে কোনো অপরাধ বা দায় প্রতিষ্ঠিত হয় কি না, তা সাক্ষ্যপ্রমাণের ভিত্তিতে উপযুক্ত কর্তৃপক্ষের নির্ধারণের বিষয়; এই আবেদনে এরূপ কোনো সিদ্ধান্ত দাবি করা হচ্ছে না।",
        "malayalam": "അപേക്ഷകൻ ബോധിപ്പിച്ച മേൽപ്പറഞ്ഞ വസ്തുതകൾ, യോഗ്യതയുള്ള അധികാരിയുടെ പരിശോധനയ്ക്കും അന്വേഷണത്തിനും വിധേയമായി, പ്രഥമദൃഷ്ട്യാ {acts} വ്യവസ്ഥകളെ ആകർഷിക്കുന്നതായി കാണപ്പെടുന്നു. യഥാർത്ഥത്തിൽ ഏതെങ്കിലും കുറ്റമോ ബാധ്യതയോ നിലനിൽക്കുന്നുണ്ടോ എന്നത് തെളിവുകളുടെ അടിസ്ഥാനത്തിൽ യോഗ്യതയുള്ള അധികാരി തീരുമാനിക്കേണ്ട കാര്യമാണ്; ഈ അപേക്ഷയിൽ അത്തരമൊരു നിഗമനവും അവകാശപ്പെടുന്നില്ല.",
        "marathi": "अर्जदाराने कथन केलेली वरील तथ्ये, सक्षम प्राधिकाऱ्याच्या पडताळणी व तपासाच्या अधीन राहून, प्रथमदर्शनी {acts} च्या तरतुदी आकर्षित करताना दिसतात. प्रत्यक्षात कोणताही गुन्हा अथवा दायित्व सिद्ध होते किंवा नाही, हे पुराव्याच्या आधारे सक्षम प्राधिकाऱ्याने ठरवायचे आहे; या अर्जात असा कोणताही निष्कर्ष मांडलेला नाही.",
        "gujarati": "અરજદારે જણાવેલ ઉપરોક્ત હકીકતો, સક્ષમ સત્તાધિકારીની ચકાસણી અને તપાસને આધીન રહીને, પ્રથમ દૃષ્ટિએ {acts} ની જોગવાઈઓ આકર્ષતી જણાય છે. વાસ્તવમાં કોઈ ગુનો કે જવાબદારી બને છે કે કેમ, તે પુરાવાના આધારે સક્ષમ સત્તાધિકારીએ નક્કી કરવાનું છે; આ અરજીમાં એવો કોઈ નિષ્કર્ષ રજૂ કરવામાં આવતો નથી.",
        "punjabi": "ਬਿਨੈਕਾਰ ਵੱਲੋਂ ਦੱਸੇ ਗਏ ਉਪਰੋਕਤ ਤੱਥ, ਸਮਰੱਥ ਅਧਿਕਾਰੀ ਦੀ ਪੜਤਾਲ ਅਤੇ ਜਾਂਚ ਦੇ ਅਧੀਨ, ਪਹਿਲੀ ਨਜ਼ਰੇ {acts} ਦੀਆਂ ਵਿਵਸਥਾਵਾਂ ਨੂੰ ਆਕਰਸ਼ਿਤ ਕਰਦੇ ਪ੍ਰਤੀਤ ਹੁੰਦੇ ਹਨ। ਅਸਲ ਵਿੱਚ ਕੋਈ ਜੁਰਮ ਜਾਂ ਜ਼ਿੰਮੇਵਾਰੀ ਬਣਦੀ ਹੈ ਜਾਂ ਨਹੀਂ, ਇਹ ਸਬੂਤਾਂ ਦੇ ਆਧਾਰ ਉੱਤੇ ਸਮਰੱਥ ਅਧਿਕਾਰੀ ਨੇ ਤੈਅ ਕਰਨਾ ਹੈ; ਇਸ ਬਿਨੈ-ਪੱਤਰ ਵਿੱਚ ਅਜਿਹਾ ਕੋਈ ਸਿੱਟਾ ਨਹੀਂ ਕੱਢਿਆ ਜਾ ਰਿਹਾ।",
        "odia": "ଆବେଦନକାରୀଙ୍କ ଦ୍ୱାରା କଥିତ ଉପରୋକ୍ତ ତଥ୍ୟଗୁଡ଼ିକ, ସକ୍ଷମ ପ୍ରାଧିକାରୀଙ୍କ ଯାଞ୍ଚ ଏବଂ ଅନୁସନ୍ଧାନ ସାପେକ୍ଷରେ, ପ୍ରଥମ ଦୃଷ୍ଟିରେ {acts}ର ବ୍ୟବସ୍ଥାଗୁଡ଼ିକୁ ଆକର୍ଷିତ କରୁଥିବା ପରି ଜଣାପଡ଼ୁଛି। ପ୍ରକୃତରେ କୌଣସି ଅପରାଧ କିମ୍ବା ଦାୟିତ୍ୱ ପ୍ରତିଷ୍ଠିତ ହେଉଛି କି ନାହିଁ, ତାହା ପ୍ରମାଣ ଆଧାରରେ ସକ୍ଷମ ପ୍ରାଧିକାରୀ ନିର୍ଣ୍ଣୟ କରିବେ; ଏହି ଆବେଦନରେ ସେପରି କୌଣସି ସିଦ୍ଧାନ୍ତ ଉପସ୍ଥାପିତ କରାଯାଉ ନାହିଁ।",
        "urdu": "درخواست گزار کے بیان کردہ مذکورہ بالا حقائق، مجاز اتھارٹی کی تصدیق اور تفتیش سے مشروط، بادی النظر میں {acts} کی دفعات کو اپنی جانب متوجہ کرتے معلوم ہوتے ہیں۔ درحقیقت کوئی جرم یا ذمہ داری بنتی ہے یا نہیں، اس کا تعین شواہد کی بنیاد پر مجاز اتھارٹی کو کرنا ہے؛ اس درخواست میں ایسا کوئی نتیجہ اخذ نہیں کیا جا رہا۔",
    },
    # Phase 4 "Draft Coverage Expansion": hedged structural statements for
    # the new Pleading category's Cause of Action/Jurisdiction/Limitation/
    # Valuation and Court Fee sections. Per the Phase 4 plan's "hedge, don't
    # compute" decision, none of these assert a specific day-count or rupee
    # figure -- a real limitation period or court-fee amount is state- and
    # statute-specific, and this engine does not compute either.
    "cause_of_action_hedged": {
        "hindi": "इस कार्यवाही का वाद कारण, उपरोक्त वर्णित तथ्यों के अनुसार, इस दस्तावेज़ में बताई गई परिस्थितियों से उत्पन्न हुआ।",
        "marathi": "या कार्यवाहीचे वाद कारण, वर नमूद केल्याप्रमाणे, या दस्तऐवजात नमूद केलेल्या वस्तुस्थितीवरून उद्भवले आहे.",
        "gujarati": "આ કાર્યવાહીનું વાદ કારણ, ઉપર જણાવ્યા મુજબ, આ દસ્તાવેજમાં દર્શાવેલ હકીકતો પરથી ઉદ્ભવ્યું છે.",
        "bengali": "এই কার্যধারার মামলার কারণ, উপরে বর্ণিত হিসাবে, এই দলিলে উল্লিখিত ঘটনাবলী থেকে উদ্ভূত হয়েছে।",
        "punjabi": "ਇਸ ਕਾਰਵਾਈ ਦਾ ਮੁਕੱਦਮੇ ਦਾ ਕਾਰਨ, ਜਿਵੇਂ ਉੱਪਰ ਦੱਸਿਆ ਗਿਆ ਹੈ, ਇਸ ਦਸਤਾਵੇਜ਼ ਵਿੱਚ ਦਰਸਾਏ ਤੱਥਾਂ ਤੋਂ ਪੈਦਾ ਹੋਇਆ ਹੈ।",
        "tamil": "இந்த நடவடிக்கைக்கான வழக்குக் காரணம், மேலே கூறியவாறு, இந்த ஆவணத்தில் குறிப்பிடப்பட்டுள்ள உண்மைகளிலிருந்து எழுந்துள்ளது.",
        "telugu": "ఈ ప్రొసీడింగ్ యొక్క దావా కారణం, పైన పేర్కొన్నట్లుగా, ఈ పత్రంలో తెలిపిన వాస్తవాల నుండి ఉద్భవించింది.",
        "kannada": "ಈ ವ್ಯವಹಾರದ ದಾವೆಯ ಕಾರಣ, ಮೇಲೆ ತಿಳಿಸಿದಂತೆ, ಈ ದಸ್ತಾವೇಜಿನಲ್ಲಿ ತಿಳಿಸಲಾದ ಸಂಗತಿಗಳಿಂದ ಉದ್ಭವಿಸಿದೆ.",
        "malayalam": "ഈ നടപടിയുടെ വ്യവഹാര കാരണം, മേൽപ്പറഞ്ഞ പ്രകാരം, ഈ രേഖയിൽ പ്രസ്താവിച്ച വസ്തുതകളിൽ നിന്ന് ഉടലെടുത്തതാണ്.",
        "odia": "ଏହି କାର୍ଯ୍ୟର ମାମଲା କାରଣ, ଉପରେ ବର୍ଣ୍ଣିତ ପରି, ଏହି ଦଲିଲରେ ଉଲ୍ଲେଖିତ ତଥ୍ୟରୁ ଉତ୍ପନ୍ନ ହୋଇଛି।",
        "urdu": "اس کارروائی کی وجہ دعویٰ، جیسا کہ اوپر بیان کیا گیا ہے، اس دستاویز میں درج حقائق سے پیدا ہوئی ہے۔",
    },
    "jurisdiction_hedged": {
        "hindi": "उपरोक्त वाद कारण एवं पक्षकारों को दृष्टिगत रखते हुए, इस मामले की सुनवाई एवं विचारण हेतु इस न्यायालय/मंच को अधिकारिता प्राप्त है।",
        "marathi": "वर नमूद वाद कारण व पक्षकार लक्षात घेता, या प्रकरणाची सुनावणी व चौकशी करण्याचा अधिकार या न्यायालयास/मंचास आहे.",
        "gujarati": "ઉપર જણાવેલ વાદ કારણ અને પક્ષકારોને ધ્યાનમાં રાખીને, આ બાબતની સુનાવણી અને ચકાસણી કરવાની અધિકારિતા આ કોર્ટ/મંચ ધરાવે છે.",
        "bengali": "উপরে উল্লিখিত মামলার কারণ ও পক্ষগণের প্রেক্ষিতে, এই বিষয়ে শুনানি ও বিচার করার এখতিয়ার এই আদালত/ফোরামের রয়েছে।",
        "punjabi": "ਉੱਪਰ ਦੱਸੇ ਮੁਕੱਦਮੇ ਦੇ ਕਾਰਨ ਅਤੇ ਧਿਰਾਂ ਨੂੰ ਧਿਆਨ ਵਿੱਚ ਰੱਖਦੇ ਹੋਏ, ਇਸ ਮਾਮਲੇ ਦੀ ਸੁਣਵਾਈ ਅਤੇ ਵਿਚਾਰ ਕਰਨ ਦਾ ਅਧਿਕਾਰ ਇਸ ਅਦਾਲਤ/ਮੰਚ ਕੋਲ ਹੈ।",
        "tamil": "மேலே கூறப்பட்ட வழக்குக் காரணம் மற்றும் தரப்பினரைக் கருத்தில் கொண்டு, இந்த விவகாரத்தை விசாரித்து தீர்ப்பளிக்க இந்த நீதிமன்றத்திற்கு/மன்றத்திற்கு அதிகார வரம்பு உள்ளது.",
        "telugu": "పైన పేర్కొన్న దావా కారణం మరియు పక్షాలను పరిగణనలోకి తీసుకుని, ఈ విషయాన్ని విచారించి తీర్పు చెప్పే అధికార పరిధి ఈ న్యాయస్థానం/వేదికకు ఉంది.",
        "kannada": "ಮೇಲೆ ತಿಳಿಸಿದ ದಾವೆಯ ಕಾರಣ ಮತ್ತು ಪಕ್ಷಗಳನ್ನು ಪರಿಗಣಿಸಿ, ಈ ವಿಷಯವನ್ನು ವಿಚಾರಣೆ ಮಾಡಲು ಮತ್ತು ತೀರ್ಮಾನಿಸಲು ಈ ನ್ಯಾಯಾಲಯ/ವೇದಿಕೆಗೆ ಅಧಿಕಾರ ವ್ಯಾಪ್ತಿ ಇದೆ.",
        "malayalam": "മേൽപ്പറഞ്ഞ വ്യവഹാര കാരണവും കക്ഷികളും കണക്കിലെടുത്ത്, ഈ വിഷയം വിചാരണ ചെയ്ത് തീർപ്പാക്കാൻ ഈ കോടതിക്ക്/ഫോറത്തിന് അധികാരപരിധി ഉണ്ട്.",
        "odia": "ଉପରେ ବର୍ଣ୍ଣିତ ମାମଲା କାରଣ ଏବଂ ପକ୍ଷଗଣଙ୍କୁ ଦୃଷ୍ଟିରେ ରଖି, ଏହି ମାମଲାର ଶୁଣାଣି ଏବଂ ବିଚାର କରିବାର ଅଧିକାର ଏହି ନ୍ୟାୟାଳୟ/ମଞ୍ଚର ଅଛି।",
        "urdu": "مذکورہ بالا وجہ دعویٰ اور فریقین کو مدِ نظر رکھتے ہوئے، اس معاملے کی سماعت اور فیصلہ کرنے کا دائرہ اختیار اس عدالت/فورم کو حاصل ہے۔",
    },
    "limitation_hedged": {
        "hindi": "यह कार्यवाही परिसीमा अधिनियम, 1963 एवं अन्य प्रासंगिक विधि के अंतर्गत निर्धारित परिसीमा अवधि के भीतर प्रस्तुत की जा रही है।",
        "marathi": "ही कार्यवाही परिसीमा अधिनियम, 1963 व इतर लागू कायद्यानुसार विहित परिसीमा कालावधीत दाखल करण्यात येत आहे.",
        "gujarati": "આ કાર્યવાહી પરિસીમા અધિનિયમ, 1963 અને અન્ય લાગુ કાયદા હેઠળ નિર્ધારિત પરિસીમા સમયગાળામાં દાખલ કરવામાં આવી રહી છે.",
        "bengali": "এই কার্যধারা পরিসীমা আইন, 1963 এবং অন্যান্য প্রযোজ্য আইনের অধীনে নির্ধারিত সময়সীমার মধ্যে দাখিল করা হচ্ছে।",
        "punjabi": "ਇਹ ਕਾਰਵਾਈ ਪਰਿਸੀਮਾ ਐਕਟ, 1963 ਅਤੇ ਹੋਰ ਲਾਗੂ ਕਾਨੂੰਨ ਅਧੀਨ ਨਿਰਧਾਰਤ ਸਮਾਂ-ਸੀਮਾ ਦੇ ਅੰਦਰ ਦਾਇਰ ਕੀਤੀ ਜਾ ਰਹੀ ਹੈ।",
        "tamil": "இந்த நடவடிக்கை வரம்புச் சட்டம், 1963 மற்றும் பிற பொருந்தும் சட்டத்தின் கீழ் நிர்ணயிக்கப்பட்ட காலக்கெடுவுக்குள் தாக்கல் செய்யப்படுகிறது.",
        "telugu": "ఈ ప్రొసీడింగ్ పరిమితి చట్టం, 1963 మరియు ఇతర వర్తించే చట్టం ప్రకారం నిర్దేశించిన పరిమితి కాలంలోనే దాఖలు చేయబడుతోంది.",
        "kannada": "ಈ ವ್ಯವಹಾರವನ್ನು ಮಿತಿ ಕಾಯ್ದೆ, 1963 ಮತ್ತು ಇತರ ಅನ್ವಯವಾಗುವ ಕಾನೂನಿನಡಿ ನಿಗದಿಪಡಿಸಿದ ಕಾಲಮಿತಿಯೊಳಗೆ ಸಲ್ಲಿಸಲಾಗುತ್ತಿದೆ.",
        "malayalam": "ഈ നടപടി പരിമിതി നിയമം, 1963 ഉം മറ്റ് ബാധകമായ നിയമവും അനുസരിച്ച് നിശ്ചയിച്ചിട്ടുള്ള കാലപരിധിക്കുള്ളിൽ ഫയൽ ചെയ്യുന്നു.",
        "odia": "ଏହି କାର୍ଯ୍ୟ ପରିସୀମା ଅଧିନିୟମ, 1963 ଏବଂ ଅନ୍ୟ ପ୍ରଯୁଜ୍ୟ ଆଇନ ଅନୁଯାୟୀ ନିର୍ଦ୍ଧାରିତ ସମୟସୀମା ମଧ୍ୟରେ ଦାଖଲ କରାଯାଉଛି।",
        "urdu": "یہ کارروائی میعاد ایکٹ، 1963 اور دیگر قابلِ اطلاق قانون کے تحت مقررہ میعاد کے اندر دائر کی جا رہی ہے۔",
    },
    "valuation_court_fee_hedged": {
        "hindi": "यह कार्यवाही न्यायालय शुल्क एवं अधिकारिता के प्रयोजन हेतु उपरोक्तानुसार मूल्यांकित है, तथा संबंधित न्यायालय शुल्क अधिनियम के अंतर्गत लागू न्यायालय शुल्क तदनुसार अदा/चस्पा किया गया है।",
        "marathi": "ही कार्यवाही न्यायालय शुल्क व अधिकारितेच्या प्रयोजनार्थ वर नमूद केल्याप्रमाणे मूल्यांकित आहे, व संबंधित न्यायालय शुल्क अधिनियमानुसार लागू न्यायालय शुल्क त्यानुसार भरलेले/चिकटवलेले आहे.",
        "gujarati": "આ કાર્યવાહી કોર્ટ ફી અને અધિકારિતાના હેતુ માટે ઉપર જણાવ્યા મુજબ મૂલ્યાંકિત છે, અને સંબંધિત કોર્ટ ફી અધિનિયમ હેઠળ લાગુ કોર્ટ ફી તે મુજબ ચૂકવવામાં/લગાવવામાં આવી છે.",
        "bengali": "এই কার্যধারা আদালত ফি এবং এখতিয়ারের উদ্দেশ্যে উপরে উল্লিখিত হিসাবে মূল্যায়িত, এবং প্রাসঙ্গিক আদালত ফি আইনের অধীনে প্রযোজ্য আদালত ফি সেই অনুযায়ী প্রদান/সংযুক্ত করা হয়েছে।",
        "punjabi": "ਇਹ ਕਾਰਵਾਈ ਅਦਾਲਤੀ ਫੀਸ ਅਤੇ ਅਧਿਕਾਰ ਖੇਤਰ ਦੇ ਉਦੇਸ਼ ਲਈ ਉੱਪਰ ਦੱਸੇ ਅਨੁਸਾਰ ਮੁੱਲਾਂਕਿਤ ਹੈ, ਅਤੇ ਸਬੰਧਤ ਅਦਾਲਤੀ ਫੀਸ ਐਕਟ ਅਧੀਨ ਲਾਗੂ ਅਦਾਲਤੀ ਫੀਸ ਉਸ ਅਨੁਸਾਰ ਅਦਾ/ਲਗਾਈ ਗਈ ਹੈ।",
        "tamil": "இந்த நடவடிக்கை நீதிமன்றக் கட்டணம் மற்றும் அதிகார வரம்பு நோக்கங்களுக்காக மேலே கூறியவாறு மதிப்பிடப்பட்டுள்ளது, மேலும் தொடர்புடைய நீதிமன்றக் கட்டணச் சட்டத்தின் கீழ் பொருந்தும் நீதிமன்றக் கட்டணம் அதற்கேற்ப செலுத்தப்பட்டு/ஒட்டப்பட்டுள்ளது.",
        "telugu": "ఈ ప్రొసీడింగ్ కోర్టు ఫీజు మరియు అధికార పరిధి ప్రయోజనాల కోసం పైన పేర్కొన్నట్లు మదింపు చేయబడింది, మరియు సంబంధిత కోర్టు ఫీజుల చట్టం ప్రకారం వర్తించే కోర్టు ఫీజు తదనుగుణంగా చెల్లించబడింది/అతికించబడింది.",
        "kannada": "ಈ ವ್ಯವಹಾರವನ್ನು ನ್ಯಾಯಾಲಯ ಶುಲ್ಕ ಮತ್ತು ಅಧಿಕಾರ ವ್ಯಾಪ್ತಿಯ ಉದ್ದೇಶಕ್ಕಾಗಿ ಮೇಲೆ ತಿಳಿಸಿದಂತೆ ಮೌಲ್ಯಮಾಪನ ಮಾಡಲಾಗಿದೆ, ಮತ್ತು ಸಂಬಂಧಿತ ನ್ಯಾಯಾಲಯ ಶುಲ್ಕ ಕಾಯ್ದೆಯಡಿ ಅನ್ವಯವಾಗುವ ನ್ಯಾಯಾಲಯ ಶುಲ್ಕವನ್ನು ಅದರಂತೆ ಪಾವತಿಸಲಾಗಿದೆ/ಅಂಟಿಸಲಾಗಿದೆ.",
        "malayalam": "ഈ നടപടി കോടതി ഫീസ്, അധികാരപരിധി എന്നിവയുടെ ആവശ്യത്തിനായി മേൽപ്പറഞ്ഞ പ്രകാരം മൂല്യനിർണ്ണയം ചെയ്തിരിക്കുന്നു, ബന്ധപ്പെട്ട കോടതി ഫീസ് നിയമപ്രകാരം ബാധകമായ കോടതി ഫീസ് അതനുസരിച്ച് അടച്ചിട്ടുണ്ട്/പതിച്ചിട്ടുണ്ട്.",
        "odia": "ଏହି କାର୍ଯ୍ୟ ନ୍ୟାୟାଳୟ ଶୁଳ୍କ ଏବଂ ଅଧିକାର କ୍ଷେତ୍ର ପ୍ରୟୋଜନ ପାଇଁ ଉପରେ ବର୍ଣ୍ଣିତ ପରି ମୂଲ୍ୟାଙ୍କିତ, ଏବଂ ସମ୍ବନ୍ଧିତ ନ୍ୟାୟାଳୟ ଶୁଳ୍କ ଅଧିନିୟମ ଅନୁଯାୟୀ ପ୍ରଯୁଜ୍ୟ ନ୍ୟାୟାଳୟ ଶୁଳ୍କ ତଦନୁସାରେ ପ୍ରଦାନ/ସଂଲଗ୍ନ କରାଯାଇଛି।",
        "urdu": "یہ کارروائی عدالتی فیس اور دائرہ اختیار کے مقصد کے لیے مذکورہ بالا کے مطابق تشخیص شدہ ہے، اور متعلقہ عدالتی فیس ایکٹ کے تحت قابلِ اطلاق عدالتی فیس اسی مطابق ادا/چسپاں کی گئی ہے۔",
    },
    # Phase 4 QA pass: `general_power_of_attorney`'s agent (`respondent_name`/
    # `respondent_address`) had nowhere to render in the Testamentary
    # builder's Recitals -- see `_deterministic_testamentary_sections`.
    "in_favour_of_label": {
        "hindi": "के पक्ष में",
        "marathi": "च्या बाजूने",
        "gujarati": "ની તરફેણમાં",
        "bengali": "এর পক্ষে",
        "punjabi": "ਦੇ ਹੱਕ ਵਿੱਚ",
        "tamil": "சாதகமாக",
        "telugu": "అనుకూలంగా",
        "kannada": "ಪರವಾಗಿ",
        "malayalam": "അനുകൂലമായി",
        "odia": "ପକ୍ଷରେ",
        "urdu": "کے حق میں",
    },
    "versus_label": {
        "hindi": "बनाम",
        "marathi": "विरुद्ध",
        "gujarati": "વિરુદ્ધ",
        "bengali": "বনাম",
        "punjabi": "ਬਨਾਮ",
        "tamil": "எதிராக",
        "telugu": "వర్సెస్",
        "kannada": "ವಿರುದ್ಧ",
        "malayalam": "വേഴ്സസ്",
        "odia": "ବନାମ",
        "urdu": "بنام",
    },
    "witness_attestation_text": {
        "hindi": "उपर्युक्त नामित निष्पादक द्वारा निम्नलिखित साक्षियों की उपस्थिति में हस्ताक्षरित एवं निष्पादित, जिन्होंने निष्पादक एवं एक-दूसरे की उपस्थिति में नीचे हस्ताक्षर किए हैं:",
        "marathi": "वर नामनिर्देशित निष्पादकाने खालील साक्षीदारांच्या उपस्थितीत स्वाक्षरी करून निष्पादित केले असून, त्यांनी निष्पादक व एकमेकांच्या उपस्थितीत खाली स्वाक्षरी केली आहे:",
        "gujarati": "ઉપર નામાંકિત નિષ્પાદક દ્વારા નીચેના સાક્ષીઓની હાજરીમાં સહી કરીને નિષ્પાદિત, જેમણે નિષ્પાદક અને એકબીજાની હાજરીમાં નીચે સહી કરી છે:",
        "bengali": "উপরে নামিত নির্বাহক কর্তৃক নিম্নলিখিত সাক্ষীদের উপস্থিতিতে স্বাক্ষরিত ও সম্পাদিত, যাঁরা নির্বাহক ও একে অপরের উপস্থিতিতে নিচে স্বাক্ষর করেছেন:",
        "punjabi": "ਉੱਪਰ ਨਾਮਿਤ ਨਿਸ਼ਪਾਦਕ ਵੱਲੋਂ ਹੇਠ ਲਿਖੇ ਗਵਾਹਾਂ ਦੀ ਮੌਜੂਦਗੀ ਵਿੱਚ ਦਸਤਖਤ ਕਰਕੇ ਨਿਸ਼ਪਾਦਿਤ, ਜਿਨ੍ਹਾਂ ਨੇ ਨਿਸ਼ਪਾਦਕ ਅਤੇ ਇੱਕ-ਦੂਜੇ ਦੀ ਮੌਜੂਦਗੀ ਵਿੱਚ ਹੇਠਾਂ ਦਸਤਖਤ ਕੀਤੇ ਹਨ:",
        "tamil": "மேலே பெயரிடப்பட்ட நிறைவேற்றுநரால் கீழே குறிப்பிடப்பட்ட சாட்சிகளின் முன்னிலையில் கையொப்பமிடப்பட்டு நிறைவேற்றப்பட்டது; அவர்கள் நிறைவேற்றுநர் மற்றும் ஒருவரையொருவர் முன்னிலையில் கீழே கையொப்பமிட்டுள்ளனர்:",
        "telugu": "పైన పేర్కొన్న నిర్వాహకుడు దిగువ పేర్కొన్న సాక్షుల సమక్షంలో సంతకం చేసి నిర్వహించారు; వారు నిర్వాహకుడు మరియు ఒకరినొకరు సమక్షంలో క్రింద సంతకం చేశారు:",
        "kannada": "ಮೇಲೆ ಹೆಸರಿಸಲಾದ ನಿರ್ವಾಹಕರು ಕೆಳಗಿನ ಸಾಕ್ಷಿಗಳ ಸಮ್ಮುಖದಲ್ಲಿ ಸಹಿ ಮಾಡಿ ನಿರ್ವಹಿಸಿದ್ದಾರೆ; ಅವರು ನಿರ್ವಾಹಕರ ಮತ್ತು ಪರಸ್ಪರರ ಸಮ್ಮುಖದಲ್ಲಿ ಕೆಳಗೆ ಸಹಿ ಮಾಡಿದ್ದಾರೆ:",
        "malayalam": "മേൽപ്പറഞ്ഞ നിർവ്വാഹകൻ താഴെ പറയുന്ന സാക്ഷികളുടെ സാന്നിധ്യത്തിൽ ഒപ്പുവെച്ച് നിർവ്വഹിച്ചു; അവർ നിർവ്വാഹകന്റെയും പരസ്പരവും സാന്നിധ്യത്തിൽ താഴെ ഒപ്പുവെച്ചിട്ടുണ്ട്:",
        "odia": "ଉପରେ ନାମିତ ନିର୍ବାହକଙ୍କ ଦ୍ୱାରା ନିମ୍ନଲିଖିତ ସାକ୍ଷୀମାନଙ୍କ ଉପସ୍ଥିତିରେ ହସ୍ତାକ୍ଷର କରି ନିଷ୍ପାଦିତ, ଯେଉଁମାନେ ନିର୍ବାହକ ଏବଂ ପରସ୍ପରଙ୍କ ଉପସ୍ଥିତିରେ ତଳେ ହସ୍ତାକ୍ଷର କରିଛନ୍ତି:",
        "urdu": "مذکورہ بالا نامزد نافذ کنندہ کی جانب سے درج ذیل گواہوں کی موجودگی میں دستخط کرکے نافذ کیا گیا، جنہوں نے نافذ کنندہ اور ایک دوسرے کی موجودگی میں نیچے دستخط کیے ہیں:",
    },
    "evidence_paragraph": {
        "hindi": "प्रार्थी के पास उपरोक्त कथन के समर्थन में निम्नलिखित सामग्री उपलब्ध है, जिसे आवश्यकता पड़ने पर प्रस्तुत करने के लिए प्रार्थी तत्पर है: {documents}।",
        "tamil": "மேற்கண்ட கூற்றுக்கு ஆதரவாக மனுதாரரிடம் பின்வரும் ஆவணங்கள் உள்ளன, தேவைப்படும் போது அவற்றை சமர்ப்பிக்க மனுதாரர் தயாராக உள்ளார்: {documents}.",
        "telugu": "పై విషయాలకు మద్దతుగా దరఖాస్తుదారు వద్ద ఈ క్రింది సామగ్రి ఉంది, అవసరమైనప్పుడు వాటిని సమర్పించడానికి దరఖాస్తుదారు సిద్ధంగా ఉన్నారు: {documents}.",
        "kannada": "ಮೇಲಿನ ಹೇಳಿಕೆಗೆ ಪೂರಕವಾಗಿ ಅರ್ಜಿದಾರರ ಬಳಿ ಈ ಕೆಳಗಿನ ಸಾಮಗ್ರಿ ಇದೆ, ಅಗತ್ಯವಿದ್ದಾಗ ಅದನ್ನು ಸಲ್ಲಿಸಲು ಅರ್ಜಿದಾರರು ಸಿದ್ಧರಿದ್ದಾರೆ: {documents}.",
        "bengali": "উপরোক্ত বক্তব্যের সমর্থনে আবেদনকারীর নিকট নিম্নলিখিত উপকরণ রয়েছে, প্রয়োজনে তা দাখিল করতে আবেদনকারী প্রস্তুত: {documents}।",
        "malayalam": "മേൽപ്പറഞ്ഞ പ്രസ്താവനയെ പിന്തുണയ്ക്കുന്ന താഴെപ്പറയുന്ന രേഖകൾ അപേക്ഷകന്റെ പക്കലുണ്ട്; ആവശ്യമുള്ളപ്പോൾ അവ ഹാജരാക്കാൻ അപേക്ഷകൻ സന്നദ്ധനാണ്: {documents}.",
        "marathi": "वरील कथनाच्या पुष्ट्यर्थ अर्जदाराकडे पुढील सामग्री उपलब्ध असून, आवश्यकता भासल्यास ती सादर करण्यास अर्जदार तयार आहे: {documents}.",
        "gujarati": "ઉપરોક્ત કથનના સમર્થનમાં અરજદાર પાસે નીચેની સામગ્રી ઉપલબ્ધ છે, જે જરૂર પડ્યે રજૂ કરવા અરજદાર તૈયાર છે: {documents}.",
        "punjabi": "ਉਪਰੋਕਤ ਬਿਆਨ ਦੀ ਪੁਸ਼ਟੀ ਲਈ ਬਿਨੈਕਾਰ ਕੋਲ ਹੇਠ ਲਿਖੀ ਸਮੱਗਰੀ ਮੌਜੂਦ ਹੈ, ਜਿਸਨੂੰ ਲੋੜ ਪੈਣ ਉੱਤੇ ਪੇਸ਼ ਕਰਨ ਲਈ ਬਿਨੈਕਾਰ ਤਿਆਰ ਹੈ: {documents}।",
        "odia": "ଉପରୋକ୍ତ କଥନର ସମର୍ଥନରେ ଆବେଦନକାରୀଙ୍କ ପାଖରେ ନିମ୍ନଲିଖିତ ସାମଗ୍ରୀ ଉପଲବ୍ଧ ଅଛି, ଆବଶ୍ୟକ ହେଲେ ତାହା ଉପସ୍ଥାପନ କରିବାକୁ ଆବେଦନକାରୀ ପ୍ରସ୍ତୁତ ଅଛନ୍ତି: {documents}।",
        "urdu": "مذکورہ بالا بیان کی تائید میں درخواست گزار کے پاس درج ذیل مواد موجود ہے، جسے ضرورت پڑنے پر پیش کرنے کے لیے درخواست گزار تیار ہے: {documents}۔",
    },
    "prayer_intro": {
        "hindi": "उपरोक्त परिस्थितियों में, प्रार्थी सादर प्रार्थना करता/करती है कि:",
        "tamil": "மேற்கண்ட சூழ்நிலைகளில், மனுதாரர் பின்வருமாறு தாழ்மையுடன் கோருகிறார்:",
        "telugu": "పైన పేర్కొన్న పరిస్థితులలో, దరఖాస్తుదారు ఈ క్రింది విధంగా సవినయంగా ప్రార్థిస్తున్నారు:",
        "kannada": "ಮೇಲಿನ ಸಂದರ್ಭಗಳಲ್ಲಿ, ಅರ್ಜಿದಾರರು ಈ ಕೆಳಗಿನಂತೆ ವಿನಮ್ರವಾಗಿ ಪ್ರಾರ್ಥಿಸುತ್ತಾರೆ:",
        "bengali": "উপরোক্ত পরিস্থিতিতে, আবেদনকারী সবিনয়ে প্রার্থনা করছেন যে:",
        "malayalam": "മേൽപ്പറഞ്ഞ സാഹചര്യങ്ങളിൽ, അപേക്ഷകൻ താഴെപ്പറയും വിധം വിനീതമായി അഭ്യർത്ഥിക്കുന്നു:",
        "marathi": "वरील परिस्थितीत, अर्जदार सविनय प्रार्थना करतो/करते की:",
        "gujarati": "ઉપરોક્ત સંજોગોમાં, અરજદાર સવિનય પ્રાર્થના કરે છે કે:",
        "punjabi": "ਉਪਰੋਕਤ ਹਾਲਾਤਾਂ ਵਿੱਚ, ਬਿਨੈਕਾਰ ਸਨਿਮਰ ਬੇਨਤੀ ਕਰਦਾ ਹੈ ਕਿ:",
        "odia": "ଉପରୋକ୍ତ ପରିସ୍ଥିତିରେ, ଆବେଦନକାରୀ ସବିନୟ ପ୍ରାର୍ଥନା କରୁଛନ୍ତି ଯେ:",
        "urdu": "مذکورہ بالا حالات میں، درخواست گزار ادب کے ساتھ استدعا کرتا/کرتی ہے کہ:",
    },
    "prayer_residual": {
        "hindi": "तथा मामले के तथ्यों एवं परिस्थितियों के अनुसार जो अन्य आदेश/कार्रवाई उचित एवं न्यायसंगत हो, वह भी की जाए।",
        "tamil": "மேலும், வழக்கின் உண்மைகள் மற்றும் சூழ்நிலைகளுக்கு ஏற்ப நியாயமான மற்றும் தகுந்த வேறு எந்த உத்தரவும் பிறப்பிக்கப்படுமாறு கோருகிறேன்.",
        "telugu": "అలాగే, కేసు యొక్క వాస్తవాలు మరియు పరిస్థితుల దృష్ట్యా న్యాయబద్ధమైన మరియు సముచితమైన ఇతర ఏ ఉత్తర్వునైనా జారీ చేయవలసిందిగా కోరుతున్నాను.",
        "kannada": "ಹಾಗೂ, ಪ್ರಕರಣದ ಸಂಗತಿಗಳು ಮತ್ತು ಸಂದರ್ಭಗಳಿಗೆ ಅನುಗುಣವಾಗಿ ನ್ಯಾಯೋಚಿತ ಮತ್ತು ಸೂಕ್ತವಾದ ಇತರ ಯಾವುದೇ ಆದೇಶವನ್ನೂ ಹೊರಡಿಸಬೇಕೆಂದು ಕೋರಲಾಗಿದೆ.",
        "bengali": "এবং মামলার ঘটনা ও পরিস্থিতি অনুযায়ী যে অন্য কোনো আদেশ ন্যায়সঙ্গত ও উপযুক্ত হয়, তাও প্রদান করা হোক।",
        "malayalam": "കൂടാതെ, കേസിന്റെ വസ്തുതകൾക്കും സാഹചര്യങ്ങൾക്കും അനുസൃതമായി ന്യായവും ഉചിതവുമായ മറ്റ് ഏത് ഉത്തരവും പുറപ്പെടുവിക്കണമെന്ന് അഭ്യർത്ഥിക്കുന്നു.",
        "marathi": "तसेच, प्रकरणाच्या तथ्यांनुसार व परिस्थितीनुसार जो अन्य आदेश योग्य व न्याय्य असेल, तोही देण्यात यावा.",
        "gujarati": "તથા, કેસની હકીકતો અને સંજોગો અનુસાર જે અન્ય આદેશ યોગ્ય અને ન્યાયસંગત હોય, તે પણ આપવામાં આવે.",
        "punjabi": "ਅਤੇ, ਮਾਮਲੇ ਦੇ ਤੱਥਾਂ ਅਤੇ ਹਾਲਾਤਾਂ ਅਨੁਸਾਰ ਜੋ ਹੋਰ ਹੁਕਮ ਉਚਿਤ ਅਤੇ ਨਿਆਂਸੰਗਤ ਹੋਵੇ, ਉਹ ਵੀ ਦਿੱਤਾ ਜਾਵੇ।",
        "odia": "ଏବଂ, ମାମଲାର ତଥ୍ୟ ଏବଂ ପରିସ୍ଥିତି ଅନୁସାରେ ଯେଉଁ ଅନ୍ୟ ଆଦେଶ ଉଚିତ ଏବଂ ନ୍ୟାୟସଙ୍ଗତ ହେବ, ତାହା ମଧ୍ୟ ଦିଆଯାଉ।",
        "urdu": "نیز، معاملے کے حقائق و حالات کے مطابق جو دیگر حکم مناسب اور منصفانہ ہو، وہ بھی صادر فرمایا جائے۔",
    },
    "acknowledgement_request": {
        "hindi": "प्रार्थी यह भी निवेदन करता/करती है कि इस आवेदन की पावती, उसकी प्राप्ति संख्या एवं दिनांक सहित, प्रार्थी को प्रदान की जाए।",
        "tamil": "இந்த மனுவின் ஒப்புகைச் சீட்டு, அதன் பெறுநர் எண் மற்றும் தேதியுடன், மனுதாரருக்கு வழங்கப்பட வேண்டும் என்றும் கோருகிறேன்.",
        "telugu": "ఈ దరఖాస్తు యొక్క రసీదును, దాని స్వీకరణ సంఖ్య మరియు తేదీతో సహా, దరఖాస్తుదారునికి అందించవలసిందిగా కూడా కోరుతున్నాను.",
        "kannada": "ಈ ಅರ್ಜಿಯ ಸ್ವೀಕೃತಿಯನ್ನು, ಅದರ ಸ್ವೀಕೃತಿ ಸಂಖ್ಯೆ ಮತ್ತು ದಿನಾಂಕ ಸಹಿತ, ಅರ್ಜಿದಾರರಿಗೆ ನೀಡಬೇಕೆಂದೂ ಕೋರಲಾಗಿದೆ.",
        "bengali": "আবেদনকারী আরও নিবেদন করছেন যে এই আবেদনের প্রাপ্তি স্বীকারপত্র, তার প্রাপ্তি সংখ্যা ও তারিখসহ, আবেদনকারীকে প্রদান করা হোক।",
        "malayalam": "ഈ അപേക്ഷയുടെ കൈപ്പറ്റ് രസീത്, അതിന്റെ രസീത് നമ്പറും തീയതിയും സഹിതം, അപേക്ഷകന് നൽകണമെന്നും അഭ്യർത്ഥിക്കുന്നു.",
        "marathi": "अर्जदार असेही विनंती करतो/करते की या अर्जाची पोहोच, तिच्या पावती क्रमांक व दिनांकासह, अर्जदारास देण्यात यावी.",
        "gujarati": "અરજદાર એવી પણ વિનંતી કરે છે કે આ અરજીની પહોંચ, તેના પહોંચ નંબર અને તારીખ સહિત, અરજદારને આપવામાં આવે.",
        "punjabi": "ਬਿਨੈਕਾਰ ਇਹ ਵੀ ਬੇਨਤੀ ਕਰਦਾ ਹੈ ਕਿ ਇਸ ਬਿਨੈ-ਪੱਤਰ ਦੀ ਰਸੀਦ, ਉਸਦੇ ਰਸੀਦ ਨੰਬਰ ਅਤੇ ਮਿਤੀ ਸਮੇਤ, ਬਿਨੈਕਾਰ ਨੂੰ ਦਿੱਤੀ ਜਾਵੇ।",
        "odia": "ଆବେଦନକାରୀ ଏହା ମଧ୍ୟ ନିବେଦନ କରୁଛନ୍ତି ଯେ ଏହି ଆବେଦନର ପ୍ରାପ୍ତି ସ୍ୱୀକୃତି, ଏହାର ପ୍ରାପ୍ତି ସଂଖ୍ୟା ଏବଂ ତାରିଖ ସହିତ, ଆବେଦନକାରୀଙ୍କୁ ପ୍ରଦାନ କରାଯାଉ।",
        "urdu": "درخواست گزار یہ بھی گزارش کرتا/کرتی ہے کہ اس درخواست کی رسید، اس کے رسید نمبر اور تاریخ کے ساتھ، درخواست گزار کو فراہم کی جائے۔",
    },
    "cooperation_undertaking": {
        "hindi": "प्रार्थी अन्वेषण/कार्यवाही में हर आवश्यक सहयोग देने तथा अपेक्षित होने पर उपस्थित होकर कथन अंकित कराने के लिए सदैव तत्पर है।",
        "tamil": "விசாரணை/நடவடிக்கைகளில் தேவையான அனைத்து ஒத்துழைப்பையும் வழங்கவும், கோரப்படும் போது நேரில் ஆஜராகி வாக்குமூலம் அளிக்கவும் மனுதாரர் எப்போதும் தயாராக உள்ளார்.",
        "telugu": "దర్యాప్తు/చర్యలలో అవసరమైన అన్ని విధాలా సహకరించడానికి మరియు కోరినప్పుడు హాజరై వాంగ్మూలం ఇవ్వడానికి దరఖాస్తుదారు ఎల్లప్పుడూ సిద్ధంగా ఉన్నారు.",
        "kannada": "ತನಿಖೆ/ಕ್ರಮಗಳಲ್ಲಿ ಅಗತ್ಯವಿರುವ ಎಲ್ಲ ಸಹಕಾರ ನೀಡಲು ಮತ್ತು ಕೋರಿದಾಗ ಹಾಜರಾಗಿ ಹೇಳಿಕೆ ದಾಖಲಿಸಲು ಅರ್ಜಿದಾರರು ಸದಾ ಸಿದ್ಧರಿದ್ದಾರೆ.",
        "bengali": "তদন্ত/কার্যক্রমে প্রয়োজনীয় সব ধরনের সহযোগিতা প্রদান করতে এবং প্রয়োজনে উপস্থিত হয়ে জবানবন্দি দিতে আবেদনকারী সর্বদা প্রস্তুত।",
        "malayalam": "അന്വേഷണത്തിലും നടപടികളിലും ആവശ്യമായ എല്ലാ സഹകരണവും നൽകാനും, ആവശ്യപ്പെടുമ്പോൾ ഹാജരായി മൊഴി നൽകാനും അപേക്ഷകൻ എപ്പോഴും സന്നദ്ധനാണ്.",
        "marathi": "तपासात/कार्यवाहीत आवश्यक ते सर्व सहकार्य देण्यास व मागणी केल्यास हजर राहून जबाब नोंदविण्यास अर्जदार सदैव तयार आहे.",
        "gujarati": "તપાસ/કાર્યવાહીમાં જરૂરી તમામ સહકાર આપવા તથા માંગણી થયે હાજર રહી નિવેદન નોંધાવવા અરજદાર હંમેશા તૈયાર છે.",
        "punjabi": "ਜਾਂਚ/ਕਾਰਵਾਈ ਵਿੱਚ ਲੋੜੀਂਦਾ ਹਰ ਸਹਿਯੋਗ ਦੇਣ ਅਤੇ ਲੋੜ ਪੈਣ ਉੱਤੇ ਹਾਜ਼ਰ ਹੋ ਕੇ ਬਿਆਨ ਦਰਜ ਕਰਵਾਉਣ ਲਈ ਬਿਨੈਕਾਰ ਹਮੇਸ਼ਾ ਤਿਆਰ ਹੈ।",
        "odia": "ଅନୁସନ୍ଧାନ/କାର୍ଯ୍ୟାନୁଷ୍ଠାନରେ ଆବଶ୍ୟକ ସମସ୍ତ ସହଯୋଗ ଦେବାକୁ ଏବଂ ଆବଶ୍ୟକ ହେଲେ ଉପସ୍ଥିତ ହୋଇ ବୟାନ ଦେବାକୁ ଆବେଦନକାରୀ ସର୍ବଦା ପ୍ରସ୍ତୁତ ଅଛନ୍ତି।",
        "urdu": "تفتیش/کارروائی میں ہر ضروری تعاون فراہم کرنے اور طلب کیے جانے پر حاضر ہو کر بیان قلمبند کرانے کے لیے درخواست گزار ہمہ وقت تیار ہے۔",
    },
    "no_consequence_stated": {
        "hindi": "उपरोक्त घटना के कारण प्रार्थी को असुविधा एवं मानसिक क्लेश हुआ है, तथा प्रार्थी इस विषय में सक्षम प्राधिकारी के हस्तक्षेप का अपेक्षी है।",
        "tamil": "மேற்கண்ட சம்பவத்தால் மனுதாரர் சிரமத்தையும் மனவேதனையையும் அனுபவித்துள்ளார், மேலும் இவ்விவகாரத்தில் தகுதிவாய்ந்த அதிகாரியின் தலையீட்டை எதிர்பார்க்கிறார்.",
        "telugu": "పై సంఘటన కారణంగా దరఖాస్తుదారు అసౌకర్యాన్ని మరియు మానసిక వేదనను అనుభవించారు, మరియు ఈ విషయంలో సమర్థ అధికారి జోక్యాన్ని ఆశిస్తున్నారు.",
        "kannada": "ಮೇಲಿನ ಘಟನೆಯಿಂದಾಗಿ ಅರ್ಜಿದಾರರು ಅನಾನುಕೂಲತೆ ಮತ್ತು ಮಾನಸಿಕ ಕ್ಲೇಶವನ್ನು ಅನುಭವಿಸಿದ್ದಾರೆ, ಮತ್ತು ಈ ವಿಷಯದಲ್ಲಿ ಸಕ್ಷಮ ಪ್ರಾಧಿಕಾರದ ಮಧ್ಯಪ್ರವೇಶವನ್ನು ನಿರೀಕ್ಷಿಸುತ್ತಾರೆ.",
        "bengali": "উপরোক্ত ঘটনার কারণে আবেদনকারী অসুবিধা ও মানসিক যন্ত্রণার সম্মুখীন হয়েছেন, এবং এ বিষয়ে উপযুক্ত কর্তৃপক্ষের হস্তক্ষেপ প্রত্যাশা করছেন।",
        "malayalam": "മേൽപ്പറഞ്ഞ സംഭവം കാരണം അപേക്ഷകന് അസൗകര്യവും മാനസിക വിഷമവും ഉണ്ടായിട്ടുണ്ട്; ഈ വിഷയത്തിൽ യോഗ്യതയുള്ള അധികാരിയുടെ ഇടപെടൽ അപേക്ഷകൻ പ്രതീക്ഷിക്കുന്നു.",
        "marathi": "वरील घटनेमुळे अर्जदारास गैरसोय व मानसिक त्रास सहन करावा लागला असून, या विषयी सक्षम प्राधिकाऱ्याच्या हस्तक्षेपाची अपेक्षा आहे.",
        "gujarati": "ઉપરોક્ત ઘટનાના કારણે અરજદારને અસુવિધા અને માનસિક ત્રાસ થયો છે, અને આ બાબતે સક્ષમ સત્તાધિકારીના હસ્તક્ષેપની અપેક્ષા છે.",
        "punjabi": "ਉਪਰੋਕਤ ਘਟਨਾ ਕਾਰਨ ਬਿਨੈਕਾਰ ਨੂੰ ਅਸੁਵਿਧਾ ਅਤੇ ਮਾਨਸਿਕ ਪ੍ਰੇਸ਼ਾਨੀ ਹੋਈ ਹੈ, ਅਤੇ ਇਸ ਸਬੰਧ ਵਿੱਚ ਸਮਰੱਥ ਅਧਿਕਾਰੀ ਦੇ ਦਖ਼ਲ ਦੀ ਉਮੀਦ ਹੈ।",
        "odia": "ଉପରୋକ୍ତ ଘଟଣା କାରଣରୁ ଆବେଦନକାରୀ ଅସୁବିଧା ଏବଂ ମାନସିକ ଯନ୍ତ୍ରଣା ଭୋଗିଛନ୍ତି, ଏବଂ ଏହି ବିଷୟରେ ସକ୍ଷମ ପ୍ରାଧିକାରୀଙ୍କ ହସ୍ତକ୍ଷେପ ଆଶା କରୁଛନ୍ତି।",
        "urdu": "مذکورہ بالا واقعے کے باعث درخواست گزار کو تکلیف اور ذہنی اذیت پہنچی ہے، اور اس ضمن میں مجاز اتھارٹی کی مداخلت متوقع ہے۔",
    },
    "verification_text": {
        "hindi": (
            "सत्यापित किया जाता है कि उपरोक्त शपथपत्र की विषय-वस्तु मेरी जानकारी और विश्वास के अनुसार "
            "सत्य एवं सही है, तथा इसमें कोई तथ्य छिपाया नहीं गया है।"
        ),
        "tamil": (
            "மேற்கூறிய சத்தியக்கடதாசியின் உள்ளடக்கம் எனது அறிவு மற்றும் நம்பிக்கையின்படி உண்மையானது "
            "மற்றும் சரியானது என்றும், இதில் எந்தவொரு தகவலும் மறைக்கப்படவில்லை என்றும் உறுதிப்படுத்துகிறேன்."
        ),
        "telugu": (
            "పైన పేర్కొన్న అఫిడవిట్ యొక్క విషయం నా జ్ఞానం మరియు నమ్మకం మేరకు నిజమైనది మరియు "
            "సరైనదని, మరియు ఇందులో ఏ విషయమూ దాచబడలేదని ధృవీకరించడమైనది."
        ),
        "kannada": (
            "ಮೇಲಿನ ಪ್ರಮಾಣಪತ್ರದ ವಿಷಯವು ನನ್ನ ಅರಿವು ಮತ್ತು ನಂಬಿಕೆಯ ಪ್ರಕಾರ ನಿಜ ಮತ್ತು ಸರಿಯಾಗಿದೆ ಎಂದು "
            "ಮತ್ತು ಇದರಲ್ಲಿ ಯಾವುದೇ ಸಂಗತಿಯನ್ನು ಮರೆಮಾಚಲಾಗಿಲ್ಲ ಎಂದು ಪರಿಶೀಲಿಸಲಾಗಿದೆ."
        ),
        "bengali": (
            "যাচাই করা হলো যে উপরোক্ত হলফনামার বিষয়বস্তু আমার জ্ঞান ও বিশ্বাস অনুযায়ী সত্য ও সঠিক, "
            "এবং এতে কোনো তথ্য গোপন করা হয়নি।"
        ),
        "malayalam": "മേൽപ്പറഞ്ഞ സത്യപ്രസ്താവനയിലെ ഉള്ളടക്കം എന്റെ അറിവിലും വിശ്വാസത്തിലും സത്യവും ശരിയുമാണെന്നും, ഇതിൽ ഒന്നും മറച്ചുവെച്ചിട്ടില്ലെന്നും സാക്ഷ്യപ്പെടുത്തുന്നു.",
        "marathi": "वरील प्रतिज्ञापत्राची सामग्री माझ्या माहिती व विश्वासाप्रमाणे सत्य व बरोबर आहे आणि यात कोणतीही गोष्ट लपवलेली नाही, असे पडताळण्यात येते.",
        "gujarati": "પુષ્ટિ કરવામાં આવે છે કે ઉપરોક્ત સોગંદનામાની સામગ્રી મારી જાણકારી અને માન્યતા મુજબ સાચી અને સાચી છે, અને તેમાં કંઈપણ છુપાવવામાં આવ્યું નથી.",
        "punjabi": "ਤਸਦੀਕ ਕੀਤੀ ਜਾਂਦੀ ਹੈ ਕਿ ਉਪਰੋਕਤ ਹਲਫ਼ਨਾਮੇ ਦੀ ਸਮੱਗਰੀ ਮੇਰੀ ਜਾਣਕਾਰੀ ਅਤੇ ਵਿਸ਼ਵਾਸ ਅਨੁਸਾਰ ਸੱਚ ਅਤੇ ਸਹੀ ਹੈ, ਅਤੇ ਇਸ ਵਿੱਚ ਕੁਝ ਵੀ ਲੁਕਾਇਆ ਨਹੀਂ ਗਿਆ।",
        "odia": "ଯାଞ୍ଚ କରାଯାଉଛି ଯେ ଉପରୋକ୍ତ ଶପଥପତ୍ରର ବିଷୟବସ୍ତୁ ମୋର ଜ୍ଞାନ ଏବଂ ବିଶ୍ୱାସ ଅନୁସାରେ ସତ୍ୟ ଏବଂ ସଠିକ୍, ଏବଂ ଏଥିରେ କୌଣସି ବିଷୟ ଲୁଚାଯାଇ ନାହିଁ।",
        "urdu": "تصدیق کی جاتی ہے کہ مذکورہ بالا حلف نامے کا مواد میری معلومات اور یقین کے مطابق درست اور صحیح ہے، اور اس میں کچھ بھی چھپایا نہیں گیا۔",
    },
    "complaint_verification_text": {
        "hinglish": "Yeh satyapit kiya jata hai ki is complaint/application ki samagri meri jankari aur vishwas ke anusaar satya aur sahi hai, aur koi mahatvapurn tathya chhipaya nahi gaya hai.",
        "hindi": "सत्यापित किया जाता है कि उपरोक्त शिकायत/आवेदन की विषय-वस्तु मेरी जानकारी और विश्वास के अनुसार सत्य एवं सही है, तथा इसमें कोई महत्वपूर्ण तथ्य छिपाया नहीं गया है।",
        "tamil": "இந்த புகார்/விண்ணப்பத்தின் உள்ளடக்கம் எனது அறிவுக்கும் நம்பிக்கைக்கும் எட்டியவரை உண்மையும் சரியானதும் ஆகும் என்றும், எந்த முக்கிய உண்மையும் மறைக்கப்படவில்லை என்றும் உறுதிப்படுத்துகிறேன்.",
        "telugu": "ఈ ఫిర్యాదు/దరఖాస్తులోని విషయాలు నా జ్ఞానం మరియు నమ్మకం మేరకు నిజమైనవి మరియు సరైనవని, ఏ ముఖ్యమైన విషయమూ దాచబడలేదని ధృవీకరిస్తున్నాను.",
        "kannada": "ಈ ದೂರು/ಅರ್ಜಿಯ ವಿಷಯಗಳು ನನ್ನ ತಿಳುವಳಿಕೆ ಮತ್ತು ನಂಬಿಕೆಯ ಮಟ್ಟಿಗೆ ಸತ್ಯ ಮತ್ತು ಸರಿಯಾಗಿವೆ ಹಾಗೂ ಯಾವುದೇ ಪ್ರಮುಖ ಸಂಗತಿಯನ್ನು ಮರೆಮಾಚಿಲ್ಲ ಎಂದು ಪರಿಶೀಲಿಸುತ್ತೇನೆ.",
        "bengali": "এই অভিযোগ/আবেদনের বিষয়বস্তু আমার জ্ঞান ও বিশ্বাস অনুযায়ী সত্য ও সঠিক এবং কোনো গুরুত্বপূর্ণ তথ্য গোপন করা হয়নি বলে যাচাই করছি।",
        "malayalam": "ഈ പരാതി/അപേക്ഷയിലെ ഉള്ളടക്കം എന്റെ അറിവിലും വിശ്വാസത്തിലും സത്യവും ശരിയുമാണെന്നും പ്രധാനപ്പെട്ട ഒരു വസ്തുതയും മറച്ചുവെച്ചിട്ടില്ലെന്നും സാക്ഷ്യപ്പെടുത്തുന്നു.",
        "marathi": "वरील तक्रार/अर्जातील मजकूर माझ्या माहिती व विश्वासाप्रमाणे सत्य व बरोबर आहे आणि कोणतीही महत्त्वाची बाब लपवलेली नाही, असे मी सत्यापित करतो/करते.",
        "gujarati": "આ ફરિયાદ/અરજીની સામગ્રી મારી જાણકારી અને માન્યતા મુજબ સાચી અને યોગ્ય છે તથા કોઈ મહત્વપૂર્ણ હકીકત છુપાવવામાં આવી નથી તેવું હું ચકાસું છું.",
        "punjabi": "ਇਸ ਸ਼ਿਕਾਇਤ/ਅਰਜ਼ੀ ਦੀ ਸਮੱਗਰੀ ਮੇਰੀ ਜਾਣਕਾਰੀ ਅਤੇ ਵਿਸ਼ਵਾਸ ਅਨੁਸਾਰ ਸੱਚੀ ਅਤੇ ਸਹੀ ਹੈ ਅਤੇ ਕੋਈ ਮਹੱਤਵਪੂਰਨ ਤੱਥ ਨਹੀਂ ਲੁਕਾਇਆ ਗਿਆ, ਇਸ ਦੀ ਤਸਦੀਕ ਕਰਦਾ/ਕਰਦੀ ਹਾਂ।",
        "odia": "ଏହି ଅଭିଯୋଗ/ଆବେଦନର ବିଷୟବସ୍ତୁ ମୋର ଜ୍ଞାନ ଓ ବିଶ୍ୱାସ ଅନୁଯାୟୀ ସତ୍ୟ ଓ ସଠିକ୍ ଏବଂ କୌଣସି ଗୁରୁତ୍ୱପୂର୍ଣ୍ଣ ତଥ୍ୟ ଲୁଚାଯାଇ ନାହିଁ ବୋଲି ମୁଁ ଯାଞ୍ଚ କରୁଛି।",
        "urdu": "تصدیق کی جاتی ہے کہ اس شکایت/درخواست کا متن میری معلومات اور یقین کے مطابق درست اور صحیح ہے اور کوئی اہم حقیقت نہیں چھپائی گئی۔",
    },
}


def phrase(key: str, language: str, default: str, **kwargs: str) -> str:
    """The localized boilerplate/label text for `key` in `language`, with any
    `{placeholder}` in the chosen template filled from `kwargs`.

    `default` is the original English wording (passed in by the caller,
    which already has it inline as the pre-Part-53 literal) -- used whenever
    `language` isn't covered for that `key` (english/hinglish, or any
    language outside the fixed set above). Never raises, never returns a
    blank string.
    """
    from app.drafting.public_localization import localized_public

    template = localized_public(
        "phrase:" + key, language, _PHRASES.get(key, {}).get(language, default)
    )
    return template.format(**kwargs) if kwargs else template


# Per-template addressee lines used by the Complaint/Affidavit/Application
# deterministic builders (`template.authority_label` in `engine.py`) --
# Notice-category templates compute their own "To" from the respondent's own
# name/address instead, so their `authority_label` is never rendered and
# isn't included here.
_AUTHORITY_LABEL_TRANSLATIONS: dict[str, dict[str, str]] = {
    "civil_plaint": {
        "hindi": "सिविल न्यायाधीश (कनिष्ठ प्रभाग) के न्यायालय में,",
        "marathi": "दिवाणी न्यायाधीश (कनिष्ठ स्तर) यांच्या न्यायालयात,",
        "gujarati": "સિવિલ જજ (જુનિયર ડિવિઝન) ની કોર્ટમાં,",
        "bengali": "সিভিল জজ (জুনিয়র ডিভিশন)-এর আদালতে,",
        "punjabi": "ਸਿਵਲ ਜੱਜ (ਜੂਨੀਅਰ ਡਿਵੀਜ਼ਨ) ਦੀ ਅਦਾਲਤ ਵਿੱਚ,",
        "tamil": "சிவில் நீதிபதி (ஜூனியர் டிவிஷன்) நீதிமன்றத்தில்,",
        "telugu": "సివిల్ జడ్జి (జూనియర్ డివిజన్) న్యాయస్థానంలో,",
        "kannada": "ಸಿವಿಲ್ ನ್ಯಾಯಾಧೀಶರ (ಕಿರಿಯ ವಿಭಾಗ) ನ್ಯಾಯಾಲಯದಲ್ಲಿ,",
        "malayalam": "സിവിൽ ജഡ്ജിയുടെ (ജൂനിയർ ഡിവിഷൻ) കോടതിയിൽ,",
        "odia": "ସିଭିଲ ଜଜ (କନିଷ୍ଠ ବିଭାଗ) ଙ୍କ ନ୍ୟାୟାଳୟରେ,",
        "urdu": "سول جج (جونیئر ڈویژن) کی عدالت میں،",
    },
    "bail_application": {
        "hindi": "सत्र न्यायाधीश के न्यायालय में,",
        "marathi": "सत्र न्यायाधीश यांच्या न्यायालयात,",
        "gujarati": "સેશન્સ જજની કોર્ટમાં,",
        "bengali": "দায়রা জজের আদালতে,",
        "punjabi": "ਸੈਸ਼ਨ ਜੱਜ ਦੀ ਅਦਾਲਤ ਵਿੱਚ,",
        "tamil": "செஷன்ஸ் நீதிபதி நீதிமன்றத்தில்,",
        "telugu": "సెషన్స్ జడ్జి న్యాయస్థానంలో,",
        "kannada": "ಸೆಷನ್ಸ್ ನ್ಯಾಯಾಧೀಶರ ನ್ಯಾಯಾಲಯದಲ್ಲಿ,",
        "malayalam": "സെഷൻസ് ജഡ്ജിയുടെ കോടതിയിൽ,",
        "odia": "ସେସନ୍ସ ଜଜଙ୍କ ନ୍ୟାୟାଳୟରେ,",
        "urdu": "سیشن جج کی عدالت میں،",
    },
    # Phase 4 Batch 2.
    "civil_appeal": {
        "hindi": "जिला न्यायाधीश के न्यायालय में,",
        "marathi": "जिल्हा न्यायाधीश यांच्या न्यायालयात,",
        "gujarati": "જિલ્લા ન્યાયાધીશની કોર્ટમાં,",
        "bengali": "জেলা জজের আদালতে,",
        "punjabi": "ਜ਼ਿਲ੍ਹਾ ਜੱਜ ਦੀ ਅਦਾਲਤ ਵਿੱਚ,",
        "tamil": "மாவட்ட நீதிபதி நீதிமன்றத்தில்,",
        "telugu": "జిల్లా న్యాయమూర్తి న్యాయస్థానంలో,",
        "kannada": "ಜಿಲ್ಲಾ ನ್ಯಾಯಾಧೀಶರ ನ್ಯಾಯಾಲಯದಲ್ಲಿ,",
        "malayalam": "ജില്ലാ ജഡ്ജിയുടെ കോടതിയിൽ,",
        "odia": "ଜିଲ୍ଲା ଜଜଙ୍କ ନ୍ୟାୟାଳୟରେ,",
        "urdu": "ضلع جج کی عدالت میں،",
    },
    "discharge_application": {
        "hindi": "मुख्य न्यायिक मजिस्ट्रेट के न्यायालय में,",
        "marathi": "मुख्य न्यायदंडाधिकारी यांच्या न्यायालयात,",
        "gujarati": "મુખ્ય ન્યાયિક મેજિસ્ટ્રેટની કોર્ટમાં,",
        "bengali": "প্রধান বিচার বিভাগীয় ম্যাজিস্ট্রেটের আদালতে,",
        "punjabi": "ਮੁੱਖ ਨਿਆਂਇਕ ਮੈਜਿਸਟਰੇਟ ਦੀ ਅਦਾਲਤ ਵਿੱਚ,",
        "tamil": "தலைமை நீதித்துறை மாஜிஸ்திரேட் நீதிமன்றத்தில்,",
        "telugu": "ముఖ్య న్యాయ మేజిస్ట్రేట్ న్యాయస్థానంలో,",
        "kannada": "ಮುಖ್ಯ ನ್ಯಾಯಿಕ ಮ್ಯಾಜಿಸ್ಟ್ರೇಟ್ ನ್ಯಾಯಾಲಯದಲ್ಲಿ,",
        "malayalam": "ചീഫ് ജുഡീഷ്യൽ മജിസ്ട്രേറ്റിന്റെ കോടതിയിൽ,",
        "odia": "ମୁଖ୍ୟ ବିଚାରିକ ମ୍ୟାଜିଷ୍ଟ୍ରେଟଙ୍କ ନ୍ୟାୟାଳୟରେ,",
        "urdu": "چیف جوڈیشل مجسٹریٹ کی عدالت میں،",
    },
    "private_complaint": {
        "hindi": "मुख्य न्यायिक मजिस्ट्रेट,",
        "marathi": "मुख्य न्यायदंडाधिकारी,",
        "gujarati": "મુખ્ય ન્યાયિક મેજિસ્ટ્રેટ,",
        "bengali": "প্রধান বিচার বিভাগীয় ম্যাজিস্ট্রেট,",
        "punjabi": "ਮੁੱਖ ਨਿਆਂਇਕ ਮੈਜਿਸਟਰੇਟ,",
        "tamil": "தலைமை நீதித்துறை மாஜிஸ்திரேட்,",
        "telugu": "ముఖ్య న్యాయ మేజిస్ట్రేట్,",
        "kannada": "ಮುಖ್ಯ ನ್ಯಾಯಿಕ ಮ್ಯಾಜಿಸ್ಟ್ರೇಟ್,",
        "malayalam": "ചീഫ് ജുഡീഷ്യൽ മജിസ്ട്രേറ്റ്,",
        "odia": "ମୁଖ୍ୟ ବିଚାରିକ ମ୍ୟାଜିଷ୍ଟ୍ରେଟ,",
        "urdu": "چیف جوڈیشل مجسٹریٹ،",
    },
    "fir_application": {
        "hindi": "पुलिस अधीक्षक,",
        "marathi": "पोलीस अधीक्षक,",
        "gujarati": "પોલીસ અધિક્ષક,",
        "bengali": "পুলিশ সুপার,",
        "punjabi": "ਪੁਲਿਸ ਸੁਪਰਡੈਂਟ,",
        "tamil": "காவல் கண்காணிப்பாளர்,",
        "telugu": "పోలీసు సూపరింటెండెంట్,",
        "kannada": "ಪೊಲೀಸ್ ವರಿಷ್ಠಾಧಿಕಾರಿ,",
        "malayalam": "പോലീസ് സൂപ്രണ്ട്,",
        "odia": "ପୋଲିସ ଅଧୀକ୍ଷକ,",
        "urdu": "پولیس سپرنٹنڈنٹ،",
    },
    "divorce_petition": {
        "hindi": "प्रधान न्यायाधीश, पारिवारिक न्यायालय में,",
        "marathi": "प्रमुख न्यायाधीश, कौटुंबिक न्यायालयात,",
        "gujarati": "મુખ્ય ન્યાયાધીશ, કૌટુંબિક અદાલતમાં,",
        "bengali": "প্রধান বিচারক, পারিবারিক আদালতে,",
        "punjabi": "ਪ੍ਰਧਾਨ ਜੱਜ, ਪਰਿਵਾਰਕ ਅਦਾਲਤ ਵਿੱਚ,",
        "tamil": "முதன்மை நீதிபதி, குடும்ப நீதிமன்றத்தில்,",
        "telugu": "ప్రధాన న్యాయమూర్తి, కుటుంబ న్యాయస్థానంలో,",
        "kannada": "ಪ್ರಧಾನ ನ್ಯಾಯಾಧೀಶರು, ಕುಟುಂಬ ನ್ಯಾಯಾಲಯದಲ್ಲಿ,",
        "malayalam": "പ്രിൻസിപ്പൽ ജഡ്ജി, കുടുംബ കോടതിയിൽ,",
        "odia": "ପ୍ରଧାନ ବିଚାରପତି, ପାରିବାରିକ ନ୍ୟାୟାଳୟରେ,",
        "urdu": "پرنسپل جج، فیملی کورٹ میں،",
    },
    "writ_petition": {
        "hindi": "उच्च न्यायालय (रिट क्षेत्राधिकार) में,",
        "marathi": "उच्च न्यायालय (रिट अधिकारक्षेत्र) मध्ये,",
        "gujarati": "હાઈકોર્ટ (રિટ અધિકારક્ષેત્ર) માં,",
        "bengali": "হাইকোর্টে (রিট এখতিয়ার),",
        "punjabi": "ਹਾਈ ਕੋਰਟ (ਰਿੱਟ ਅਧਿਕਾਰ ਖੇਤਰ) ਵਿੱਚ,",
        "tamil": "உயர் நீதிமன்றத்தில் (ரிட் அதிகார வரம்பு),",
        "telugu": "హైకోర్టులో (రిట్ అధికార పరిధి),",
        "kannada": "ಹೈಕೋರ್ಟ್‌ನಲ್ಲಿ (ರಿಟ್ ಅಧಿಕಾರ ವ್ಯಾಪ್ತಿ),",
        "malayalam": "ഹൈക്കോടതിയിൽ (റിട്ട് അധികാരപരിധി),",
        "odia": "ହାଇକୋର୍ଟରେ (ରିଟ୍ ଅଧିକାର କ୍ଷେତ୍ର),",
        "urdu": "ہائی کورٹ (رٹ کا دائرہ اختیار) میں،",
    },
    "departmental_representation": {
        "hindi": "विभागाध्यक्ष,",
        "marathi": "विभागप्रमुख,",
        "gujarati": "વિભાગના વડા,",
        "bengali": "বিভাগীয় প্রধান,",
        "punjabi": "ਵਿਭਾਗ ਦੇ ਮੁਖੀ,",
        "tamil": "துறைத் தலைவர்,",
        "telugu": "విభాగాధిపతి,",
        "kannada": "ಇಲಾಖಾ ಮುಖ್ಯಸ್ಥರು,",
        "malayalam": "വകുപ്പ് മേധാവി,",
        "odia": "ବିଭାଗ ମୁଖ୍ୟ,",
        "urdu": "محکمہ کا سربراہ،",
    },
    "consumer_appeal": {
        "hindi": "राज्य उपभोक्ता विवाद प्रतितोष आयोग में,",
        "marathi": "राज्य ग्राहक तक्रार निवारण आयोगात,",
        "gujarati": "રાજ્ય ગ્રાહક વિવાદ નિવારણ આયોગમાં,",
        "bengali": "রাজ্য ভোক্তা বিরোধ নিষ্পত্তি কমিশনে,",
        "punjabi": "ਰਾਜ ਖਪਤਕਾਰ ਝਗੜਾ ਨਿਵਾਰਣ ਕਮਿਸ਼ਨ ਵਿੱਚ,",
        "tamil": "மாநில நுகர்வோர் தகராறு தீர்வு ஆணையத்தில்,",
        "telugu": "రాష్ట్ర వినియోగదారుల వివాదాల పరిష్కార కమిషన్‌లో,",
        "kannada": "ರಾಜ್ಯ ಗ್ರಾಹಕ ವಿವಾದ ಪರಿಹಾರ ಆಯೋಗದಲ್ಲಿ,",
        "malayalam": "സംസ്ഥാന ഉപഭോക്തൃ തർക്ക പരിഹാര കമ്മീഷനിൽ,",
        "odia": "ରାଜ୍ୟ ଗ୍ରାହକ ବିବାଦ ନିବାରଣ ଆୟୋଗରେ,",
        "urdu": "ریاستی صارف تنازعات کے ازالے کے کمیشن میں،",
    },
    "intermediary_grievance_complaint": {
        "hindi": "शिकायत अधिकारी,",
        "marathi": "तक्रार अधिकारी,",
        "gujarati": "ફરિયાદ અધિકારી,",
        "bengali": "অভিযোগ কর্মকর্তা,",
        "punjabi": "ਸ਼ਿਕਾਇਤ ਅਧਿਕਾਰੀ,",
        "tamil": "குறை தீர்ப்பு அதிகாரி,",
        "telugu": "ఫిర్యాదుల అధికారి,",
        "kannada": "ಕುಂದುಕೊರತೆ ಅಧಿಕಾರಿ,",
        "malayalam": "പരാതി പരിഹാര ഉദ്യോഗസ്ഥൻ,",
        "odia": "ଅଭିଯୋଗ ଅଧିକାରୀ,",
        "urdu": "شکایت افسر،",
    },
    "data_privacy_complaint": {
        "hindi": "शिकायत अधिकारी / डेटा संरक्षण अधिकारी,",
        "marathi": "तक्रार अधिकारी / डेटा संरक्षण अधिकारी,",
        "gujarati": "ફરિયાદ અધિકારી / ડેટા સંરક્ષણ અધિકારી,",
        "bengali": "অভিযোগ কর্মকর্তা / ডেটা সুরক্ষা কর্মকর্তা,",
        "punjabi": "ਸ਼ਿਕਾਇਤ ਅਧਿਕਾਰੀ / ਡਾਟਾ ਸੁਰੱਖਿਆ ਅਧਿਕਾਰੀ,",
        "tamil": "குறை தீர்ப்பு அதிகாரி / தரவு பாதுகாப்பு அதிகாரி,",
        "telugu": "ఫిర్యాదుల అధికారి / డేటా రక్షణ అధికారి,",
        "kannada": "ಕುಂದುಕೊರತೆ ಅಧಿಕಾರಿ / ದತ್ತಾಂಶ ಸಂರಕ್ಷಣಾ ಅಧಿಕಾರಿ,",
        "malayalam": "പരാതി പരിഹാര ഉദ്യോഗസ്ഥൻ / ഡാറ്റ സംരക്ഷണ ഉദ്യോഗസ്ഥൻ,",
        "odia": "ଅଭିଯୋଗ ଅଧିକାରୀ / ତଥ୍ୟ ସୁରକ୍ଷା ଅଧିକାରୀ,",
        "urdu": "شکایت افسر / ڈیٹا پروٹیکشن افسر،",
    },
    "affidavit": {
        "hindi": "नोटरी पब्लिक / सक्षम प्राधिकारी के समक्ष,",
        "tamil": "நோட்டரி பப்ளிக் / தகுதியுள்ள அதிகாரி முன்,",
        "telugu": "నోటరీ పబ్లిక్ / సమర్థ అధికారి ముందు,",
        "kannada": "ನೋಟರಿ ಪಬ್ಲಿಕ್ / ಸಮರ್ಥ ಪ್ರಾಧಿಕಾರದ ಮುಂದೆ,",
        "bengali": "নোটারি পাবলিক / সক্ষম কর্তৃপক্ষের সমীপে,",
        "malayalam": "നോട്ടറി പബ്ലിക് / യോഗ്യതയുള്ള അധികാരിയുടെ മുമ്പാകെ,",
        "marathi": "नोटरी पब्लिक / सक्षम प्राधिकरणासमोर,",
        "gujarati": "નોટરી પબ્લિક / સક્ષમ સત્તાધિકારી સમક્ષ,",
        "punjabi": "ਨੋਟਰੀ ਪਬਲਿਕ / ਸਮਰੱਥ ਅਥਾਰਟੀ ਸਾਹਮਣੇ,",
        "odia": "ନୋଟାରୀ ପବ୍ଲିକ / ସକ୍ଷମ କର୍ତ୍ତୃପକ୍ଷଙ୍କ ସମ୍ମୁଖରେ,",
        "urdu": "نوٹری پبلک / مجاز اتھارٹی کے سامنے،",
    },
    "consumer_complaint": {
        "hindi": "जिला उपभोक्ता विवाद प्रतितोष आयोग के समक्ष,",
        "tamil": "மாவட்ட நுகர்வோர் தகராறு தீர்வாணையம் முன்,",
        "telugu": "జిల్లా వినియోగదారుల వివాద పరిష్కార కమిషన్ ముందు,",
        "kannada": "ಜಿಲ್ಲಾ ಗ್ರಾಹಕರ ವ್ಯಾಜ್ಯ ಪರಿಹಾರ ಆಯೋಗದ ಮುಂದೆ,",
        "bengali": "জেলা ভোক্তা বিরোধ নিষ্পত্তি কমিশনের সমীপে,",
        "malayalam": "ജില്ലാ ഉപഭോക്തൃ തർക്ക പരിഹാര കമ്മീഷന്റെ മുമ്പാകെ,",
        "marathi": "जिल्हा ग्राहक तक्रार निवारण आयोगासमोर,",
        "gujarati": "જિલ્લા ગ્રાહક વિવાદ નિવારણ પંચ સમક્ષ,",
        "punjabi": "ਜ਼ਿਲ੍ਹਾ ਖਪਤਕਾਰ ਵਿਵਾਦ ਨਿਪਟਾਰਾ ਕਮਿਸ਼ਨ ਸਾਹਮਣੇ,",
        "odia": "ଜିଲ୍ଲା ଗ୍ରାହକ ବିବାଦ ନିରାକରଣ କମିଶନଙ୍କ ସମ୍ମୁଖରେ,",
        "urdu": "ضلع صارف تنازعات ازالہ کمیشن کے سامنے،",
    },
    # Deliberately no leading "To,"/localized-equivalent line here: the
    # section HEADING itself already reads "To"/"सेवा में" (via
    # `heading_translations.py`) -- a value that repeated it verbatim
    # produced a visible duplicate ("सेवा में\nसेवा में," in an exported
    # document) until this was fixed.
    "cyber_crime_complaint": {
        "hindi": "प्रभारी अधिकारी, साइबर अपराध सेल,",
        "tamil": "பொறுப்பு அதிகாரி, இணையவழி குற்றப் பிரிவு,",
        "telugu": "ఇన్‌ఛార్జ్ అధికారి, సైబర్ క్రైమ్ సెల్,",
        "kannada": "ಉಸ್ತುವಾರಿ ಅಧಿಕಾರಿ, ಸೈಬರ್ ಕ್ರೈಮ್ ಸೆಲ್,",
        "bengali": "দায়িত্বপ্রাপ্ত কর্মকর্তা, সাইবার ক্রাইম সেল,",
        "malayalam": "ചുമതലയുള്ള ഓഫീസർ, സൈബർ ക്രൈം സെൽ,",
        "marathi": "प्रभारी अधिकारी, सायबर क्राइम सेल,",
        "gujarati": "ઇન્ચાર્જ અધિકારી, સાયબર ક્રાઇમ સેલ,",
        "punjabi": "ਇੰਚਾਰਜ ਅਫ਼ਸਰ, ਸਾਈਬਰ ਕ੍ਰਾਈਮ ਸੈੱਲ,",
        "odia": "ପ୍ରଭାରୀ ଅଧିକାରୀ, ସାଇବର କ୍ରାଇମ୍ ସେଲ୍,",
        "urdu": "انچارج افسر، سائبر کرائم سیل،",
    },
    "police_complaint": {
        "hindi": "थाना प्रभारी,",
        "tamil": "தாணா அதிகாரி,",
        "telugu": "స్టేషన్ హౌస్ ఆఫీసర్,",
        "kannada": "ಠಾಣಾ ಅಧಿಕಾರಿ,",
        "bengali": "থানা ইনচার্জ,",
        "malayalam": "സ്റ്റേഷൻ ഹൗസ് ഓഫീസർ,",
        "marathi": "ठाणे प्रभारी,",
        "gujarati": "સ્ટેશન હાઉસ ઓફિસર,",
        "punjabi": "ਸਟੇਸ਼ਨ ਹਾਊਸ ਅਫ਼ਸਰ,",
        "odia": "ଷ୍ଟେସନ୍ ହାଉସ୍ ଅଫିସର୍,",
        "urdu": "اسٹیشن ہاؤس افسر،",
    },
    "lost_document_affidavit": {
        "hindi": "नोटरी पब्लिक / सक्षम प्राधिकारी के समक्ष",
    },
    "rti_application": {
        "hindi": "जन सूचना अधिकारी,",
        "tamil": "பொது தகவல் அதிகாரி,",
        "telugu": "ప్రజా సమాచార అధికారి,",
        "kannada": "ಸಾರ್ವಜನಿಕ ಮಾಹಿತಿ ಅಧಿಕಾರಿ,",
        "bengali": "পাবলিক ইনফরমেশন অফিসার,",
        "malayalam": "പബ്ലിക് ഇൻഫർമേഷൻ ഓഫീസർ,",
        "marathi": "जन माहिती अधिकारी,",
        "gujarati": "જાહેર માહિતી અધિકારી,",
        "punjabi": "ਪਬਲਿਕ ਇਨਫਰਮੇਸ਼ਨ ਅਫ਼ਸਰ,",
        "odia": "ସାର୍ବଜନୀନ ସୂଚନା ଅଧିକାରୀ,",
        "urdu": "پبلک انفارمیشن آفیسر،",
    },
    "sp_complaint": {
        "hindi": "पुलिस अधीक्षक,",
        "tamil": "காவல் கண்காணிப்பாளர்,",
        "telugu": "పోలీసు సూపరింటెండెంట్,",
        "kannada": "ಪೊಲೀಸ್ ಅಧೀಕ್ಷಕರು,",
        "bengali": "পুলিশ সুপার,",
        "malayalam": "പോലീസ് സൂപ്രണ്ട്,",
        "marathi": "पोलीस अधीक्षक,",
        "gujarati": "પોલીસ સુપ્રિન્ટેન્ડન્ટ,",
        "punjabi": "ਪੁਲਿਸ ਸੁਪਰਡੈਂਟ,",
        "odia": "ପୋଲିସ୍ ସୁପରିଣ୍ଟେଣ୍ଡେଣ୍ଟ,",
        "urdu": "سپرنٹنڈنٹ پولیس،",
    },
}

# Hindi coverage for authority labels shared by many templates.  Keeping
# these keyed by the canonical English value avoids duplicating the same
# reviewed translation across every employment, police and affidavit YAML.
_HINDI_AUTHORITY_LABELS: dict[str, str] = {
    "Before the Notary Public / Competent Authority,": "नोटरी पब्लिक / सक्षम प्राधिकारी के समक्ष,",
    "The Branch Manager / Nodal Officer (Fraud & Grievance),": "शाखा प्रबंधक / नोडल अधिकारी (धोखाधड़ी एवं शिकायत),",
    "The Registrar of Births and Deaths,": "जन्म एवं मृत्यु रजिस्ट्रार,",
    "The Officer In-Charge, Cyber Crime Cell,": "प्रभारी अधिकारी, साइबर अपराध प्रकोष्ठ,",
    "The Officer In-charge, Cyber Crime Cell,": "प्रभारी अधिकारी, साइबर अपराध प्रकोष्ठ,",
    "The Protection Officer / The Station House Officer,": "संरक्षण अधिकारी / थाना प्रभारी,",
    "Before the District Consumer Disputes Redressal Commission,": "जिला उपभोक्ता विवाद प्रतितोष आयोग के समक्ष,",
    "The Human Resources Manager,": "मानव संसाधन प्रबंधक,",
    "The Tehsildar / Revenue Officer,": "तहसीलदार / राजस्व अधिकारी,",
    "The Station House Officer,": "थाना प्रभारी,",
    "The Food and Civil Supplies Officer,": "खाद्य एवं नागरिक आपूर्ति अधिकारी,",
    "The Principal / Scholarship Committee,": "प्रधानाचार्य / छात्रवृत्ति समिति,",
    "The Superintendent of Police,": "पुलिस अधीक्षक,",
}

_PHASE3_AUTHORITY_LABELS: dict[str, dict[str, str]] = {
    "The Branch Manager / Nodal Officer (Fraud & Grievance),": {
        "tamil": "கிளை மேலாளர் / நோடல் அதிகாரி (மோசடி மற்றும் குறைதீர்ப்பு),",
        "telugu": "శాఖ మేనేజర్ / నోడల్ అధికారి (మోసం మరియు ఫిర్యాదులు),",
        "bengali": "শাখা ব্যবস্থাপক / নোডাল কর্মকর্তা (প্রতারণা ও অভিযোগ),",
        "marathi": "शाखा व्यवस्थापक / नोडल अधिकारी (फसवणूक व तक्रार निवारण),",
        "gujarati": "શાખા વ્યવસ્થાપક / નોડલ અધિકારી (છેતરપિંડી અને ફરિયાદ),",
        "kannada": "ಶಾಖಾ ವ್ಯವಸ್ಥಾಪಕ / ನೋಡಲ್ ಅಧಿಕಾರಿ (ವಂಚನೆ ಮತ್ತು ದೂರು),",
        "malayalam": "ബ്രാഞ്ച് മാനേജർ / നോഡൽ ഓഫീസർ (തട്ടിപ്പും പരാതിയും),",
        "punjabi": "ਸ਼ਾਖਾ ਪ੍ਰਬੰਧਕ / ਨੋਡਲ ਅਧਿਕਾਰੀ (ਧੋਖਾਧੜੀ ਅਤੇ ਸ਼ਿਕਾਇਤ),",
        "odia": "ଶାଖା ପରିଚାଳକ / ନୋଡାଲ ଅଧିକାରୀ (ଠକେଇ ଏବଂ ଅଭିଯୋଗ),",
        "urdu": "برانچ منیجر / نوڈل افسر (فراڈ اور شکایت)،",
    },
    "The Registrar of Births and Deaths,": {
        "tamil": "பிறப்பு மற்றும் இறப்பு பதிவாளர்,",
        "telugu": "జనన మరణాల రిజిస్ట్రార్,",
        "bengali": "জন্ম ও মৃত্যু নিবন্ধক,",
        "marathi": "जन्म व मृत्यू निबंधक,",
        "gujarati": "જન્મ અને મૃત્યુ રજિસ્ટ્રાર,",
        "kannada": "ಜನನ ಮತ್ತು ಮರಣ ನೋಂದಣಾಧಿಕಾರಿ,",
        "malayalam": "ജനന-മരണ രജിസ്ട്രാർ,",
        "punjabi": "ਜਨਮ ਅਤੇ ਮੌਤ ਰਜਿਸਟਰਾਰ,",
        "odia": "ଜନ୍ମ ଓ ମୃତ୍ୟୁ ନିବନ୍ଧକ,",
        "urdu": "رجسٹرار پیدائش و اموات،",
    },
    "The Protection Officer / The Station House Officer,": {
        "tamil": "பாதுகாப்பு அதிகாரி / காவல் நிலைய அதிகாரி,",
        "telugu": "రక్షణ అధికారి / స్టేషన్ హౌస్ అధికారి,",
        "bengali": "সুরক্ষা কর্মকর্তা / থানার ভারপ্রাপ্ত কর্মকর্তা,",
        "marathi": "संरक्षण अधिकारी / पोलीस ठाणे प्रभारी,",
        "gujarati": "સંરક્ષણ અધિકારી / પોલીસ સ્ટેશન ઇન્ચાર્જ,",
        "kannada": "ರಕ್ಷಣಾಧಿಕಾರಿ / ಠಾಣಾಧಿಕಾರಿ,",
        "malayalam": "സംരക്ഷണ ഓഫീസർ / സ്റ്റേഷൻ ഹൗസ് ഓഫീസർ,",
        "punjabi": "ਸੁਰੱਖਿਆ ਅਧਿਕਾਰੀ / ਥਾਣਾ ਮੁਖੀ,",
        "odia": "ସୁରକ୍ଷା ଅଧିକାରୀ / ଥାନା ଅଧିକାରୀ,",
        "urdu": "تحفظ افسر / اسٹیشن ہاؤس افسر،",
    },
    "The Human Resources Manager,": {
        "tamil": "மனிதவள மேலாளர்,",
        "telugu": "మానవ వనరుల మేనేజర్,",
        "bengali": "মানবসম্পদ ব্যবস্থাপক,",
        "marathi": "मानव संसाधन व्यवस्थापक,",
        "gujarati": "માનવ સંસાધન વ્યવસ્થાપક,",
        "kannada": "ಮಾನವ ಸಂಪನ್ಮೂಲ ವ್ಯವಸ್ಥಾಪಕ,",
        "malayalam": "മാനവവിഭവ മാനേജർ,",
        "punjabi": "ਮਨੁੱਖੀ ਸਰੋਤ ਪ੍ਰਬੰਧਕ,",
        "odia": "ମାନବ ସମ୍ବଳ ପରିଚାଳକ,",
        "urdu": "منیجر برائے انسانی وسائل،",
    },
    "The Tehsildar / Revenue Officer,": {
        "tamil": "வட்டாட்சியர் / வருவாய் அதிகாரி,",
        "telugu": "తహసీల్దార్ / రెవెన్యూ అధికారి,",
        "bengali": "তহসিলদার / রাজস্ব কর্মকর্তা,",
        "marathi": "तहसीलदार / महसूल अधिकारी,",
        "gujarati": "તહસીલદાર / મહેસૂલ અધિકારી,",
        "kannada": "ತಹಶೀಲ್ದಾರ್ / ಕಂದಾಯ ಅಧಿಕಾರಿ,",
        "malayalam": "തഹസിൽദാർ / റവന്യൂ ഓഫീസർ,",
        "punjabi": "ਤਹਿਸੀਲਦਾਰ / ਮਾਲ ਅਧਿਕਾਰੀ,",
        "odia": "ତହସିଲଦାର / ରାଜସ୍ୱ ଅଧିକାରୀ,",
        "urdu": "تحصیلدار / افسر مال،",
    },
    "The Food and Civil Supplies Officer,": {
        "tamil": "உணவு மற்றும் குடிமைப் பொருள் வழங்கல் அதிகாரி,",
        "telugu": "ఆహార మరియు పౌర సరఫరాల అధికారి,",
        "bengali": "খাদ্য ও অসামরিক সরবরাহ কর্মকর্তা,",
        "marathi": "अन्न व नागरी पुरवठा अधिकारी,",
        "gujarati": "અન્ન અને નાગરિક પુરવઠા અધિકારી,",
        "kannada": "ಆಹಾರ ಮತ್ತು ನಾಗರಿಕ ಸರಬರಾಜು ಅಧಿಕಾರಿ,",
        "malayalam": "ഭക്ഷ്യ-പൊതുവിതരണ ഓഫീസർ,",
        "punjabi": "ਖੁਰਾਕ ਅਤੇ ਨਾਗਰਿਕ ਸਪਲਾਈ ਅਧਿਕਾਰੀ,",
        "odia": "ଖାଦ୍ୟ ଓ ବେସାମରିକ ଯୋଗାଣ ଅଧିକାରୀ,",
        "urdu": "افسر خوراک و شہری رسد،",
    },
    "The Principal / Scholarship Committee,": {
        "tamil": "முதல்வர் / உதவித்தொகைக் குழு,",
        "telugu": "ప్రిన్సిపాల్ / ఉపకార వేతన కమిటీ,",
        "bengali": "অধ্যক্ষ / বৃত্তি কমিটি,",
        "marathi": "प्राचार्य / शिष्यवृत्ती समिती,",
        "gujarati": "આચાર્ય / શિષ્યવૃત્તિ સમિતિ,",
        "kannada": "ಪ್ರಾಂಶುಪಾಲರು / ವಿದ್ಯಾರ್ಥಿವೇತನ ಸಮಿತಿ,",
        "malayalam": "പ്രിൻസിപ്പൽ / സ്കോളർഷിപ്പ് കമ്മിറ്റി,",
        "punjabi": "ਪ੍ਰਿੰਸੀਪਲ / ਵਜ਼ੀਫ਼ਾ ਕਮੇਟੀ,",
        "odia": "ଅଧ୍ୟକ୍ଷ / ବୃତ୍ତି କମିଟି,",
        "urdu": "پرنسپل / وظیفہ کمیٹی،",
    },
}


def localized_authority_label(draft_id: str, default: str, language: str) -> str:
    """The addressee line for a Complaint/Affidavit/Application template,
    localized to `language`. Falls back to `default` (the template's own
    English `authority_label`) when `draft_id`/`language` isn't covered.
    """
    from app.drafting.public_localization import localized_public

    cached = localized_public("authority:" + draft_id, language, "")
    if cached:
        return cached
    translated = _AUTHORITY_LABEL_TRANSLATIONS.get(draft_id, {}).get(language)
    if translated:
        return translated
    authority_family = {
        "address_affidavit": "affidavit",
        "identity_affidavit": "affidavit",
        "lost_document_affidavit": "affidavit",
        "name_change_affidavit": "affidavit",
        "ecommerce_complaint": "consumer_complaint",
        "service_complaint": "consumer_complaint",
        "online_fraud_complaint": "cyber_crime_complaint",
        "missing_person_report": "police_complaint",
        "mobile_theft_complaint": "police_complaint",
        "threat_complaint": "police_complaint",
        "vehicle_theft_complaint": "police_complaint",
        # Phase 4 Batch 2: exact-duplicate authority_label text reused across
        # templates in the same court-filing family, rather than
        # re-translating the identical string for each draft_id.
        "civil_written_statement": "civil_plaint",
        "injunction_application": "civil_plaint",
        "anticipatory_bail_application": "bail_application",
        "protest_petition": "discharge_application",
        "maintenance_application": "divorce_petition",
        "child_custody_petition": "divorce_petition",
        "restitution_conjugal_rights_petition": "divorce_petition",
        "consumer_affidavit": "affidavit",
        "declaration_affidavit": "affidavit",
        "undertaking_affidavit": "affidavit",
        "data_breach_complaint": "data_privacy_complaint",
    }.get(draft_id)
    if authority_family:
        translated = _AUTHORITY_LABEL_TRANSLATIONS.get(authority_family, {}).get(language)
        if translated:
            return translated
    if language == "hindi":
        return _HINDI_AUTHORITY_LABELS.get(default, default)
    translated = _PHASE3_AUTHORITY_LABELS.get(default, {}).get(language)
    if translated:
        return translated
    return default


# Part 54 "Complete Multilingual Drafting Pass" item 3: the handful of
# templates with a fixed `subject_template` (`app/drafting/templates/*.yaml`)
# -- the ONE piece of the deterministic fallback's "Subject" section that
# wasn't already localized by Part 51/53's `phrase()` boilerplate. Any
# `{placeholder}` is preserved and filled the same way `_subject_line`
# already fills the English original.
_SUBJECT_TEMPLATE_TRANSLATIONS: dict[str, dict[str, str]] = {
    "property_partition_notice": {
        "hindi": "संपत्ति में हिस्सेदारी और बंटवारे की मांग हेतु कानूनी नोटिस",
    },
    "cheque_bounce_notice": {
        "hindi": "परक्राम्य लिखत अधिनियम, 1881 की धारा 138 के अंतर्गत सांविधिक सूचना — चेक संख्या {cheque_number} का अनादरण",
        "tamil": "பேரம் பேசக்கூடிய கருவிகள் சட்டம், 1881-ன் பிரிவு 138-ன் கீழ் சட்டப்பூர்வ அறிவிப்பு — காசோலை எண் {cheque_number} நிராகரிப்பு",
        "telugu": "నెగోషియబుల్ ఇన్‌స్ట్రుమెంట్స్ చట్టం, 1881 సెక్షన్ 138 ప్రకారం చట్టబద్ధ నోటీసు — చెక్ నంబర్ {cheque_number} తిరస్కరణ",
        "kannada": "ನೆಗೋಷಿಯಬಲ್ ಇನ್‌ಸ್ಟ್ರುಮೆಂಟ್ಸ್ ಕಾಯ್ದೆ, 1881ರ ಸೆಕ್ಷನ್ 138ರ ಅಡಿಯಲ್ಲಿ ಶಾಸನಬದ್ಧ ನೋಟಿಸ್ — ಚೆಕ್ ಸಂಖ್ಯೆ {cheque_number} ತಿರಸ್ಕಾರ",
        "bengali": "নেগোশিয়েবল ইনস্ট্রুমেন্টস অ্যাক্ট, ১৮৮১-এর ধারা ১৩৮ অনুযায়ী সংবিধিবদ্ধ নোটিশ — চেক নম্বর {cheque_number} প্রত্যাখ্যান",
        "malayalam": "നെഗോഷ്യബിൾ ഇൻസ്ട്രുമെന്റ്സ് ആക്ട്, 1881 സെക്ഷൻ 138 പ്രകാരമുള്ള നിയമപരമായ അറിയിപ്പ് — ചെക്ക് നമ്പർ {cheque_number} മടങ്ങൽ",
        "marathi": "निगोशिएबल इन्स्ट्रुमेंट्स कायदा, १८८१ च्या कलम १३८ अंतर्गत वैधानिक सूचना — धनादेश क्रमांक {cheque_number} चा अनादर",
        "gujarati": "નેગોશિયેબલ ઇન્સ્ટ્રુમેન્ટ્સ એક્ટ, 1881 ની કલમ 138 હેઠળ કાયદેસર સૂચના — ચેક નંબર {cheque_number} નો અસ્વીકાર",
        "punjabi": "ਨੈਗੋਸ਼ੀਏਬਲ ਇੰਸਟਰੂਮੈਂਟਸ ਐਕਟ, 1881 ਦੀ ਧਾਰਾ 138 ਅਧੀਨ ਕਾਨੂੰਨੀ ਨੋਟਿਸ — ਚੈੱਕ ਨੰਬਰ {cheque_number} ਦਾ ਅਸਵੀਕਾਰ",
        "odia": "ନେଗୋଶିଏବଲ ଇନଷ୍ଟ୍ରୁମେଣ୍ଟସ୍ ଆକ୍ଟ, 1881 ର ଧାରା 138 ଅନୁଯାୟୀ ଆଇନଗତ ବିଜ୍ଞପ୍ତି — ଚେକ୍ ନମ୍ବର {cheque_number} ପ୍ରତ୍ୟାଖ୍ୟାନ",
        "urdu": "نیگوشی ایبل انسٹرومنٹس ایکٹ 1881 کی دفعہ 138 کے تحت قانونی نوٹس — چیک نمبر {cheque_number} کی بے عزتی",
    },
    "police_complaint": {
        "hindi": "प्राथमिकी (एफआईआर) दर्ज करने/उचित पुलिस कार्रवाई हेतु आवेदन",
        "tamil": "FIR பதிவு / பொருத்தமான காவல் நடவடிக்கைக்கான விண்ணப்பம்",
        "telugu": "FIR నమోదు / తగిన పోలీసు చర్య కోసం దరఖాస్తు",
        "kannada": "FIR ದಾಖಲೆ / ಸೂಕ್ತ ಪೊಲೀಸ್ ಕ್ರಮಕ್ಕಾಗಿ ಅರ್ಜಿ",
        "bengali": "FIR নথিভুক্তি / উপযুক্ত পুলিশি ব্যবস্থার জন্য আবেদন",
        "malayalam": "എഫ്ഐആർ രജിസ്റ്റർ ചെയ്യുന്നതിനും ഉചിതമായ പോലീസ് നടപടിക്കും വേണ്ടിയുള്ള അപേക്ഷ",
        "marathi": "एफआयआर नोंदणी / योग्य पोलीस कारवाईसाठी अर्ज",
        "gujarati": "એફઆઈઆર નોંધણી / યોગ્ય પોલીસ કાર્યવાહી માટે અરજી",
        "punjabi": "ਐਫਆਈਆਰ ਦਰਜ ਕਰਨ / ਢੁਕਵੀਂ ਪੁਲਿਸ ਕਾਰਵਾਈ ਲਈ ਬਿਨੈ",
        "odia": "FIR ପଞ୍ଜୀକରଣ / ଉପଯୁକ୍ତ ପୋଲିସ୍ କାର୍ଯ୍ୟାନୁଷ୍ଠାନ ପାଇଁ ଆବେଦନ",
        "urdu": "ایف آئی آر کے اندراج / مناسب پولیس کارروائی کے لیے درخواست",
    },
    "recovery_notice": {
        "hindi": "₹{principal_amount} की धनवापसी/वसूली हेतु मांग",
        "tamil": "ரூ.{principal_amount} திரும்பப் பெறுதல்/வசூலுக்கான கோரிக்கை",
        "telugu": "రూ.{principal_amount} వాపసు/రికవరీ కోసం డిమాండ్",
        "kannada": "₹{principal_amount} ಮರುಪಾವತಿ/ವಸೂಲಿಗಾಗಿ ಬೇಡಿಕೆ",
        "bengali": "₹{principal_amount} ফেরত/আদায়ের জন্য দাবি",
        "malayalam": "₹{principal_amount} തിരിച്ചടവ്/തിരിച്ചുപിടിക്കലിനുള്ള ആവശ്യം",
        "marathi": "₹{principal_amount} परतफेड/वसुलीची मागणी",
        "gujarati": "₹{principal_amount} ની ચુકવણી/વસૂલાત માટેની માંગ",
        "punjabi": "₹{principal_amount} ਦੀ ਵਾਪਸੀ/ਵਸੂਲੀ ਲਈ ਮੰਗ",
        "odia": "₹{principal_amount} ପ୍ରତ୍ୟାବର୍ତ୍ତନ/ଆଦାୟ ପାଇଁ ଦାବି",
        "urdu": "₹{principal_amount} کی واپسی/وصولی کا مطالبہ",
    },
}

_HINDI_SUBJECT_TEMPLATES: dict[str, str] = {
    "show_cause_notice": "{allegation} के संबंध में कारण बताओ सूचना",
    "legal_notice": "{expected_relief} के संबंध में कानूनी नोटिस",
    "bank_fraud_complaint": "खाते में ₹{fraud_amount} के अनधिकृत लेन-देन के संबंध में शिकायत",
    "consumer_notice": "सेवा में कमी / दोषपूर्ण उत्पाद {product_or_service} के संबंध में कानूनी नोटिस",
    "contract_breach_notice": "दिनांक {contract_date} के अनुबंध के उल्लंघन के संबंध में कानूनी नोटिस",
    "defamation_notice": "मानहानि के संबंध में कानूनी नोटिस",
    "domestic_violence_complaint": "{accused_details} के विरुद्ध घरेलू हिंसा की शिकायत",
    "ecommerce_complaint": "{platform_name} पर आदेश संख्या {order_id} के संबंध में शिकायत",
    "missing_person_report": "लापता व्यक्ति {missing_person_name} के संबंध में रिपोर्ट",
    "mobile_theft_complaint": "मोबाइल फोन चोरी के संबंध में शिकायत (आईएमईआई: {imei_number})",
    "mou_agreement": "{contract_purpose} के लिए समझौता ज्ञापन",
    "online_fraud_complaint": "₹{fraud_amount} की ऑनलाइन धोखाधड़ी के संबंध में शिकायत",
    "product_return_request": "{product_or_service} की वापसी / प्रतिस्थापन / धनवापसी हेतु अनुरोध",
    "property_dispute_notice": "{property_address} स्थित संपत्ति के विवाद के संबंध में कानूनी नोटिस",
    "service_complaint": "सेवा में कमी के संबंध में शिकायत: {product_or_service}",
    "tenancy_termination_notice": "{rented_premises_address} स्थित परिसर की किरायेदारी समाप्त करने का नोटिस",
    "threat_complaint": "{accused_details} द्वारा आपराधिक धमकी के संबंध में शिकायत",
    "vehicle_theft_complaint": "पंजीकरण संख्या {vehicle_number} वाले {vehicle_type} की चोरी के संबंध में शिकायत",
}

_HINDI_GENERIC_SUBJECTS: dict[str, str] = {
    "cyber_crime_complaint": "साइबर अपराध के संबंध में शिकायत",
    "legal_notice": "विधिक मांग के संबंध में कानूनी नोटिस",
}


# Part 53 "PDF Hindi Rendering + Professional Layout Audit": the role
# designator shown under the signatory's name in the closing block --
# "प्रार्थी" (Petitioner) for a Complaint, "आवेदक" (Applicant) for an
# Application (matching the "Applicant Name" field label wording already
# used throughout that category).
#
# Part 56 "Advocate-Style Draft Redesign" reverses this file's original
# "Notice deliberately has no designator -- a notice is a letter between
# private parties, not a petition to an authority" reasoning: the new
# unified Notice/Complaint skeleton (`templates/base.py`) now gives every
# Notice-category document its own "Prayer" section too, so "प्रार्थी"
# ("one who makes the prayer") is thematically consistent with every
# unified-skeleton document, not a mismatch for Notice specifically anymore.
_CLOSING_DESIGNATOR_TRANSLATIONS: dict[str, dict[str, str]] = {
    "Notice": {
        "english": "Sender",
        "hindi": "प्रेषक",
        "tamil": "அனுப்புநர்",
        "telugu": "పంపినవారు",
        "kannada": "ಕಳುಹಿಸುವವರು",
        "bengali": "প্রেরক",
        "malayalam": "അയയ്ക്കുന്നയാൾ",
        "marathi": "प्रेषक",
        "gujarati": "પ્રેષક",
        "punjabi": "ਭੇਜਣ ਵਾਲਾ",
        "odia": "ପ୍ରେରକ",
        "urdu": "بھیجنے والا",
    },
    "Complaint": {
        "english": "Complainant",
        "hindi": "शिकायतकर्ता",
        "tamil": "புகார்தாரர்",
        "telugu": "ఫిర్యాదుదారు",
        "kannada": "ದೂರುದಾರ",
        "bengali": "অভিযোগকারী",
        "malayalam": "പരാതിക്കാരൻ",
        "marathi": "तक्रारदार",
        "gujarati": "ફરિયાદી",
        "punjabi": "ਸ਼ਿਕਾਇਤਕਰਤਾ",
        "odia": "ଅଭିଯୋଗକାରୀ",
        "urdu": "شکایت کنندہ",
    },
    "Application": {
        "english": "Applicant",
        "hindi": "आवेदक",
        "tamil": "விண்ணப்பதாரர்",
        "telugu": "దరఖాస్తుదారు",
        "kannada": "ಅರ್ಜಿದಾರ",
        "bengali": "আবেদনকারী",
        "malayalam": "അപേക്ഷകൻ",
        "marathi": "अर्जदार",
        "gujarati": "અરજદાર",
        "punjabi": "ਬਿਨੈਕਾਰ",
        "odia": "ଆବେଦନକାରୀ",
        "urdu": "درخواست گزار",
    },
    # Reuses the same vocabulary as Notice/Complaint ("Petitioner") -- broad
    # enough for both a plaint's plaintiff and a bail/writ application's
    # petitioner, and avoids inventing a third near-synonym set.
    "Pleading": {
        "english": "Petitioner",
        "hindi": "प्रार्थी",
        "tamil": "மனுதாரர்",
        "telugu": "పిటిషనర్",
        "kannada": "ಅರ್ಜಿದಾರ",
        "bengali": "আবেদনকারী",
        "malayalam": "അപേക്ഷകൻ",
        "marathi": "अर्जदार",
        "gujarati": "અરજદાર",
        "punjabi": "ਬਿਨੈਕਾਰ",
        "odia": "ଆବେଦନକାରୀ",
        "urdu": "درخواست گزار",
    },
}


def closing_designator(category: str, language: str) -> str:
    """The role label shown under the signatory's name for `category`
    ("Petitioner"/"प्रार्थी" for a Notice or Complaint, "Applicant"/"आवेदक"
    for an Application). Empty string for Affidavit/any other category, or
    any language outside the fixed set above -- callers skip the line
    entirely rather than render a blank/fabricated label.
    """
    return _CLOSING_DESIGNATOR_TRANSLATIONS.get(category, {}).get(language, "")


def localized_subject_template(draft_id: str, default: str, language: str) -> str:
    """The fixed `subject_template` string for `draft_id`, localized to
    `language` -- still containing the same `{placeholder}` token(s) as
    `default`, filled by the caller exactly as it fills the English
    original. Falls back to `default` when `draft_id`/`language` isn't
    covered.
    """
    translated = _SUBJECT_TEMPLATE_TRANSLATIONS.get(draft_id, {}).get(language)
    if translated:
        return translated
    if language == "hindi":
        return _HINDI_SUBJECT_TEMPLATES.get(draft_id, default)
    if language not in {"english", "hinglish"}:
        import re

        from app.drafting.templates import get_template
        from app.drafting.title_translations import localized_title

        template = get_template(draft_id)
        title = localized_title(template, language) if template else draft_id
        placeholders = list(dict.fromkeys(re.findall(r"\{([^{}]+)\}", default)))
        values = " / ".join(f"{{{name}}}" for name in placeholders)
        return f"{title}: {values}" if values else title
    return default


def localized_generic_subject(draft_id: str, default: str, language: str) -> str:
    """Localized final fallback when neither a fixed subject nor relief exists."""
    if language == "hindi":
        return _HINDI_GENERIC_SUBJECTS.get(draft_id, default)
    if language not in {"english", "hinglish"}:
        from app.drafting.templates import get_template
        from app.drafting.title_translations import localized_title

        template = get_template(draft_id)
        if template:
            return localized_title(template, language)
    return default
