(() => {
  "use strict";

  const $ = (selector) => document.querySelector(selector);
  const state = {
    accessToken: sessionStorage.getItem("vakilsetu_access_token") || "",
    refreshToken: sessionStorage.getItem("vakilsetu_refresh_token") || "",
    userId: sessionStorage.getItem("vakilsetu_user_id") || "",
    // The initial screen is a fresh conversation. Resume a saved session
    // only after the user opens it from history.
    sessionId: "",
    busy: false,
    historyLoadVersion: 0,
    abortController: null,
    authMode: "login",
    feedbackTarget: null,
    documents: [],
    uploadJob: null,
    conversations: [],
  };

  const els = {
    composer: $("#chatComposer"), input: $("#questionInput"), send: $("#sendButton"),
    messageList: $("#messageList"), viewport: $("#messageViewport"), welcome: $("#welcomeState"),
    status: $("#connectionStatus"), language: $("#languageSelect"), mode: $("#explanationMode"),
    history: $("#historyList"), sidebar: $("#sidebar"), authButton: $("#authButton"),
    authButtonText: $("#authButtonText"), authDialog: $("#authDialog"), authForm: $("#authForm"),
    authTitle: $("#authTitle"), authSubtitle: $("#authSubtitle"), authSubmit: $("#authSubmit"),
    authSwitch: $("#authSwitch"), authError: $("#authError"), email: $("#emailInput"),
    password: $("#passwordInput"), name: $("#nameInput"), nameField: $("#nameField"),
    documentInput: $("#documentInput"), uploadButton: $("#uploadButton"), uploadStatus: $("#uploadStatus"),
    documentList: $("#documentList"), historySearch: $("#historySearch"), state: $("#stateSelect"),
    progress: $("#progressSteps"), stop: $("#stopButton"), fontSize: $("#fontSizeButton"),
    feedbackDialog: $("#feedbackDialog"), feedbackForm: $("#feedbackForm"), feedbackCategory: $("#feedbackCategory"), feedbackComment: $("#feedbackComment"),
    accountDialog: $("#accountDialog"), detailsDialog: $("#detailsDialog"),
    detailsForm: $("#detailsForm"), detailsFields: $("#detailsFields"),
    themeToggle: $("#themeToggle"), micButton: $("#micButton"),
    openDraftWorkspaceBtn: $("#openDraftWorkspaceBtn"), draftWorkspace: $("#draftWorkspace"),
    draftWorkspaceTitle: $("#draftWorkspaceTitle"), draftLiveEditor: $("#draftLiveEditor"),
    draftMetaSection: $("#draftMetaSection"), draftUrgencyBanner: $("#draftUrgencyBanner"),
    closeDraftWorkspace: $("#closeDraftWorkspace"), copyDraftBtn: $("#copyDraftBtn"),
    downloadDraftBtn: $("#downloadDraftBtn"), appShell: $("#assistant"),
  };

  function headers(extra = {}) {
    return { "Content-Type": "application/json", ...(state.accessToken ? { Authorization: `Bearer ${state.accessToken}` } : {}), ...extra };
  }

  function safeUrl(value) {
    try { const url = new URL(value, location.origin); return ["http:", "https:"].includes(url.protocol) ? url.href : ""; }
    catch { return ""; }
  }

  function setStatus(message, isError = false) {
    els.status.textContent = message;
    els.status.classList.toggle("message-error", isError);
  }

  function timeLabel() {
    return new Intl.DateTimeFormat(undefined, { hour: "2-digit", minute: "2-digit" }).format(new Date());
  }

  function createMessage(role, text = "") {
    els.welcome.hidden = true;
    els.messageList.classList.add("visible");
    const node = $("#messageTemplate").content.firstElementChild.cloneNode(true);
    node.classList.add(role);
    if (role === "assistant") {
      node.querySelector(".message-avatar").textContent = "§";
      node.querySelector(".message-meta strong").textContent = "VakilSetu Legal AI";
    } else {
      node.querySelector(".message-avatar").textContent = "👤";
      node.querySelector(".message-meta strong").textContent = "";
    }
    node.querySelector(".message-meta span").textContent = timeLabel();
    node.querySelector(".message-content").textContent = text;
    els.messageList.appendChild(node);
    scrollToEnd();
    return node;
  }

  function appendFormattedInline(parent, text) {
    if (!text) return;
    const pattern = /(\*\*[^*]+\*\*|__[^_]+__|`[^`]+`|\*[^*\n]+\*|_[^_\n]+_)/g;
    let lastIndex = 0;
    let match;
    while ((match = pattern.exec(text)) !== null) {
      if (match.index > lastIndex) {
        parent.appendChild(document.createTextNode(text.slice(lastIndex, match.index)));
      }
      const token = match[0];
      if (token.startsWith("**") && token.endsWith("**")) {
        const strong = document.createElement("strong");
        strong.textContent = token.slice(2, -2);
        parent.appendChild(strong);
      } else if (token.startsWith("__") && token.endsWith("__")) {
        const strong = document.createElement("strong");
        strong.textContent = token.slice(2, -2);
        parent.appendChild(strong);
      } else if (token.startsWith("`") && token.endsWith("`")) {
        const code = document.createElement("code");
        code.className = "legal-code";
        code.textContent = token.slice(1, -1);
        parent.appendChild(code);
      } else if ((token.startsWith("*") && token.endsWith("*")) || (token.startsWith("_") && token.endsWith("_"))) {
        const em = document.createElement("em");
        em.textContent = token.slice(1, -1);
        parent.appendChild(em);
      }
      lastIndex = pattern.lastIndex;
    }
    if (lastIndex < text.length) {
      parent.appendChild(document.createTextNode(text.slice(lastIndex)));
    }
  }

  function renderLawyerDocument(container, text) {
    container.replaceChildren();
    if (!text) return;
    const rawLines = text.split("\n");
    let currentList = null;
    let currentParagraphLines = [];

    function flushParagraph() {
      if (!currentParagraphLines.length) return;
      const pText = currentParagraphLines.join(" ").trim();
      currentParagraphLines = [];
      if (!pText) return;

      const isDisclaimer = /^(?:\*?Disclaimer:?|This information is provided for educational|यह जानकारी केवल|Yeh jaankari|Yeh information)/i.test(pText);
      if (isDisclaimer) {
        const note = document.createElement("div");
        note.className = "legal-disclaimer-note";
        const icon = document.createElement("span");
        icon.className = "disclaimer-icon";
        icon.textContent = "⚖️";
        const span = document.createElement("span");
        appendFormattedInline(span, pText.replace(/^\*+|\*+$/g, ""));
        note.append(icon, span);
        container.appendChild(note);
      } else {
        const p = document.createElement("p");
        p.className = "legal-paragraph";
        appendFormattedInline(p, pText);
        container.appendChild(p);
      }
    }

    function flushList() {
      if (!currentList) return;
      container.appendChild(currentList);
      currentList = null;
    }

    for (let i = 0; i < rawLines.length; i++) {
      const line = rawLines[i].trim();
      if (!line) {
        flushParagraph();
        flushList();
        continue;
      }

      const headingMatch = line.match(/^(#{1,4})\s+(.+)$/);
      if (headingMatch) {
        flushParagraph();
        flushList();
        const level = Math.min(headingMatch[1].length + 1, 4);
        const h = document.createElement(`h${level}`);
        h.className = "legal-heading";
        appendFormattedInline(h, headingMatch[2]);
        container.appendChild(h);
        continue;
      }

      const quoteMatch = line.match(/^>\s*(.+)$/);
      if (quoteMatch) {
        flushParagraph();
        flushList();
        const quote = document.createElement("blockquote");
        quote.className = "legal-quote";
        appendFormattedInline(quote, quoteMatch[1]);
        container.appendChild(quote);
        continue;
      }

      const numMatch = line.match(/^(\d+)[.)]\s+(.+)$/);
      if (numMatch) {
        flushParagraph();
        if (!currentList || currentList.tagName.toLowerCase() !== "ol") {
          flushList();
          currentList = document.createElement("ol");
          currentList.className = "legal-numbered-list";
        }
        const li = document.createElement("li");
        appendFormattedInline(li, numMatch[2]);
        currentList.appendChild(li);
        continue;
      }

      const bulletMatch = line.match(/^[-*•]\s+(.+)$/);
      if (bulletMatch) {
        flushParagraph();
        if (!currentList || currentList.tagName.toLowerCase() !== "ul") {
          flushList();
          currentList = document.createElement("ul");
          currentList.className = "legal-bullet-list";
        }
        const li = document.createElement("li");
        appendFormattedInline(li, bulletMatch[1]);
        currentList.appendChild(li);
        continue;
      }

      currentParagraphLines.push(line);
    }

    flushParagraph();
    flushList();
  }

  function activateProgress(step) {
    els.progress.classList.remove("hidden");
    const order = ["search", "review", "answer"];
    const current = order.indexOf(step);
    els.progress.querySelectorAll("span").forEach((node, index) => node.classList.toggle("active", index <= current));
  }

  function clearProgress() { els.progress.classList.add("hidden"); }

  // --- Theme management (Dark / Light Mode) ---
  function initTheme() {
    const saved = localStorage.getItem("vakilsetu_theme");
    const isDark = saved === "dark" || (!saved && window.matchMedia?.("(prefers-color-scheme: dark)").matches);
    document.body.classList.toggle("dark-mode", isDark);
    updateThemeIcon(isDark);
  }

  function updateThemeIcon(isDark) {
    const icon = els.themeToggle?.querySelector(".theme-icon");
    if (icon) icon.textContent = isDark ? "☀️" : "🌙";
    if (els.themeToggle) els.themeToggle.title = isDark ? "Switch to light theme" : "Switch to dark theme";
  }

  function toggleTheme() {
    const isDark = document.body.classList.toggle("dark-mode");
    localStorage.setItem("vakilsetu_theme", isDark ? "dark" : "light");
    updateThemeIcon(isDark);
    setStatus(isDark ? "Dark theme enabled." : "Light theme enabled.");
  }

  // --- Voice Input (Web Speech API for all Indian Languages) ---
  const SPEECH_LANG_MAP = {
    english: "en-IN",
    hindi: "hi-IN",
    hinglish: "hi-IN",
    bengali: "bn-IN",
    marathi: "mr-IN",
    telugu: "te-IN",
    tamil: "ta-IN",
    gujarati: "gu-IN",
    urdu: "ur-IN",
    kannada: "kn-IN",
    odia: "or-IN",
    malayalam: "ml-IN",
    punjabi: "pa-IN",
    assamese: "as-IN",
    maithili: "hi-IN",
    santali: "hi-IN",
    kashmiri: "ur-IN",
    nepali: "ne-NP",
    konkani: "kok-IN",
    sindhi: "sd-IN",
    dogri: "hi-IN",
    bodo: "as-IN",
    manipuri: "mni-IN",
    sanskrit: "sa-IN",
  };

  let speechRecognition = null;
  let isListening = false;
  let capturedVoiceInput = false;

  function initSpeechRecognition() {
    const SpeechRec = window.SpeechRecognition || window.webkitSpeechRecognition;
    if (!SpeechRec) {
      if (els.micButton) els.micButton.title = "Voice recognition not supported in this browser (Chrome/Edge recommended).";
      return null;
    }
    const recognition = new SpeechRec();
    recognition.continuous = false;
    recognition.interimResults = false;
    recognition.maxAlternatives = 1;

    recognition.onstart = () => {
      isListening = true;
      els.micButton?.classList.add("listening");
      els.micButton?.setAttribute("aria-pressed", "true");
      setStatus("Listening... Speak in your language.");
    };

    recognition.onresult = (event) => {
      const transcript = Array.from(event.results)
        .map((r) => r[0].transcript)
        .join("");
      if (transcript) {
        els.input.value = [els.input.value.trim(), transcript.trim()].filter(Boolean).join(" ").slice(0, els.input.maxLength);
        capturedVoiceInput = true;
        resizeInput();
      }
    };

    recognition.onerror = (event) => {
      isListening = false;
      els.micButton?.classList.remove("listening");
      els.micButton?.setAttribute("aria-pressed", "false");
      if (event.error !== "no-speech") {
        setStatus(`Voice notice: ${event.error}`, true);
      }
    };

    recognition.onend = () => {
      isListening = false;
      els.micButton?.classList.remove("listening");
      els.micButton?.setAttribute("aria-pressed", "false");
      if (capturedVoiceInput) {
        setStatus("Voice input captured. Review it and press Send.");
        els.input.focus();
      }
    };

    return recognition;
  }

  function toggleSpeechRecognition() {
    if (!speechRecognition) speechRecognition = initSpeechRecognition();
    if (!speechRecognition) {
      setStatus("Voice recognition is not supported in this browser.", true);
      return;
    }
    if (isListening) {
      try { speechRecognition.stop(); } catch {}
      isListening = false;
      els.micButton?.classList.remove("listening");
    } else {
      capturedVoiceInput = false;
      const selectedLang = (els.language?.value || "hinglish").toLowerCase();
      speechRecognition.lang = SPEECH_LANG_MAP[selectedLang] || "en-IN";
      try {
        speechRecognition.start();
      } catch {
        try { speechRecognition.stop(); } catch {}
        isListening = false;
        els.micButton?.classList.remove("listening");
        setStatus("Could not start voice input. Check microphone permissions.", true);
      }
    }
  }

  // --- Legal Risk & Statutory Urgency Indicator ---
  const URGENCY_RULES = [
    {
      regex: /(?:cheque\s*bounce|bounced\s*cheque|section\s*138|sec\.?\s*138|138\s*ni\s*act|चेक\s*बाउंस|धारा\s*138)/i,
      level: "critical",
      icon: "🔴",
      title: "Statutory Limitation Notice: 30-Day & 15-Day Windows Active (NI Act Section 138)",
      detail: "Demand notice must be dispatched within 30 days of bank bounce memo. The drawer has 15 days to pay from receipt. If unpaid, criminal complaint must be filed in Court within the subsequent 30 days."
    },
    {
      regex: /(?:cyber\s*fraud|online\s*fraud|bank\s*fraud|scam|money\s*deducted|otp\s*fraud|साइबर\s*फ्रॉड|पैसे\s*कट\s*गए|1930)/i,
      level: "critical",
      icon: "⚡",
      title: "Immediate Golden Hours Fraud Alert: Call Helpline 1930",
      detail: "Dial national helpline 1930 immediately or register at cybercrime.gov.in within 2-4 hours to invoke emergency financial hold and freeze stolen funds."
    },
    {
      regex: /(?:arrest|bail|anticipatory\s*bail|police\s*custody|lockup|गिरफ्तारी|जमानत|थाने\s*में\s*बंद)/i,
      level: "critical",
      icon: "🚨",
      title: "Liberty Safeguard: Mandatory 24-Hour Production Before Magistrate",
      detail: "Under Article 22(2) of Constitution & Section 58 BNSS, arrested person must be produced before nearest Judicial Magistrate within 24 hours of arrest. Right to legal counsel is guaranteed under Article 22(1)."
    },
    {
      regex: /(?:domestic\s*violence|threat|assault|beating|घरेलू\s*हिंसा|जान\s*से\s*मारने|धमकी)/i,
      level: "critical",
      icon: "🛡️",
      title: "Emergency Protection Alert: Dial 112 / Women Helpline 181",
      detail: "Immediate police emergency response is reachable at 112. Women helpline 181 provides protection officers and shelter home access under the PWDV Act."
    },
    {
      regex: /(?:consumer\s*forum|consumer\s*court|defective\s*goods|deficiency\s*in\s*service|उपभोक्ता)/i,
      level: "advisory",
      icon: "⏳",
      title: "Statutory Limitation: 2 Years under Consumer Protection Act 2019",
      detail: "Consumer complaints before District Consumer Commission must be filed within 2 years from date of cause of action (Sec 69 CPA 2019)."
    }
  ];

  function isInformationalQuery(text) {
    if (!text) return false;
    const lower = text.toLowerCase().trim();
    return /^(?:what\s+is|what\s+are|define|definition\s+of|meaning\s+of|explain|kya\s+hota\s+hai|kya\s+hoti\s+hai|kya\s+h|kyab\s+hota\s+hai|samjhao|batao\s+kya)/i.test(lower) ||
           /(?:kya\s+hota\s+hai|kya\s+hoti\s+hai|kya\s+hai\??$|meaning\s+kya\s+hai|definition\s+kya\s+hai)/i.test(lower);
  }

  function detectUrgency(text) {
    if (!text) return null;
    if (isInformationalQuery(text)) return null;
    for (const rule of URGENCY_RULES) {
      if (rule.regex.test(text)) return rule;
    }
    return null;
  }

  function renderUrgencyMeter(node, answer, question) {
    const card = node.querySelector(".urgency-meter-card");
    if (card) {
      card.classList.add("hidden");
      card.replaceChildren();
    }
  }


  // Read-aloud playback for individual chat answers.
  let activeSpeakingNode = null;


  let speechGen = 0;
  let voiceCache = new Map();
  if ("speechSynthesis" in window) {
    window.speechSynthesis.onvoiceschanged = () => voiceCache.clear();
  }

  function pickVoice(lang) {
    const key = (lang || "hi-IN").toLowerCase();
    if (voiceCache.has(key)) return voiceCache.get(key);
    const voices = window.speechSynthesis.getVoices();
    if (!voices.length) return null; // not loaded yet; do not cache
    const prefix = key.slice(0, 2);
    const rank = (v) => {
      const n = v.name.toLowerCase();
      let score = 0;
      if (v.lang.toLowerCase().replace("_", "-") === key) score += 4;
      if (/natural|online|neural/.test(n)) score += 3; // Edge neural voices sound the most human
      if (/google/.test(n)) score += 2;
      if (/india|\bin\b/.test(n)) score += 1;
      return score;
    };
    const pool = voices.filter((v) => v.lang.toLowerCase().startsWith(prefix));
    const best = pool.sort((a, b) => rank(b) - rank(a))[0]
      || voices.find((v) => v.lang.includes("IN") || v.name.includes("India"))
      || null;
    if (best) voiceCache.set(key, best);
    return best;
  }

  function cleanForSpeech(text) {
    return String(text || "")
      .replace(/```[\s\S]*?```/g, " ")
      .replace(/^#{1,6}\s+/gm, "")
      .replace(/\*\*(.*?)\*\*/g, "$1")
      .replace(/[*_#`>]/g, "")
      .replace(/\[(?:Source|Sources|स्रोत)[^\]]*\]/gi, "")
      .replace(/\(\s*(?:Source|Sources)[^)]*\)/gi, "")
      .replace(/https?:\/\/\S+/g, "")
      .replace(/\p{Extended_Pictographic}/gu, "")
      .replace(/\s+/g, " ")
      .trim();
  }

  // Chrome silently stops a single long utterance after ~15s, so speech always goes out as
  // sentence-sized chunks. This also lets a barge-in cut the agent off mid-answer promptly.
  function splitForSpeech(text, maxLen = 170) {
    const sentences = text.split(/(?<=[.!?।॥])\s+/);
    const out = [];
    for (let s of sentences) {
      s = s.trim();
      while (s.length > maxLen) {
        let cut = s.lastIndexOf(",", maxLen);
        if (cut < 60) cut = s.lastIndexOf(" ", maxLen);
        if (cut < 60) cut = maxLen;
        out.push(s.slice(0, cut + 1).trim());
        s = s.slice(cut + 1).trim();
      }
      if (s) out.push(s);
    }
    return out;
  }

  function speakText(text, lang = "hi-IN", onStart, onEnd, opts = {}) {
    if (!("speechSynthesis" in window)) return null;
    const synth = window.speechSynthesis;
    const cleanText = cleanForSpeech(text);
    if (!cleanText) return null;
    if (opts.interrupt !== false) synth.cancel();

    // A newer speakText()/cancel supersedes this one; its late onend/onerror must not fire callbacks.
    const gen = ++speechGen;
    const chunks = splitForSpeech(cleanText);
    const voice = pickVoice(lang);
    let remaining = chunks.length;
    let started = false;
    let finished = false;
    const finish = () => {
      if (finished || gen !== speechGen) return;
      finished = true;
      if (onEnd) onEnd();
    };
    let last = null;
    for (const chunk of chunks) {
      const utterance = new SpeechSynthesisUtterance(chunk);
      utterance.lang = lang;
      utterance.rate = opts.rate || 0.96; // articulate, unhurried lawyer pace
      utterance.pitch = 1.0;
      if (voice) utterance.voice = voice;
      utterance.onstart = () => {
        if (started || gen !== speechGen) return;
        started = true;
        if (onStart) onStart();
      };
      const done = () => { remaining -= 1; if (remaining <= 0) finish(); };
      utterance.onend = done;
      utterance.onerror = done;
      synth.speak(utterance);
      last = utterance;
    }
    return last;
  }


  function speakMessageAnswer(node, button) {
    if (window.speechSynthesis && window.speechSynthesis.speaking) {
      window.speechSynthesis.cancel();
      if (activeSpeakingNode) {
        const oldBtn = activeSpeakingNode.querySelector(".speak-answer");
        if (oldBtn) oldBtn.textContent = "🔊 Suniye";
      }
      if (activeSpeakingNode === node) {
        activeSpeakingNode = null;
        return;
      }
    }
    activeSpeakingNode = node;
    const content = node.querySelector(".message-content")?.textContent ||
                    node.querySelector(".answer-structure")?.textContent || "";
    button.textContent = "⏹️ Rokein";
    const selectedLang = (els.language?.value || "hinglish").toLowerCase();
    speakText(
      content,
      SPEECH_LANG_MAP[selectedLang] || "hi-IN",
      () => { button.textContent = "⏹️ Rokein"; },
      () => {
        button.textContent = "🔊 Suniye";
        activeSpeakingNode = null;
      }
    );
  }

  // --- Interactive Legal Citations Extractor & Hover Cards ---
  const CITATION_STATUTE_INFO = {
    "bns": "Bharatiya Nyaya Sanhita, 2023 (Substantive Criminal Code)",
    "bnss": "Bharatiya Nagarik Suraksha Sanhita, 2023 (Criminal Procedure Code)",
    "bsa": "Bharatiya Sakshya Adhiniyam, 2023 (Evidence Code)",
    "ni act": "Negotiable Instruments Act, 1881 (Cheque Bounce & Commercial Paper)",
    "cpc": "Code of Civil Procedure, 1908 (Civil Litigation Procedure)",
    "constitution": "Constitution of India (Supreme Law of the Land)",
    "consumer": "Consumer Protection Act, 2019 (Consumer Rights & Forums)"
  };

  function extractCitations(text) {
    if (!text) return [];
    const citations = [];
    const seen = new Set();
    const patterns = [
      { regex: /\b(BNS|Bharatiya Nyaya Sanhita)\s*(?:Section|Sec\.?|s\.)?\s*(\d{1,4}[A-Z]?)\b/gi, act: "BNS" },
      { regex: /\b(BNSS|Bharatiya Nagarik Suraksha Sanhita)\s*(?:Section|Sec\.?|s\.)?\s*(\d{1,4}[A-Z]?)\b/gi, act: "BNSS" },
      { regex: /\b(BSA|Bharatiya Sakshya Adhiniyam)\s*(?:Section|Sec\.?|s\.)?\s*(\d{1,4}[A-Z]?)\b/gi, act: "BSA" },
      { regex: /\b(?:Section|Sec\.?|धारा|कलम)\s*(\d{1,4}[A-Z]?)\s*(?:of\s+the\s+)?(NI Act|Negotiable Instruments Act|Consumer Protection Act|CPC|CrPC|IPC|Contract Act|RERA)\b/gi, flipped: true },
      { regex: /\b(?:Article|Art\.?|अनुच्छेद)\s*(\d{1,3}[A-Z]?)\b(?:\s*(?:of\s+the\s+)?(?:Indian\s+)?Constitution)?/gi, act: "Constitution" }
    ];

    for (const p of patterns) {
      let match;
      while ((match = p.regex.exec(text)) !== null) {
        let label = "";
        let act = p.act || "";
        if (p.flipped) {
          label = `Section ${match[1]} ${match[2]}`;
          act = match[2];
        } else if (p.act === "Constitution") {
          label = `Article ${match[1]}`;
        } else {
          label = `${p.act} Sec ${match[2]}`;
        }
        if (!seen.has(label)) {
          seen.add(label);
          citations.push({ label, act, match: match[0] });
        }
      }
    }
    return citations.slice(0, 6);
  }

  function renderCitationPills(node, answer) {
    const row = node.querySelector(".citation-pills-row");
    if (!row) return;
    const citations = extractCitations(answer);
    if (!citations.length) {
      row.classList.add("hidden");
      return;
    }
    row.replaceChildren();
    citations.forEach((c) => {
      const pill = document.createElement("span");
      pill.className = "citation-pill";
      pill.textContent = `§ ${c.label}`;
      const tooltip = CITATION_STATUTE_INFO[c.act.toLowerCase()] || "Indian Statutory Law";
      pill.title = tooltip;
      pill.addEventListener("click", () => {
        sendQuestion(`Explain ${c.label} in detail under Indian law.`);
      });
      row.appendChild(pill);
    });
    row.classList.remove("hidden");
  }

  // --- Split-Screen Live Draft Editor & Document Workspace Preview ---
  let activeDraftData = null;

  function openDraftWorkspace(title, text, meta = {}) {
    activeDraftData = { title, text, meta };
    if (els.draftWorkspaceTitle) els.draftWorkspaceTitle.textContent = title || "Legal Document Workspace";
    if (els.draftLiveEditor) els.draftLiveEditor.innerText = text || "";
    if (els.draftMetaSection) {
      els.draftMetaSection.replaceChildren();
      if (meta.language) {
        const langChip = document.createElement("span");
        langChip.className = "pill";
        langChip.textContent = `🌐 ${meta.language.toUpperCase()}`;
        els.draftMetaSection.appendChild(langChip);
      }
      if (meta.document_type) {
        const typeChip = document.createElement("span");
        typeChip.className = "pill verified";
        typeChip.textContent = `⚖️ ${meta.document_type}`;
        els.draftMetaSection.appendChild(typeChip);
      }
      const editableChip = document.createElement("span");
      editableChip.className = "pill";
      editableChip.textContent = "✏️ Live Editable";
      els.draftMetaSection.appendChild(editableChip);
    }
    const urgency = detectUrgency(text);
    if (els.draftUrgencyBanner) {
      if (urgency) {
        els.draftUrgencyBanner.className = `draft-urgency-banner ${urgency.level}`;
        els.draftUrgencyBanner.textContent = `${urgency.icon} ${urgency.title}`;
        els.draftUrgencyBanner.classList.remove("hidden");
      } else {
        els.draftUrgencyBanner.classList.add("hidden");
      }
    }
    els.draftWorkspace?.classList.remove("hidden");
    els.appShell?.classList.add("split-workspace");
    els.openDraftWorkspaceBtn?.classList.remove("hidden");
  }

  function closeDraftWorkspace() {
    const text = els.draftLiveEditor?.innerText;
    if (activeDraftData && typeof text === "string" && text !== activeDraftData.text) {
      activeDraftData.text = text;
      setStatus("Workspace edits are kept in this tab. Use the draft review editor to save changes for PDF export.");
    }
    els.draftWorkspace?.classList.add("hidden");
    els.appShell?.classList.remove("split-workspace");
  }

  function resetConversationPanels() {
    activeDraftData = null;
    closeDraftWorkspace();
    if (els.draftLiveEditor) els.draftLiveEditor.textContent = "";
    els.draftMetaSection?.replaceChildren();
    if (els.draftWorkspaceTitle) els.draftWorkspaceTitle.textContent = "";
    state.uploadJob = null;
    hideUploadProgress();
    setUploadStatus("");
  }

  function copyDraftText() {
    const text = els.draftLiveEditor?.innerText || "";
    if (text) {
      navigator.clipboard?.writeText(text);
      setStatus("Document text copied to clipboard.");
    }
  }

  function downloadDraftText() {
    const text = els.draftLiveEditor?.innerText || "";
    if (!text) return;
    const title = (els.draftWorkspaceTitle?.textContent || "legal_document").replace(/[^a-zA-Z0-9_-]/g, "_");
    const blob = new Blob([text], { type: "text/plain;charset=utf-8" });
    const href = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = href;
    a.download = `${title}.txt`;
    a.click();
    URL.revokeObjectURL(href);
    setStatus("Document downloaded.");
  }

  function configureWorkspacePreview(node, result, answer) {
    const btn = node.querySelector(".workspace-open-button");
    if (!btn) return;

    let docTitle = "";
    let docText = "";
    const meta = {
      language: result.detected_language || els.language?.value || "english",
      document_type: result.workflow_name || result.conversation_intent || "Legal Document"
    };

    if (result.draft) {
      docTitle = result.draft.title || result.draft.template_name || "Legal Notice / Agreement";
      docText = result.draft.full_text || "";
      if (!docText && result.draft.sections) {
        docText = Object.entries(result.draft.sections)
          .map(([k, v]) => `${k.toUpperCase()}\n${v}`)
          .join("\n\n");
      }
      if (!docText) docText = answer;
    } else if (result.artifact?.kind === "draft") {
      docTitle = result.artifact?.label || "Legal Document Draft";
      docText = answer;
    }

    if (docText && (result.draft || docText.length > 250)) {
      btn.classList.remove("hidden");
      btn.onclick = () => {
        openDraftWorkspace(docTitle || "Legal Document Draft", docText, meta);
      };
      if (result.draft?.draft_id && result.draft?.stage === "preview_ready") {
        openDraftWorkspace(docTitle, docText, meta);
      }
    } else {
      btn.classList.add("hidden");
    }
  }

  function renderResult(node, result) {
    node.classList.remove("pending");
    node.querySelector(".legal-thinking-indicator")?.remove();
    node.querySelector(".answer-structure").replaceChildren();
    const answer = cleanAnswer(result.answer, result.general_knowledge_used) || "No answer was returned.";
    const content = node.querySelector(".message-content");
    content.dir = "auto";
    node.dataset.messageId = result.message_id || "";
    node.dataset.question = node.dataset.question || "";
    const isDocQa = /document/i.test(result.workflow_name || result.conversation_intent || "") && !result.draft;
    if (isDocQa && renderAnswerStructure(node, answer, result, answerLanguage(result, node.dataset.question))) {
      content.textContent = "";
    } else {
      renderLawyerDocument(content, answer);
    }
    configureDetailsForm(node, answer, result);
    configureArtifactDownload(node, result.artifact);
    configureDraftPreview(node, result);
    renderUrgencyMeter(node, answer, node.dataset.question);
    renderCitationPills(node, answer);
    configureWorkspacePreview(node, result, answer);
    const warning = node.querySelector(".answer-warning");
    if (result.general_knowledge_used) {
      const language = String(result.detected_language || "").toLowerCase();
      warning.textContent = language === "hindi"
        ? "सामान्य जानकारी — उपयोग से पहले वर्तमान कानून या किसी योग्य अधिवक्ता से पुष्टि करें।"
        : language === "hinglish"
          ? "General information — use karne se pehle current law ya qualified advocate se verify karein."
          : "General information — verify against current law or with a qualified advocate before relying on it.";
      warning.classList.remove("hidden");
    }
    const meta = node.querySelector(".answer-meta");
    meta.replaceChildren();
    const addPill = (text, kind = "") => {
      const pill = document.createElement("span"); pill.className = `pill ${kind}`; pill.textContent = text; meta.appendChild(pill);
    };
    if (hasVerifiedEvidence(result)) {
      const labels = state.workflowLocales?.[answerLanguage(result, node.dataset.question)] || {};
      addPill(labels.verified || "📚", "verified");
      const confidence = Number.isFinite(result.overall_confidence)
        ? Math.min(result.confidence, result.overall_confidence) : result.confidence;
      if (Number.isFinite(confidence)) addPill(`${Math.round(confidence * 100)}%`);
    }
    if (Number.isFinite(result.latency_ms)) addPill(`${(result.latency_ms / 1000).toFixed(1)}s`);
    if (result.cache_hit) addPill("Fast cached result");

    const actions = node.querySelector(".message-actions");
    actions.classList.remove("hidden");

    scrollToEnd();
  }

  function answerLanguage(result, question = "") {
    const explicit = els.language.value;
    if (explicit) return explicit;
    const text = `${question} ${result.answer || ""}`;
    if (/[\u0900-\u097F]/.test(text)) return "hindi";
    // Detectors can classify Roman Hindi as English; user wording should win
    // for presentation labels, so a Hinglish answer never gets English cards.
    if (/\b(?:mera|meri|mere|mujhe|kya|kaise|hai|hain|aur|btao|batao|tum|aap|biwi|patni|nam|naam|sawaal|krna|karo)\b/i.test(text)) return "hinglish";
    const detected = String(result.detected_language || "").toLowerCase();
    return state.workflowLocales?.[detected] || ["hindi", "hinglish", "english"].includes(detected) ? detected : "english";
  }

  function hasVerifiedEvidence(result) {
    if (result.draft || result.workflow_name || result.current_step || result.requires_confirmation || result.general_knowledge_used || result.no_verified_context) return false;
    const sources = result.sources || [];
    return sources.length > 0 && sources.every((source) => source.verification_status === "verified");
  }

  function configureDraftPreview(node, result) {
    const draft = result.draft;
    if (!draft) return;
    const target = node.querySelector(".answer-structure");
    const labels = draft.ui_text || state.workflowLocales?.[draft.document_language] || {};
    const card = document.createElement("section"); card.className = "draft-review-card";
    card.dir = ["urdu", "sindhi", "kashmiri"].includes(draft.document_language) ? "rtl" : "ltr";
    const title = document.createElement("strong"); title.textContent = labels.review || "✓";
    if (draft.review_status === "pending") title.textContent += ` — ${labels.review_pending || labels.missing || "⚠"}`;
    card.appendChild(title);
    const languageLabel = document.createElement("label");
    languageLabel.textContent = labels.language || "🌐";
    const language = els.language.cloneNode(true); language.removeAttribute("id");
    language.value = draft.document_language || "english";
    language.disabled = !draft.draft_id && draft.stage !== "confirm_summary";
    languageLabel.appendChild(language); card.appendChild(languageLabel);
    const facts = document.createElement("details");
    const factsTitle = document.createElement("summary"); factsTitle.textContent = labels.supplied_facts || labels.review;
    facts.appendChild(factsTitle);
    for (const [key, value] of Object.entries(draft.supplied_facts || draft.fields || {})) {
      const item = document.createElement("p"); item.textContent = `${draft.field_labels?.[key] || humanizeKey(key)}: ${value}`; facts.appendChild(item);
    }
    card.appendChild(facts);
    if ((draft.changed_fields || []).length) {
      const changes = document.createElement("p"); changes.textContent = `${labels.facts_changed || labels.review}: ${draft.changed_fields.map(key => draft.field_labels?.[key] || key).join(", ")}`; card.appendChild(changes);
    }
    for (const [key, change] of Object.entries(draft.source_changes || {})) {
      const item = document.createElement("p"); item.textContent = `${draft.field_labels?.[key] || key}: ${change.before || "—"} → ${change.after || "—"}`; card.appendChild(item);
    }
    const languageReview = document.createElement("p"); languageReview.textContent = labels.native_review_pending || labels.language; card.appendChild(languageReview);
    if ((draft.content_missing_fields || []).length) {
      const completeness = document.createElement("details");
      const heading = document.createElement("summary"); heading.textContent = labels.content_details || labels.missing; completeness.appendChild(heading);
      for (const key of draft.content_missing_fields) {
        const question = document.createElement("p"); question.textContent = draft.field_labels?.[key] || labels.missing; completeness.appendChild(question);
      }
      const guidance = document.createElement("p"); guidance.textContent = labels.content_optional || labels.missing; completeness.appendChild(guidance);
      card.appendChild(completeness);
    }
    if ((draft.critical_missing_fields || draft.unresolved_fields || []).length || (draft.review_findings || draft.audit_findings || []).length) {
      const warning = document.createElement("div"); warning.className = "draft-review-warning";
      const heading = document.createElement("strong"); heading.textContent = labels.missing || "⚠";
      warning.appendChild(heading);
      for (const key of draft.critical_missing_fields || draft.unresolved_fields || []) {
        const item = document.createElement("p"); item.textContent = draft.field_labels?.[key] || "…"; warning.appendChild(item);
      }
      for (const finding of draft.review_findings || draft.audit_findings || []) {
        const item = document.createElement("p"); item.textContent = [finding.detail, finding.excerpt].filter(Boolean).join(": ") || "⚠"; warning.appendChild(item);
      }
      card.appendChild(warning);
    }
    if (draft.stage === "confirm_summary") {
      const confirm = document.createElement("button"); confirm.type = "button";
      confirm.textContent = `✓ ${labels.review || ""}`;
      confirm.addEventListener("click", () => { facts.open = !facts.open; });
      card.appendChild(confirm);
      const generate = document.createElement("button"); generate.type = "button";
      generate.textContent = draft.document_language === "hindi" ? "मसौदा बनाएँ" : "Generate draft";
      generate.addEventListener("click", () => sendQuestion(`generate draft in ${language.value || draft.document_language}`));
      card.appendChild(generate);
    }
    if (draft.draft_id && (Object.keys(draft.field_labels || {}).length || Object.keys(draft.sections || {}).length)) {
      const editor = document.createElement("details");
      editor.className = "draft-editor";
      const summary = document.createElement("summary"); summary.textContent = labels.edit || "✎"; editor.appendChild(summary);
      const inputs = [];
      const sectionInputs = [];
      for (const key of Object.keys(draft.field_labels || draft.fields || {})) {
        const value = draft.fields?.[key] || "";
        const label = document.createElement("label"); label.textContent = draft.field_labels?.[key] || humanizeKey(key);
        const input = document.createElement("textarea"); input.value = value; input.rows = Math.min(8, Math.max(2, value.split("\n").length));
        label.appendChild(input); editor.appendChild(label); inputs.push([key, input]);
      }
      for (const [key, value] of Object.entries(draft.sections || {})) {
        const label = document.createElement("label"); label.textContent = draft.section_labels?.[key] || humanizeKey(key);
        const input = document.createElement("textarea"); input.value = value; input.dir = "auto"; input.rows = Math.min(12, Math.max(3, value.split("\n").length));
        label.appendChild(input); editor.appendChild(label); sectionInputs.push([key, input]);
      }
      const save = document.createElement("button"); save.type = "button"; save.textContent = labels.save || "✓";
      save.addEventListener("click", async () => {
        const fields = Object.fromEntries(inputs.filter(([key, input]) => input.value !== (draft.fields?.[key] || "")).map(([key, input]) => [key, input.value]));
        const sections = Object.fromEntries(sectionInputs.filter(([key, input]) => input.value !== (draft.sections?.[key] || "")).map(([key, input]) => [key, input.value]));
        const targetLanguage = language.value || draft.document_language;
        if (!Object.keys(fields).length && !Object.keys(sections).length && targetLanguage === draft.document_language) return;
        save.disabled = true;
        try {
          const response = await fetch("/draft/edit", { method: "POST", headers: headers(), body: JSON.stringify({ draft_id: draft.draft_id, session_id: state.sessionId, fields, sections, expected_version: draft.version, target_language: targetLanguage }) });
          const payload = await response.json();
          if (!response.ok) throw new Error(payload.error?.message || labels.missing || "⚠");
          const updated = { ...result, answer: payload.full_text, draft: { ...draft, disclaimer: payload.disclaimer, fields: payload.fields, version: payload.version, section_labels: payload.section_labels, field_labels: payload.field_labels, unresolved_fields: payload.unresolved_fields, sections: payload.sections, full_text: payload.full_text, audit_findings: payload.audit_findings, document_language: payload.language, ui_text: payload.ui_text || labels } };
          Object.assign(updated.draft, { review_status: payload.review_status, critical_missing_fields: payload.critical_missing_fields, review_findings: payload.review_findings, supplied_facts: payload.supplied_facts, native_review_status: payload.native_review_status, source_changes: payload.source_changes, changed_fields: Object.keys(fields) });
          Object.assign(updated.draft, { content_status: payload.content_status, content_missing_fields: payload.content_missing_fields, content_questions: payload.content_questions });
          renderResult(node, updated); setStatus(labels.save || "✓");
        } catch (error) { setStatus(error.message, true); }
        finally { save.disabled = false; }
      });
      editor.appendChild(save); card.appendChild(editor);
      for (const fmt of draft.available_export_formats || []) {
        const button = document.createElement("button"); button.type = "button"; button.textContent = `↓ ${fmt.toUpperCase()}`;
        button.addEventListener("click", () => downloadArtifact({ kind: "draft", draft_id: draft.draft_id, fmt, download_path: "/draft/export" }, button).catch((error) => setStatus(error.message, true)));
        card.appendChild(button);
      }
    }
    const disclaimer = draft.disclaimer;
    if (draft.draft_id && disclaimer) {
      const note = document.createElement("p"); note.className = "draft-disclaimer"; note.dir = "auto"; note.textContent = disclaimer; card.appendChild(note);
    }
    target.appendChild(card);
  }

  function humanizeKey(key) {
    return String(key).replace(/_/g, " ").replace(/^./, (letter) => letter.toUpperCase());
  }

  function structureLabels(language) {
    if (language === "hindi") return { summary: "मुख्य जानकारी", next: "अगले कदम", detail: "विस्तृत जानकारी" };
    if (language === "hinglish") return { summary: "Mukhya Jankari", next: "Agle Kadam", detail: "Zaroori Niyam" };
    return { summary: "Summary", next: "What to do next", detail: "More detail" };
  }

  function renderAnswerStructure(node, answer, result, language) {
    const target = node.querySelector(".answer-structure"); target.replaceChildren();
    const normalized = String(answer || "").replace(/\r/g, "").trim();
    // Render document prose without HTML injection or sentence-based splitting.
    // Headings and quotes retain the order and page references supplied by QA.
    if (/document/i.test(result.workflow_name || result.conversation_intent || "") && !result.draft) {
      for (const block of normalized.split(/\n\s*\n/)) {
        const item = document.createElement(/^>/.test(block) ? "blockquote" : "p");
        const heading = /^#{1,6}\s+/.test(block);
        item.textContent = block.replace(/^#{1,6}\s+/gm, "").replace(/^>\s?/gm, "").replace(/^[-*]\s+/gm, "• ");
        if (heading) item.className = "document-heading";
        item.dir = "auto"; target.appendChild(item);
      }
      for (const action of result.allowed_actions || []) {
        const button = document.createElement("button"); button.type = "button";
        button.className = "toolbar-button"; button.textContent = action;
        button.addEventListener("click", () => sendQuestion(action)); target.appendChild(button);
      }
      for (const citation of result.citations || []) {
        if (!citation.document_id || !/^\d+$/.test(String(citation.page))) continue;
        const button = document.createElement("button"); button.type = "button";
        button.className = "toolbar-button"; button.textContent = `PDF · ${citation.page}`;
        button.addEventListener("click", async () => {
          try {
            const query = new URLSearchParams({ session_id: state.sessionId });
            const response = await authedFetch(`/documents/${encodeURIComponent(citation.document_id)}/original?${query}`);
            if (!response.ok) throw new Error("The original PDF could not be opened.");
            const url = URL.createObjectURL(await response.blob());
            const viewer = document.createElement("iframe"); viewer.src = `${url}#page=${citation.page}`;
            viewer.title = `PDF ${citation.page}`; viewer.className = "document-page-viewer";
            target.appendChild(viewer);
            setTimeout(() => URL.revokeObjectURL(url), 300000);
          } catch (error) { setStatus(error.message, true); }
        });
        target.appendChild(button);
      }
      return true;
    }
    // A generated legal document and a draft questionnaire must remain in
    // their original order.  Splitting them into "summary" cards makes the
    // actual document look incomplete and hides the fields a user must answer.
    if (result.draft || result.workflow_name || result.current_step || result.requires_confirmation) return false;
    const sections = [];
    const labels = structureLabels(language);
    const stepMatch = normalized.match(/(?:^|\n)\s*(?:\d+[.)]|[-•*])\s+([\s\S]+)/m);
    if (stepMatch && normalized.length > 280) {
      const first = normalized.slice(0, stepMatch.index).trim();
      const steps = normalized.slice(stepMatch.index).trim();
      if (first) sections.push([labels.summary, first, ""]);
      sections.push([labels.next, steps, "next"]);
    } else if (normalized.length > 700) {
      const paragraphs = normalized.split(/\n\s*\n/);
      if (paragraphs.length >= 2) {
        sections.push([labels.summary, paragraphs[0].trim(), ""]);
        sections.push([labels.detail, paragraphs.slice(1).join("\n\n").trim(), ""]);
      } else {
        const sentences = normalized.split(/(?<=[.!?।])\s+/);
        sections.push([labels.summary, sentences.slice(0, 3).join(" "), ""]);
        sections.push([labels.detail, sentences.slice(3).join(" "), ""]);
      }
    }
    for (const [title, body, kind] of sections) {
      const section = document.createElement("section"); section.className = `answer-section ${kind}`;
      const heading = document.createElement("strong"); heading.textContent = title;
      section.appendChild(heading);

      const rawBlocks = body.split(/\n+/).map(l => l.trim()).filter(Boolean);
      let currentList = null;
      for (const block of rawBlocks) {
        const bulletMatch = block.match(/^(?:[-*•]|\d+[.)])\s+(.+)$/);
        if (bulletMatch) {
          if (!currentList) {
            currentList = document.createElement("ul");
            currentList.className = "answer-bullet-list";
            section.appendChild(currentList);
          }
          const li = document.createElement("li");
          li.textContent = bulletMatch[1];
          currentList.appendChild(li);
        } else {
          currentList = null;
          const p = document.createElement("p");
          p.textContent = block;
          section.appendChild(p);
        }
      }
      target.appendChild(section);
    }
    return sections.length > 0;
  }

  function extractRequestedDetails(answer, result) {
    if (result.draft?.missing_fields?.length && result.draft.field_labels) {
      return result.draft.missing_fields.map((key) => result.draft.field_labels[key]).filter(Boolean);
    }
    if (result.draft || result.workflow_name || result.current_step || result.requires_confirmation) {
      const normalized = String(answer || "").replace(/\r/g, "");
      if (!/(?:details?|information|particulars|जानकारी|विवरण)/i.test(normalized)) return [];
      const fields = [];
      const matcher = /^\s*\d+[.)]\s*([^\n:]{2,110})(?::\s*[^\n]*)?\s*$/gm;
      let match;
      while ((match = matcher.exec(normalized))) {
        const label = match[1].replace(/[*_]/g, "").trim();
        if (label && !fields.includes(label)) fields.push(label);
      }
      return fields.length >= 2 && fields.length <= 12 ? fields : [];
    }
    return [];
  }

  function configureDetailsForm(node, answer, result) {
    const fields = extractRequestedDetails(answer, result);
    const button = node.querySelector(".details-form-button");
    if (result.draft?.ui_text?.missing) button.textContent = result.draft.ui_text.missing;
    button.classList.toggle("hidden", fields.length === 0);
    if (fields.length) { button.dataset.fields = JSON.stringify(fields); button.dataset.uiText = JSON.stringify(result.draft?.ui_text || {}); }
    else delete button.dataset.fields;
  }

  function configureArtifactDownload(node, artifact) {
    const button = node.querySelector(".artifact-download-button");
    const safePath = artifact && typeof artifact.download_path === "string" ? safeUrl(artifact.download_path) : "";
    const sameOrigin = safePath && new URL(safePath).origin === location.origin;
    button.classList.toggle("hidden", !sameOrigin);
    if (sameOrigin) {
      button.textContent = artifact.label || "Download file";
      button.dataset.artifact = JSON.stringify(artifact);
    } else delete button.dataset.artifact;
  }

  async function downloadArtifact(artifact, button) {
    const endpoint = safeUrl(artifact.download_path);
    if (!endpoint || new URL(endpoint).origin !== location.origin) throw new Error("This download link is not available.");
    button.disabled = true; const previousLabel = button.textContent; button.textContent = "Preparing download…";
    try {
      let response;
      if (artifact.kind === "draft") {
        response = await fetch(endpoint, { method: "POST", headers: headers(), body: JSON.stringify({ draft_id: artifact.draft_id, format: artifact.fmt, session_id: state.sessionId }) });
      } else {
        const url = new URL(endpoint);
        if (artifact.fmt) url.searchParams.set("fmt", artifact.fmt);
        if (artifact.session_id || state.sessionId) url.searchParams.set("session_id", artifact.session_id || state.sessionId);
        response = await fetch(url, { headers: state.accessToken ? { Authorization: `Bearer ${state.accessToken}` } : {} });
      }
      if (!response.ok) throw new Error("The file could not be downloaded. Please try again.");
      const blob = await response.blob(); const href = URL.createObjectURL(blob); const link = document.createElement("a");
      let downloadName = artifact.filename || `${artifact.kind || "document"}.${artifact.fmt || "pdf"}`;
      const disposition = response.headers.get("content-disposition");
      if (disposition && disposition.includes("filename=")) {
        const match = disposition.match(/filename[^;=\n]*=((['"]).*?\2|[^;\n]*)/);
        if (match && match[1]) downloadName = match[1].replace(/['"]/g, "").trim();
      }
      link.href = href; link.download = downloadName; link.click(); URL.revokeObjectURL(href);
      setStatus("Download started.");
    } finally { button.disabled = false; button.textContent = previousLabel; }
  }

  function openDetailsForm(fields, labels = {}) {
    els.detailsFields.replaceChildren();
    if (labels.missing) {
      els.detailsDialog.querySelector("h2").textContent = labels.missing;
      els.detailsDialog.querySelector(".eyebrow").textContent = labels.edit;
      els.detailsDialog.querySelector("p").textContent = "";
      els.detailsForm.querySelector("button[type='submit']").textContent = labels.save;
    }
    fields.forEach((label, index) => {
      const field = document.createElement("label");
      field.textContent = `${index + 1}. ${label}`;
      const input = document.createElement("textarea");
      input.name = `detail-${index}`; input.required = true; input.rows = 2;
      input.dataset.label = label;
      input.placeholder = label;
      field.appendChild(input); els.detailsFields.appendChild(field);
    });
    els.detailsDialog.showModal();
    els.detailsFields.querySelector("textarea")?.focus();
  }

  function cleanAnswer(answer, generalKnowledgeUsed = false) {
    let text = String(answer || "").replace(/\r/g, "");
    text = text.replace(/\\([.)>])/g, "$1");
    text = text.replace(/\\_([^_\n]+)\\_/g, "$1");
    if (generalKnowledgeUsed) {
      text = text.replace(/^\s*General Legal Knowledge\s*(?:\([^\n]*\))?\s*/i, "");
      text = text.replace(/\s*This answer is based on general legal knowledge and has NOT been verified against[\s\S]*$/i, "");
      text = text.replace(/\s*Yeh jawab general legal knowledge par based hai aur isse[\s\S]*$/i, "");
      text = text.replace(/\s*यह उत्तर सामान्य कानूनी जानकारी पर आधारित है और इसे[\s\S]*$/i, "");
    }
    return text.trim();
  }

  function cleanStreamingAnswer(answer) {
    const text = String(answer || "").replace(/\r/g, "");
    const trimmed = text.trimStart();
    const label = "general legal knowledge";
    if (label.startsWith(trimmed.toLowerCase())) return "";
    if (/^general legal knowledge/i.test(trimmed)) {
      const completeHeader = /^General Legal Knowledge\s*(?:\([^)]*\))?\s*/i.exec(trimmed);
      if (completeHeader && (trimmed.includes(")") || trimmed.length > 140)) return cleanAnswer(trimmed.slice(completeHeader[0].length), true);
      return "";
    }
    return cleanAnswer(text, true);
  }

  // `crypto.randomUUID` exists only in secure contexts (https or localhost). The
  // server also listens on the LAN over plain http, where it is undefined and
  // the first question used to throw and leave the UI locked. getRandomValues
  // is available everywhere, so fall back to an RFC 4122 v4 id built from it.
  function newSessionId() {
    if (typeof crypto.randomUUID === "function") return crypto.randomUUID();
    const bytes = crypto.getRandomValues(new Uint8Array(16));
    bytes[6] = (bytes[6] & 0x0f) | 0x40; bytes[8] = (bytes[8] & 0x3f) | 0x80;
    const hex = [...bytes].map((byte) => byte.toString(16).padStart(2, "0"));
    return `${hex.slice(0, 4).join("")}-${hex.slice(4, 6).join("")}-${hex.slice(6, 8).join("")}-${hex.slice(8, 10).join("")}-${hex.slice(10).join("")}`;
  }

  function ensureSessionId() {
    if (!state.sessionId) {
      state.sessionId = newSessionId();
      sessionStorage.setItem("vakilsetu_session_id", state.sessionId);
    }
    return state.sessionId;
  }

  // --- Private documents: upload with progress, choose the active one, delete ---

  function authHeaders() { return state.accessToken ? { Authorization: `Bearer ${state.accessToken}` } : {}; }

  // One request, retried once with a fresh token if the access token expired.
  async function authedFetch(url, options = {}) {
    const send = () => fetch(url, { ...options, headers: { ...(options.headers || {}), ...authHeaders() } });
    let response = await send();
    if (response.status === 401 && state.refreshToken && await refreshAccessToken()) response = await send();
    return response;
  }

  function setUploadStatus(text, kind = "") {
    els.uploadStatus.textContent = text; els.uploadStatus.className = `upload-status ${kind}`.trim();
  }

  const uploadUi = {
    box: $("#uploadProgress"), bar: $("#uploadProgressBar"), text: $("#uploadProgressText"),
    cancel: $("#uploadCancelButton"), retry: $("#uploadRetryButton"),
  };

  function showUploadProgress(job) {
    if (!uploadUi.box) return;
    uploadUi.box.hidden = false;
    uploadUi.bar.value = job.progress_percent || 0;
    const pages = job.total_pages ? ` (${job.processed_pages ?? 0}/${job.total_pages})` : "";
    uploadUi.text.textContent = `${job.message || job.status}${job.message ? "" : pages}`;
    uploadUi.cancel.hidden = !job.can_cancel;
    uploadUi.retry.hidden = !job.can_retry;
    els.uploadStatus.textContent = "";
  }

  function hideUploadProgress() { if (uploadUi.box) uploadUi.box.hidden = true; }

  function waitForButton(button) {
    return new Promise((resolve) => button.addEventListener("click", resolve, { once: true }));
  }

  // Polls an upload job until it reaches a final state. `completed` is shown only
  // once the server says indexing has actually finished.
  async function followUploadJob(job, file) {
    const jobId = job.job_id;
    const sessionId = ensureSessionId();
    state.uploadJob = jobId;
    let polls = 0;
    const query = `session_id=${encodeURIComponent(ensureSessionId())}`;
    try {
      for (;;) {
        if (state.sessionId !== sessionId) return;
        showUploadProgress(job);
        if (job.status === "completed") {
          hideUploadProgress();
          setUploadStatus(`✓ ${job.filename || file.name} ready`, "success");
          const warning = job.result?.warnings?.[0];
          setStatus(warning ? `Document uploaded. ${warning}` : "Document uploaded privately. Ask a question about it.", Boolean(warning));
          els.input.placeholder = "Ask a question about your uploaded document..."; els.input.focus();
          await refreshDocuments();
          return;
        }
        if (job.status === "cancelled") { hideUploadProgress(); setUploadStatus("Upload cancelled."); return; }
        if (job.status === "failed") {
          const message = job.error?.message || "Document upload failed.";
          if (!job.can_retry) { hideUploadProgress(); setUploadStatus(message, "error"); return; }
          showUploadProgress({ ...job, message: `${message} Retry?` });
          const choice = await Promise.race([
            waitForButton(uploadUi.retry).then(() => "retry"),
            waitForButton(uploadUi.cancel).then(() => "cancel"),
          ]);
          if (choice === "cancel") { hideUploadProgress(); setUploadStatus(message, "error"); return; }
          const retried = await authedFetch(`/upload/jobs/${encodeURIComponent(job.job_id)}/retry?${query}`, { method: "POST" });
          if (!retried.ok) { hideUploadProgress(); setUploadStatus("Retry is not possible. Please upload the file again.", "error"); return; }
          job = await retried.json();
          continue;
        }
        polls += 1;
        // 1s while it is moving, easing to 2s on a long job.
        await new Promise((resolve) => setTimeout(resolve, polls > 40 ? 2000 : 1000));
        const poll = await authedFetch(`/upload/jobs/${encodeURIComponent(job.job_id)}?${query}`);
        if (!poll.ok) { hideUploadProgress(); setUploadStatus("Lost track of this upload. Refresh to see your documents.", "error"); return; }
        job = await poll.json();
      }
    } finally { if (state.uploadJob === jobId) state.uploadJob = null; }
  }

  async function cancelUploadJob() {
    if (!state.uploadJob) return;
    uploadUi.cancel.hidden = true; uploadUi.text.textContent = "Cancelling…";
    await authedFetch(`/upload/jobs/${encodeURIComponent(state.uploadJob)}/cancel?session_id=${encodeURIComponent(ensureSessionId())}`, { method: "POST" }).catch(() => {});
  }

  async function uploadSynchronously(file, form, sessionId) {
    // Servers without /upload/async: the original single-request upload.
    const response = await authedFetch("/upload", { method: "POST", body: form });
    const payload = await response.json().catch(() => ({}));
    if (state.sessionId !== sessionId) return;
    if (!response.ok) {
      if (response.status === 401) throw new Error("Sign in to upload a private document.");
      throw new Error(payload.error?.message || "Document upload failed.");
    }
    setUploadStatus(`✓ ${payload.filename || file.name} ready`, "success");
    setStatus("Document uploaded privately. Ask a question about it.");
    els.input.placeholder = "Ask a question about your uploaded document..."; els.input.focus();
    await refreshDocuments();
  }

  async function uploadDocument(file) {
    if (!file || state.busy || state.uploadJob) return;
    if (file.size > 25 * 1024 * 1024) { setUploadStatus("Maximum file size is 25 MB.", "error"); return; }
    els.uploadButton.disabled = true; setUploadStatus(`Uploading ${file.name}…`);
    const sessionId = ensureSessionId();
    const form = new FormData(); form.append("file", file); form.append("session_id", sessionId);
    try {
      const response = await authedFetch("/upload/async", { method: "POST", body: form });
      if (state.sessionId !== sessionId) return;
      if (response.status === 404 || response.status === 405) { await uploadSynchronously(file, form, sessionId); return; }
      const payload = await response.json().catch(() => ({}));
      if (state.sessionId !== sessionId) return;
      if (!response.ok) {
        if (response.status === 401) throw new Error("Sign in to upload a private document.");
        throw new Error(payload.error?.message || "Document upload failed.");
      }
      await followUploadJob(payload, file);
    } catch (error) {
      if (state.sessionId !== sessionId) return;
      hideUploadProgress(); setUploadStatus(error.message, "error");
      if (/sign in/i.test(error.message)) { state.authMode = "login"; configureAuthDialog(); els.authDialog.showModal(); }
    } finally { els.uploadButton.disabled = false; els.documentInput.value = ""; }
  }

  // "Temporary - removed in ~5h" for uploads that expire; nothing for kept documents.
  function retentionNote(doc) {
    if (!doc.expires_at) return "";
    const hours = Math.ceil((new Date(doc.expires_at).getTime() - Date.now()) / 3600000);
    if (Number.isNaN(hours)) return "";
    return hours <= 1 ? "Temporary · removed within the hour" : `Temporary · removed in ~${hours}h`;
  }

  function renderDocuments() {
    els.documentList.replaceChildren();
    if (!state.documents.length) { const note = document.createElement("span"); note.className = "empty-note"; note.textContent = "No private documents in this chat."; els.documentList.appendChild(note); return; }
    for (const doc of state.documents) {
      const row = document.createElement("div"); row.className = `document-row${doc.active ? " active" : ""}`;
      const chip = document.createElement("button"); chip.type = "button"; chip.className = "document-chip";
      chip.setAttribute("aria-pressed", String(Boolean(doc.active)));
      chip.title = doc.active ? "Active document" : "Make this the active document";
      const name = document.createElement("span"); name.className = "document-name"; name.textContent = doc.filename || "Private document";
      const meta = document.createElement("span"); meta.className = "document-meta";
      const status = doc.status && doc.status !== "indexed" ? `${doc.status} · ` : "";
      meta.textContent = `${doc.active ? "Active · " : ""}${status}${retentionNote(doc)}`.replace(/ · $/, "");
      chip.append(name, meta); chip.addEventListener("click", () => selectDocument(doc));
      const remove = document.createElement("button"); remove.type = "button"; remove.className = "document-remove"; remove.textContent = "×";
      remove.setAttribute("aria-label", `Delete ${name.textContent}`); remove.title = "Delete document";
      remove.addEventListener("click", () => deleteDocument(doc)); row.append(chip, remove); els.documentList.appendChild(row);
    }
    if (state.documents.length >= 2) {
      const compare = document.createElement("button"); compare.type = "button"; compare.className = "quiet-button document-compare";
      compare.textContent = "Compare documents"; compare.title = "Ask the assistant to compare two of your documents";
      compare.addEventListener("click", () => sendQuestion("compare these documents"));
      els.documentList.appendChild(compare);
    }
  }

  async function refreshDocuments() {
    if (!state.sessionId) { state.documents = []; renderDocuments(); return; }
    const sessionId = state.sessionId;
    try {
      const response = await authedFetch(`/documents?session_id=${encodeURIComponent(state.sessionId)}`);
      if (response.ok) {
        const payload = await response.json();
        if (sessionId !== state.sessionId) return;
        state.documents = payload.documents || []; renderDocuments();
      }
    } catch { /* Document listing is non-critical. */ }
  }

  // Which document "this document" means is an explicit choice, not "the last upload".
  async function selectDocument(doc) {
    if (doc.active) return;
    try {
      const response = await authedFetch("/documents/active", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ session_id: ensureSessionId(), document_id: doc.document_id }) });
      if (!response.ok) throw new Error("Could not switch the active document.");
      state.documents = state.documents.map((item) => ({ ...item, active: item.document_id === doc.document_id }));
      renderDocuments(); setStatus(`“${doc.filename || "Document"}” is now the active document.`);
    } catch (error) { setStatus(error.message, true); }
  }

  async function deleteDocument(doc) {
    if (!confirm(`Delete “${doc.filename || "this document"}”? Its text, analysis and file are removed.`)) return;
    try {
      const response = await authedFetch(`/documents/${encodeURIComponent(doc.document_id)}?session_id=${encodeURIComponent(state.sessionId)}`, { method: "DELETE" });
      if (!response.ok) {
        // 503 means the document is already unreachable but cleanup is unfinished: never claim it is gone.
        const payload = await response.json().catch(() => ({}));
        await refreshDocuments();
        throw new Error(payload.error?.message || "Document could not be deleted.");
      }
      state.documents = state.documents.filter((item) => item.document_id !== doc.document_id); renderDocuments(); setStatus("Private document deleted.");
    } catch (error) { setStatus(error.message, true); }
  }

  function scrollToEnd() { requestAnimationFrame(() => { els.viewport.scrollTop = els.viewport.scrollHeight; }); }
  function resizeInput() { els.input.style.height = "auto"; els.input.style.height = `${Math.min(els.input.scrollHeight, 150)}px`; }

  function isHindiText(text) {
    return /[\u0900-\u097F]/.test(String(text || ""));
  }

  function isGreeting(text) {
    const q = String(text || "").trim().toLowerCase();
    return /^(?:h(?:i+|ey+|ello+)|namaste+|pranam+|kya\s*haal\s*hai|kem\s*cho|sasriyakal|adaab|salaam|good\s*(?:morning|evening|afternoon|day)|ram\s*ram|radhe\s*radhe)\b[?!.\s]*$/i.test(q);
  }

  function isGenericTitle(title) {
    if (!title) return true;
    const t = title.trim().toLowerCase();
    return /^(?:new\s+legal\s+consultation|new\s+matter|नई\s+कानूनी\s+सलाह|greeting|hi+|hello|hey|namaste|legal\s+consultation)$/i.test(t);
  }

  function generateSmartTitle(question, language = "english") {
    const q = String(question || "").trim();
    if (isGreeting(q)) return "Greeting";
    if (/security\s+deposit/i.test(q) && /legal\s+notice/i.test(q)) {
      return "Security Deposit Legal Notice";
    }
    if (!q) return language === "hindi" ? "नई कानूनी सलाह" : "New Legal Consultation";

    const domains = [
      { regex: /(?:cheque|check)\s*(?:bounce|dishonou?r)|section\s*138|138\s*ni/i, title: "Cheque Bounce (NI Act § 138)" },
      { regex: /(?:anticipatory\s*bail|regular\s*bail|bail\s*application|custody|गिरफ्तारी|जमानत)/i, title: "Bail & Custody Advisory" },
      { regex: /(?:police\s*complaint|f\.?i\.?r|file\s*fir|than[ae]|zero\s*fir)/i, title: "Police Complaint & FIR" },
      { regex: /(?:consumer\s*forum|consumer\s*court|defective\s*product|amazon\s*refund|flipkart\s*refund|उपभोक्ता)/i, title: "Consumer Dispute Advisory" },
      { regex: /(?:mutual\s*divorce|divorce\s*petition|talaq|alimony|maintenance|child\s*custody|तलाक)/i, title: "Matrimonial & Divorce Query" },
      { regex: /(?:rent\s*agreement|tenant|landlord|eviction|makan\s*malik|kirayedari|किराया)/i, title: "Rental & Tenancy Dispute" },
      { regex: /(?:cyber\s*crime|cyber\s*fraud|online\s*scam|phishing|otp\s*fraud|upi\s*fraud)/i, title: "Cyber Crime & Online Fraud" },
      { regex: /(?:property\s*registry|partition\s*suit|ancestral\s*property|khasra|khatauni|wasiyat|will\s*draft)/i, title: "Property & Land Matter" },
      { regex: /(?:salary\s*not\s*paid|unlawful\s*termination|gratuity|pf\s*withdrawal|naukri|bonus)/i, title: "Employment & Labor Dispute" },
      { regex: /(?:defamation|manhani|reputation\s*harm)/i, title: "Defamation Legal Notice" },
      { regex: /(?:medical\s*negligence|doctor\s*negligence|hospital\s*death)/i, title: "Medical Negligence Claim" },
      { regex: /(?:domestic\s*violence|dowry|498a|dv\s*act)/i, title: "Domestic Violence & 498A" }
    ];

    for (const d of domains) {
      if (d.regex.test(q)) return d.title;
    }

    let cleaned = q
      .replace(/^(?:what\s+should\s+i\s+do\s+if|what\s+can\s+i\s+do\s+when|how\s+to\s+deal\s+with|how\s+can\s+i|how\s+to|can\s+i|kya\s+karein\s+agar|kya\s+karna\s+chahiye\s+agar|mujhe\s+batao|please\s+explain|tell\s+me\s+about|kya\s+hoga\s+agar)\s+/i, "")
      .replace(/[?!.]+$/, "")
      .trim();

    if (cleaned.length > 38) {
      const cut = cleaned.slice(0, 36);
      const lastSpace = cut.lastIndexOf(" ");
      cleaned = (lastSpace > 18 ? cut.slice(0, lastSpace) : cut) + "…";
    }
    return cleaned ? cleaned.charAt(0).toUpperCase() + cleaned.slice(1) : "Legal Consultation";
  }

  function rememberConversation(question, sessionId, result) {
    if (!sessionId) return;
    const existing = state.conversations.find((item) => item.id === sessionId);
    const lang = els.language.value || (isHindiText(question) ? "hindi" : "english");
    const draftTitle = result?.draft?.template_name || result?.draft?.title;
    const smartTitle = draftTitle && !/security\s+deposit/i.test(question)
      ? draftTitle
      : generateSmartTitle(question, lang);

    if (!existing) {
      state.conversations.unshift({ id: sessionId, title: smartTitle });
    } else {
      if (isGenericTitle(existing.title) && !isGreeting(question)) {
        existing.title = smartTitle;
      }
    }
    state.conversations = state.conversations.slice(0, 15);
    saveConversationHistory();
    renderHistory();
  }

  function renderHistory() {
    els.history.replaceChildren();
    if (!state.conversations.length) {
      const empty = document.createElement("div"); empty.className = "history-item"; empty.textContent = "Your conversations will appear here"; els.history.appendChild(empty); return;
    }
    const filter = els.historySearch.value.trim().toLowerCase();
    for (const item of state.conversations.filter((conversation) => conversation.title.toLowerCase().includes(filter))) {
      const row = document.createElement("div"); row.className = `history-row ${item.id === state.sessionId ? "active" : ""}`;
      const button = document.createElement("button"); button.type = "button"; button.className = `history-item ${item.id === state.sessionId ? "active" : ""}`;
      button.textContent = item.title; button.title = item.title;
      button.addEventListener("click", () => loadHistory(item.id));
      button.addEventListener("dblclick", () => renameConversation(item));
      const remove = document.createElement("button"); remove.type = "button"; remove.className = "history-delete";
      remove.textContent = "×"; remove.title = `Delete ${item.title}`; remove.setAttribute("aria-label", `Delete conversation: ${item.title}`);
      remove.addEventListener("click", () => deleteConversation(item));
      row.append(button, remove); els.history.appendChild(row);
    }
  }

  function renameConversation(item) {
    const title = prompt("Rename conversation", item.title);
    if (!title?.trim()) return;
    item.title = title.trim().slice(0, 58); saveConversationHistory(); renderHistory();
  }

  function showWelcome() {
    resetConversationPanels();
    state.historyLoadVersion += 1;
    state.sessionId = ""; sessionStorage.removeItem("vakilsetu_session_id");
    state.documents = [];
    els.messageList.replaceChildren(); els.messageList.classList.remove("visible");
    els.welcome.hidden = false; setStatus(""); renderHistory(); renderDocuments(); els.sidebar.classList.remove("open");
  }

  async function deleteConversation(item) {
    if (state.busy || !confirm(`Delete “${item.title}”? This cannot be undone.`)) return;
    setStatus("Deleting conversation…");
    try {
      let response = await fetch(`/chat?session_id=${encodeURIComponent(item.id)}`, { method: "DELETE", headers: headers() });
      if (response.status === 401 && state.refreshToken && await refreshAccessToken()) {
        response = await fetch(`/chat?session_id=${encodeURIComponent(item.id)}`, { method: "DELETE", headers: headers() });
      }
      if (!response.ok) {
        const problem = await response.json().catch(() => ({}));
        throw new Error(problem.error?.message || "Conversation could not be deleted.");
      }
      state.conversations = state.conversations.filter((conversation) => conversation.id !== item.id);
      saveConversationHistory();
      if (state.sessionId === item.id) showWelcome();
      else { renderHistory(); setStatus("Conversation deleted."); }
    } catch (error) { setStatus(error.message, true); }
  }

  async function loadHistory(sessionId) {
    if (state.busy) return;
    const version = ++state.historyLoadVersion;
    state.busy = true; els.send.disabled = true; els.input.disabled = true;
    setStatus("Loading conversation…");
    try {
      const response = await authedFetch(`/history?session_id=${encodeURIComponent(sessionId)}`, {
        headers: state.accessToken ? { Authorization: `Bearer ${state.accessToken}` } : {},
      });
      if (!response.ok) throw new Error("Conversation could not be loaded.");
      const payload = await response.json();
      if (version !== state.historyLoadVersion) return;
      if (state.sessionId !== sessionId) resetConversationPanels();
      state.sessionId = sessionId; sessionStorage.setItem("vakilsetu_session_id", sessionId);
      state.documents = []; renderDocuments(); els.messageList.replaceChildren(); renderHistory();
      for (const message of payload.messages || []) {
        if (!["user", "assistant"].includes(message.role)) continue;
        const node = createMessage(message.role, message.content);
        if (message.role === "assistant") {
          renderLawyerDocument(node.querySelector(".message-content"), message.content);
        }
      }
      setStatus(""); els.sidebar.classList.remove("open"); refreshDocuments();
      try {
        await restoreLatestDraft(sessionId, version);
      } catch {
        if (version === state.historyLoadVersion) setStatus("The latest draft could not be loaded.", true);
      }
    } catch (error) { if (version === state.historyLoadVersion) setStatus(error.message, true); }
    finally { state.busy = false; els.send.disabled = false; els.input.disabled = false; }
  }

  async function restoreLatestDraft(sessionId, historyVersion) {
    const history = await authedFetch("/draft-history", {
      method: "POST",
      headers: headers(),
      body: JSON.stringify({ session_id: sessionId, limit: 1 }),
    });
    if (!history.ok) throw new Error("Draft history unavailable.");
    const { drafts } = await history.json();
    const latest = drafts?.[0];
    if (!latest || historyVersion !== state.historyLoadVersion) return;
    const response = await authedFetch(
      `/draft/${encodeURIComponent(latest.draft_id)}/review?session_id=${encodeURIComponent(sessionId)}`,
      { headers: headers() },
    );
    if (!response.ok) throw new Error("Draft review unavailable.");
    const review = await response.json();
    if (historyVersion !== state.historyLoadVersion) return;
    const sections = review.editable_sections || {};
    const versions = (review.version_history || []).map(item => item.version_number);
    const answer = Object.entries(sections).map(([heading, text]) => `${heading}\n${text}`).join("\n\n");
    const node = createMessage("assistant", "");
    renderResult(node, {
      answer: `Latest saved draft\n\n${answer}`,
      draft: {
        stage: "preview",
        draft_id: latest.draft_id,
        template_name: latest.template_name,
        document_language: latest.language,
        fields: review.user_facts,
        field_labels: review.field_labels,
        section_labels: review.section_labels,
        disclaimer: review.disclaimer,
        sections,
        version: versions.length ? Math.max(...versions) : undefined,
        review_findings: review.possible_assumptions,
        available_export_formats: review.final_export_blocked ? [] : ["pdf", "docx", "txt", "rtf"],
      },
    });
  }

  function parseSseFrame(frame) {
    const event = /^event:\s*(.*)$/m.exec(frame)?.[1];
    const dataLine = /^data:\s*(.*)$/m.exec(frame)?.[1];
    if (!event || dataLine === undefined) return null;
    try { return { event, data: JSON.parse(dataLine) }; } catch { return null; }
  }

  async function sendQuestion(question) {
    if (state.busy) return;
    const emergency = emergencyMessage(question);
    // Send the user's facts to the conversation engine. It asks for state
    // and district when needed; keyword matching must not block draft replies.
    state.busy = true; els.send.disabled = true; els.input.disabled = true;
    createMessage("user", question);
    if (emergency) renderEmergency(emergency);
    const assistant = createMessage("assistant", ""); assistant.classList.add("pending");
    const content = assistant.querySelector(".message-content");
    assistant.dataset.question = question;

    // Attach domain-specific legal thinking indicator
    const thinkingEl = document.createElement("div");
    thinkingEl.className = "legal-thinking-indicator";
    thinkingEl.setAttribute("role", "status");

    const spinner = document.createElement("div");
    spinner.className = "thinking-spinner";
    spinner.textContent = "⚖️";

    const textWrap = document.createElement("div");
    textWrap.className = "thinking-text-wrap";

    const isHindi = isHindiText(question);
    const thinkingSteps = isHindi ? [
      { badge: "कानूनी विश्लेषण", text: "कानूनी प्रश्न एवं क्षेत्राधिकार की समीक्षा..." },
      { badge: "अधिनियम संदर्भ", text: "संबंधित वैधानिक प्रावधानों एवं धाराओं की खोज..." },
      { badge: "न्यायिक उपचार", text: "अदालती प्रक्रिया एवं उपचारों का मिलान..." },
      { badge: "सलाह निर्माण", text: "औपचारिक अधिवक्ता परामर्श तैयार किया जा रहा है..." }
    ] : [
      { badge: "LEGAL REASONING", text: "Analyzing legal query & jurisdictional scope…" },
      { badge: "STATUTORY REVIEW", text: "Reviewing applicable acts, sections & limitations…" },
      { badge: "PRECEDENT CHECK", text: "Cross-referencing judicial remedies & procedures…" },
      { badge: "COUNSEL FORMULATION", text: "Formulating formal advocate legal advisory…" }
    ];

    const badge = document.createElement("span");
    badge.className = "thinking-badge";
    badge.textContent = thinkingSteps[0].badge;

    const stepText = document.createElement("span");
    stepText.className = "thinking-step-text";
    stepText.textContent = thinkingSteps[0].text;

    textWrap.append(badge, stepText);
    thinkingEl.append(spinner, textWrap);

    const messageBody = assistant.querySelector(".message-body");
    messageBody.insertBefore(thinkingEl, content);

    let thinkingIndex = 0;
    const thinkingTimer = setInterval(() => {
      thinkingIndex = (thinkingIndex + 1) % thinkingSteps.length;
      const step = thinkingSteps[thinkingIndex];
      stepText.style.opacity = "0";
      setTimeout(() => {
        badge.textContent = step.badge;
        stepText.textContent = step.text;
        stepText.style.opacity = "1";
      }, 150);
    }, 1300);

    const cleanupThinking = () => {
      clearInterval(thinkingTimer);
      if (thinkingEl.parentNode) thinkingEl.remove();
    };

    const started = performance.now(); state.abortController = new AbortController();
    let timedOut = false;
    const timeout = setTimeout(() => { timedOut = true; state.abortController?.abort(); }, 180000);
    const requestVersion = state.historyLoadVersion;
    els.stop.classList.remove("hidden"); activateProgress("search");
    setStatus("Searching verified legal sources…");
    try {
      // Built INSIDE the try: anything that throws here must reach the catch and
      // the finally below, which re-enable the input. Outside it, one exception
      // left the composer disabled and the answer bubble pending forever.
      const sessionId = ensureSessionId();
      sessionStorage.setItem("vakilsetu_pending_session", sessionId);
      rememberConversation(question, sessionId);
      const requestBody = JSON.stringify({ question, session_id: sessionId, selected_state_code: els.state.value || null, language: els.language.value || null, explanation_mode: els.mode.value });
      let response = await fetch("/chat/stream", {
        method: "POST", headers: headers({ Accept: "text/event-stream" }), signal: state.abortController.signal,
        body: requestBody,
      });
      if (response.status === 401 && state.refreshToken && await refreshAccessToken()) {
        response = await fetch("/chat/stream", { method: "POST", headers: headers({ Accept: "text/event-stream" }), signal: state.abortController.signal,
          body: requestBody });
      }
      if (!response.ok || !response.body) {
        const problem = await response.json().catch(() => ({}));
        throw new Error(problem.error?.message || `Request failed (${response.status}).`);
      }
      const reader = response.body.getReader(); const decoder = new TextDecoder(); let buffer = ""; let streamedAnswer = ""; let finalResult = null; let streamError = null;
      for (;;) {
        const { value, done } = await reader.read();
        buffer = (buffer + decoder.decode(value || new Uint8Array(), { stream: !done }))
          .replace(/\r\n/g, "\n");
        let boundary;
        while ((boundary = buffer.indexOf("\n\n")) >= 0) {
          const parsed = parseSseFrame(buffer.slice(0, boundary).replace(/\r/g, "")); buffer = buffer.slice(boundary + 2);
          if (parsed?.event === "token") {
            cleanupThinking();
            activateProgress("answer");
            streamedAnswer += parsed.data;
            content.textContent = cleanStreamingAnswer(streamedAnswer);
            scrollToEnd();
          }
          if (parsed?.event === "error") streamError = parsed.data;
          if (parsed?.event === "done") finalResult = parsed.data;
        }
        if (done) break;
      }
      // A stream with no `done` event never reached grounding/verification, so
      // whatever tokens arrived are unverified legal text: report it and offer a
      // retry rather than presenting it as a finished answer.
      if (streamError) throw new Error(streamError.message || "The request could not be completed.");
      if (!finalResult) throw new Error("The response ended before verification completed. Please retry.");
      if (requestVersion !== state.historyLoadVersion) return;
      cleanupThinking();
      state.sessionId = finalResult.session_id || state.sessionId; sessionStorage.setItem("vakilsetu_session_id", state.sessionId); activateProgress("review");
      rememberConversation(question, state.sessionId, finalResult); renderResult(assistant, finalResult);
      const elapsed = ((performance.now() - started) / 1000).toFixed(1);
      setStatus(`Completed in ${elapsed}s${finalResult.cache_hit ? " · cache assisted" : ""}`);
    } catch (error) {
      cleanupThinking();
      if (requestVersion !== state.historyLoadVersion) return;
      assistant.classList.remove("pending"); content.classList.add("message-error");
      content.textContent = timedOut ? "The request timed out. You can retry in this conversation." : error.name === "AbortError" ? "Request cancelled." : error.message;
      assistant.querySelector(".message-actions").classList.remove("hidden");
      setStatus("You can retry your question.", true);
    } finally { sessionStorage.removeItem("vakilsetu_pending_session"); cleanupThinking(); clearTimeout(timeout); state.busy = false; state.abortController = null; els.send.disabled = false; els.input.disabled = false; els.stop.classList.add("hidden"); clearProgress(); els.input.focus(); }
  }

  function emergencyMessage(question) {
    if (/(?:immediate danger|attack(?:ed)?|suicide|self.?harm|jaan se maar|maar raha|domestic violence|violence)/i.test(question)) return "If anyone is in immediate danger, call 112 now or go to the nearest police station/hospital. Keep yourself safe first; do not confront anyone alone.";
    if (/(?:cyber fraud|upi fraud|online fraud|bank fraud|otp fraud)/i.test(question)) return "For a suspected cyber-financial fraud, call 1930 immediately and report it at cybercrime.gov.in. Preserve screenshots, transaction IDs and bank messages.";
    return "";
  }
  function renderEmergency(message) { const node = createMessage("assistant", message); const structure = node.querySelector(".answer-structure"); const card = document.createElement("section"); card.className = "answer-section urgent"; const heading=document.createElement("strong"); heading.textContent="Urgent safety step"; const text=document.createElement("p"); text.textContent=message; card.append(heading,text); structure.appendChild(card); node.querySelector(".message-content").textContent=""; setStatus("Urgent guidance shown. You can add more details when safe."); }

  async function sendFeedback(node, rating, category = null) {
    if (!state.sessionId || !node.dataset.messageId) { setStatus("Feedback is available after a completed answer.", true); return; }
    try {
      const response = await fetch("/feedback", { method: "POST", headers: headers(), body: JSON.stringify({ session_id: state.sessionId, message_id: node.dataset.messageId, rating, category, comment: category ? els.feedbackComment.value.trim() || null : null }) });
      if (!response.ok) throw new Error("Feedback could not be saved.");
      setStatus("Thank you — your feedback was recorded."); node.querySelector(".feedback-up").disabled = true; node.querySelector(".feedback-down").disabled = true;
    } catch (error) { setStatus(error.message, true); }
  }

  function exportCurrentChat() {
    const lines = [...els.messageList.querySelectorAll(".message")].map((node) => `${node.classList.contains("user") ? "You" : "VakilSetu Legal AI"}: ${node.querySelector(".message-content").textContent}`).join("\n\n");
    const blob = new Blob([`VakilSetu Legal AI conversation\n\n${lines}`], { type: "text/plain" }); const href = URL.createObjectURL(blob); const link = document.createElement("a"); link.href = href; link.download = "vakilsetu-conversation.txt"; link.click(); URL.revokeObjectURL(href);
  }

  async function deleteMyData() {
    if (!state.accessToken) { setStatus("Sign in to delete account data.", true); return; }
    if (!confirm("Delete all account data? This cannot be undone.")) return;
    try { const response = await fetch("/me/data", { method: "DELETE", headers: headers() }); if (!response.ok) throw new Error("Account data could not be deleted."); const key = conversationHistoryKey(); if (key) localStorage.removeItem(key); clearAuth(); showWelcome(); els.accountDialog.close(); setStatus("Your account data was deleted."); } catch (error) { setStatus(error.message, true); }
  }

  async function refreshAccessToken() {
    try {
      const response = await fetch("/refresh", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ refresh_token: state.refreshToken }) });
      if (!response.ok) return false; saveAuth(await response.json()); return true;
    } catch { return false; }
  }

  function saveAuth(payload) {
    const previousHistoryKey = conversationHistoryKey();
    state.accessToken = payload.access_token || ""; state.refreshToken = payload.refresh_token || ""; state.userId = payload.user_id || "";
    if (previousHistoryKey !== conversationHistoryKey()) {
      state.abortController?.abort();
      sessionStorage.removeItem("vakilsetu_pending_session");
      restoreConversationHistory();
      showWelcome();
    }
    sessionStorage.setItem("vakilsetu_access_token", state.accessToken); sessionStorage.setItem("vakilsetu_refresh_token", state.refreshToken); sessionStorage.setItem("vakilsetu_user_id", state.userId);
    els.authButtonText.textContent = state.accessToken ? "My account" : "Sign in";
  }

  function conversationHistoryKey() {
    return state.accessToken && state.userId ? `vakilsetu_conversations:${state.userId}` : null;
  }

  function saveConversationHistory() {
    const key = conversationHistoryKey();
    if (key) localStorage.setItem(key, JSON.stringify(state.conversations));
  }

  function restoreConversationHistory() {
    const key = conversationHistoryKey();
    state.conversations = [];
    if (!key) return;
    try {
      const items = JSON.parse(localStorage.getItem(key) || "[]");
      if (Array.isArray(items)) state.conversations = items;
    } catch { /* Ignore invalid browser history. */ }
  }

  function clearAuth() {
    state.abortController?.abort();
    const historyKey = conversationHistoryKey();
    if (historyKey) localStorage.removeItem(historyKey);
    ["vakilsetu_access_token", "vakilsetu_refresh_token", "vakilsetu_user_id", "vakilsetu_pending_session"].forEach((key) => sessionStorage.removeItem(key));
    state.accessToken = state.refreshToken = state.userId = "";
    state.conversations = [];
    els.authButtonText.textContent = "Sign in";
  }

  function configureAuthDialog() {
    const register = state.authMode === "register";
    els.authTitle.textContent = register ? "Create your account" : "Sign in to VakilSetu";
    els.authSubtitle.textContent = register ? "Save consultations securely across sessions." : "Continue your private legal workspace.";
    els.authSubmit.textContent = register ? "Create account" : "Sign in";
    els.authSwitch.textContent = register ? "Already registered? Sign in" : "New here? Create an account";
    els.nameField.classList.toggle("hidden", !register); els.name.required = register; els.password.autocomplete = register ? "new-password" : "current-password"; els.authError.textContent = "";
  }

  els.composer.addEventListener("submit", (event) => { event.preventDefault(); const question = els.input.value.trim(); if (!question || state.busy) return; els.input.value = ""; resizeInput(); sendQuestion(question); });
  els.input.addEventListener("input", resizeInput);
  els.historySearch.addEventListener("input", renderHistory);
  els.uploadButton.addEventListener("click", () => els.documentInput.click());
  if (uploadUi.cancel) uploadUi.cancel.addEventListener("click", cancelUploadJob);
  els.documentInput.addEventListener("change", () => uploadDocument(els.documentInput.files?.[0]));
  els.input.addEventListener("keydown", (event) => { if (event.key === "Enter" && !event.shiftKey) { event.preventDefault(); els.composer.requestSubmit(); } });
  $("#promptGrid").addEventListener("click", (event) => { const button = event.target.closest("[data-prompt]"); if (button) { els.input.value = button.dataset.prompt; resizeInput(); els.composer.requestSubmit(); } });
  $("#newChatButton").addEventListener("click", () => { if (state.abortController) state.abortController.abort(); showWelcome(); });
  $("#clearHistoryButton").addEventListener("click", () => { if (!state.conversations.length || !confirm("Remove all conversations from this browser list?")) return; state.conversations=[]; saveConversationHistory(); showWelcome(); });
  $("#refreshDocumentsButton").addEventListener("click", refreshDocuments);
  $("#openSidebar").addEventListener("click", () => els.sidebar.classList.add("open"));
  $("#closeSidebar").addEventListener("click", () => els.sidebar.classList.remove("open"));
  els.stop.addEventListener("click", () => state.abortController?.abort());
  els.fontSize.addEventListener("click", () => { const enabled = document.body.classList.toggle("large-text"); els.fontSize.setAttribute("aria-pressed", String(enabled)); localStorage.setItem("vakilsetu_large_text", String(enabled)); });
  els.messageList.addEventListener("click", (event) => { const button = event.target.closest(".answer-action, .details-form-button, .artifact-download-button"); if (!button) return; const node = button.closest(".message"); if (button.classList.contains("details-form-button")) { try { openDetailsForm(JSON.parse(button.dataset.fields || "[]"), JSON.parse(button.dataset.uiText || "{}")); } catch { setStatus("Details form could not be opened. Please reply in chat.", true); } } else if (button.classList.contains("artifact-download-button")) { try { downloadArtifact(JSON.parse(button.dataset.artifact || "{}"), button).catch((error) => setStatus(error.message, true)); } catch { setStatus("Download could not be prepared.", true); } } else if (button.classList.contains("speak-answer")) { speakMessageAnswer(node, button); } else if (button.classList.contains("copy-answer")) { navigator.clipboard?.writeText(node.querySelector(".message-content").textContent); setStatus("Answer copied."); } else if (button.classList.contains("retry-answer")) { const question = node.dataset.question; if (question) sendQuestion(question); } else if (button.classList.contains("feedback-up")) { sendFeedback(node, 5, "helpful"); } else if (button.classList.contains("feedback-down")) { state.feedbackTarget = node; els.feedbackComment.value = ""; els.feedbackDialog.showModal(); } });
  els.authButton.addEventListener("click", () => { if (state.accessToken) { els.accountDialog.showModal(); } else { state.authMode = "login"; configureAuthDialog(); els.authDialog.showModal(); } });
  els.authSwitch.addEventListener("click", () => { state.authMode = state.authMode === "login" ? "register" : "login"; configureAuthDialog(); });
  els.authForm.addEventListener("submit", async (event) => {
    event.preventDefault(); if (event.submitter?.value === "cancel") return els.authDialog.close();
    els.authSubmit.disabled = true; els.authError.textContent = "";
    const body = { email: els.email.value.trim(), password: els.password.value };
    if (state.authMode === "register") body.full_name = els.name.value.trim();
    try {
      const response = await fetch(state.authMode === "register" ? "/register" : "/login", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
      const payload = await response.json(); if (!response.ok) throw new Error(payload.error?.message || "Authentication failed.");
      saveAuth(payload); els.authDialog.close(); setStatus("Signed in securely.");
    } catch (error) { els.authError.textContent = error.message; }
    finally { els.authSubmit.disabled = false; }
  });
  els.feedbackForm.addEventListener("submit", (event) => { event.preventDefault(); if (event.submitter?.value === "cancel") return els.feedbackDialog.close(); if (state.feedbackTarget) sendFeedback(state.feedbackTarget, 1, els.feedbackCategory.value); els.feedbackDialog.close(); });
  $("#accountClose").addEventListener("click", () => els.accountDialog.close());
  $("#exportChatButton").addEventListener("click", exportCurrentChat);
  $("#deleteMyDataButton").addEventListener("click", deleteMyData);
  $("#signOutButton").addEventListener("click", async () => {
    try {
      const response = await fetch("/logout", { method: "POST", headers: headers(), body: JSON.stringify({ refresh_token: state.refreshToken || null }) });
      if (!response.ok) throw new Error("Sign-out could not revoke the session. Please retry.");
      clearAuth(); state.conversations = []; showWelcome(); els.accountDialog.close();
      setStatus("Signed out securely.");
    } catch (error) { setStatus(error.message, true); }
  });
  $("#detailsClose").addEventListener("click", () => els.detailsDialog.close());
  els.detailsForm.addEventListener("submit", (event) => { event.preventDefault(); const values = [...els.detailsFields.querySelectorAll("textarea")].map((input, index) => `${index + 1}. ${input.dataset.label}: ${input.value.trim()}`).filter((line) => !line.endsWith(": ")); if (!values.length) return; els.detailsDialog.close(); sendQuestion(values.join("\n")); });

  els.themeToggle?.addEventListener("click", toggleTheme);
  els.micButton?.addEventListener("click", toggleSpeechRecognition);
  els.openDraftWorkspaceBtn?.addEventListener("click", () => {
    if (activeDraftData) openDraftWorkspace(activeDraftData.title, activeDraftData.text, activeDraftData.meta);
    else openDraftWorkspace("Live Legal Document", els.input.value || "Draft editor preview...");
  });
  els.closeDraftWorkspace?.addEventListener("click", closeDraftWorkspace);
  els.copyDraftBtn?.addEventListener("click", copyDraftText);
  els.downloadDraftBtn?.addEventListener("click", downloadDraftText);

  initTheme();
  localStorage.removeItem("vakilsetu_conversations");
  restoreConversationHistory();
  saveAuth({ access_token: state.accessToken, refresh_token: state.refreshToken, user_id: state.userId });
  if (localStorage.getItem("vakilsetu_large_text") === "true") { document.body.classList.add("large-text"); els.fontSize.setAttribute("aria-pressed", "true"); }
  const previousSession = sessionStorage.getItem("vakilsetu_pending_session") ||
    sessionStorage.getItem("vakilsetu_session_id");
  sessionStorage.removeItem("vakilsetu_pending_session");
  showWelcome(); resizeInput();
  if (previousSession && state.conversations.some(({ id }) => id === previousSession)) {
    loadHistory(previousSession);
  }
  fetch("/frontend-assets/drafting-locales.json").then((response) => response.json()).then((labels) => { state.workflowLocales = labels; }).catch(() => {});
  fetch("/health/ready").then((response) => { if (!response.ok) throw new Error(); }).catch(() => setStatus("Assistant is starting. Please wait a moment.", true));
})();
