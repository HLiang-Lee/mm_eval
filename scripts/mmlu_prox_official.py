"""Official MMLU-ProX 5-shot CoT prompts and answer extraction.

The templates follow EleutherAI lm-evaluation-harness `mmlu_prox`.
Few-shot examples are the first five validation rows of the same subject.
"""
import os
import re

from mmlu_prox_lang_libs import LANG_LIBS, LANG_SUBJECTS

LETTERS = "ABCDEFGHIJ"
CHOICES = list(LETTERS)
MAX_OPT = 10

# Harness YAML regexes. Other dashboard languages are built from the
# official answer suffix in LANG_LIBS.
EXTRACT = {
    "en": re.compile(r"answer is \(?([ABCDEFGHIJ])\)?", re.I),
    "zh": re.compile(r"答案是 \(?([ABCDEFGHIJ])\)?"),
    "ja": re.compile(r"答えは \(?([ABCDEFGHIJ])\)? です"),
}


def subject_key(category):
    text = str(category or "").strip().lower().replace(" ", "_")
    return text


def subject_name(lang, category):
    key = subject_key(category)
    names = LANG_SUBJECTS.get(lang) or LANG_SUBJECTS["en"]
    return names.get(key) or names.get(str(category or "").strip()) or str(category or "")


def extract_regex(lang):
    if lang in EXTRACT:
        return EXTRACT[lang]
    suffix = LANG_LIBS[lang][5]
    prefix = re.escape(suffix.split("({})")[0])
    tail = suffix.split("({})")[1] if "({})" in suffix else ""
    pattern = prefix + r"\(?([ABCDEFGHIJ])\)?" + re.escape(tail)
    return re.compile(pattern)


def extract_letter(lang, text):
    found = extract_regex(lang).findall(text or "")
    return found[0].upper() if found else ""


# Letter-only 5-shot control: same five validation examples, no CoT.
LETTER_INSTRUCTION = {
    "en": "The following are multiple choice questions (with answers) about {subject}. Reply with the option letter only.",
    "zh": "以下是关于{subject}的选择题（带有答案）。只回答选项字母。",
    "ja": "以下は{subject}に関する選択問題（解答付き）です。選択肢の文字だけを答えてください。",
    "es": "Las siguientes son preguntas de opción múltiple (con respuestas) sobre {subject}. Responde solo con la letra de la opción.",
    "fr": "Voici des questions à choix multiples (avec réponses) sur {subject}. Répondez uniquement par la lettre de l'option.",
    "de": "Im Folgenden sind Multiple-Choice-Fragen (mit Antworten) zu {subject}. Antworten Sie nur mit dem Buchstaben der Option.",
    "ar": "فيما يلي أسئلة اختيار من متعدد (مع إجابات) حول {subject}. أجب بحرف الخيار فقط.",
    "ru": "Ниже приведены вопросы с множественным выбором о {subject} (с ответами). Ответьте только буквой варианта.",
    "pt": "A seguir estão perguntas de múltipla escolha (com respostas) sobre {subject}. Responda apenas com a letra da opção.",
    "it": "Di seguito sono riportate domande a scelta multipla (con risposte) su {subject}. Rispondi solo con la lettera dell'opzione.",
    "vi": "Dưới đây là các câu hỏi trắc nghiệm về {subject} (kèm đáp án). Chỉ trả lời bằng chữ cái của lựa chọn.",
    "hi": "निम्नलिखित {subject} के बारे में बहुविकल्पीय प्रश्न (उत्तरों के साथ) हैं। केवल विकल्प का अक्षर लिखें।",
    "th": "ต่อไปนี้เป็นคำถามปรนัย (พร้อมคำตอบ) เกี่ยวกับ {subject} ตอบเฉพาะตัวอักษรของตัวเลือกเท่านั้น",
    "id": "Berikut adalah pertanyaan pilihan ganda tentang {subject} (dengan jawaban). Jawab hanya dengan huruf pilihan.",
    "bn": "নিম্নলিখিত {subject} সম্পর্কে বহুনির্বাচনী প্রশ্ন (উত্তরসহ)। শুধু বিকল্পের অক্ষর লিখুন।",
    "ur": "درج ذیل {subject} کے متعلق متعدد انتخابی سوالات ہیں (جوابات کے ساتھ)۔ صرف آپشن کا حرف لکھیں۔",
}


def format_example(lang, example, including_answer):
    lib = LANG_LIBS[lang]
    prompt = lib[0] + "\n"
    prompt += str(example["question"]) + "\n"
    prompt += lib[1] + "\n"
    for index in range(MAX_OPT):
        option = example.get(f"option_{index}")
        if option is None:
            continue
        text = str(option).strip()
        if text in ("", "N/A"):
            continue
        prompt += "{}. {}\n".format(CHOICES[index], text)
    if including_answer:
        cot = str(example.get("cot_content") or "")
        prompt += cot.replace(lib[4], lib[2]) + "\n\n"
    else:
        prompt += lib[2]
    return prompt


def answer_prefix(lang):
    text = LANG_LIBS[lang][2]
    for sep in (":", "："):
        if sep in text:
            return text.split(sep, 1)[0] + sep
    return text


def format_letter_example(lang, example, including_answer):
    lib = LANG_LIBS[lang]
    prompt = lib[0] + "\n"
    prompt += str(example["question"]) + "\n"
    prompt += lib[1] + "\n"
    for index in range(MAX_OPT):
        option = example.get(f"option_{index}")
        if option is None:
            continue
        text = str(option).strip()
        if text in ("", "N/A"):
            continue
        prompt += "{}. {}\n".format(CHOICES[index], text)
    prefix = answer_prefix(lang)
    if including_answer:
        letter = str(example.get("answer") or "").strip().upper()[:1]
        prompt += "{} {}\n\n".format(prefix, letter)
    else:
        prompt += prefix
    return prompt


def description(lang, category):
    lib = LANG_LIBS[lang]
    suffix = lib[5].format("X")
    text = lib[3].format(subject=subject_name(lang, category), ans_suffix=suffix)
    return text.strip() + "\n"


def build_prompt(lang, row, fewshot_rows):
    parts = [description(lang, row.get("category"))]
    for example in fewshot_rows:
        parts.append(format_example(lang, example, True))
    parts.append(format_example(lang, row, False))
    return "".join(parts)


def letter_description(lang, category):
    template = LETTER_INSTRUCTION.get(lang) or LETTER_INSTRUCTION["en"]
    return template.format(subject=subject_name(lang, category)).strip() + "\n"


def build_letter_prompt(lang, row, fewshot_rows):
    parts = [letter_description(lang, row.get("category"))]
    for example in fewshot_rows:
        parts.append(format_letter_example(lang, example, True))
    parts.append(format_letter_example(lang, row, False))
    return "".join(parts)


def parquet_path(lang, split):
    roots = []
    mmlu_dir = os.environ.get("MM_EVAL_MMLU", "")
    if mmlu_dir:
        roots.append(mmlu_dir)
    data = os.environ.get("MM_EVAL_DATA", "")
    if data:
        roots.append(os.path.join(data, "hf", "MMLU-ProX"))
    hf_home = os.environ.get("HF_HOME", "")
    if hf_home:
        snap = os.path.join(hf_home, "hub", "datasets--li-lab--MMLU-ProX", "snapshots")
        if os.path.isdir(snap):
            for name in os.listdir(snap):
                roots.append(os.path.join(snap, name))
    filename = f"{split}-00000-of-00001.parquet"
    for root in roots:
        candidate = os.path.join(root, lang, filename)
        if os.path.exists(candidate):
            return candidate
    return ""
