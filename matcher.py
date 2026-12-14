"""Local ML (TF-IDF + skill/activity scoring) matcher and detailed, natural-grammar note generator."""

from __future__ import annotations

import hashlib
import math
import re
from datetime import datetime
from collections import Counter
from dataclasses import dataclass

from local_llm import evaluate_profile_with_local_llm, generate_text_with_local_llm

MAX_NOTE_CHARS = 300

STOP_WORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has", "he",
    "in", "is", "it", "its", "of", "on", "or", "that", "the", "to", "was", "were",
    "will", "with", "we", "our", "you", "your", "i", "im", "my", "this", "their",
})

HIRING_TERMS = (
    "hiring",
    "we're hiring",
    "hiring interns",
    "hiring engineers",
    "looking for interns",
    "looking for engineers",
    "looking to hire",
    "join our team",
    "open roles",
    "recruiting",
    "building",
    "early stage",
    "seed",
)

BAD_FOCUS_RE = re.compile(
    r"\b(?:i'm|i am|im|my|we're|we are|ex-|former|previously|iit|nit|bits|b\.?tech|m\.?tech|graduated|leader|enthusiast|mentor|advisor|speaker|student|years|experience|passionate|helping founders|thinks like|works like)\b",
    re.IGNORECASE,
)

TITLE_WORDS_RE = re.compile(
    r"\b(?:co-?founder|founder|ceo|cto|coo|cmo|cpo|md|director|president|manager|lead|engineer|developer|intern|architect|specialist|consultant)\b",
    re.IGNORECASE,
)

PRODUCT_HINT_RE = re.compile(
    r"\b(?:ai|ml|llm|saas|platform|software|systems?|automation|analytics|security|cloud|data|apps?|agents?|study|fintech|healthtech|edtech|robotics|workflows?|tools?|solutions?|api|devtools|payments?|productivity|intelligence)\b",
    re.IGNORECASE,
)


@dataclass
class MatchResult:
    score: float
    tfidf_sim: float
    matched_skills: list[str]
    matched_domains: list[str]
    hiring_signals: list[str]
    activity_label: str
    activity_score: float
    company_name: str
    focus_phrase: str
    product_topic: str


@dataclass
class ProfileClassification:
    is_valid_target: bool
    skip_status: str
    category: str
    reason: str
    source: str


def _contains_term(text: str, term: str) -> bool:
    """Match a skill/domain term with word boundaries so short tokens like 'ai' don't false-match."""
    escaped = re.escape(term.strip().lower())
    if not escaped:
        return False
    return re.search(rf"(?<![a-z0-9]){escaped}(?![a-z0-9])", text.lower()) is not None


def _strip_emojis(text: str) -> str:
    """Remove emojis and non-ASCII symbols so notes stay clean and readable."""
    cleaned = re.sub(r"[^\x20-\x7E]+", " ", text)
    return re.sub(r"\s+", " ", cleaned).strip()


GENERIC_COMPANY_NAMES = frozenset({
    "stealth startup",
    "stealth",
    "stealth mode",
    "stealth company",
    "stealth ai",
    "startup",
    "ai startup",
    "tech startup",
    "saas startup",
    "my startup",
    "a startup",
})


def extract_company_name(headline: str, experience_text: str = "") -> str:
    """Best-effort extraction of the founder's startup/company name."""
    for source in (headline, experience_text):
        if not source:
            continue
        clean = _strip_emojis(source)
        patterns = [
            r"(?:@\s*|\bat\s+|\bof\s+)([A-Z][A-Za-z0-9.&' ]{1,30})",
            r"(?:co-?founder|founder)\s*[,:-]\s*([A-Z][A-Za-z0-9.&' ]{1,30})",
        ]
        for pat in patterns:
            m = re.search(pat, clean, re.IGNORECASE)
            if m:
                raw = m.group(1)
                if not raw or not raw[0].isupper():
                    continue
                company = re.split(r"[|•,\n(/]|(?:\s+-\s*)|(?:\s+and\s+)", raw)[0].strip()
                company = re.sub(r"\b(?:Pvt|Ltd|Inc|LLC)\.?$", "", company, flags=re.IGNORECASE).strip(" .,-")
                if (
                    2 <= len(company) <= 28
                    and company.lower() not in GENERIC_COMPANY_NAMES
                    and not company.lower().startswith("ex-")
                ):
                    return company
    return ""


def extract_focus_phrase(headline: str, about: str = "") -> str:
    """Extract ONLY clean gerund product descriptions ('building ...', 'developing ...') for safe grammar."""
    segments: list[str] = []
    if headline:
        segments.extend(re.split(r"[|•\n]+", _strip_emojis(headline)))
    if about:
        about_clean = re.sub(r"^about\s*", "", _strip_emojis(about), flags=re.IGNORECASE)
        segments.extend(re.split(r"[.!?\n]+", about_clean)[:3])

    gerund_re = re.compile(
        r"^(building|developing|creating|powering|automating|solving|scaling)\s+([a-zA-Z0-9 ,&'/-]{4,48})$",
        re.IGNORECASE,
    )

    for seg in segments:
        s = seg.strip(" -,:;.")
        if not s or BAD_FOCUS_RE.search(s):
            continue
        m = gerund_re.match(s)
        if m:
            verb = m.group(1).lower()
            rest = m.group(2).strip(" -,:;.")
            if "@" in rest or len(rest.split()) < 2:
                continue
            phrase = f"{verb} {rest}"
            if 12 <= len(phrase) <= 56:
                return phrase
    return ""


def extract_product_topic(headline: str, company_name: str = "") -> str:
    """Extract a clean noun phrase describing the startup's product/space from the headline."""
    if not headline:
        return ""
    for seg in re.split(r"[|•\n]+", _strip_emojis(headline)):
        s = seg.strip(" -,:;.")
        if not s or len(s) < 6 or len(s) > 48:
            continue
        if "@" in s or BAD_FOCUS_RE.search(s) or TITLE_WORDS_RE.search(s):
            continue
        if company_name and company_name.lower() in s.lower():
            continue
        if PRODUCT_HINT_RE.search(s) and 2 <= len(s.split()) <= 6:
            return s
    return ""


def score_activity(activity_text: str) -> tuple[float, str]:
    """Parse LinkedIn Activity timestamps (e.g., 2d, 1w, 1mo, 1yr) into a recency score."""
    if not activity_text or not activity_text.strip():
        return 0.0, "inactive (no activity section)"

    lower = activity_text.lower()
    if (
        "hasn't posted" in lower
        or "hasn’t posted" in lower
        or "no recent activity" in lower
        or "no posts yet" in lower
    ):
        return 0.0, "inactive (hasn't posted lately)"

    patterns = [
        (r"\b(\d+)\s*(?:m|min|mins|minute|minutes|h|hr|hrs|hour|hours)\b", 1.0, "very active (today)"),
        (r"\b(\d+)\s*(?:d|day|days)\b", 0.95, "active ({n}d ago)"),
        (r"\b(\d+)\s*(?:w|wk|wks|week|weeks)\b", None, "active ({n}w ago)"),
        (r"\b(\d+)\s*(?:mo|mos|month|months)\b", None, "inactive ({n}mo ago)"),
        (r"\b(\d+)\s*(?:y|yr|yrs|year|years)\b", 0.10, "inactive ({n}yr ago)"),
    ]
    best_score = 0.0
    best_label = "inactive (no recent date)"

    for pat, fixed_score, label_fmt in patterns:
        for match in re.finditer(pat, lower):
            n = int(match.group(1))
            if fixed_score is None:
                if "w" in pat:
                    # 1w-2w is genuinely active (0.85); 3w+ is borderline (0.60).
                    sc = 0.85 if n <= 2 else 0.60
                else:
                    sc = 0.45 if n <= 1 else (0.25 if n <= 3 else 0.10)
            else:
                sc = fixed_score
            if sc > best_score:
                best_score = sc
                best_label = label_fmt.format(n=n)

    if best_score == 0.0 and ("posted" in lower or "reposted" in lower or "commented" in lower):
        return 0.50, "unclear recency (no timestamp)"
    return best_score, best_label


def _ngrams(text: str) -> Counter[str]:
    tokens = [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOP_WORDS and len(t) > 1]
    grams = list(tokens)
    grams.extend(f"{tokens[i]} {tokens[i + 1]}" for i in range(len(tokens) - 1))
    return Counter(grams)


def compute_tfidf_similarity(user_doc: str, target_doc: str) -> float:
    """Compute unigram+bigram TF-IDF cosine similarity between user and founder profiles."""
    c1 = _ngrams(user_doc)
    c2 = _ngrams(target_doc)
    if not c1 or not c2:
        return 0.0

    vocab = set(c1) | set(c2)
    idf = {
        term: math.log(3.0 / (1.0 + (1 if term in c1 else 0) + (1 if term in c2 else 0))) + 1.0
        for term in vocab
    }

    dot = sum((c1[t] * idf[t]) * (c2[t] * idf[t]) for t in (set(c1) & set(c2)))
    norm1 = math.sqrt(sum((c1[t] * idf[t]) ** 2 for t in c1))
    norm2 = math.sqrt(sum((c2[t] * idf[t]) ** 2 for t in c2))
    if norm1 == 0.0 or norm2 == 0.0:
        return 0.0
    return max(0.0, min(1.0, dot / (norm1 * norm2)))


_NON_FOUNDER_ROLE_RE = re.compile(
    r"\b(?:assistant\s+to\s+(?:the\s+)?co-?founder|executive\s+assistant|personal\s+assistant)\b",
    re.IGNORECASE,
)

_CURRENT_INTERN_RE = re.compile(
    r"(?:"
    r"\bfounder(?:'s|s)?\s+office\s+intern\b|"
    r"\b(?:co-?\s*)?founder\s+intern\b|"
    r"\b(?:summer|winter|spring|fall|incoming|research|software|ai|ml|data|product|tech|engineering|marketing|operations|business)\s+intern\b|"
    r"\b(?:trainee|apprentice)\b|"
    r"\b(?:campus|student)\s+ambassador\b"
    r")",
    re.IGNORECASE,
)

_PAST_OR_HIRING_INTERN_RE = re.compile(
    r"\b(?:ex-?\s*intern|former\s+intern|past\s+intern|previously\s+intern|hiring\s+interns?|looking\s+for\s+interns?|mentor(?:ing)?\s+interns?)\b",
    re.IGNORECASE,
)

_GENERIC_INTERN_RE = re.compile(
    r"\bintern\b(?:\s*(?:@|at|in|-|\||,|/)|\s*$)",
    re.IGNORECASE,
)

_SELF_STUDENT_RE = re.compile(
    r"(?:"
    r"\b(?:cs|cse|it|ece|eee|ai|ml|engineering|college|university|undergrad(?:uate)?|b\.?tech|btech|b\.?e\.?|m\.?tech|mtech|bca|mca|bba|bsc|msc|phd|final[\s-]year|2nd[\s-]year|3rd[\s-]year|sophomore|junior|freshman)\s+student\b|"
    r"\bstudent\s+(?:at|@|in|pursuing|founder|co-?founder|developer|engineer|entrepreneur)\b|"
    r"\bpursuing\s+(?:b\.?tech|btech|b\.?e\.?|m\.?tech|mtech|bca|mca|bba|bachelor|master|degree|engineering)\b|"
    r"\b(?:undergraduate|undergrad)\s+(?:at|@|in|student|researcher|founder)\b|"
    r"\b(?:looking|actively\s+looking|seeking|open)\s+(?:for|to)\s+(?:an?\s+)?(?:internships?|summer\s+internships?|full[\s-]time\s+roles?|sde\s+roles?|opportunities)\b|"
    r"\bopen\s+to\s+work\b|"
    r"\b(?:aspiring|incoming)\s+(?:founder|co-?founder|entrepreneur|sde|swe|intern)\b|"
    r"\b(?:gdsc|gdg|mlsa|ieee\s+student|acm\s+student)\s+(?:lead|organizer|chapter|head|president|core\s+member)\b|"
    r"\b(?:class|batch)\s+of\s+20(?:2[7-9]|3[0-9])\b"
    r")",
    re.IGNORECASE,
)

_DEGREE_MARKER_RE = re.compile(
    r"\b(?:b\.?tech|btech|b\.?e\.?|bachelor|m\.?tech|mtech|bca|mca|bba|bsc|msc|university|institute\s+of\s+technology|college\s+of\s+engineering|polytechnic)\b",
    re.IGNORECASE,
)


def _has_ongoing_education(education_text: str, current_year: int | None = None) -> str | None:
    """Return a short reason if Education shows an ongoing college degree, else None."""
    if not education_text or not education_text.strip():
        return None
    year_now = current_year or datetime.now().year
    text = re.sub(r"\s+", " ", education_text)
    if not _DEGREE_MARKER_RE.search(text):
        return None

    for match in re.finditer(r"\b(20\d{2})\s*(?:-|–|—|\bto\b)\s*(20\d{2}|present)\b", text, re.IGNORECASE):
        start_y = int(match.group(1))
        end_tok = match.group(2).lower()
        if end_tok == "present" and start_y >= year_now - 6:
            return f"Ongoing degree listed in Education ({match.group(0)})"
        if end_tok.isdigit():
            end_y = int(end_tok)
            if start_y <= year_now and end_y > year_now and end_y <= year_now + 6:
                return f"Ongoing degree ending {end_y} listed in Education ({match.group(0)})"

    exp_match = re.search(r"\bexpected\s+(?:graduation\s+)?(20\d{2})\b", text, re.IGNORECASE)
    if exp_match and int(exp_match.group(1)) > year_now:
        return f"Expected graduation {exp_match.group(1)} listed in Education"
    return None


def classify_candidate_profile(
    config: dict,
    profile_data: dict[str, str],
    llm_backend: tuple[str, str, str] | None = None,
) -> ProfileClassification:
    """Classify full profile to filter out interns, current students, student founders, and non-decision-makers."""
    headline = profile_data.get("headline", "")
    top_card = profile_data.get("top_card_text", "")
    about = profile_data.get("about", "")
    current_exp = profile_data.get("current_experience", "")
    education = profile_data.get("education", "")

    role_surface = " | ".join(part for part in (headline, current_exp, top_card[:500]) if part)
    bio_surface = " | ".join(part for part in (headline, current_exp, about[:1200]) if part)

    if _NON_FOUNDER_ROLE_RE.search(role_surface):
        return ProfileClassification(
            is_valid_target=False,
            skip_status="skipped_not_founder",
            category="non_decision_maker",
            reason="Headline/current role is Assistant/EA, not a decision-maker.",
            source="rules",
        )

    cleaned_role = _PAST_OR_HIRING_INTERN_RE.sub(" ", role_surface)
    if _CURRENT_INTERN_RE.search(cleaned_role) or _GENERIC_INTERN_RE.search(_PAST_OR_HIRING_INTERN_RE.sub(" ", f"{headline} | {current_exp}")):
        return ProfileClassification(
            is_valid_target=False,
            skip_status="skipped_student_intern",
            category="intern",
            reason="Headline or current Experience indicates an Intern/Trainee/Ambassador role.",
            source="rules",
        )

    student_match = _SELF_STUDENT_RE.search(bio_surface)
    if student_match:
        return ProfileClassification(
            is_valid_target=False,
            skip_status="skipped_student_intern",
            category="student_founder" if re.search(r"\b(?:co-?\s*)?founder\b", headline, re.IGNORECASE) else "student",
            reason=f"Profile self-identifies as student/job-seeker ('{student_match.group(0).strip()}').",
            source="rules",
        )

    ongoing_edu = _has_ongoing_education(education)
    if ongoing_edu:
        return ProfileClassification(
            is_valid_target=False,
            skip_status="skipped_student_intern",
            category="student_founder" if re.search(r"\b(?:co-?\s*)?founder\b", headline, re.IGNORECASE) else "student",
            reason=ongoing_edu,
            source="rules",
        )

    if llm_backend is not None:
        llm_verdict = evaluate_profile_with_local_llm(config, profile_data, backend_info=llm_backend)
        if llm_verdict is not None:
            cat = llm_verdict.get("category") or "non_decision_maker"
            reason = llm_verdict.get("reason") or "Screened by LLM"
            is_stu_intern = llm_verdict.get("is_student_or_intern") or cat in ("student_founder", "intern", "student", "job_seeker")
            if not llm_verdict.get("decision_maker") or is_stu_intern:
                return ProfileClassification(
                    is_valid_target=False,
                    skip_status="skipped_student_intern" if is_stu_intern else "skipped_not_founder",
                    category=cat,
                    reason=reason,
                    source="llm",
                )
            return ProfileClassification(
                is_valid_target=True,
                skip_status="",
                category=cat,
                reason=reason,
                source="llm",
            )
        return ProfileClassification(
            is_valid_target=True,
            skip_status="",
            category="real_founder",
            reason="Passed full-profile rules (LLM returned fallback).",
            source="rules (llm fallback)",
        )

    return ProfileClassification(
        is_valid_target=True,
        skip_status="",
        category="real_founder",
        reason="Passed full-profile rules.",
        source="rules",
    )


def score_profile(config: dict, profile_data: dict[str, str]) -> MatchResult:
    """Score how well a Co-Founder's profile + activity matches the user's skills and goals."""
    skills = [s.strip() for s in config.get("skills", []) if s.strip()]
    domains = [d.strip() for d in config.get("target_domains", []) if d.strip()]
    user_role = config.get("internship_role", "")
    value_pitch = config.get("value_pitch", "")

    # Exclude student/seeking bio words so peers looking for internships don't inflate TF-IDF.
    user_doc = " ".join([user_role, value_pitch, " ".join(skills), " ".join(domains)])

    headline = profile_data.get("headline", "")
    about = profile_data.get("about", "")
    experience = profile_data.get("experience", "")
    profile_skills = profile_data.get("skills", "")
    activity = profile_data.get("activity", "")

    target_doc = " ".join([headline, about, experience, profile_skills, activity])

    tfidf_sim = compute_tfidf_similarity(user_doc, target_doc)
    matched_skills = [s for s in skills if _contains_term(target_doc, s)]
    matched_domains = [d for d in domains if _contains_term(target_doc, d)]
    hiring_signals = [h for h in HIRING_TERMS if _contains_term(target_doc, h)]
    activity_score, activity_label = score_activity(activity)
    company_name = extract_company_name(headline, experience)
    focus_phrase = extract_focus_phrase(headline, about)
    product_topic = extract_product_topic(headline, company_name)

    sim_component = min(1.0, tfidf_sim / 0.28) * 35.0
    overlap_raw = len(matched_skills) * 1.5 + len(matched_domains) * 0.8
    overlap_component = min(1.0, overlap_raw / 4.0) * 35.0
    activity_component = activity_score * 20.0
    hiring_component = 10.0 if hiring_signals else 0.0

    total = round(sim_component + overlap_component + activity_component + hiring_component, 1)

    if not matched_skills and not matched_domains and tfidf_sim < 0.04:
        total = min(total, 15.0)

    return MatchResult(
        score=total,
        tfidf_sim=round(tfidf_sim, 3),
        matched_skills=matched_skills,
        matched_domains=matched_domains,
        hiring_signals=hiring_signals,
        activity_label=activity_label,
        activity_score=activity_score,
        company_name=company_name,
        focus_phrase=focus_phrase,
        product_topic=product_topic,
    )


def _format_list(items: list[str]) -> str:
    formatted = ["LLMs" if item.strip().upper() == "LLM" else item for item in items]
    if not formatted:
        return ""
    if len(formatted) == 1:
        return formatted[0]
    if len(formatted) == 2:
        return f"{formatted[0]} and {formatted[1]}"
    return f"{', '.join(formatted[:-1])}, and {formatted[-1]}"


def _clean_first_name(full_name: str) -> str:
    """Extract first name and normalize ALL-CAPS names like SUMIT -> Sumit."""
    first = (full_name.strip().split() or ["there"])[0]
    if first.isupper() and len(first) > 1:
        return first.capitalize()
    return first


def _dedup_skills_against_text(skills: list[str], text: str, limit: int = 3) -> list[str]:
    """Filter out skills already mentioned in text so prose never repeats e.g. 'AI ... with AI'."""
    lower = text.lower()
    filtered = [
        s for s in skills
        if not _contains_term(lower, s) and not _contains_term(lower, f"{s}s")
    ]
    return filtered[:limit] if filtered else skills[:limit]


def generate_custom_note(
    config: dict,
    full_name: str,
    match: MatchResult,
    *,
    headline: str = "",
    about: str = "",
    llm_backend: tuple[str, str, str] | None = None,
) -> str:
    """Build a natural, human-sounding <=300-char connection note (via local LLM or template)."""
    first_name = _clean_first_name(full_name)
    role = config.get("internship_role", "Software & AI Engineering").strip()
    pitch = config.get("value_pitch", "building AI tools and full-stack web apps").strip()

    cfg_skills = [s.strip() for s in config.get("skills", []) if s.strip()]
    merged = list(dict.fromkeys(match.matched_skills + cfg_skills))
    company = match.company_name
    focus = match.focus_phrase
    product = match.product_topic

    context_text = f"{focus} {product} {pitch}".strip()
    chosen_skills = _dedup_skills_against_text(merged, context_text, limit=3)
    skills_str = _format_list(chosen_skills) or "Python and full-stack development"

    if llm_backend is not None or (config.get("llm_provider") or "").lower() not in ("none", "off", "false", "template"):
        sys_prompt = (
            "Write a short, polite LinkedIn connection note under 285 characters from a student seeking an internship. "
            "Rules: plain conversational English, NO em dashes, NO double dashes, NO hashtags, NO placeholders, "
            "NO hype words like 'energetic' or 'game-changer'. Output ONLY the note text."
        )
        usr_prompt = (
            f"Recipient first name: {first_name}\n"
            f"Company: {company or 'unknown'}\n"
            f"Headline: {headline[:180]}\n"
            f"About snippet: {about[:260]}\n"
            f"Matched skills: {skills_str}\n"
            f"Student goal: {role} internship, {pitch}\n"
            "Write 2-3 short sentences under 285 characters total."
        )
        llm_note = generate_text_with_local_llm(
            config,
            sys_prompt,
            usr_prompt,
            max_chars=MAX_NOTE_CHARS,
            backend_info=llm_backend,
        )
        if llm_note:
            return llm_note
    pitch_with_skills = pitch if skills_str.lower() in pitch.lower() else f"{pitch} with {skills_str}"

    non_dup_domains = [d for d in match.matched_domains if d.lower() not in skills_str.lower() and d.lower() not in context_text.lower()]
    topic = non_dup_domains[0] if non_dup_domains else (match.matched_domains[0] if match.matched_domains else "early-stage tech")
    is_hiring = any(k in match.hiring_signals for k in ("hiring", "we're hiring", "intern", "internship", "looking for"))

    candidates: list[str] = []

    if company and focus:
        candidates.extend([
            f"Hi {first_name}, saw what your team at {company} is doing around {focus}. I'm looking for a {role} internship and work with {skills_str}. Happy to share my projects if you're open to connecting.",
            f"Hi {first_name}, noticed {company} is {focus}. I'm currently looking for a {role} internship focused on {pitch_with_skills}. Would love to connect.",
        ])
    elif company and product:
        candidates.extend([
            f"Hi {first_name}, came across {company} and your work on {product}. I'm looking for a {role} internship and have been {pitch_with_skills}. Happy to share my work if you're open to connecting.",
            f"Hi {first_name}, saw what you're building with {product} at {company}. I'm looking for a {role} internship and mostly work with {skills_str}. Would love to connect.",
        ])
    elif company:
        if is_hiring:
            candidates.append(
                f"Hi {first_name}, saw you're growing the team at {company}. I'm looking for a {role} internship and spend my time {pitch_with_skills}. Happy to share my resume if you're open to connecting."
            )
        candidates.extend([
            f"Hi {first_name}, came across {company} and wanted to connect. I'm looking for a {role} internship where I can help with {pitch_with_skills}. Happy to share my projects anytime.",
            f"Hi {first_name}, been following what you're building at {company}. I'm looking for a {role} internship and work with {skills_str}. Would be great to connect.",
        ])
    elif focus:
        candidates.extend([
            f"Hi {first_name}, saw your work {focus} and wanted to connect. I'm looking for a {role} internship and spend my time {pitch_with_skills}. Happy to share my projects.",
        ])
    elif product:
        candidates.extend([
            f"Hi {first_name}, came across your work on {product}. I'm looking for a {role} internship and have been {pitch_with_skills}. Would love to connect.",
        ])
    else:
        candidates.extend([
            f"Hi {first_name}, saw your recent posts in {topic} and wanted to connect. I'm looking for a {role} internship and spend my time {pitch_with_skills}. Happy to share my resume.",
            f"Hi {first_name}, been following your updates around {topic}. I'm looking for a {role} internship and work with {skills_str}. Would love to connect and share some of my work.",
        ])

    seed = int(hashlib.md5(full_name.encode("utf-8")).hexdigest(), 16)
    ordered = candidates[seed % len(candidates):] + candidates[:seed % len(candidates)]

    for option in ordered:
        if len(option) <= MAX_NOTE_CHARS:
            return option

    compact_options = [
        f"Hi {first_name}, came across your work{' at ' + company if company else ''} on {product or focus or topic}. I'm looking for a {role} internship and work with {skills_str}. Would love to connect.",
        f"Hi {first_name}, came across your work{' at ' + company if company else ''} and wanted to connect. I'm looking for a {role} internship with {skills_str} experience. Happy to share my resume.",
    ]
    for opt in compact_options:
        if len(opt) <= MAX_NOTE_CHARS:
            return opt
    return compact_options[-1][: MAX_NOTE_CHARS - 3].rstrip() + "..."


def generate_followup_dm(
    config: dict,
    full_name: str,
    headline: str = "",
    matched_skills_csv: str = "",
    llm_backend: tuple[str, str, str] | None = None,
) -> str:
    """Build a natural, varied follow-up DM tailored to each founder (via local LLM or template)."""
    first_name = _clean_first_name(full_name)
    role = config.get("internship_role", "Software & AI Engineering").strip()
    pitch = config.get("value_pitch", "building AI tools and full-stack web apps").strip()

    company = extract_company_name(headline)
    focus = extract_focus_phrase(headline)
    product = extract_product_topic(headline, company)

    row_skills = [
        s.strip()
        for s in matched_skills_csv.split(",")
        if s.strip() and s.strip().lower() != "none"
    ]
    cfg_skills = [s.strip() for s in config.get("skills", []) if s.strip()]
    merged_skills = list(dict.fromkeys(row_skills + cfg_skills))

    context_text = f"{pitch} {focus} {product}".strip()
    chosen_skills = _dedup_skills_against_text(merged_skills, context_text, limit=3)
    skills_str = _format_list(chosen_skills) or "Python and full-stack development"

    portfolio = config.get("portfolio_url", "").strip()
    resume = config.get("resume_link", "").strip()
    your_name = config.get("your_name", "").strip()

    if llm_backend is not None or (config.get("llm_provider") or "").lower() not in ("none", "off", "false", "template"):
        sys_prompt = (
            "Write a short, warm LinkedIn follow-up DM after a founder accepted a connection request. "
            "Rules: 3 short paragraphs, plain natural English, NO em dashes, NO double dashes, NO hype words, "
            "NO placeholders, do not include URLs (they are appended separately). Output ONLY the message body."
        )
        usr_prompt = (
            f"Founder first name: {first_name}\n"
            f"Company: {company or 'unknown'}\n"
            f"Headline: {headline[:200]}\n"
            f"Matched skills: {_format_list(row_skills[:3]) or skills_str}\n"
            f"Student goal: {role} internship, {pitch} using {skills_str}\n"
            "Thank them for connecting, mention their work naturally, and offer to share resume or do a small starter task."
        )
        llm_dm = generate_text_with_local_llm(
            config,
            sys_prompt,
            usr_prompt,
            max_chars=900,
            backend_info=llm_backend,
        )
        if llm_dm:
            parts = [llm_dm]
            links = [
                x for x in (
                    f"GitHub / Portfolio: {portfolio}" if portfolio else "",
                    f"Resume: {resume}" if resume else "",
                ) if x
            ]
            if links:
                parts.append("\n".join(links))
            if your_name:
                parts.append(f"Thanks,\n{your_name}")
            return "\n\n".join(parts)

    seed = int(hashlib.md5(full_name.encode("utf-8")).hexdigest(), 16)

    if company and focus:
        openers = [
            f"Hi {first_name}, thanks for accepting. I saw that {company} is {focus} and wanted to follow up.",
            f"Hi {first_name}, appreciate you connecting. Been checking out what your team at {company} is doing around {focus}.",
        ]
    elif company and product:
        openers = [
            f"Hi {first_name}, thanks for connecting. Your work on {product} at {company} looked really interesting.",
            f"Hi {first_name}, appreciate you accepting. Good to follow what you're building with {product} at {company}.",
        ]
    elif company:
        openers = [
            f"Hi {first_name}, thanks for connecting. I've been checking out what you're building at {company}.",
            f"Hi {first_name}, appreciate the connection. Interesting to see what your team is working on at {company}.",
        ]
    else:
        openers = [
            f"Hi {first_name}, thanks for connecting. Enjoyed reading your recent posts on LinkedIn.",
            f"Hi {first_name}, appreciate you accepting. Good to connect with founders actively building right now.",
        ]

    if row_skills:
        row_skills_str = _format_list(row_skills[:3])
        extra_skills_str = _format_list(_dedup_skills_against_text(merged_skills, f"{context_text} {row_skills_str}", limit=3)) or skills_str
        middles = [
            f"I'm currently looking for a {role} internship. Most of my recent work has been {pitch} with {skills_str}.",
            f"Since you're working around {row_skills_str}, I'd love to explore a {role} internship where I can help with {extra_skills_str}.",
            f"Right now I'm looking for a {role} internship and spend most of my time {pitch} using {skills_str}.",
        ]
    else:
        middles = [
            f"I'm currently looking for a {role} internship and spend most of my time {pitch} using {skills_str}.",
            f"Right now I'm looking for a {role} internship where I can contribute with {skills_str}.",
            f"I'm exploring {role} internships at early-stage teams and build projects with {skills_str}.",
        ]

    closers = [
        "If your team has any internship openings or an upcoming project I could help with, I'd be glad to share my resume or take on a small starter task.",
        "If you have room for an intern in the coming weeks, let me know and I'll send over my resume and a couple of projects.",
        "Would you be open to a quick 10-minute chat if you're looking for extra engineering help?",
    ]

    opener = openers[seed % len(openers)]
    middle = middles[(seed // 3) % len(middles)]
    closer = closers[(seed // 7) % len(closers)]

    lines = [opener, "", middle]

    links: list[str] = []
    if portfolio:
        links.append(f"GitHub / Portfolio: {portfolio}")
    if resume:
        links.append(f"Resume: {resume}")
    if links:
        lines.append("")
        lines.extend(links)

    lines.extend(["", closer])
    if your_name:
        lines.append(f"\nThanks,\n{your_name}")
    return "\n".join(lines)


def generate_inmail(
    config: dict,
    full_name: str,
    match: MatchResult,
    *,
    headline: str = "",
    about: str = "",
    llm_backend: tuple[str, str, str] | None = None,
) -> tuple[str, str]:
    """Build a natural, non-robotic subject + body for LinkedIn Premium InMail."""
    first_name = _clean_first_name(full_name)
    role = config.get("internship_role", "Software & AI Engineering").strip()
    pitch = config.get("value_pitch", "building AI tools and full-stack web apps").strip()
    cfg_skills = [s.strip() for s in config.get("skills", []) if s.strip()]
    pool = list(dict.fromkeys(match.matched_skills + cfg_skills))
    skills = _dedup_skills_against_text(pool, pitch, limit=3)
    skills_str = _format_list(skills) or "Python and full-stack development"

    company = match.company_name
    subject = f"{role} Internship - {company}" if company else f"{role} Internship"
    subject = subject[:80]

    portfolio = config.get("portfolio_url", "").strip()
    resume = config.get("resume_link", "").strip()
    your_name = config.get("your_name", "").strip()

    if llm_backend is not None or (config.get("llm_provider") or "").lower() not in ("none", "off", "false", "template"):
        sys_prompt = (
            "Write a short, polite LinkedIn InMail from a student asking a startup founder about an internship. "
            "Rules: 3 short paragraphs, plain natural English, NO em dashes, NO double dashes, NO hype words, "
            "NO placeholders, do not include URLs. Output ONLY the email body."
        )
        usr_prompt = (
            f"Founder first name: {first_name}\n"
            f"Company: {company or 'unknown'}\n"
            f"Headline: {headline[:200]}\n"
            f"About snippet: {about[:280]}\n"
            f"Matched skills: {skills_str}\n"
            f"Student goal: {role} internship, {pitch} using {skills_str}\n"
            "Reference what they are building and offer to send resume or do a small starter task."
        )
        llm_body = generate_text_with_local_llm(
            config,
            sys_prompt,
            usr_prompt,
            max_chars=1000,
            backend_info=llm_backend,
        )
        if llm_body:
            parts = [llm_body]
            links = [
                x for x in (
                    f"GitHub / Portfolio: {portfolio}" if portfolio else "",
                    f"Resume: {resume}" if resume else "",
                ) if x
            ]
            if links:
                parts.append("\n".join(links))
            if your_name:
                parts.append(f"Thanks,\n{your_name}")
            return subject, "\n\n".join(parts)

    detail = match.focus_phrase or match.product_topic
    opener = f"Hi {first_name},"
    if company and detail:
        context = f"I saw your recent posts and what you're working on at {company} around {detail}."
    elif company:
        context = f"I saw your recent posts and what you're building at {company}."
    else:
        context = "I saw your recent posts on LinkedIn and wanted to reach out."

    body_parts = [
        opener,
        "",
        f"{context} I'm currently looking for a {role} internship, and most of my work has been {pitch} using {skills_str}.",
    ]
    if portfolio or resume:
        body_parts.append("")
        if portfolio:
            body_parts.append(f"GitHub / Portfolio: {portfolio}")
        if resume:
            body_parts.append(f"Resume: {resume}")
    body_parts.extend([
        "",
        "If your team has any open internship spots or upcoming projects I could help with, I'd be glad to send my resume or take on a small starter task.",
    ])
    if your_name:
        body_parts.append(f"\nThanks,\n{your_name}")

    return subject, "\n".join(body_parts)


POST_TECH_TERMS = (
    "RAG", "FastAPI", "LangChain", "LangGraph", "async queues", "caching", "WebSockets",
    "embeddings", "vector db", "evals", "fine-tuning", "agents", "inference", "Docker",
    "Redis", "Postgres", "Next.js", "TypeScript", "React", "Python", "LLMs", "API",
    "CI/CD", "webhooks", "deployment", "MVP", "onboarding", "pricing", "distribution",
)


def _extract_post_specifics(
    post_text: str,
    matched_skills: list[str],
    matched_domains: list[str],
) -> tuple[str, list[str]]:
    """Extract a concrete metric/milestone and specific tools/concepts from the post."""
    clean = _strip_emojis(post_text)
    metric = ""
    metric_match = re.search(
        r"\b(\d+(?:\.\d+)?%\s*(?:latency|faster|improvement|reduction|drop|boost|accuracy|growth|users)?|"
        r"\d+(?:\.\d+)?x\s*(?:faster|cheaper|better)?|"
        r"\d+\+?\s*(?:users|customers|students|founders|devs|developers|months|weeks|days|prototypes|iterations))\b",
        clean,
        re.IGNORECASE,
    )
    if metric_match:
        metric = re.sub(r"\s+", " ", metric_match.group(1)).strip()

    found_terms: list[str] = []
    for term in POST_TECH_TERMS:
        if _contains_term(clean, term) or (term == "LLMs" and _contains_term(clean, "LLM")):
            found_terms.append(term)
    for sk in matched_skills:
        lbl = "LLMs" if sk.strip().upper() == "LLM" else sk.strip()
        if lbl not in found_terms:
            found_terms.append(lbl)
    if not found_terms and matched_domains:
        found_terms.append(matched_domains[0])

    return metric, found_terms[:3]


def _detect_post_theme(post_text: str, matched_skills: list[str], matched_domains: list[str]) -> tuple[str, str]:
    """Detect the central theme and a concise noun topic from a LinkedIn post."""
    lower = post_text.lower()
    topic = _format_list(matched_skills[:2]) or (matched_domains[0] if matched_domains else "engineering")

    if any(k in lower for k in ("open source", "open-source", "open sourced", "open-sourced", "github")):
        return "open_source", topic
    if any(k in lower for k in ("launched", "launch", "shipped", "shipping", "live now", "v1", "beta", "built")):
        return "launch", topic
    if any(k in lower for k in ("lesson", "learned", "mistake", "failed", "failure", "hardest", "wish i knew")):
        return "lesson", topic
    if any(k in lower for k in ("latency", "faster", "speed", "performance", "cut ", "reduced", "accuracy", "benchmark")):
        return "performance", topic
    if any(k in lower for k in ("hiring", "intern", "internship", "join our team", "growing the team")):
        return "hiring", topic
    return "insight", topic


def generate_post_comment(
    config: dict,
    author_name: str,
    author_headline: str,
    post_text: str,
    match: MatchResult,
    *,
    llm_backend: tuple[str, str, str] | None = None,
) -> str:
    """Build a short, plain, non-slop human comment reacting to a concrete detail in the post."""
    first_name = _clean_first_name(author_name)
    theme, fallback_topic = _detect_post_theme(post_text, match.matched_skills, match.matched_domains)
    metric, specific_terms = _extract_post_specifics(post_text, match.matched_skills, match.matched_domains)
    tech_str = _format_list(specific_terms[:2]) or fallback_topic

    if llm_backend is not None or (config.get("llm_provider") or "").lower() not in ("none", "off", "false", "template"):
        sys_prompt = (
            "Write ONE short, plain LinkedIn comment (50-140 characters) like a normal engineering student replying "
            "to a post. Reference a specific number or tool from the post. NO motivational slogans, NO 'keep building', "
            "NO 'compounds fast', NO 'great post', NO 'love seeing', NO 'always good to see', NO em dashes, "
            "NO hashtags, NO job pitches. Output ONLY the comment."
        )
        usr_prompt = (
            f"Author first name: {first_name}\n"
            f"Author headline: {author_headline[:150]}\n"
            f"Post text: {post_text[:700]}\n"
            f"Specifics: metric={metric or 'none'}, tools={tech_str}, theme={theme}\n"
            "Write 1 natural, understated sentence."
        )
        llm_comment = generate_text_with_local_llm(
            config,
            sys_prompt,
            usr_prompt,
            max_chars=180,
            backend_info=llm_backend,
        )
        if llm_comment:
            return llm_comment

    company = match.company_name
    where = f" at {company}" if company else ""
    seed = int(hashlib.md5((author_name + post_text[:40]).encode("utf-8")).hexdigest(), 16)
    use_name = (seed % 3 == 0)
    prefix = f"{first_name}, " if use_name else ""

    if theme == "open_source":
        options = [
            f"{prefix}appreciate you putting the {tech_str} code on GitHub{where}. Way easier to learn from real code than blog posts.",
            f"Nice, thanks for open-sourcing the {tech_str} setup{where}. Going to read through how you structured it.",
        ]
    elif theme == "launch":
        if metric:
            options = [
                f"{prefix}congrats on getting the {tech_str} build out{where} to {metric}.",
                f"Congrats on shipping{where}, getting {tech_str} in front of {metric} is a solid step.",
            ]
        else:
            options = [
                f"{prefix}congrats on shipping the {tech_str} release{where}.",
                f"Nice milestone getting the {tech_str} build live{where}.",
            ]
    elif theme == "lesson":
        if metric:
            options = [
                f"{prefix}{metric} before figuring that out is super relatable with {tech_str}. Glad you shared the real version.",
                f"Easy trap to fall into with {tech_str}, especially around {metric}. Good reminder.",
            ]
        else:
            options = [
                f"{prefix}super relatable takeaway on {tech_str}. Good reminder to keep things simple early on.",
                f"Fair point on {tech_str}, most people skip talking about the failed iterations.",
            ]
    elif theme == "performance":
        if metric:
            options = [
                f"{prefix}{metric} improvement on {tech_str}{where} is solid, nice tuning.",
                f"Cutting {tech_str} overhead by {metric}{where} makes a real difference in prod.",
            ]
        else:
            options = [
                f"{prefix}nice tuning on the {tech_str} side{where}, latency adds up fast otherwise.",
                f"Good improvement on {tech_str}{where}, clean engineering shows up right away in speed.",
            ]
    elif theme == "hiring":
        options = [
            f"{prefix}good luck with the intern search{where}, {tech_str} is a fun stack to work on.",
            f"Hope you find good folks for the {tech_str} role{where}.",
        ]
    else:
        options = [
            f"{prefix}clean setup with {tech_str}, saves a lot of debugging headache later.",
            f"Makes a lot of sense on {tech_str}, simple setups usually hold up better in prod.",
        ]

    chosen = options[(seed // 5) % len(options)]
    return chosen[0].upper() + chosen[1:]
