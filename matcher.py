"""Local ML (TF-IDF + skill/activity scoring) matcher and detailed, natural-grammar note generator."""

from __future__ import annotations

import hashlib
import math
import re
from collections import Counter
from dataclasses import dataclass

MAX_NOTE_CHARS = 300

STOP_WORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has", "he",
    "in", "is", "it", "its", "of", "on", "or", "that", "the", "to", "was", "were",
    "will", "with", "we", "our", "you", "your", "i", "im", "my", "this", "their",
})

HIRING_TERMS = (
    "hiring",
    "we're hiring",
    "looking for",
    "intern",
    "internship",
    "join our team",
    "open roles",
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


def score_profile(config: dict, profile_data: dict[str, str]) -> MatchResult:
    """Score how well a Co-Founder's profile + activity matches the user's skills and goals."""
    skills = [s.strip() for s in config.get("skills", []) if s.strip()]
    domains = [d.strip() for d in config.get("target_domains", []) if d.strip()]
    user_role = config.get("internship_role", "")
    user_bio = config.get("my_bio", "")

    user_doc = " ".join([user_role, user_bio, " ".join(skills), " ".join(domains)])

    headline = profile_data.get("headline", "")
    about = profile_data.get("about", "")
    experience = profile_data.get("experience", "")
    activity = profile_data.get("activity", "")

    target_doc = " ".join([headline, about, experience, activity])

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


def _dedup_skills_against_text(skills: list[str], text: str, limit: int = 3) -> list[str]:
    """Filter out skills already mentioned in text so prose never repeats e.g. 'AI ... using AI'."""
    lower = text.lower()
    filtered = [s for s in skills if not _contains_term(lower, s)]
    return filtered[:limit] if filtered else skills[:limit]


def generate_custom_note(config: dict, full_name: str, match: MatchResult) -> str:
    """Build a detailed, grammatically clean <=300-char connection note tailored to the founder."""
    first_name = (full_name.strip().split() or ["there"])[0]
    role = config.get("internship_role", "Software & AI Engineering").strip()
    pitch = config.get("value_pitch", "building end-to-end AI and full-stack web apps").strip()

    chosen_skills = match.matched_skills[:3] if match.matched_skills else config.get("skills", [])[:3]
    company = match.company_name
    focus = match.focus_phrase
    product = match.product_topic

    context_text = f"{focus} {product} {pitch}".lower()
    if context_text.strip():
        deduped = [s for s in chosen_skills if s.lower() not in context_text]
        if deduped:
            chosen_skills = deduped
        else:
            chosen_skills = [s for s in config.get("skills", []) if s.lower() not in context_text][:2] or chosen_skills

    skills_str = _format_list(chosen_skills) or "Python and full-stack development"
    pitch_with_skills = pitch if skills_str.lower() in pitch.lower() else f"{pitch} using {skills_str}"

    non_dup_domains = [d for d in match.matched_domains if d.lower() not in skills_str.lower() and d.lower() not in context_text]
    topic = non_dup_domains[0] if non_dup_domains else (match.matched_domains[0] if match.matched_domains else "tech startups")
    is_hiring = any(k in match.hiring_signals for k in ("hiring", "we're hiring", "intern", "internship", "looking for"))

    candidates: list[str] = []

    if company and focus:
        candidates.extend([
            f"Hi {first_name}, really impressed by how {company} is {focus}. I'm seeking a {role} internship where I can contribute with {skills_str}—happy to share my resume and projects if you're open to a quick chat!",
            f"Hi {first_name}, loved seeing how {company} is {focus}! I'm looking for a {role} internship focused on {pitch_with_skills}. Would love to connect and share my work!",
        ])
    elif company and product:
        candidates.extend([
            f"Hi {first_name}, {company}'s work on {product} caught my eye! I'm seeking a {role} internship and have hands-on experience {pitch_with_skills}. Happy to share my projects if you're open to connecting!",
            f"Hi {first_name}, came across {company} and your focus on {product}. I'm looking for a {role} internship where I can add value with {skills_str}. Would love to connect and share my resume!",
        ])
    elif company:
        if is_hiring:
            candidates.append(
                f"Hi {first_name}, noticed you're growing the team at {company}! I'm seeking a {role} internship and bring hands-on experience {pitch_with_skills}. Happy to share my resume and projects!"
            )
        candidates.extend([
            f"Hi {first_name}, {company} looks super interesting! I'm seeking a {role} internship where I can contribute by {pitch_with_skills}. Happy to share my projects if you're open to a quick chat!",
            f"Hi {first_name}, came across your work at {company} and wanted to connect. I'm looking for a {role} internship and bring hands-on {skills_str} experience—would love to share my resume and learn about your team!",
        ])
    elif focus:
        candidates.extend([
            f"Hi {first_name}, loved seeing your work {focus}! I'm seeking a {role} internship focused on {pitch_with_skills}. Happy to share my resume and projects if you're open to connecting!",
        ])
    elif product:
        candidates.extend([
            f"Hi {first_name}, your work around {product} stood out to me! I'm looking for a {role} internship and bring hands-on experience {pitch_with_skills}. Would love to connect and share my work!",
        ])
    else:
        candidates.extend([
            f"Hi {first_name}, great seeing your recent posts in {topic}! I'm looking for a {role} internship where I can contribute by {pitch_with_skills}. Happy to share my resume if you're open to connecting!",
            f"Hi {first_name}, enjoyed following your updates around {topic}. I'm seeking a {role} internship and bring hands-on {skills_str} experience—would love to connect and share some of my projects!",
        ])

    seed = int(hashlib.md5(full_name.encode("utf-8")).hexdigest(), 16)
    ordered = candidates[seed % len(candidates):] + candidates[:seed % len(candidates)]

    for option in ordered:
        if len(option) <= MAX_NOTE_CHARS:
            return option

    # Slightly tighter fallback if a company/product string was very long.
    compact_options = [
        f"Hi {first_name}, {company + ' ' if company else ''}caught my eye{', especially ' + (product or focus) if (product or focus) else ''}! I'm seeking a {role} internship with {skills_str} experience—happy to share my resume and projects!",
        f"Hi {first_name}, came across your work{' at ' + company if company else ''} and wanted to connect. I'm seeking a {role} internship with hands-on {skills_str} experience—happy to share my resume!",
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
) -> str:
    """Build a varied, personalized follow-up DM tailored to each founder and their matched skills."""
    first_name = (full_name.strip().split() or ["there"])[0]
    role = config.get("internship_role", "Software & AI Engineering").strip()
    pitch = config.get("value_pitch", "building end-to-end AI and full-stack web apps").strip()

    company = extract_company_name(headline)
    focus = extract_focus_phrase(headline)
    product = extract_product_topic(headline, company)

    # Prefer skills that actually matched this founder's profile, topped up with config skills.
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

    seed = int(hashlib.md5(full_name.encode("utf-8")).hexdigest(), 16)

    if company and focus:
        openers = [
            f"Hi {first_name}, thanks for connecting! Seeing how {company} is {focus} really stood out to me.",
            f"Hi {first_name}, appreciate the connection! Really like what your team at {company} is doing around {focus}.",
        ]
    elif company and product:
        openers = [
            f"Hi {first_name}, thanks for connecting! {company}'s focus on {product} caught my attention.",
            f"Hi {first_name}, appreciate you accepting! Excited to follow what you're building with {product} at {company}.",
        ]
    elif company:
        openers = [
            f"Hi {first_name}, thanks for connecting! I've been checking out what you're building at {company}.",
            f"Hi {first_name}, appreciate the connect! Really interesting to see the work coming out of {company}.",
        ]
    else:
        openers = [
            f"Hi {first_name}, thanks for connecting! I've been enjoying your recent posts and startup work on LinkedIn.",
            f"Hi {first_name}, appreciate you accepting! Great connecting with builders actively shipping in the startup space.",
        ]

    if row_skills:
        row_skills_str = _format_list(row_skills[:3])
        extra_skills_str = _format_list(_dedup_skills_against_text(merged_skills, f"{context_text} {row_skills_str}", limit=3)) or skills_str
        middles = [
            f"I'm currently looking for a {role} internship—especially around {pitch}, with hands-on experience in {skills_str}.",
            f"Since your work overlaps with {row_skills_str}, I'd love to explore a {role} internship where I can contribute with {extra_skills_str}.",
            f"I'm seeking a hands-on {role} internship right now, focusing on {pitch} using {skills_str}.",
        ]
    else:
        middles = [
            f"I'm currently looking for a {role} internship where I can contribute immediately by {pitch} with {skills_str}.",
            f"I'm exploring {role} internships right now and spend most of my time {pitch} using {skills_str}.",
            f"Right now I'm seeking a {role} internship and bring practical experience in {skills_str}.",
        ]

    closers = [
        "If you're bringing on interns or have an upcoming project I could help with, I'd love to share my work or take on a small starter task!",
        "Would you be open to a quick 10-minute chat if your team has any internship needs coming up?",
        "If there's room for an intern who ships fast, I'd be glad to send over my resume and a couple of recent builds.",
    ]

    opener = openers[seed % len(openers)]
    middle = middles[(seed // 3) % len(middles)]
    closer = closers[(seed // 7) % len(closers)]

    lines = [opener, "", middle]

    links: list[str] = []
    if portfolio:
        links.append(f"Portfolio/GitHub: {portfolio}")
    if resume:
        links.append(f"Resume: {resume}")
    if links:
        lines.append("")
        lines.extend(links)

    lines.extend(["", closer])
    if your_name:
        lines.append(f"\nBest,\n{your_name}")
    return "\n".join(lines)


def generate_inmail(config: dict, full_name: str, match: MatchResult) -> tuple[str, str]:
    """Build a subject + body for LinkedIn Premium InMail to high-match Follow-only founders."""
    first_name = (full_name.strip().split() or ["there"])[0]
    role = config.get("internship_role", "Software & AI Engineering").strip()
    pitch = config.get("value_pitch", "building end-to-end AI and full-stack web apps").strip()
    pool = match.matched_skills or [s.strip() for s in config.get("skills", []) if s.strip()]
    skills = _dedup_skills_against_text(pool, pitch, limit=4)
    skills_str = _format_list(skills) or "Python and full-stack development"

    company = match.company_name
    subject = f"{role} Internship - {company}" if company else f"{role} Internship Inquiry"
    subject = subject[:80]

    portfolio = config.get("portfolio_url", "").strip()
    resume = config.get("resume_link", "").strip()
    your_name = config.get("your_name", "").strip()

    detail = match.focus_phrase or match.product_topic
    opener = f"Hi {first_name},"
    if company and detail:
        context = f"I came across your work at {company} on {detail} and wanted to reach out directly."
    elif company:
        context = f"I came across your work at {company} and wanted to reach out directly."
    else:
        context = "I came across your recent LinkedIn posts and wanted to reach out directly."
    body_parts = [
        opener,
        "",
        f"{context} I'm looking for a {role} internship where I can contribute hands-on—especially {pitch} with {skills_str}.",
    ]
    if portfolio or resume:
        body_parts.append("")
        if portfolio:
            body_parts.append(f"Portfolio/GitHub: {portfolio}")
        if resume:
            body_parts.append(f"Resume: {resume}")
    body_parts.extend([
        "",
        "If you're open to an energetic intern who ships fast, I'd love to share more or take on a small sample task!",
    ])
    if your_name:
        body_parts.append(f"\nBest,\n{your_name}")

    return subject, "\n".join(body_parts)
