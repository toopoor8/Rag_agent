import re
from pathlib import Path

from curl_cffi import requests
from bs4 import BeautifulSoup

REPLACERS = [
    (re.compile(r"\xa0"), " "),  
    (re.compile(r"\[\s*\d+(?:\s*[,;\-–]\s*\d+)*\s*\]"), " "),  
    (re.compile(r"\[\s*\]"), " "), 
    (re.compile(r"\(\s*fig\.?\s*\d+[a-z]?\s*\)", re.I), " "),  
    (re.compile(r"\bfig\.?\s*\d+[a-z]?\b", re.I), " "),        
    (re.compile(r"\bfigure\s*\d+[a-z]?\b", re.I), " "),
    (re.compile(r"^\s*keywords?:?\s*.+$", re.I), " "),        
    (re.compile(r"[ \t]+"), " "),                              
]

TAIL_CUT = re.compile(r"\n\s*(references|acknowledg(e)?ments|funding)\s*\n", re.I)
MANY_NEWLINES = re.compile(r"\n{3,}")

def clean_text(text: str) -> str:
    lines = []
    for line in text.splitlines():
        cleaned_line = line
        for rx, repl in REPLACERS:
            cleaned_line = rx.sub(repl, cleaned_line)
        
        if not is_noise_line(cleaned_line):
            lines.append(cleaned_line)
    
    text = "\n".join(lines)
    text = TAIL_CUT.split(text, maxsplit=1)[0]
    text = MANY_NEWLINES.sub("\n\n", text).strip()
    text = text.replace('\n', ' ')

    return text

def is_noise_line(line: str) -> bool:
    s = line.strip()
    if not s:
        return True
    
    low = s.lower()

    if "open in a new tab" in low:
        return True

    if re.match(r"^(table|figure)\s*\d+[\.:]?\s*$", low):
        return True

    letters = sum(ch.isalpha() for ch in s)
    digits = sum(ch.isdigit() for ch in s)
    other = len(s) - letters - digits

    if len(s) >= 20:
        digit_ratio = digits / len(s)
        nonalpha_ratio = (digits + other) / len(s)
        if digit_ratio > 0.25 and letters < 20:
            return True
        if nonalpha_ratio > 0.60 and letters < 25:
            return True

    return False


def drop_leading_title(text: str, titles: set[str]) -> str:
    lines = [ln.strip() for ln in text.splitlines()]
    while lines and not lines[0]:
        lines.pop(0)
    if lines and lines[0].lower() in titles:
        lines = lines[1:]
        
    return "\n".join(lines).strip()


def extract_section(article_soup: BeautifulSoup, keywords: list[str]) -> str:
    body = article_soup.find("section", class_="body main-article-body")
    if not body:
        return ""

    parts = []
    for sec in body.find_all(["section", "div"], recursive=True):
        h = sec.find(["h2", "h3"])
        if not h:
            continue
        header = h.get_text(" ", strip=True).lower()
        if any(k in header for k in keywords):
            ps = sec.find_all("p")
            if ps:
                parts.append("\n".join(p.get_text(" ", strip=True) for p in ps))
            else:
                parts.append(sec.get_text("\n", strip=True))

    return clean_text("\n\n".join(parts))


def save_article(pmcid: str, article_name: str, abstract: str, intro: str, concl: str, out_dir: Path) -> None:
    blocks = []

    blocks.append(f"PMCID\n{pmcid}")
    blocks.append(f"TITLE\n{article_name}")

    if abstract:
        abstract = drop_leading_title(abstract, {"abstract"})
        blocks.append("ABSTRACT\n" + abstract)

    if intro:
        intro = drop_leading_title(intro, {"introduction", "background"})
        blocks.append("INTRODUCTION\n" + intro)

    if concl:
        concl = drop_leading_title(concl, {"conclusion", "conclusions"})
        blocks.append("CONCLUSION\n" + concl)

    if not blocks:
        return

    (out_dir / f"{pmcid}.txt").write_text(
        "\n\n".join(blocks) + "\n",
        encoding="utf-8"
    )


def get_articles(parsing_theme: str):
    session = requests.Session(impersonate="chrome142")
    out_dir = Path("articles") / parsing_theme  
    if out_dir.exists() and any(out_dir.iterdir()):
        return
    
    out_dir.mkdir(parents=True, exist_ok=True)
    
    for page in range(1, 11):
        request = session.get(
            "https://pmc.ncbi.nlm.nih.gov/search/",
            params={"term": parsing_theme, "sort": "relevance", "page": page},
            timeout=30,
        )

        soup = BeautifulSoup(request.text, "html.parser")
        tags = soup.find_all("a", class_="usa-link docsum-title docsum-link")
        urls = [t.get("href") for t in tags if t.get("href")]

        for url in urls:
            article = session.get(url)
            article_text = BeautifulSoup(article.text, "html.parser")
            article_name = article_text.find("hgroup").get_text()

            pmcid = url.rstrip("/").split("/")[-1]

            abstract = extract_section(article_text, ["abstract"])
            intro = extract_section(article_text, ["introduction", "background"])

            concl = extract_section(article_text, ["conclusion", "conclusions"])
            if not concl:
                concl = extract_section(article_text, ["discussion"])

            save_article(pmcid, article_name, abstract, intro, concl, out_dir)
            print("saved:", out_dir / f"{pmcid}.txt")
