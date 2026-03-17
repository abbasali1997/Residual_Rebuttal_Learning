import json
import re
from typing import List, Dict
import fitz  # PyMuPDF
from openai import OpenAI

client = OpenAI()

def extract_text_from_pdf(pdf_path: str) -> str:
    doc = fitz.open(pdf_path)
    text = []
    for page in doc:
        text.append(page.get_text("text"))
    doc.close()
    return "\n".join(text)


def clean_text(text: str) -> str:
    text = text.replace("\r", "\n")
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text


def find_section_titles(text: str) -> List[str]:
    lines = [line.strip() for line in text.splitlines()]
    titles = []

    numbered_pattern = re.compile(
        r'^\d+(?:\.\d+)*\.?\s+[A-Z][A-Za-z0-9 ,:/\-\(\)&]+$'
    )

    plain_heading_pattern = re.compile(
        r'^(Abstract|Introduction|Background|Related Work|Methodology|Methods|'
        r'Experiments|Results|Discussion|Conclusion|Conclusions|References|'
        r'Acknowledgments?|Appendix|Limitations|Future Work)$',
        re.IGNORECASE
    )

    for line in lines:
        if not line:
            continue

        candidate = re.sub(r"\s+", " ", line).strip()

        if len(candidate) > 100:
            continue

        if numbered_pattern.match(candidate):
            titles.append(candidate)
            continue

        if plain_heading_pattern.match(candidate):
            titles.append(candidate)

    seen = set()
    unique_titles = []
    for t in titles:
        k = t.lower()
        if k not in seen:
            seen.add(k)
            unique_titles.append(t)

    return unique_titles


def split_into_sections(text: str, section_titles: List[str]) -> Dict[str, str]:
    if not section_titles:
        return {}

    escaped_titles = [re.escape(title) for title in section_titles]
    pattern = r'(?m)^(' + '|'.join(escaped_titles) + r')\s*$'

    matches = list(re.finditer(pattern, text))
    sections = {}

    for i, match in enumerate(matches):
        title = match.group(1)
        start = match.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        sections[title] = text[start:end].strip()

    return sections


def extract_abstract(text: str) -> str:
    """
    Try to extract abstract text between 'Abstract' and the next section heading.
    """
    abstract_match = re.search(
        r'(?is)\bAbstract\b\s*(.*?)(?=\n\s*(?:\d+(?:\.\d+)*\.?\s+[A-Z]|Introduction|Background|Related Work|Methods?|Conclusion|References)\b)',
        text
    )
    return abstract_match.group(1).strip()[:3000] if abstract_match else ""


def choose_relevant_titles_with_llm(
    section_titles: List[str],
    user_goal: str,
    paper_title: str = "",
    abstract: str = "",
    max_sections: int = 3,
    model: str = "gpt-4.1-mini"
) -> List[str]:
    """
    Ask the LLM to choose the most relevant section titles.
    """
    prompt = f"""
You are helping select the most relevant sections from a research paper.

User goal:
{user_goal}

Paper title:
{paper_title or "Unknown"}

Paper abstract:
{abstract or "Not available"}

Available section titles:
{json.dumps(section_titles, ensure_ascii=False, indent=2)}

Return ONLY valid JSON in this format:
{{
  "selected_titles": ["title1", "title2", "title3"]
}}

Rules:
- Pick at most {max_sections} titles
- Only choose titles exactly from the provided list
- Prefer sections that best help with the user's goal
- Avoid References/Acknowledgments unless explicitly relevant
"""

    response = client.responses.create(
        model=model,
        input=prompt
    )

    text = response.output_text.strip()

    try:
        data = json.loads(text)
        selected = data.get("selected_titles", [])
        valid_titles = set(section_titles)
        return [t for t in selected if t in valid_titles][:max_sections]
    except json.JSONDecodeError:
        return []


def get_selected_sections(sections: Dict[str, str], selected_titles: List[str]) -> Dict[str, str]:
    return {title: sections[title] for title in selected_titles if title in sections}


if __name__ == "__main__":
    pdf_path = "paper.pdf"
    user_goal = "Find the sections most relevant for understanding the method and experimental results."

    text = clean_text(extract_text_from_pdf(pdf_path))
    section_titles = find_section_titles(text)
    sections = split_into_sections(text, section_titles)
    abstract = extract_abstract(text)

    selected_titles = choose_relevant_titles_with_llm(
        section_titles=section_titles,
        user_goal=user_goal,
        paper_title="My Research Paper",
        abstract=abstract,
        max_sections=3,
        model="gpt-4.1-mini"
    )

    print("LLM selected titles:")
    print(selected_titles)

    selected_sections = get_selected_sections(sections, selected_titles)

    for title, content in selected_sections.items():
        print("\n" + "=" * 80)
        print(title)
        print("=" * 80)
        print(content[:4000])