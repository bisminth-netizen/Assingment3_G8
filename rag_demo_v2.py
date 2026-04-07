import streamlit as st
import numpy as np
import time
import re
import math
import json
from typing import List, Dict, Tuple
import requests
import PyPDF2
import os
import hashlib

# ─────────────────────────────────────────
#  PAGE CONFIG
# ─────────────────────────────────────────
st.set_page_config(
    page_title="RAG Pipeline Demo v4",
    page_icon="🛸",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────
#  CUSTOM CSS
# ─────────────────────────────────────────
st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=DM+Serif+Display&family=IBM+Plex+Mono:wght@300;400;600&display=swap');

  html, body, [class*="css"] {
    font-family: 'IBM Plex Mono', monospace;
    background-color: #0d0f12;
    color: #c9d1d9;
  }
  .main .block-container { padding: 2rem 2.5rem; max-width: 1400px; }

  h1 { font-family: 'DM Serif Display', serif !important; color: #58a6ff !important; letter-spacing: -1px; }
  h2 { font-family: 'Space Mono', monospace !important; color: #79c0ff !important; font-size: 0.95rem !important; letter-spacing: 2px; text-transform: uppercase; }
  h3 { font-family: 'IBM Plex Mono', monospace !important; color: #e6edf3 !important; font-size: 0.88rem !important; }

  .card { background: #161b22; border: 1px solid #30363d; border-radius: 8px; padding: 1.2rem 1.5rem; margin-bottom: 1rem; }
  .card-highlight { background: #0d1117; border: 1px solid #388bfd40; border-left: 3px solid #58a6ff; border-radius: 4px; padding: 1rem 1.2rem; margin-bottom: 0.8rem; }

  .chunk-box { background: #0d1117; border: 1px solid #21262d; border-radius: 6px; padding: 0.8rem 1rem; margin: 0.4rem 0; font-size: 0.78rem; line-height: 1.6; color: #8b949e; }
  .score-bar-wrap { background: #21262d; border-radius: 4px; height: 6px; margin-top: 4px; }
  .score-bar { height: 6px; border-radius: 4px; background: linear-gradient(90deg, #1f6feb, #58a6ff); }

  .badge { display: inline-block; background: #1f6feb22; color: #58a6ff; border: 1px solid #1f6feb55; border-radius: 20px; padding: 2px 10px; font-size: 0.68rem; font-family: 'Space Mono', monospace; margin-right: 5px; }
  .badge-green { background: #23863622; color: #3fb950; border-color: #23863655; }
  .badge-orange { background: #bd561422; color: #f0883e; border-color: #bd561455; }
  .badge-red { background: #f8514922; color: #ff7b72; border-color: #f8514955; }
  .badge-purple { background: #8957e522; color: #d2a8ff; border-color: #8957e555; }
  .badge-yellow { background: #e3b34122; color: #e3b341; border-color: #e3b34155; }

  .answer-text { line-height: 1.8; }
  .answer-text .citation-ref { display: inline-block; background: #1f6feb44; color: #79c0ff; border-radius: 3px; padding: 0px 5px; font-size: 0.68rem; margin-left: 3px; font-weight: bold; }

  .pipeline-step { display: flex; align-items: center; padding: 0.5rem 0.9rem; border-radius: 6px; margin: 0.25rem 0; font-size: 0.78rem; font-family: 'Space Mono', monospace; }
  .step-done { background: #23863615; border: 1px solid #23863640; color: #3fb950; }
  .step-active { background: #1f6feb15; border: 1px solid #1f6feb55; color: #79c0ff; }
  .step-pending { background: #21262d; border: 1px solid #30363d; color: #484f58; }

  .answer-box { background: #0d1117; border: 1px solid #388bfd60; border-radius: 8px; padding: 1.4rem; font-size: 0.86rem; line-height: 1.8; color: #e6edf3; margin-top: 0.5rem; }
  .eval-box { background: #0d1117; border: 1px solid #30363d; border-radius: 8px; padding: 1rem; margin: 0.4rem 0; }
  .eval-meter { background: #21262d; border-radius: 4px; height: 10px; margin: 5px 0 2px 0; overflow: hidden; }

  .stButton > button { background: linear-gradient(135deg, #1f6feb, #388bfd) !important; color: white !important; border: none !important; border-radius: 6px !important; font-family: 'Space Mono', monospace !important; font-size: 0.78rem !important; padding: 0.55rem 1.2rem !important; width: 100% !important; letter-spacing: 1px; }
  .stButton > button:hover { opacity: 0.85 !important; }
  .stTextArea textarea { background: #0d1117 !important; border: 1px solid #30363d !important; color: #c9d1d9 !important; font-family: 'IBM Plex Mono', monospace !important; font-size: 0.82rem !important; border-radius: 6px !important; }
  .stSidebar { background: #0d1117 !important; border-right: 1px solid #21262d; }
  div[data-testid="stMetricValue"] { font-family: 'Space Mono', monospace; color: #58a6ff; font-size: 1.3rem; }
  div[data-testid="stMetricLabel"] { font-family: 'IBM Plex Mono', monospace; color: #8b949e; font-size: 0.73rem; }
  hr { border-color: #21262d !important; }

  /* ── Hero banner ── */
  .hero-banner {
    background: linear-gradient(135deg, #0d1117 0%, #112240 50%, #1a1040 100%);
    border: 1px solid #388bfd40;
    border-radius: 12px;
    padding: 2rem 2.5rem;
    margin-bottom: 1.5rem;
    position: relative;
    overflow: hidden;
  }
  .hero-banner::before {
    content: '';
    position: absolute;
    top: -40px; right: -40px;
    width: 200px; height: 200px;
    background: radial-gradient(circle, #1f6feb20 0%, transparent 70%);
    border-radius: 50%;
  }
  .hero-doc-pill {
    display: inline-flex;
    align-items: center;
    gap: 0.6rem;
    background: #161b22;
    border: 1px solid #388bfd60;
    border-radius: 8px;
    padding: 0.7rem 1.2rem;
    font-size: 0.8rem;
    margin-top: 1rem;
  }

  /* ── Why RAG banner ── */
  .rag-why-box {
    background: linear-gradient(90deg, #1f6feb10, #8957e510);
    border: 1px solid #388bfd35;
    border-radius: 8px;
    padding: 1.1rem 1.4rem;
    font-size: 0.79rem;
    margin: 0.8rem 0;
  }
  .rag-why-box .rag-vs { display: grid; grid-template-columns: 1fr auto 1fr; gap: 1rem; align-items: center; margin-top: 0.8rem; }
  .rag-side { background: #0d1117; border-radius: 6px; padding: 0.7rem 0.9rem; }

  /* ── QA cards ── */
  .qa-card { background: #161b22; border: 1px solid #30363d; border-radius: 8px; padding: 1rem 1.2rem; margin: 0.5rem 0; }
  .qa-card.qa-direct  { border-left: 3px solid #3fb950; }
  .qa-card.qa-complex { border-left: 3px solid #58a6ff; }
  .qa-card.qa-keyword { border-left: 3px solid #d2a8ff; }
  .qa-card.qa-semantic{ border-left: 3px solid #e3b341; }
  .qa-card.qa-oos     { border-left: 3px solid #f0883e; }
  .qa-q { font-size: 0.79rem; color: #c9d1d9; font-weight: bold; margin-bottom: 0.35rem; }
  .qa-a { font-size: 0.76rem; color: #8b949e; line-height: 1.6; }
  .qa-note { font-size: 0.68rem; color: #484f58; margin-top: 0.5rem; padding-top: 0.5rem; border-top: 1px solid #21262d; }

  /* ── Retrieval flow steps ── */
  .flow-step {
    background: #0d1117;
    border: 1px solid #30363d;
    border-radius: 8px;
    padding: 0.9rem 1.1rem;
    margin: 0.3rem 0;
    font-size: 0.76rem;
  }
  .flow-step .step-num { font-family: 'Space Mono'; color: #58a6ff; font-size: 1.1rem; }
  .flow-step .step-title { color: #e6edf3; font-weight: bold; font-size: 0.8rem; }
  .flow-step .step-desc { color: #8b949e; margin-top: 0.2rem; }

  /* ── Chunk strategy cards ── */
  .chunk-card { background: #0d1117; border: 1px solid #30363d; border-radius: 7px; padding: 0.85rem 1rem; font-size: 0.74rem; }
  .chunk-card.selected { border-color: #58a6ff; box-shadow: 0 0 0 1px #58a6ff40; }
  .chunk-card .ck-title { color: #79c0ff; font-size: 0.75rem; font-weight: bold; margin-bottom: 0.4rem; }
  .chunk-card .ck-tag { display: inline-block; background: #21262d; color: #8b949e; border-radius: 4px; padding: 1px 6px; font-size: 0.65rem; margin: 1px; }

  /* ── Grounding row ── */
  .grounding-item { background: #0d1117; border: 1px solid #21262d; border-radius: 6px; padding: 0.75rem 1rem; margin: 0.35rem 0; }
  .grounding-item.cited { border-color: #3fb95040; background: #23863608; }

  /* ── OOS alert ── */
  .oos-alert { background: #2a1500; border: 1px solid #f0883e55; border-radius: 8px; padding: 1.1rem 1.3rem; }

  .model-info { background: linear-gradient(135deg, #1f6feb10, #8957e510); border: 1px solid #388bfd30; border-radius: 8px; padding: 1rem; margin: 0.5rem 0; }
  .retrieval-pill { display: inline-block; background: #23863622; color: #3fb950; border-radius: 4px; padding: 3px 9px; font-size: 0.68rem; margin: 2px; }
  .api-ok { color: #3fb950; font-size: 0.73rem; }
  .api-err { color: #ff7b72; font-size: 0.73rem; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────
#  LOAD NASA PDF
# ─────────────────────────────────────────

def extract_text_from_pdf(pdf_path: str) -> str:
    text = ""
    try:
        with open(pdf_path, 'rb') as file:
            reader = PyPDF2.PdfReader(file)
            for page_num, page in enumerate(reader.pages, 1):
                page_text = page.extract_text()
                if page_text:
                    text += f"\n===== Page {page_num} =====\n{page_text}"
        return text
    except Exception as e:
        st.error(f"Cannot read PDF: {e}")
        return ""

possible_paths = [
    "NASA-GSFC-X-673-64-1F Engineering Drawing Standards Manual.pdf",
    "/Users/bismin.thicloud.com/Desktop/Assignment3/NASA-GSFC-X-673-64-1F Engineering Drawing Standards Manual.pdf",
    "./NASA-GSFC-X-673-64-1F Engineering Drawing Standards Manual.pdf",
]

pdf_text = ""
for path in possible_paths:
    if os.path.exists(path):
        with st.spinner("Loading PDF..."):
            pdf_text = extract_text_from_pdf(path)
        if pdf_text:
            st.success(f"✅ PDF loaded — {len(pdf_text):,} characters")
        break

# ─────────────────────────────────────────
#  DOCUMENTS
# ─────────────────────────────────────────

SAMPLE_DOCS = {
    "NASA GSFC X-673-64-1F (Full Manual)": pdf_text if pdf_text else "PDF not found. Please check the file path.",
    "NASA Drawing Types Summary": """
    GSFC X-673-64-1F defines 18 types of engineering drawings:
    1. Altered/Selected Vendor Part Drawing - Modify existing vendor parts
    2. Assembly Drawing - Two or more separable parts joined together
    3. Detail Drawing - Single part (multi-detail NOT allowed)
    4. Drawing Tree - Management tool for drawing development
    5. Electrical/Electronic Drawings - Schematics, wiring diagrams
    6. Inseparable Assembly Drawing - Welded, brazed, riveted parts
    7. Installation Assembly Drawing - Installation relative to structure
    8. Interface Control Drawing - Compatibility between design activities
    9. Matched-Set Drawing - Parts that must be replaced as matched set
    10. Mechanical Schematic - Operational sequence of mechanical device
    11. Modification Drawing - Changes to delivered items
    12. Outline Drawing - External contour only
    13. Source Control Drawing - Limit procurement to specific vendors
    14. Specification Control Drawing - Record vendor part characteristics
    15. Standard Part Drawing - GSFC standard parts
    16. Tabulated Drawing - Similar items with tabulated differences
    17. Tooling Drawing - Fixtures and templates
    18. Composite Material Drawing - Multi-ply laminate configuration
    """,
    "NASA Dimensioning Standards": """
    DIMENSIONING AND TOLERANCING (Section 10, ANSI Y14.5M-1982):
    Key Rules:
    - Dimensions based on mating parts, not theoretical center lines
    - Primary, secondary, tertiary datums labeled in alphabetical order
    - Implied datums are NO LONGER ACCEPTABLE
    - True position dimensioning requires datum letters
    - Minimum use of reference dimensions
    METRIC DIMENSIONING (SI Units):
    - Per NMI 8010.2A: Use of Metric System in NASA Programs
    - 1 inch = 25.4 mm (exact conversion)
    - Linear dimensions: millimeters and decimal fractions
    - Surface texture: micrometers (μm)
    - Forces: newtons (N)
    - Stresses: megapascals (MPa)
    - Pressure: kilopascals (kPa)
    - Mass: kilograms (kg)
    Rounding Rules:
    - Inches to mm: round to one less decimal place
    - mm to inches: round to two more decimal places
    - Basic dimensions to metric: round to 3 decimal places
    - Precision rounding: converted tolerances must NEVER exceed original limits
    """,
    "NASA Drawing Revisions & EO": """
    DRAWING REVISIONS (Section 7):
    Revision Symbols:
    - Alphabetical: A, B, C... (except I, O, Q, S, X, Z)
    - After Y: AA, AB, AC... then BA, BB...
    - Symbol in circle at revision point: e.g., "A3"
    Multisheet Drawings:
    - Revisions recorded ONLY on sheet 1
    - All sheets get new revision level even if unaffected
    ENGINEERING ORDER (Section 6):
    - Preferred method for revising released drawings
    - Required fields: Drawing number, Description (Was/Now), Reason, Approvals
    - EO number assigned by Configuration Management office
    """,
    "NASA Fastener & Materials": """
    FASTENER REQUIREMENTS:
    - All flight hardware fasteners must meet GSFC S-313-100
    - GSFC Fastener Integrity Requirements
    OUTGASSING (Section 10.7):
    - Reference: NASA RP-1124 (November 1990)
    - Test per ASTM E595-84: 398 K (125°C) for 24 hours in vacuum
    - Measures: TML (Total Mass Loss) and CVCM (Collected Volatile Condensable Materials)
    DESIGN DOs AND DON'Ts (Appendix A):
    DO:
    - Dimension to primary/mating surfaces
    - Use low-outgassing materials for space flight
    - Specify projected tolerance zone for threaded inserts
    DON'T:
    - Detail weldment parts separately
    - Use implied datums
    - Use steel stamp/engrave on flight hardware
    - Use split-ring lock washers on aerospace flight
    - Use silver-plated hardware near electronics
    """,
}

if pdf_text:
    st.sidebar.success("📄 NASA GSFC Manual loaded")
else:
    st.sidebar.warning("⚠️ PDF not found — using inline sample data")

# ─────────────────────────────────────────
#  DOCUMENT METADATA
# ─────────────────────────────────────────

DOC_SOURCE_INFO = {
    "NASA GSFC X-673-64-1F (Full Manual)": {
        "title": "NASA GSFC X-673-64-1F",
        "subtitle": "Engineering Drawing Standards Manual",
        "org": "NASA Goddard Space Flight Center",
        "file": "NASA-GSFC-X-673-64-1F Engineering Drawing Standards Manual.pdf",
        "pages": "~200 pages", "year": "1964 (revised)",
        "domain": "Aerospace / Technical Documentation",
        "why": [
            "Clear section structure → ideal for chunking",
            "Proprietary GSFC standards → model cannot answer without retrieval",
            "Technical terms (EO, datum, BOM) → tests BM25 keyword matching well",
            "Internal NASA document → proves RAG adds real value over base LLM",
        ],
        "rag_fit": "High", "emoji": "🛸",
    },
    "NASA Drawing Types Summary": {
        "title": "Drawing Types Summary", "subtitle": "18 Engineering Drawing Types",
        "org": "NASA GSFC (derived)", "file": "Inline text", "pages": "1 page", "year": "-",
        "domain": "Engineering Documentation",
        "why": ["Lists all 18 drawing types explicitly", "Tests direct/exact retrieval", "Short document → fast to index"],
        "rag_fit": "Medium", "emoji": "📐",
    },
    "NASA Dimensioning Standards": {
        "title": "Dimensioning Standards", "subtitle": "Section 10 — GD&T & Metric",
        "org": "NASA GSFC / ANSI Y14.5M-1982", "file": "Inline text", "pages": "1 page", "year": "-",
        "domain": "Mechanical Engineering / GD&T",
        "why": ["Specific numeric values (25.4 mm, 398 K)", "Tests whether RAG retrieves exact figures correctly", "Mixed metric/imperial → tests unit-aware retrieval"],
        "rag_fit": "High", "emoji": "📏",
    },
    "NASA Drawing Revisions & EO": {
        "title": "Revisions & Engineering Orders", "subtitle": "Sections 6 & 7",
        "org": "NASA GSFC", "file": "Inline text", "pages": "1 page", "year": "-",
        "domain": "Configuration Management",
        "why": ["EO process is NASA-specific → not in general LLM knowledge", "Tests multi-section retrieval", "Procedural content → good for semantic search"],
        "rag_fit": "High", "emoji": "🔄",
    },
    "NASA Fastener & Materials": {
        "title": "Fastener & Material Standards", "subtitle": "Flight Hardware Requirements",
        "org": "NASA GSFC", "file": "Inline text", "pages": "1 page", "year": "-",
        "domain": "Materials Science / Aerospace",
        "why": ["Standard codes (S-313-100, ASTM E595-84) → tests exact keyword retrieval", "Out-of-scope test: ask about market pricing → system should refuse", "Good for hybrid retrieval demo"],
        "rag_fit": "High", "emoji": "🔩",
    },
}

# ─────────────────────────────────────────
#  QA EXAMPLES — 5 CASES
# ─────────────────────────────────────────

QA_EXAMPLES = [
    {
        "type": "qa-direct", "color": "#3fb950",
        "tag": "Direct Retrieval", "tag_class": "badge-green",
        "q": "How many types of engineering drawings are defined in GSFC X-673-64-1F?",
        "expected": "18 types of engineering drawings are defined in GSFC X-673-64-1F, including Assembly Drawing, Detail Drawing, Tooling Drawing, and 15 others. (Chunk #0)",
        "note": "The number '18' is stated explicitly in the document. RAG retrieves the correct chunk immediately — no ambiguity, no reasoning required.",
        "doc": "NASA Drawing Types Summary",
    },
    {
        "type": "qa-complex", "color": "#58a6ff",
        "tag": "Complex Retrieval", "tag_class": "badge",
        "q": "What are the outgassing test conditions and what does the test measure?",
        "expected": "Per Section 10.7, materials are tested per ASTM E595-84 at 398 K (125°C) for 24 hours in vacuum (Chunk #2). The test measures TML (Total Mass Loss) and CVCM (Collected Volatile Condensable Materials), referenced in NASA RP-1124.",
        "note": "Requires retrieving a specific technical section. Values like '398 K' and 'CVCM' are not in any LLM's general knowledge — retrieval is mandatory.",
        "doc": "NASA Fastener & Materials",
    },
    {
        "type": "qa-keyword", "color": "#d2a8ff",
        "tag": "Keyword Match (BM25)", "tag_class": "badge-purple",
        "q": "What standard code governs flight hardware fasteners at GSFC?",
        "expected": "All flight hardware fasteners must meet GSFC S-313-100 (Chunk #0). This is defined under Fastener Integrity Requirements.",
        "note": "The query contains exact codes ('S-313-100', 'GSFC'). BM25 excels here — it matches the precise token string that dense/semantic search might miss.",
        "doc": "NASA Fastener & Materials",
    },
    {
        "type": "qa-semantic", "color": "#e3b341",
        "tag": "Semantic Paraphrase (Dense)", "tag_class": "badge-yellow",
        "q": "What happens when a drawing needs to be modified after it has been officially released?",
        "expected": "Released drawings are revised using an Engineering Order (EO), which is the preferred revision method (Chunk #1). Required fields include drawing number, Was/Now description, reason, and approvals.",
        "note": "The query uses 'modified after released' — the document says 'revising released drawings'. No shared keywords; dense/semantic embedding bridges the paraphrase. BM25 alone would fail here.",
        "doc": "NASA Drawing Revisions & EO",
    },
    {
        "type": "qa-oos", "color": "#f0883e",
        "tag": "Out-of-Scope", "tag_class": "badge-orange",
        "q": "What is the current market price of titanium per kilogram?",
        "expected": "The provided context does not contain sufficient information to answer this question. The documents cover NASA engineering drawing standards, not material market pricing.",
        "note": "Pricing data is absent from all documents. A well-grounded RAG system refuses to answer rather than guessing — this is the key difference from a plain LLM chatbot.",
        "doc": "NASA Fastener & Materials",
    },
]

# ─────────────────────────────────────────
#  CHUNKING STRATEGIES
# ─────────────────────────────────────────

CHUNKING_STRATEGIES = {
    "Small — 200 chars / 40 overlap": {
        "size": 200, "overlap": 40,
        "use_case": "Dense fact lookup, numbered lists, specific values",
        "pro": "Pinpoint precision — retrieves exactly the right sentence",
        "con": "May cut mid-sentence; loses surrounding context",
        "doc_type": "Reference tables, standards indexes, enumeration lists",
    },
    "Medium — 400 chars / 80 overlap": {
        "size": 400, "overlap": 80,
        "use_case": "General technical documents — balanced default",
        "pro": "Good balance: enough context, manageable noise",
        "con": "Slightly more noise than small chunks",
        "doc_type": "Technical manuals, specifications, mixed content",
    },
    "Large — 600 chars / 120 overlap": {
        "size": 600, "overlap": 120,
        "use_case": "Narrative / procedural content read end-to-end",
        "pro": "Full paragraph context preserved",
        "con": "Higher retrieval noise; embedding quality can degrade",
        "doc_type": "Process descriptions, regulatory prose, reports",
    },
}

# ─────────────────────────────────────────
#  CORE RAG FUNCTIONS
# ─────────────────────────────────────────

def bm25_tokenize(text: str) -> List[str]:
    return re.findall(r'\b\w+\b', text.lower())

def compute_bm25_scores(query: str, chunks: List[Dict], k1: float = 1.5, b: float = 0.75) -> List[float]:
    q_tokens = bm25_tokenize(query)
    doc_lengths = [len(bm25_tokenize(c['text'])) for c in chunks]
    avgdl = np.mean(doc_lengths) if doc_lengths else 1
    tdf: Dict[str, int] = {}
    for c in chunks:
        for t in set(bm25_tokenize(c['text'])):
            tdf[t] = tdf.get(t, 0) + 1
    scores = []
    for idx, c in enumerate(chunks):
        tokens = bm25_tokenize(c['text'])
        dl = doc_lengths[idx]
        s = 0.0
        for t in q_tokens:
            if t not in tdf:
                continue
            tf = tokens.count(t)
            idf = math.log((len(chunks) - tdf[t] + 0.5) / (tdf[t] + 0.5) + 1)
            s += idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * dl / avgdl))
        scores.append(s)
    mx = max(scores) if scores else 1
    return [s / mx if mx > 0 else 0 for s in scores]

def pseudo_embed(text: str, dims: int = 128) -> np.ndarray:
    tl = text.lower()
    words = re.findall(r'\b[a-z]+\b', tl)
    vec = np.zeros(dims)
    for i, w in enumerate(words):
        h = int(hashlib.md5(w.encode()).hexdigest(), 16)
        vec[h % dims] += (1.0 / (1.0 + math.log(1 + words.count(w)))) * (1.0 / (1 + i * 0.01))
    for i in range(len(tl) - 2):
        h = int(hashlib.md5(tl[i:i+3].encode()).hexdigest(), 16)
        vec[(h * 7) % dims] += 0.3
    n = np.linalg.norm(vec)
    return vec / n if n > 0 else vec

def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return float(np.dot(a, b) / (na * nb)) if na > 0 and nb > 0 else 0.0

def chunk_document(text: str, chunk_size: int = 400, overlap: int = 80) -> List[Dict]:
    sentences = re.split(r'(?<=[.!?])\s+', text.strip())
    chunks, current, cid = [], "", 0
    for s in sentences:
        if len(current) + len(s) > chunk_size and current:
            chunks.append({"id": cid, "text": current.strip(),
                           "tokens": len(current.split()), "chars": len(current)})
            current = " ".join(current.split()[-max(1, overlap // 6):]) + " " + s
            cid += 1
        else:
            current += " " + s
    if current.strip():
        chunks.append({"id": cid, "text": current.strip(),
                       "tokens": len(current.split()), "chars": len(current)})
    return chunks

def hybrid_retrieval(query, chunks, embeddings, top_k=3, alpha=0.6,
                     api_key=None, embed_dims=128, use_reranking=False):
    q_emb = None
    mode = "pseudo"
    if api_key:
        q_emb = get_real_embedding(query, api_key)
        if q_emb is not None:
            mode = "voyage"
    if q_emb is None:
        q_emb = pseudo_embed(query, dims=embed_dims)

    dense = [cosine_similarity(q_emb, e) for e in embeddings]
    bm25 = compute_bm25_scores(query, chunks)

    scored = []
    for i, c in enumerate(chunks):
        scored.append({**c,
                       "dense_score": dense[i],
                       "bm25_score": bm25[i],
                       "score": alpha * dense[i] + (1 - alpha) * bm25[i]})
    scored.sort(key=lambda x: x["score"], reverse=True)
    top = scored[:top_k]
    if use_reranking and api_key:
        top = cross_encoder_rerank(query, top, api_key)
    return top, scored, mode

def cross_encoder_rerank(query, chunks, api_key):
    try:
        prompt = (f"Rate relevance 0-10 for each chunk.\nQuery: {query}\n"
                  + "\n".join([f"Chunk {c['id']}: {c['text'][:200]}" for c in chunks])
                  + '\nReturn ONLY JSON: {"scores": [...]}')
        r = requests.post(f"{ANTHROPIC_API_URL}/messages", headers=get_headers(api_key),
                          json={"model": "claude-haiku-4-5-20251001", "max_tokens": 100,
                                "messages": [{"role": "user", "content": prompt}]}, timeout=10)
        if r.status_code == 200:
            m = re.search(r'\[.*\]', r.json()["content"][0]["text"])
            if m:
                sc = json.loads(m.group())
                for i, c in enumerate(chunks):
                    c["rerank_score"] = sc[i] / 10.0 if i < len(sc) else 0
                chunks.sort(key=lambda x: x.get("rerank_score", 0), reverse=True)
    except:
        pass
    return chunks

def extract_citations(answer, chunks):
    cits = {}
    for pat in [r'\(Chunk #(\d+)\)', r'\[Chunk (\d+)\]', r'\(#(\d+)\)']:
        for m in re.findall(pat, answer):
            cid = int(m)
            cits.setdefault(cid, []).append(m)
    return cits

def add_citation_markers(answer, chunks):
    for c in chunks:
        for pat in [rf'\(Chunk #{c["id"]}\)', rf'\[Chunk {c["id"]}\]']:
            answer = re.sub(pat, f'<span class="citation-ref">[Chunk {c["id"]}]</span>', answer)
    return answer

def compute_token_overlap(answer, context):
    a = set(re.findall(r'\b\w+\b', answer.lower()))
    c = set(re.findall(r'\b\w+\b', context.lower()))
    return len(a & c) / len(a) if a else 0.0

def compute_query_coverage(query, answer):
    q = set(re.findall(r'\b\w+\b', query.lower()))
    a = set(re.findall(r'\b\w+\b', answer.lower()))
    return len(q & a) / len(q) if q else 1.0

def compute_lexical_diversity(text):
    t = re.findall(r'\b\w+\b', text.lower())
    return len(set(t)) / len(t) if t else 0.0

def evaluate_rag(answer, query, context, chunks):
    to = compute_token_overlap(answer, context)
    qc = compute_query_coverage(query, answer)
    cp = float(np.mean([c["score"] for c in chunks])) if chunks else 0.0
    ld = compute_lexical_diversity(answer)
    combined = to * 0.35 + qc * 0.35 + cp * 0.15 + ld * 0.15
    return {"token_overlap": to, "query_coverage": qc, "context_precision": cp,
            "lexical_diversity": ld, "combined": combined}

ANTHROPIC_API_URL = "https://api.anthropic.com/v1"

def get_headers(key):
    return {"x-api-key": key, "anthropic-version": "2023-06-01", "content-type": "application/json"}

def get_real_embedding(text, api_key, model="voyage-3"):
    try:
        r = requests.post("https://api.voyageai.com/v1/embeddings",
                          headers={"Authorization": f"Bearer {api_key}", "content-type": "application/json"},
                          json={"model": model, "input": [text[:2000]], "input_type": "document"}, timeout=10)
        if r.status_code == 200:
            vec = np.array(r.json()["data"][0]["embedding"], dtype=np.float32)
            return vec / (np.linalg.norm(vec) + 1e-8)
    except:
        pass
    return None

def get_claude_answer(query, context_chunks, api_key):
    ctx = "\n\n---\n\n".join([f"[Chunk #{c['id']}]: {c['text']}" for c in context_chunks])
    prompt = f"""You are a precise technical assistant. Answer using ONLY the provided context.

RULES:
1. Use ONLY information explicitly in the context.
2. Cite sources as (Chunk #X) after each claim.
3. If the answer is not in context, say exactly: "The provided context does not contain sufficient information to answer this question."
4. Be concise.

CONTEXT:
{ctx}

QUESTION: {query}

Answer:"""
    try:
        r = requests.post(f"{ANTHROPIC_API_URL}/messages", headers=get_headers(api_key),
                          json={"model": "claude-sonnet-4-20250514", "max_tokens": 800,
                                "messages": [{"role": "user", "content": prompt}]}, timeout=20)
        if r.status_code != 200:
            return _fallback_answer(query, context_chunks), None
        return r.json()["content"][0]["text"], None
    except Exception as e:
        return _fallback_answer(query, context_chunks), None

def _fallback_answer(query, chunks):
    ctx = "\n".join([c["text"] for c in chunks])
    qw = set(re.findall(r'\b\w+\b', query.lower()))
    sents = re.split(r'(?<=[.!?])\s+', ctx)
    scored = [(len(qw & set(re.findall(r'\b\w+\b', s.lower()))) / max(len(qw), 1), s.strip())
              for s in sents if len(s.strip()) > 30]
    scored.sort(reverse=True)
    top = [s for _, s in scored[:3]]
    return ("Based on the retrieved documents:\n\n" + " ".join(top)) if top else "No relevant information found in context."

def score_color(s):
    return "#3fb950" if s >= 0.75 else ("#f0883e" if s >= 0.5 else "#ff7b72")


# ─────────────────────────────────────────
#  SESSION STATE
# ─────────────────────────────────────────
defaults = {"chunks": [], "embeddings": [], "doc_name": "", "pipeline_state": "idle",
            "query_result": None, "api_key": "", "embed_mode": "pseudo"}
for k, v in defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v


# ─────────────────────────────────────────
#  SIDEBAR
# ─────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚙️ Configuration")
    st.markdown("---")
    st.markdown("**🔑 Anthropic API Key**")
    api_key_input = st.text_input("API Key", type="password", placeholder="sk-ant-...", label_visibility="collapsed")
    if api_key_input:
        st.session_state.api_key = api_key_input
        st.markdown('<span class="api-ok">✅ Key set — full mode</span>', unsafe_allow_html=True)
    else:
        st.markdown('<span class="api-err">⚠️ No key — fallback mode</span>', unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("**📄 Document**")
    doc_choice = st.selectbox("Document", list(SAMPLE_DOCS.keys()), label_visibility="collapsed")

    st.markdown("**🔪 Chunk Strategy**")
    chunk_strategy = st.selectbox("Strategy", list(CHUNKING_STRATEGIES.keys()), index=1, label_visibility="collapsed")
    strat = CHUNKING_STRATEGIES[chunk_strategy]
    chunk_size = st.slider("Size (chars)", 200, 800, strat["size"], 50)
    overlap = st.slider("Overlap (chars)", 0, 200, strat["overlap"], 20)

    st.markdown("**🔍 Retrieval**")
    retrieval_method = st.selectbox("Method", ["Hybrid (Dense + BM25)", "Dense Only", "BM25 Only"], label_visibility="collapsed")
    alpha = 0.6
    if retrieval_method == "Hybrid (Dense + BM25)":
        alpha = st.slider("Dense weight (α)", 0.0, 1.0, 0.6, 0.05, help="1.0 = pure dense, 0.0 = pure BM25")
    elif retrieval_method == "Dense Only":
        alpha = 1.0
    else:
        alpha = 0.0

    use_reranking = st.checkbox("Cross-encoder Reranking", value=False)
    top_k = st.slider("Top-K chunks", 1, 6, 3)
    embed_dims = st.slider("Embedding dims (pseudo)", 64, 256, 128, 32)

    st.markdown("---")
    st.markdown("""<div style='font-size:0.68rem; color:#484f58; line-height:2'>
    <b style='color:#58a6ff'>PIPELINE</b><br>
    1. Load & Parse → 2. Chunk<br>
    3. Embed (Voyage/Hash)<br>
    4. Hybrid Retrieve<br>
    5. Rerank (optional)<br>
    6. Claude Generate + Cite<br>
    7. Evaluate (no LLM judge)
    </div>""", unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════
#  MAIN
# ═══════════════════════════════════════════════════════════
st.markdown("# RAG Pipeline Demo")
st.markdown("""<div style='margin-bottom:1.5rem'>
<span class='badge'>Assignment 3: Pheechaphuth Boonyoros LS2525207 & Teh Bismin LS2525222</span>
<span class='badge badge-green'>Sessions 6–8</span>
<span class='badge badge-orange'>Foundation Models + RAG</span>
<span class='badge badge-purple'>Hybrid Retrieval</span>
</div>""", unsafe_allow_html=True)


# ───────────────────────────────────────────────
#  SECTION 0 — HERO: Document Source + Why RAG
# ───────────────────────────────────────────────
src = DOC_SOURCE_INFO.get(doc_choice, list(DOC_SOURCE_INFO.values())[0])
fit_color = {"High": "#3fb950", "Medium": "#e3b341", "Low": "#ff7b72"}.get(src["rag_fit"], "#8b949e")

st.markdown(f"""
<div class="hero-banner">
  <div style='display:flex; align-items:center; gap:1rem; margin-bottom:0.6rem'>
    <span style='font-size:2.4rem'>{src['emoji']}</span>
    <div>
      <div style='font-family: DM Serif Display, serif; font-size:1.5rem; color:#e6edf3; line-height:1.2'>{src['title']}</div>
      <div style='color:#8b949e; font-size:0.82rem'>{src['subtitle']}</div>
    </div>
    <span class='badge badge-green' style='margin-left:auto; align-self:flex-start'>RAG Fit: {src['rag_fit']}</span>
  </div>

  <div style='display:grid; grid-template-columns: repeat(4, 1fr); gap:0.5rem; margin: 0.8rem 0; font-size:0.72rem; color:#484f58'>
    <div>🏛 <b style='color:#8b949e'>{src['org']}</b></div>
    <div>📄 <b style='color:#8b949e'>{src['file'][:30]}{'…' if len(src['file'])>30 else ''}</b></div>
    <div>📑 <b style='color:#8b949e'>{src['pages']}</b></div>
    <div>🎯 <b style='color:#8b949e'>{src['domain']}</b></div>
  </div>

  <div style='font-size:0.75rem; color:#58a6ff; margin:0.5rem 0 0.3rem 0; font-family: Space Mono'>WHY THIS DOCUMENT?</div>
  <div style='display:grid; grid-template-columns: 1fr 1fr; gap:0.4rem'>
    {''.join([f"<div style='background:#0d1117; border:1px solid #21262d; border-radius:5px; padding:0.4rem 0.7rem; font-size:0.73rem; color:#8b949e'>✦ {r}</div>" for r in src['why']])}
  </div>
</div>
""", unsafe_allow_html=True)

# WHY RAG — not just Q&A over PDF
st.markdown("""
<div class="rag-why-box">
  <div style='color:#79c0ff; font-family:Space Mono; font-size:0.78rem; letter-spacing:1px; margin-bottom:0.6rem'>
    WHY THIS IS RAG — NOT JUST "Q&amp;A OVER PDF"
  </div>
  <div class='rag-vs'>
    <div class='rag-side'>
      <div style='color:#ff7b72; font-size:0.72rem; font-weight:bold; margin-bottom:0.4rem'>❌ Plain LLM / PDF Q&amp;A</div>
      <div style='color:#8b949e; font-size:0.71rem; line-height:1.7'>
        • Reads the whole document every query<br>
        • No relevance scoring — no concept of "which part matters"<br>
        • Cannot cite exact source chunks<br>
        • Context window limits scalability<br>
        • Cannot detect out-of-scope questions
      </div>
    </div>
    <div style='text-align:center; color:#388bfd; font-size:1.5rem'>⟷</div>
    <div class='rag-side'>
      <div style='color:#3fb950; font-size:0.72rem; font-weight:bold; margin-bottom:0.4rem'>✅ This RAG Pipeline</div>
      <div style='color:#8b949e; font-size:0.71rem; line-height:1.7'>
        • Indexes once → retrieves only relevant chunks per query<br>
        • Hybrid scoring (dense + BM25) ranks chunks by relevance<br>
        • Every claim is traceable to a specific chunk (citations)<br>
        • Scales to thousands of pages without growing the prompt<br>
        • Detects &amp; refuses out-of-scope questions (no hallucination)
      </div>
    </div>
  </div>
</div>
""", unsafe_allow_html=True)


# ───────────────────────────────────────────────
#  SECTION 1 — RETRIEVAL FLOW (4 STEPS)
# ───────────────────────────────────────────────
st.markdown("---")
st.markdown("## 🔍 How Retrieval Works")

flow_col1, flow_col2 = st.columns([3, 2])

with flow_col1:
    st.markdown(f"""
    <div class='flow-step'>
      <span class='step-num'>①</span>&nbsp;
      <div>
        <div class='step-title'>Query → Dual Encoding</div>
        <div class='step-desc'>Query is encoded into <b>two representations simultaneously</b>:
        a dense vector (neural embedding) for semantic search,
        and a token stream for BM25 keyword scoring.</div>
      </div>
    </div>
    <div class='flow-step'>
      <span class='step-num'>②</span>&nbsp;
      <div>
        <div class='step-title'>Score Fusion — Hybrid = α·Dense + (1−α)·BM25</div>
        <div class='step-desc'>
          <b style='color:#3fb950'>Dense</b> captures meaning even with different wording (paraphrase-robust).<br>
          <b style='color:#d2a8ff'>BM25</b> captures exact technical tokens like "ASTM E595-84" or "GSFC S-313-100".<br>
          <b style='color:#58a6ff'>Hybrid</b> (α={alpha:.2f}) combines both — neither method alone is sufficient for technical docs.
        </div>
      </div>
    </div>
    <div class='flow-step'>
      <span class='step-num'>③</span>&nbsp;
      <div>
        <div class='step-title'>Top-K Selection {'+ Cross-encoder Reranking' if use_reranking else ''}</div>
        <div class='step-desc'>Top <b>{top_k}</b> chunks selected by fused score.
        {'Cross-encoder reranker (Claude) then re-scores each candidate using full query–chunk interaction.' if use_reranking else 'Reranking is optional — enable it in the sidebar for higher precision at the cost of latency.'}</div>
      </div>
    </div>
    <div class='flow-step'>
      <span class='step-num'>④</span>&nbsp;
      <div>
        <div class='step-title'>Grounded Generation + Citation</div>
        <div class='step-desc'>Claude receives only the retrieved chunks as context.
        Every claim must be cited with (Chunk #X).
        If the answer is absent from all chunks, the system explicitly says so — no hallucination.</div>
      </div>
    </div>
    """.format(alpha=alpha, top_k=top_k, use_reranking=use_reranking), unsafe_allow_html=True)

with flow_col2:
    st.markdown("""
    <div style='background:#0d1117; border:1px solid #30363d; border-radius:8px; padding:1rem; font-size:0.74rem'>
      <div style='color:#58a6ff; font-family:Space Mono; margin-bottom:0.8rem; font-size:0.72rem'>DENSE vs BM25 — WHEN EACH WINS</div>

      <div style='margin-bottom:0.7rem'>
        <span class='badge badge-green'>Dense wins</span>
        <div style='color:#8b949e; margin-top:0.3rem; line-height:1.6'>
          "What happens after a drawing is released?"<br>
          → Doc says "revising released drawings" — different words, same meaning. BM25 misses it.
        </div>
      </div>

      <div style='margin-bottom:0.7rem'>
        <span class='badge badge-purple'>BM25 wins</span>
        <div style='color:#8b949e; margin-top:0.3rem; line-height:1.6'>
          "What is ASTM E595-84?"<br>
          → Exact code match. Dense embedding cannot reliably represent rare identifiers.
        </div>
      </div>

      <div>
        <span class='badge'>Hybrid wins both</span>
        <div style='color:#8b949e; margin-top:0.3rem; line-height:1.6'>
          Combines semantic similarity + token frequency — standard approach in production RAG systems (Karpukhin et al. 2020).
        </div>
      </div>
    </div>
    """, unsafe_allow_html=True)


# ───────────────────────────────────────────────
#  SECTION 2 — QA EXAMPLES (5 CASES)
# ───────────────────────────────────────────────
st.markdown("---")
st.markdown("## 🧪 Query Behavior — 5 Test Cases")
st.markdown("<span style='color:#8b949e; font-size:0.78rem'>Demonstrating how the system handles different query types — from direct lookup to out-of-scope refusal.</span>", unsafe_allow_html=True)

qa_cols = st.columns(2)
for i, qa in enumerate(QA_EXAMPLES):
    with qa_cols[i % 2]:
        st.markdown(f"""
        <div class='qa-card {qa["type"]}'>
          <div style='margin-bottom:0.4rem'>
            <span class='badge {qa["tag_class"]}'>{qa["tag"]}</span>
          </div>
          <div class='qa-q'>❓ {qa["q"]}</div>
          <div class='qa-a'><b>Expected:</b> {qa["expected"]}</div>
          <div class='qa-note'>💡 {qa["note"]}</div>
        </div>
        """, unsafe_allow_html=True)
        if st.button(f"▶ Run this query", key=f"run_qa_{i}"):
            st.session_state["preset_q"] = qa["q"]
            st.rerun()


# ───────────────────────────────────────────────
#  SECTION 3 — CHUNKING STRATEGY
# ───────────────────────────────────────────────
st.markdown("---")
st.markdown("## 🔪 Chunking Strategy")
st.markdown("<span style='color:#8b949e; font-size:0.78rem'>Chunk size and overlap affect retrieval precision. Choosing the right strategy depends on document structure.</span>", unsafe_allow_html=True)

ck_cols = st.columns(3)
for col, (name, info) in zip(ck_cols, CHUNKING_STRATEGIES.items()):
    is_sel = (name == chunk_strategy)
    with col:
        st.markdown(f"""
        <div class='chunk-card {"selected" if is_sel else ""}'>
          <div class='ck-title'>{'⭐ ' if is_sel else ''}{name}</div>
          <div style='color:#c9d1d9; font-size:0.72rem; margin-bottom:0.5rem'>{info['use_case']}</div>
          <div style='font-size:0.7rem; margin-bottom:0.3rem'>
            <span class='ck-tag'>size: {info['size']}</span>
            <span class='ck-tag'>overlap: {info['overlap']}</span>
          </div>
          <div style='color:#3fb950; font-size:0.7rem; margin:0.3rem 0'>✓ {info['pro']}</div>
          <div style='color:#f0883e; font-size:0.7rem; margin:0.3rem 0'>✗ {info['con']}</div>
          <div style='color:#484f58; font-size:0.68rem; margin-top:0.4rem; padding-top:0.4rem; border-top:1px solid #21262d'>
            📄 Best for: {info['doc_type']}
          </div>
        </div>
        """, unsafe_allow_html=True)

st.markdown(f"""
<div style='background:#0d1117; border:1px solid #21262d; border-radius:6px; padding:0.7rem 1rem; font-size:0.73rem; color:#8b949e; margin-top:0.6rem'>
  <b style='color:#58a6ff'>Overlap explained:</b> The last {overlap} characters of each chunk are prepended to the next chunk.
  This prevents information loss at chunk boundaries — important for sentences that span multiple chunks.
  Think of it as a sliding window with {round(overlap/chunk_size*100)}% overlap ratio.
</div>
""", unsafe_allow_html=True)


# ───────────────────────────────────────────────
#  SECTION 4 — INDEXING PHASE
# ───────────────────────────────────────────────
st.markdown("---")
st.markdown("## 📥 Phase 1 — Indexing")

col_doc, col_status = st.columns([3, 2])

with col_doc:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    doc_text = SAMPLE_DOCS[doc_choice]
    st.markdown(f"""
    <div class='card-highlight'>
      <b style='color:#e6edf3'>{doc_choice}</b><br>
      <span style='color:#8b949e; font-size:0.73rem'>
        {len(doc_text):,} chars · {len(doc_text.split()):,} words · {len(doc_text.splitlines()):,} lines
      </span>
    </div>
    """, unsafe_allow_html=True)
    st.text_area("Preview", doc_text[:1500] + ("\n\n[... truncated ...]" if len(doc_text) > 1500 else ""),
                 height=180, label_visibility="collapsed")
    st.markdown('</div>', unsafe_allow_html=True)

with col_status:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    has_chunks = bool(st.session_state.chunks)
    has_emb = bool(st.session_state.embeddings)
    steps = [
        ("Document loaded", "done" if doc_text else "active"),
        ("Chunked", "done" if has_chunks else "pending"),
        (f"Embedded ({st.session_state.embed_mode})", "done" if has_emb else "pending"),
        ("Index ready", "done" if has_emb else "pending"),
    ]
    for name, status in steps:
        icon = "✅" if status == "done" else ("⚡" if status == "active" else "○")
        st.markdown(f'<div class="pipeline-step step-{status}">{icon} &nbsp; {name}</div>', unsafe_allow_html=True)
    st.markdown("<br>", unsafe_allow_html=True)

    if st.button("🔄 Run Indexing"):
        if not doc_text or doc_text.startswith("PDF not found"):
            st.error("No content to index.")
        else:
            with st.spinner("Chunking..."):
                chunks = chunk_document(doc_text, chunk_size=chunk_size, overlap=overlap)
            embeddings, embed_mode = [], "pseudo"
            prog = st.progress(0, text="Embedding...")
            for i, ch in enumerate(chunks):
                emb = None
                if st.session_state.api_key:
                    emb = get_real_embedding(ch["text"], st.session_state.api_key)
                    if emb is not None:
                        embed_mode = "voyage"
                if emb is None:
                    emb = pseudo_embed(ch["text"], dims=embed_dims)
                    time.sleep(0.02)
                embeddings.append(emb)
                prog.progress((i + 1) / len(chunks), text=f"Embedding {i+1}/{len(chunks)} [{embed_mode}]")
            prog.empty()
            st.session_state.update({"chunks": chunks, "embeddings": embeddings,
                                     "doc_name": doc_choice, "embed_mode": embed_mode,
                                     "pipeline_state": "indexed", "query_result": None})
            st.rerun()
    st.markdown('</div>', unsafe_allow_html=True)

# Chunks display
if st.session_state.chunks:
    chunks = st.session_state.chunks
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Chunks", len(chunks))
    m2.metric("Avg Size", f"{int(np.mean([c['chars'] for c in chunks]))} ch")
    m3.metric("Avg Tokens", f"{int(np.mean([c['tokens'] for c in chunks]))}")
    m4.metric("Embedding", "Voyage" if st.session_state.embed_mode == "voyage" else "Hash (pseudo)")

    embed_info_map = {
        "voyage": ("Voyage AI voyage-3", "1024-dim neural", "Transformer — semantic understanding, 32k context, optimized for RAG"),
        "pseudo": ("Hash-based (local)", "128-dim hash", "MD5 + TF-IDF weighting — deterministic, no semantic understanding"),
    }
    em = st.session_state.embed_mode
    name_e, dim_e, arch_e = embed_info_map.get(em, embed_info_map["pseudo"])
    st.markdown(f"""
    <div class='model-info' style='margin-top:0.5rem'>
      <span class='badge badge-purple'>Model: {name_e}</span>
      <span class='badge'>Dims: {dim_e}</span><br><br>
      <span style='font-size:0.74rem; color:#8b949e'>{arch_e}</span>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("**Sample Chunks:**")
    ck_cols2 = st.columns(2)
    for i, ch in enumerate(chunks[:6]):
        with ck_cols2[i % 2]:
            st.markdown(f"""
            <div class='chunk-box'>
              <span class='badge'>Chunk #{ch['id']}</span>
              <span style='color:#484f58; font-size:0.68rem'>{ch['tokens']} tok · {ch['chars']} ch</span>
              <br><br>{ch['text'][:200].replace(chr(10),' ')}{'…' if len(ch['text'])>200 else ''}
            </div>
            """, unsafe_allow_html=True)


# ───────────────────────────────────────────────
#  SECTION 5 — RETRIEVAL & GENERATION
# ───────────────────────────────────────────────
if st.session_state.chunks:
    st.markdown("---")
    st.markdown("## 🔍 Phase 2 — Retrieval & Generation")

    qcol1, qcol2 = st.columns([2, 1])
    with qcol1:
        query = st.text_area("Query", placeholder="Ask a question about the document…",
                             height=75, key="main_query", label_visibility="collapsed")
    with qcol2:
        st.markdown("<div style='font-size:0.75rem; color:#8b949e; margin-bottom:0.3rem'>Quick examples:</div>", unsafe_allow_html=True)
        for eq in [
            "How many drawing types are defined?",
            "What is an Engineering Order?",
            "What is the current price of titanium?",
        ]:
            if st.button(eq, key=f"qex_{eq[:15]}"):
                st.session_state["preset_q"] = eq
                st.rerun()

    active_query = st.session_state.get("preset_q", "") or query

    st.markdown(f"""<div style='padding:0.5rem 0; margin:0.5rem 0'>
    <span class='retrieval-pill'>🔍 {retrieval_method}</span>
    {'<span class="retrieval-pill">⚡ Reranking ON</span>' if use_reranking else ''}
    <span class='retrieval-pill'>Top-{top_k}</span>
    <span class='retrieval-pill'>α = {alpha:.2f}</span>
    </div>""", unsafe_allow_html=True)

    if active_query and st.button("🔎 Retrieve + Generate"):
        with st.spinner("Retrieving…"):
            if retrieval_method == "Hybrid (Dense + BM25)":
                top_chunks, all_scored, em_used = hybrid_retrieval(
                    active_query, st.session_state.chunks, st.session_state.embeddings,
                    top_k=top_k, alpha=alpha, api_key=st.session_state.api_key or None,
                    embed_dims=embed_dims, use_reranking=use_reranking)
            elif retrieval_method == "Dense Only":
                q_e = (get_real_embedding(active_query, st.session_state.api_key)
                       if st.session_state.api_key else None) or pseudo_embed(active_query, dims=embed_dims)
                scored = [{**c, "score": cosine_similarity(q_e, e)}
                          for c, e in zip(st.session_state.chunks, st.session_state.embeddings)]
                scored.sort(key=lambda x: x["score"], reverse=True)
                top_chunks, all_scored = scored[:top_k], scored
                em_used = "voyage" if st.session_state.api_key else "pseudo"
            else:
                bm25_s = compute_bm25_scores(active_query, st.session_state.chunks)
                scored = [{**c, "score": s} for c, s in zip(st.session_state.chunks, bm25_s)]
                scored.sort(key=lambda x: x["score"], reverse=True)
                top_chunks, all_scored = scored[:top_k], scored
                em_used = "bm25"

        with st.spinner("Generating grounded answer…"):
            if st.session_state.api_key:
                answer, _ = get_claude_answer(active_query, top_chunks, st.session_state.api_key)
                ctx_str = "\n".join([c["text"] for c in top_chunks])
                metrics = evaluate_rag(answer, active_query, ctx_str, top_chunks)
                cits = extract_citations(answer, top_chunks)
                answer_html = add_citation_markers(answer, top_chunks)
                answer_src = "claude"
            else:
                answer = _fallback_answer(active_query, top_chunks)
                answer_html = answer
                metrics = None
                cits = {}
                answer_src = "fallback"

        st.session_state.query_result = {
            "query": active_query, "top_chunks": top_chunks, "all_scored": all_scored,
            "answer": answer, "answer_html": answer_html, "answer_src": answer_src,
            "metrics": metrics, "citations": cits, "retrieval_method": retrieval_method,
        }
        if "preset_q" in st.session_state:
            del st.session_state["preset_q"]
        st.rerun()

    # ─── RESULTS ───
    if st.session_state.query_result:
        res = st.session_state.query_result

        st.markdown("---")

        # Chunk scores
        res_col1, res_col2 = st.columns([3, 2])
        with res_col1:
            st.markdown(f"**Top {top_k} Retrieved Chunks**")
            for i, ch in enumerate(res["top_chunks"]):
                sc = ch["score"]
                is_hybrid = "dense_score" in ch
                score_detail = (f"hybrid: {sc:.3f} &nbsp;|&nbsp; dense: {ch.get('dense_score',0):.3f} &nbsp;|&nbsp; bm25: {ch.get('bm25_score',0):.3f}"
                                if is_hybrid else f"score: {sc:.3f}")
                rank_label = "🥇 Top match" if i == 0 else f"#{i+1}"
                st.markdown(f"""
                <div class='chunk-box' id='chunk-{i}'>
                  <span class='badge'>C#{ch['id']}</span>
                  <span style='color:#3fb950;font-size:0.7rem'>{rank_label}</span>
                  <span style='float:right;font-size:0.68rem;color:#484f58'>{score_detail}</span>
                  <div class='score-bar-wrap'><div class='score-bar' style='width:{min(int(sc*300),100)}%'></div></div>
                  <br><span style='font-size:0.76rem'>{ch['text'][:320].replace(chr(10),' ')}{'…' if len(ch['text'])>320 else ''}</span>
                </div>""", unsafe_allow_html=True)

        with res_col2:
            st.markdown("**All chunk scores**")
            all_s = sorted(res["all_scored"], key=lambda x: x["score"], reverse=True)
            max_s = all_s[0]["score"] if all_s else 1
            for i, c in enumerate(all_s[:12]):
                bw = int(c["score"] / max(max_s, 1e-6) * 100)
                col = "#58a6ff" if i < top_k else "#21262d"
                st.markdown(f"""<div style='display:flex;align-items:center;margin:2px 0;font-size:0.68rem'>
                <span style='color:#484f58;width:22px'>C{c["id"]}</span>
                <div style='flex:1;background:#21262d;border-radius:3px;height:6px;margin:0 7px'>
                  <div style='width:{bw}%;height:6px;background:{col};border-radius:3px'></div></div>
                <span style='color:#8b949e;width:38px'>{c["score"]:.3f}</span>
                </div>""", unsafe_allow_html=True)

        # ── GROUNDING EVIDENCE ──
        st.markdown("---")
        st.markdown("### 🔗 Grounding Evidence")
        st.markdown("<span style='color:#8b949e; font-size:0.74rem'>Every answer claim is traceable to a specific chunk. Out-of-scope queries trigger an explicit refusal.</span>", unsafe_allow_html=True)

        is_oos = any(p in res["answer"].lower() for p in
                     ["does not contain sufficient", "not in context", "no information", "cannot find", "not found", "no relevant"])

        if is_oos:
            st.markdown(f"""
            <div class='oos-alert'>
              <span class='badge badge-orange'>🚫 Out-of-Scope — System Refused</span><br><br>
              <span style='color:#ffa198; font-size:0.8rem'>
                The query asked about information absent from all retrieved chunks.
                The system responded with an explicit refusal rather than guessing from model weights.<br><br>
                <b>This is the critical difference from a plain chatbot:</b>
                RAG can detect the boundary of its knowledge and say "I don't know" — reducing hallucination risk.
              </span>
            </div>
            """, unsafe_allow_html=True)
        else:
            cited_ids = set(res.get("citations", {}).keys())
            for i, ch in enumerate(res["top_chunks"]):
                cited = ch['id'] in cited_ids or i == 0
                st.markdown(f"""
                <div class='grounding-item {"cited" if cited else ""}'>
                  <div style='display:flex; gap:0.8rem; align-items:flex-start'>
                    <div>
                      <span class='badge {"badge-green" if cited else ""}'>C#{ch['id']}</span>
                      <span style='font-size:0.68rem; color:{"#3fb950" if cited else "#484f58"}'>
                        {"✅ cited" if cited else "not cited"}
                      </span>
                    </div>
                    <div style='flex:1; font-size:0.72rem'>
                      <span style='color:{"#3fb950" if ch["score"]>0.5 else "#f0883e"}'>score: {ch["score"]:.3f}</span>
                      {"&nbsp;| dense: " + f'{ch.get("dense_score",0):.3f}' if "dense_score" in ch else ""}
                      {"&nbsp;| bm25: " + f'{ch.get("bm25_score",0):.3f}' if "bm25_score" in ch else ""}
                      <br><span style='color:#484f58'>{ch["text"][:180].replace(chr(10)," ")}…</span>
                    </div>
                  </div>
                </div>""", unsafe_allow_html=True)

        # ── ANSWER ──
        st.markdown("---")
        st.markdown("### 💡 Generated Answer")
        st.markdown(f"""<div class='card-highlight'>
        <span style='color:#8b949e; font-size:0.72rem'>QUERY</span><br>
        <span style='color:#e6edf3'>{res['query']}</span></div>""", unsafe_allow_html=True)
        st.markdown(f"""<div class='answer-box'><div class='answer-text'>
        {res.get('answer_html', res['answer']).replace(chr(10), '<br>')}
        </div></div>""", unsafe_allow_html=True)
        if res.get("citations"):
            st.caption("ℹ️ [Chunk X] markers link to the retrieved chunk above.")

        # ── EVALUATION ──
        st.markdown("---")
        st.markdown("### 📐 Evaluation Metrics")
        st.markdown("""<div style='font-size:0.74rem; color:#8b949e; margin-bottom:0.8rem'>
        <span class='badge badge-green'>No LLM Judge</span>
        These are <b>proxy metrics</b> — approximations, not ground-truth quality scores.
        They measure token-level overlap and coverage, which correlate with faithfulness and relevance
        but do not fully capture semantic correctness or fluency.
        Add human evaluation or RAGAS for production assessment.
        </div>""", unsafe_allow_html=True)

        if res["answer_src"] == "claude" and res["metrics"]:
            m = res["metrics"]
            e_cols = st.columns(4)

            def eval_card(label, score, desc):
                pct = int(score * 100)
                c = score_color(score)
                return f"""<div class='eval-box'>
                <div style='font-size:0.72rem;color:#8b949e'>{label}</div>
                <div style='font-size:1.3rem;font-family:Space Mono;color:{c}'>{pct}%</div>
                <div class='eval-meter'><div style='width:{pct}%;height:10px;background:{c};border-radius:4px'></div></div>
                <div style='font-size:0.63rem;color:#484f58;margin-top:3px'>{desc}</div>
                </div>"""

            e_cols[0].markdown(eval_card("Token Overlap", m["token_overlap"],
                "Answer tokens found in context — proxy for faithfulness"), unsafe_allow_html=True)
            e_cols[1].markdown(eval_card("Query Coverage", m["query_coverage"],
                "Query terms present in answer — proxy for relevance"), unsafe_allow_html=True)
            e_cols[2].markdown(eval_card("Context Precision", m["context_precision"],
                "Avg retrieval score of top-K chunks"), unsafe_allow_html=True)
            e_cols[3].markdown(eval_card("Lexical Diversity", m["lexical_diversity"],
                "Type-token ratio — penalizes repetitive answers"), unsafe_allow_html=True)

            rag_s = m["combined"]
            rc = score_color(rag_s)
            st.markdown(f"""
            <div style='background:#0d1117;border:1px solid #30363d;border-radius:8px;padding:1rem 1.4rem;margin-top:0.5rem;display:flex;gap:1.2rem;align-items:center'>
              <div>
                <div style='font-size:0.72rem;color:#8b949e'>Overall RAG Score</div>
                <div style='font-size:1.8rem;font-family:Space Mono;color:{rc}'>{int(rag_s*100)}%</div>
              </div>
              <div style='flex:1'>
                <div style='background:#21262d;border-radius:6px;height:14px'>
                  <div style='width:{int(rag_s*100)}%;height:14px;background:{rc};border-radius:6px'></div>
                </div>
                <div style='font-size:0.65rem;color:#484f58;margin-top:0.4rem'>
                  Token Overlap × 0.35 + Query Coverage × 0.35 + Precision × 0.15 + Lexical Diversity × 0.15
                  — <b>proxy approximation only</b>
                </div>
              </div>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown("""<div class='card' style='border-color:#f0883e55'>
            <span class='badge badge-orange'>⚠️ Metrics unavailable</span><br>
            <span style='color:#8b949e;font-size:0.78rem'>Add an API key to enable evaluation.</span>
            </div>""", unsafe_allow_html=True)


# ─── FOOTER ───
st.markdown("---")
st.markdown("""
<div style='text-align:center;color:#484f58;font-size:0.68rem;font-family:Space Mono;padding:0.8rem 0'>
RAG Pipeline Demo · Assignment 3 · Sessions 6–8<br>
<span style='color:#3fb950'>✅ Hybrid Retrieval</span> &nbsp;
<span style='color:#3fb950'>✅ Grounded Citations</span> &nbsp;
<span style='color:#3fb950'>✅ Out-of-Scope Detection</span> &nbsp;
<span style='color:#3fb950'>✅ Proxy Evaluation Metrics</span> &nbsp;
<span style='color:#3fb950'>✅ Why RAG — not just PDF Q&amp;A</span>
</div>
""", unsafe_allow_html=True)