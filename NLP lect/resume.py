"""
ResumeMatch AI — Dark Professional Edition
==========================================
Install:  pip install streamlit scikit-learn nltk
Run:      streamlit run resume_matcher_dark.py
"""

import re
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import pandas as pd
import time

st.set_page_config(
    page_title="Resume Parser & Job Description Matching System",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ── MASTER CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;500;600;700;800&family=DM+Sans:ital,opsz,wght@0,9..40,300;0,9..40,400;0,9..40,500;1,9..40,300&display=swap');

/* ── RESET & BASE ── */
*, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }

html, body, [class*="css"], .stApp {
    font-family: 'DM Sans', sans-serif;
    background: #080B12 !important;
    color: #E2E8F0;
}

.main, .block-container {
    background: #080B12 !important;
    padding: 0 2rem 4rem !important;
    max-width: 1280px !important;
}

/* hide streamlit chrome */
#MainMenu, footer, header { visibility: hidden; }
.stDeployButton { display: none; }
div[data-testid="stToolbar"] { display: none; }

/* ── ANIMATED HERO ── */
.hero-wrap {
    position: relative;
    padding: 3.5rem 0 2.5rem;
    text-align: center;
    overflow: hidden;
}

.hero-bg-grid {
    position: absolute;
    inset: 0;
    background-image:
        linear-gradient(rgba(56,189,248,0.04) 1px, transparent 1px),
        linear-gradient(90deg, rgba(56,189,248,0.04) 1px, transparent 1px);
    background-size: 48px 48px;
    animation: gridPan 20s linear infinite;
}

@keyframes gridPan {
    0% { background-position: 0 0; }
    100% { background-position: 48px 48px; }
}

.hero-glow {
    position: absolute;
    top: -60px;
    left: 50%;
    transform: translateX(-50%);
    width: 600px;
    height: 300px;
    background: radial-gradient(ellipse, rgba(56,189,248,0.12) 0%, transparent 70%);
    pointer-events: none;
    animation: glowPulse 4s ease-in-out infinite;
}

@keyframes glowPulse {
    0%, 100% { opacity: 0.6; transform: translateX(-50%) scale(1); }
    50% { opacity: 1; transform: translateX(-50%) scale(1.1); }
}

.badge-pill {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    background: rgba(56,189,248,0.08);
    border: 1px solid rgba(56,189,248,0.25);
    border-radius: 999px;
    padding: 5px 14px;
    font-size: 0.72rem;
    font-weight: 500;
    color: #7DD3FC;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    margin-bottom: 1.2rem;
    font-family: 'Syne', sans-serif;
    animation: fadeSlideDown 0.6s ease both;
}

.badge-dot {
    width: 6px; height: 6px;
    border-radius: 50%;
    background: #38BDF8;
    animation: blink 1.5s ease-in-out infinite;
}

@keyframes blink {
    0%, 100% { opacity: 1; }
    50% { opacity: 0.3; }
}

@keyframes fadeSlideDown {
    from { opacity: 0; transform: translateY(-12px); }
    to   { opacity: 1; transform: translateY(0); }
}

.hero-title {
    font-family: 'Syne', sans-serif;
    font-size: clamp(2.2rem, 5vw, 3.4rem);
    font-weight: 800;
    line-height: 1.1;
    color: #F1F5F9;
    letter-spacing: -0.03em;
    animation: fadeSlideDown 0.7s ease 0.1s both;
}

.hero-title .accent {
    background: linear-gradient(135deg, #38BDF8 0%, #818CF8 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
}

.hero-sub {
    font-size: 0.95rem;
    color: #64748B;
    margin-top: 0.8rem;
    font-weight: 300;
    letter-spacing: 0.01em;
    animation: fadeSlideDown 0.7s ease 0.2s both;
}

.hero-chips {
    display: flex;
    justify-content: center;
    gap: 0.5rem;
    margin-top: 1.2rem;
    flex-wrap: wrap;
    animation: fadeSlideDown 0.7s ease 0.3s both;
}

.hchip {
    padding: 4px 12px;
    border-radius: 6px;
    font-size: 0.72rem;
    font-weight: 500;
    font-family: 'Syne', sans-serif;
    letter-spacing: 0.05em;
    border: 1px solid;
}

.hchip-blue { background: rgba(56,189,248,0.06); color: #7DD3FC; border-color: rgba(56,189,248,0.2); }
.hchip-violet { background: rgba(129,140,248,0.06); color: #A5B4FC; border-color: rgba(129,140,248,0.2); }
.hchip-emerald { background: rgba(52,211,153,0.06); color: #6EE7B7; border-color: rgba(52,211,153,0.2); }

/* ── TABS ── */
.stTabs [data-baseweb="tab-list"] {
    background: #0D1117 !important;
    border: 1px solid #1E293B !important;
    border-radius: 12px !important;
    padding: 5px !important;
    gap: 4px !important;
    margin-bottom: 1.5rem !important;
}

.stTabs [data-baseweb="tab"] {
    background: transparent !important;
    border-radius: 8px !important;
    color: #64748B !important;
    font-family: 'Syne', sans-serif !important;
    font-weight: 600 !important;
    font-size: 0.82rem !important;
    letter-spacing: 0.04em !important;
    padding: 8px 20px !important;
    border: none !important;
    transition: all 0.2s !important;
}

.stTabs [aria-selected="true"] {
    background: #1E293B !important;
    color: #F1F5F9 !important;
    box-shadow: 0 1px 3px rgba(0,0,0,0.4) !important;
}

.stTabs [data-baseweb="tab-highlight"] { display: none !important; }
.stTabs [data-baseweb="tab-border"] { display: none !important; }

/* ── DARK PANEL ── */
.dark-panel {
    background: #0D1117;
    border: 1px solid #1E293B;
    border-radius: 16px;
    padding: 1.5rem;
}

.panel-label {
    font-family: 'Syne', sans-serif;
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    color: #475569;
    margin-bottom: 0.75rem;
    display: flex;
    align-items: center;
    gap: 6px;
}

.panel-label::before {
    content: '';
    display: inline-block;
    width: 3px;
    height: 12px;
    background: #38BDF8;
    border-radius: 2px;
}

/* ── TEXT AREAS & INPUTS ── */
.stTextArea textarea {
    background: #080B12 !important;
    border: 1px solid #1E293B !important;
    border-radius: 10px !important;
    color: #CBD5E1 !important;
    font-family: 'DM Sans', sans-serif !important;
    font-size: 0.85rem !important;
    caret-color: #38BDF8 !important;
    transition: border-color 0.2s !important;
    resize: vertical !important;
}

.stTextArea textarea:focus {
    border-color: #38BDF8 !important;
    box-shadow: 0 0 0 3px rgba(56,189,248,0.08) !important;
}

.stSelectbox select,
.stSelectbox [data-baseweb="select"] > div,
.stSelectbox [class*="control"] {
    background: #0D1117 !important;
    border: 1px solid #1E293B !important;
    border-radius: 8px !important;
    color: #94A3B8 !important;
    font-size: 0.82rem !important;
}

/* ── BUTTONS ── */
.stButton > button {
    background: linear-gradient(135deg, #0EA5E9 0%, #6366F1 100%) !important;
    color: #fff !important;
    border: none !important;
    border-radius: 10px !important;
    padding: 0.7rem 2rem !important;
    font-family: 'Syne', sans-serif !important;
    font-weight: 700 !important;
    font-size: 0.85rem !important;
    letter-spacing: 0.05em !important;
    transition: all 0.25s !important;
    box-shadow: 0 4px 20px rgba(14,165,233,0.25) !important;
    position: relative !important;
    overflow: hidden !important;
}

.stButton > button:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 8px 30px rgba(14,165,233,0.35) !important;
}

.stButton > button:active {
    transform: translateY(0px) !important;
}

/* ── SCORE CARD ── */
.score-card {
    background: #0D1117;
    border: 1px solid #1E293B;
    border-radius: 20px;
    padding: 2rem 1.5rem;
    text-align: center;
    position: relative;
    overflow: hidden;
    animation: cardReveal 0.5s ease both;
}

@keyframes cardReveal {
    from { opacity: 0; transform: translateY(16px) scale(0.97); }
    to   { opacity: 1; transform: translateY(0) scale(1); }
}

.score-card::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 2px;
    border-radius: 20px 20px 0 0;
}

.score-card.green::before { background: linear-gradient(90deg, #10B981, #34D399); }
.score-card.amber::before { background: linear-gradient(90deg, #F59E0B, #FCD34D); }
.score-card.red::before   { background: linear-gradient(90deg, #EF4444, #F87171); }

.score-ring-wrap {
    display: flex;
    justify-content: center;
    margin: 0 auto 1rem;
    width: 120px; height: 120px;
    position: relative;
}

.score-ring-wrap svg { transform: rotate(-90deg); }

.score-num-overlay {
    position: absolute;
    inset: 0;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
}

.score-big {
    font-family: 'Syne', sans-serif;
    font-size: 2.2rem;
    font-weight: 800;
    line-height: 1;
}

.score-denom {
    font-size: 0.65rem;
    color: #475569;
    font-weight: 500;
    margin-top: 2px;
}

.verdict-badge {
    display: inline-block;
    padding: 4px 14px;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 600;
    font-family: 'Syne', sans-serif;
    margin-top: 0.5rem;
}

.vb-green { background: rgba(16,185,129,0.12); color: #34D399; border: 1px solid rgba(16,185,129,0.3); }
.vb-amber { background: rgba(245,158,11,0.12); color: #FCD34D; border: 1px solid rgba(245,158,11,0.3); }
.vb-red   { background: rgba(239,68,68,0.12);  color: #F87171; border: 1px solid rgba(239,68,68,0.3); }

.metric-row {
    display: flex;
    gap: 0.5rem;
    justify-content: center;
    margin-top: 1rem;
    flex-wrap: wrap;
}

.metric-pill {
    background: #161D2B;
    border: 1px solid #1E293B;
    border-radius: 8px;
    padding: 6px 12px;
    font-size: 0.75rem;
    color: #94A3B8;
    font-weight: 500;
}

.metric-pill span { color: #F1F5F9; font-weight: 600; }

/* ── PROGRESS BAR ── */
.prog-outer {
    background: #161D2B;
    border-radius: 999px;
    height: 6px;
    margin: 0.6rem 0 0.3rem;
    overflow: hidden;
}

.prog-inner {
    height: 6px;
    border-radius: 999px;
    transition: width 1s ease;
}

.prog-green { background: linear-gradient(90deg, #10B981, #34D399); }
.prog-amber { background: linear-gradient(90deg, #F59E0B, #FCD34D); }
.prog-red   { background: linear-gradient(90deg, #EF4444, #F87171); }
.prog-blue  { background: linear-gradient(90deg, #38BDF8, #818CF8); }

/* ── INFO TABLE ── */
.info-table { width: 100%; border-collapse: collapse; }

.info-table tr { border-bottom: 1px solid #161D2B; }
.info-table tr:last-child { border-bottom: none; }

.info-table td {
    padding: 8px 4px;
    font-size: 0.82rem;
    vertical-align: top;
}

.info-key {
    color: #475569;
    font-family: 'Syne', sans-serif;
    font-size: 0.68rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    white-space: nowrap;
    padding-right: 12px;
    width: 80px;
}

.info-val { color: #CBD5E1; }

/* ── SKILL TAGS ── */
.tag-cloud { display: flex; flex-wrap: wrap; gap: 0.35rem; margin-top: 0.5rem; }

.stag {
    padding: 3px 10px;
    border-radius: 6px;
    font-size: 0.74rem;
    font-weight: 500;
    font-family: 'DM Sans', sans-serif;
    border: 1px solid;
    display: inline-block;
}

.stag-green  { background: rgba(16,185,129,0.08); color: #34D399; border-color: rgba(16,185,129,0.25); }
.stag-red    { background: rgba(239,68,68,0.08);  color: #F87171; border-color: rgba(239,68,68,0.25); }
.stag-blue   { background: rgba(56,189,248,0.08); color: #7DD3FC; border-color: rgba(56,189,248,0.2); }
.stag-gray   { background: rgba(100,116,139,0.1); color: #94A3B8; border-color: rgba(100,116,139,0.25); }

/* ── SECTION LABEL ── */
.sec-lbl {
    font-family: 'Syne', sans-serif;
    font-size: 0.68rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.1em;
    color: #475569;
    margin: 1rem 0 0.5rem;
    display: flex;
    align-items: center;
    gap: 6px;
}

.sec-lbl.green { color: #10B981; }
.sec-lbl.red   { color: #EF4444; }
.sec-lbl.blue  { color: #38BDF8; }

/* ── RANK CARDS ── */
.rank-card {
    background: #0D1117;
    border: 1px solid #1E293B;
    border-radius: 14px;
    padding: 1rem 1.2rem;
    display: flex;
    align-items: center;
    gap: 1rem;
    margin-bottom: 0.6rem;
    transition: border-color 0.2s, transform 0.2s;
    animation: cardReveal 0.4s ease both;
}

.rank-card:hover {
    border-color: #334155;
    transform: translateX(4px);
}

.rank-card.top { border-color: rgba(56,189,248,0.3); }

.rank-badge {
    width: 38px; height: 38px;
    border-radius: 10px;
    display: flex;
    align-items: center;
    justify-content: center;
    font-family: 'Syne', sans-serif;
    font-weight: 800;
    font-size: 0.9rem;
    flex-shrink: 0;
}

.rb-1 { background: rgba(251,191,36,0.12); color: #FCD34D; border: 1px solid rgba(251,191,36,0.3); }
.rb-2 { background: rgba(148,163,184,0.1); color: #CBD5E1; border: 1px solid rgba(148,163,184,0.2); }
.rb-3 { background: rgba(251,146,60,0.1);  color: #FB923C; border: 1px solid rgba(251,146,60,0.25); }
.rb-n { background: #161D2B; color: #64748B; border: 1px solid #1E293B; }

.rank-score-big {
    font-family: 'Syne', sans-serif;
    font-size: 1.8rem;
    font-weight: 800;
    line-height: 1;
}

/* ── FILE UPLOADER ── */
.stFileUploader > label { color: #64748B !important; font-size: 0.8rem !important; }
[data-testid="stFileUploadDropzone"] {
    background: #0D1117 !important;
    border: 1px dashed #1E293B !important;
    border-radius: 10px !important;
    color: #64748B !important;
}

/* ── NUMBER INPUT ── */
.stNumberInput input {
    background: #0D1117 !important;
    border: 1px solid #1E293B !important;
    border-radius: 8px !important;
    color: #CBD5E1 !important;
    font-size: 0.85rem !important;
}

/* ── TEXT INPUT ── */
.stTextInput input {
    background: #080B12 !important;
    border: 1px solid #1E293B !important;
    border-radius: 8px !important;
    color: #CBD5E1 !important;
    font-size: 0.82rem !important;
}

.stTextInput input:focus {
    border-color: #38BDF8 !important;
    box-shadow: 0 0 0 3px rgba(56,189,248,0.08) !important;
}

/* ── EXPANDER ── */
.streamlit-expanderHeader {
    background: #0D1117 !important;
    border: 1px solid #1E293B !important;
    border-radius: 10px !important;
    color: #94A3B8 !important;
    font-family: 'DM Sans', sans-serif !important;
    font-size: 0.85rem !important;
}

.streamlit-expanderContent {
    background: #0D1117 !important;
    border: 1px solid #1E293B !important;
    border-top: none !important;
    border-radius: 0 0 10px 10px !important;
}

/* ── SPINNER ── */
.stSpinner > div { border-top-color: #38BDF8 !important; }

/* ── ALERTS ── */
.stAlert {
    background: #0D1117 !important;
    border: 1px solid #1E293B !important;
    border-radius: 10px !important;
    color: #94A3B8 !important;
}

/* ── DATAFRAME ── */
.stDataFrame {
    background: #0D1117 !important;
    border: 1px solid #1E293B !important;
    border-radius: 12px !important;
}

/* ── DOWNLOAD BUTTON ── */
.stDownloadButton > button {
    background: #161D2B !important;
    color: #7DD3FC !important;
    border: 1px solid rgba(56,189,248,0.25) !important;
    border-radius: 8px !important;
    font-size: 0.8rem !important;
    padding: 0.5rem 1.2rem !important;
    box-shadow: none !important;
    font-family: 'Syne', sans-serif !important;
    font-weight: 600 !important;
}

.stDownloadButton > button:hover {
    background: rgba(56,189,248,0.08) !important;
    transform: translateY(-1px) !important;
}

/* ── DIVIDER ── */
hr { border-color: #1E293B !important; margin: 1.5rem 0 !important; }

/* ── PROGRESS ST ── */
.stProgress > div > div > div {
    background: linear-gradient(90deg, #38BDF8, #818CF8) !important;
    border-radius: 999px !important;
}

.stProgress > div > div {
    background: #161D2B !important;
    border-radius: 999px !important;
    height: 6px !important;
}

/* ── SCROLLBAR ── */
::-webkit-scrollbar { width: 6px; height: 6px; }
::-webkit-scrollbar-track { background: #0D1117; }
::-webkit-scrollbar-thumb { background: #1E293B; border-radius: 3px; }
::-webkit-scrollbar-thumb:hover { background: #334155; }

/* ── DIVIDER LINE ── */
.hl { height: 1px; background: linear-gradient(90deg, transparent, #1E293B 30%, #1E293B 70%, transparent); margin: 1.5rem 0; }

/* ── LOADING ANIMATION ── */
@keyframes shimmer {
    0% { background-position: -200% 0; }
    100% { background-position: 200% 0; }
}

.processing-bar {
    height: 3px;
    background: linear-gradient(90deg, #0D1117 0%, #38BDF8 50%, #818CF8 75%, #0D1117 100%);
    background-size: 200% auto;
    animation: shimmer 1.5s linear infinite;
    border-radius: 999px;
    margin: 0.5rem 0 1rem;
}

/* ── RECOMMENDATION BOX ── */
.rec-box {
    background: rgba(56,189,248,0.05);
    border: 1px solid rgba(56,189,248,0.2);
    border-radius: 12px;
    padding: 1rem 1.2rem;
    margin-top: 0.75rem;
}

.rec-title {
    font-family: 'Syne', sans-serif;
    font-size: 0.72rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: #38BDF8;
    margin-bottom: 0.4rem;
}

.rec-text { font-size: 0.82rem; color: #94A3B8; line-height: 1.6; }

/* ── FOOTER ── */
.footer {
    text-align: center;
    padding: 2rem 0 1rem;
    font-size: 0.72rem;
    color: #334155;
    font-family: 'Syne', sans-serif;
    letter-spacing: 0.05em;
}
</style>
""", unsafe_allow_html=True)

# ── SKILL DICTIONARY ───────────────────────────────────────────────────────────
SKILLS = [
    "python","java","javascript","typescript","c++","c#","golang","rust","kotlin","swift",
    "r programming","scala","matlab","php","ruby","perl",
    "react","angular","vue","node.js","express","django","flask","fastapi","spring","laravel",
    "next.js","nuxt","svelte","jquery","bootstrap","tailwind","sass","css","html",
    "sql","mysql","postgresql","mongodb","redis","elasticsearch","firebase","dynamodb",
    "sqlite","oracle","cassandra","neo4j","influxdb",
    "aws","azure","gcp","docker","kubernetes","terraform","ansible","jenkins","git",
    "github","gitlab","bitbucket","linux","bash","powershell","nginx","apache",
    "machine learning","deep learning","nlp","computer vision","data science",
    "tensorflow","pytorch","scikit-learn","pandas","numpy","matplotlib","seaborn",
    "huggingface","bert","gpt","transformers","opencv","keras","xgboost","lightgbm",
    "graphql","rest api","microservices","grpc","kafka","rabbitmq","celery",
    "agile","scrum","jira","confluence","figma","photoshop","illustrator",
    "excel","tableau","power bi","looker","spark","hadoop","airflow","dbt",
    "cybersecurity","networking","blockchain","devops","ci/cd","mlops",
    "communication","leadership","teamwork","problem solving","analytical","management",
    "research","writing","presentation","project management","time management",
]

SAMPLE_JDS = {
    "Software Engineer": """We are hiring a Software Engineer with 2+ years of experience.
Requirements:
- Proficiency in Python and JavaScript
- Experience with React and Node.js
- Knowledge of SQL and MongoDB databases
- Familiarity with REST API and Microservices
- Experience with Docker and AWS
- Machine Learning knowledge is a plus
- Strong problem solving and communication skills
- Experience with Git and Agile/Scrum""",

    "Data Scientist": """Data Scientist role at our AI team.
Requirements:
- Strong Python skills with pandas, numpy, scikit-learn
- Experience in Machine Learning and Deep Learning
- Knowledge of NLP and Computer Vision
- TensorFlow or PyTorch required
- SQL and data pipeline experience
- Tableau or Power BI for visualization
- Strong analytical and communication skills
- Huggingface and BERT experience is a plus""",

    "Frontend Developer": """Frontend Developer needed.
Requirements:
- 3+ years with React and TypeScript
- CSS, Sass, Tailwind expertise
- GraphQL and REST API integration
- Figma and design system experience
- Performance optimization knowledge
- Agile/Scrum workflow
- Strong communication skills""",
}

SAMPLE_RESUMES = {
    "Ali (Software Eng)": """Ali Hassan
ali.hassan@email.com | +92-300-1234567
Software Engineer with 3 years experience

SKILLS: Python, JavaScript, React, Node.js, SQL, MongoDB, Docker, AWS, Git, REST API, Agile, Scrum, Problem Solving, Communication

EXPERIENCE:
Software Developer at TechCorp (2021-2024)
- Built React dashboards and Python backend APIs deployed on AWS
- Designed MongoDB schemas and SQL stored procedures
- Containerized services using Docker and Kubernetes

Junior Developer at StartupXYZ (2020-2021)
- Node.js microservices, REST API development
- Agile sprint planning with Jira

EDUCATION:
B.Tech Computer Science, FAST University, 2020""",

    "Priya (Data Science)": """Priya Patel
priya.patel@email.com | +92-321-9876543
Data Scientist with ML/NLP background

SKILLS: Python, Machine Learning, Deep Learning, TensorFlow, PyTorch, pandas, numpy, scikit-learn, SQL, NLP, Huggingface, BERT, Tableau, Git, Research, Analytical

EXPERIENCE:
Data Analyst at Analytics Co (2022-2024)
- Built ML classification models achieving 92% accuracy
- NLP pipelines using BERT for text classification
- Data visualization dashboards with Tableau and Power BI

Research Intern at AI Lab (2021)
- Computer Vision projects with PyTorch and OpenCV
- Published paper on transformer-based models

EDUCATION:
M.Tech Artificial Intelligence, IIT Delhi, 2022""",

    "Sara (Frontend)": """Sara Ahmed
sara.ahmed@email.com | +92-333-5678901
Frontend Developer

SKILLS: React, TypeScript, JavaScript, CSS, Sass, Tailwind, Figma, GraphQL, REST API, Git, Agile, Communication, Teamwork

EXPERIENCE:
UI Developer at DigitalAgency (2021-2024)
- React + TypeScript applications for 10+ enterprise clients
- Tailwind CSS design systems and component libraries
- GraphQL API integration and performance optimization

Web Dev Intern (2020)
- HTML, CSS, JavaScript responsive websites
- Figma wireframes and prototyping

EDUCATION:
B.E Software Engineering, NUST, 2021""",
}

# ── NLP CORE ───────────────────────────────────────────────────────────────────
def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-z0-9+#.\s]', ' ', text)
    return text

def extract_skills(text):
    lower = text.lower()
    return [s for s in SKILLS if re.search(r'\b' + re.escape(s) + r'\b', lower)]

def parse_resume(text):
    lines = [l.strip() for l in text.strip().split('\n') if l.strip()]
    name = lines[0] if lines else "Candidate"
    email = re.search(r'[\w.\-]+@[\w.\-]+\.\w+', text)
    phone = re.search(r'[\+]?[\d\s\-().]{10,15}', text)
    edu_kw = ["bachelor","master","phd","b.tech","m.tech","b.e","m.e","mba",
              "degree","university","college","institute","iit","nust","fast","lums"]
    education = [l for l in lines if any(k in l.lower() for k in edu_kw)][:2]
    exp_kw = ["engineer","developer","analyst","manager","lead","intern",
              "worked","experience","years","company","pvt","ltd"]
    experience = [l for l in lines if any(k in l.lower() for k in exp_kw)][:3]
    return {
        "name": name,
        "email": email.group() if email else "—",
        "phone": phone.group().strip() if phone else "—",
        "education": education,
        "experience": experience,
        "skills": extract_skills(text),
    }

def compute_match(resume_text, jd_text):
    vectorizer = TfidfVectorizer(stop_words='english', ngram_range=(1, 2))
    try:
        tfidf = vectorizer.fit_transform([clean_text(resume_text), clean_text(jd_text)])
        cos_score = float(cosine_similarity(tfidf[0:1], tfidf[1:2])[0][0])
    except Exception:
        cos_score = 0.0
    r_skills  = set(extract_skills(resume_text))
    jd_skills = extract_skills(jd_text)
    matched   = [s for s in jd_skills if s in r_skills]
    missing   = [s for s in jd_skills if s not in r_skills]
    skill_score = (len(matched) / len(jd_skills)) if jd_skills else 0.0
    final = min(int((cos_score * 0.40 + skill_score * 0.60) * 100), 100)
    return {
        "score": final,
        "cos_score": round(cos_score, 3),
        "skill_score": round(skill_score * 100, 1),
        "matched": matched,
        "missing": missing,
        "jd_skills": jd_skills,
    }

def score_cls(s):
    return "green" if s >= 70 else "amber" if s >= 45 else "red"

def score_color_hex(s):
    return "#10B981" if s >= 70 else "#F59E0B" if s >= 45 else "#EF4444"

def verdict_txt(s):
    return ("Strong Match", "vb-green") if s >= 70 else \
           ("Moderate Match", "vb-amber") if s >= 45 else \
           ("Low Match", "vb-red")

def ring_svg(score, color):
    r = 46; cx = 60; cy = 60
    circ = 2 * 3.14159 * r
    dash = circ * score / 100
    return f"""
    <svg width="120" height="120" viewBox="0 0 120 120">
      <circle cx="{cx}" cy="{cy}" r="{r}" fill="none" stroke="#161D2B" stroke-width="10"/>
      <circle cx="{cx}" cy="{cy}" r="{r}" fill="none" stroke="{color}" stroke-width="10"
              stroke-dasharray="{dash:.1f} {circ:.1f}"
              stroke-linecap="round"
              style="transition: stroke-dasharray 1s ease;"/>
    </svg>"""

def prog_color(s):
    return "green" if s >= 70 else "amber" if s >= 45 else "red"

def tags_html(skills, cls):
    return " ".join([f'<span class="stag stag-{cls}">{s}</span>' for s in skills])

def rank_badge_cls(i):
    return ["rb-1","rb-2","rb-3"][i] if i < 3 else "rb-n"

def rank_medal(i):
    return ["🥇","🥈","🥉"][i] if i < 3 else f"#{i+1}"

# ── HERO ───────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero-wrap">
  <div class="hero-bg-grid"></div>
  <div class="hero-glow"></div>
  <div style="position:relative;z-index:1;">
    <div class="badge-pill"><div class="badge-dot"></div> NLP · TF-IDF · Cosine Similarity</div>
    <div class="hero-title">Resume<span class="accent">Match</span> AI</div>
    <div class="hero-sub">Intelligent resume screening &amp; candidate ranking for modern HR teams</div>
    <div class="hero-chips">
      <span class="hchip hchip-blue">Skill Gap Analysis</span>
      <span class="hchip hchip-violet">Cosine Similarity</span>
      <span class="hchip hchip-emerald">Bulk Ranking</span>
    </div>
  </div>
</div>
""", unsafe_allow_html=True)

st.markdown('<div class="hl"></div>', unsafe_allow_html=True)

# ── TABS ───────────────────────────────────────────────────────────────────────
tab1, tab2 = st.tabs(["⚡  Single Resume Matcher", "📊  Bulk Candidate Ranking"])

# ══════════════════════════════════════════════════════════════════════════════
# TAB 1
# ══════════════════════════════════════════════════════════════════════════════
with tab1:
    col_l, col_r = st.columns(2, gap="large")

    with col_l:
        st.markdown('<div class="panel-label">Resume Input</div>', unsafe_allow_html=True)
        sr = st.selectbox("Load sample resume", ["— paste manually —"] + list(SAMPLE_RESUMES.keys()), key="sr")
        resume_text = st.text_area(
            "Resume",
            value=SAMPLE_RESUMES.get(sr, ""),
            height=300,
            placeholder="Paste full resume — name, contact, skills, experience, education…",
            label_visibility="collapsed",
        )
        up_r = st.file_uploader("Or upload .txt", type=["txt"], key="ur")
        if up_r:
            resume_text = up_r.read().decode("utf-8")

    with col_r:
        st.markdown('<div class="panel-label">Job Description</div>', unsafe_allow_html=True)
        sj = st.selectbox("Load sample JD", ["— paste manually —"] + list(SAMPLE_JDS.keys()), key="sj")
        jd_text = st.text_area(
            "Job Description",
            value=SAMPLE_JDS.get(sj, ""),
            height=300,
            placeholder="Paste job description — required skills, responsibilities, qualifications…",
            label_visibility="collapsed",
        )

    st.markdown("<br>", unsafe_allow_html=True)
    run = st.button("⚡  Analyze Match", key="run1")

    if run:
        if not resume_text.strip() or not jd_text.strip():
            st.warning("Please provide both resume and job description.")
        else:
            with st.spinner(""):
                st.markdown('<div class="processing-bar"></div>', unsafe_allow_html=True)
                time.sleep(0.6)
                result = compute_match(resume_text, jd_text)
                parsed = parse_resume(resume_text)

            st.markdown('<div class="hl"></div>', unsafe_allow_html=True)
            c1, c2, c3 = st.columns([1, 1.1, 1.1], gap="medium")

            sc = score_cls(result["score"])
            col_hex = score_color_hex(result["score"])
            vtext, vcls = verdict_txt(result["score"])
            pct = int(len(result["matched"]) / len(result["jd_skills"]) * 100) if result["jd_skills"] else 0
            pcls = prog_color(pct)

            with c1:
                st.markdown(f"""
                <div class="score-card {sc}">
                  <div class="score-ring-wrap">
                    {ring_svg(result['score'], col_hex)}
                    <div class="score-num-overlay">
                      <div class="score-big" style="color:{col_hex}">{result['score']}</div>
                      <div class="score-denom">/ 100</div>
                    </div>
                  </div>
                  <div><span class="verdict-badge {vcls}">{vtext}</span></div>
                  <div class="metric-row">
                    <div class="metric-pill">Cosine <span>{result['cos_score']}</span></div>
                    <div class="metric-pill">Skills <span>{result['skill_score']}%</span></div>
                  </div>
                  <div style="margin-top:1.2rem;text-align:left;">
                    <div style="font-size:0.75rem;color:#475569;font-family:'Syne',sans-serif;font-weight:600;text-transform:uppercase;letter-spacing:0.08em;margin-bottom:0.4rem;">
                      Skill coverage &nbsp; {len(result['matched'])}/{len(result['jd_skills'])}
                    </div>
                    <div class="prog-outer">
                      <div class="prog-inner prog-{pcls}" style="width:{pct}%"></div>
                    </div>
                    <div style="font-size:0.72rem;color:#475569;margin-top:0.3rem;">
                      ✓ {len(result['matched'])} matched &nbsp;·&nbsp; ✕ {len(result['missing'])} missing
                    </div>
                  </div>
                </div>
                """, unsafe_allow_html=True)

            with c2:
                st.markdown('<div class="panel-label">Parsed Candidate</div>', unsafe_allow_html=True)
                st.markdown(f"""
                <table class="info-table">
                  <tr><td class="info-key">Name</td><td class="info-val">{parsed['name']}</td></tr>
                  <tr><td class="info-key">Email</td><td class="info-val">{parsed['email']}</td></tr>
                  <tr><td class="info-key">Phone</td><td class="info-val">{parsed['phone']}</td></tr>
                  <tr><td class="info-key">Education</td><td class="info-val">{parsed['education'][0] if parsed['education'] else '—'}</td></tr>
                  <tr><td class="info-key">Experience</td><td class="info-val">{parsed['experience'][0] if parsed['experience'] else '—'}</td></tr>
                </table>
                """, unsafe_allow_html=True)

                st.markdown(f'<div class="sec-lbl blue">Detected Skills ({len(parsed["skills"])})</div>', unsafe_allow_html=True)
                shown = parsed["skills"][:16]
                extra = len(parsed["skills"]) - 16
                extra_tag = f'<span class="stag stag-gray">+{extra} more</span>' if extra > 0 else ""
                st.markdown(f'<div class="tag-cloud">{tags_html(shown, "blue")}{extra_tag}</div>', unsafe_allow_html=True)

            with c3:
                st.markdown('<div class="panel-label">Skill Gap Analysis</div>', unsafe_allow_html=True)

                if result["matched"]:
                    st.markdown('<div class="sec-lbl green">✓ Matched Skills</div>', unsafe_allow_html=True)
                    st.markdown(f'<div class="tag-cloud">{tags_html(result["matched"], "green")}</div>', unsafe_allow_html=True)

                if result["missing"]:
                    st.markdown('<div class="sec-lbl red">✕ Missing Skills</div>', unsafe_allow_html=True)
                    st.markdown(f'<div class="tag-cloud">{tags_html(result["missing"], "red")}</div>', unsafe_allow_html=True)

                if result["missing"]:
                    top5 = ", ".join(result["missing"][:5])
                    st.markdown(f"""
                    <div class="rec-box">
                      <div class="rec-title">💡 Recommendation</div>
                      <div class="rec-text">
                        Add these skills to improve your match score:<br>
                        <strong style="color:#7DD3FC;">{top5}</strong>
                      </div>
                    </div>
                    """, unsafe_allow_html=True)

                if not result["jd_skills"]:
                    st.info("No recognizable skill keywords found in JD. Add specific technology names.")


# ══════════════════════════════════════════════════════════════════════════════
# TAB 2
# ══════════════════════════════════════════════════════════════════════════════
with tab2:
    col_jd, col_cands = st.columns([1, 1], gap="large")

    with col_jd:
        st.markdown('<div class="panel-label">Job Description</div>', unsafe_allow_html=True)
        sjb = st.selectbox("Load sample JD", ["— paste manually —"] + list(SAMPLE_JDS.keys()), key="sjb")
        bulk_jd = st.text_area("JD Text", value=SAMPLE_JDS.get(sjb, ""), height=280,
                                label_visibility="collapsed",
                                placeholder="Paste job description…")

    with col_cands:
        st.markdown('<div class="panel-label">Candidates</div>', unsafe_allow_html=True)

        if st.button("📂  Load 3 Sample Resumes", key="load_s"):
            st.session_state["bulk_resumes"] = list(SAMPLE_RESUMES.values())
            st.session_state["bulk_names"]   = list(SAMPLE_RESUMES.keys())

        if "bulk_resumes" not in st.session_state:
            st.session_state["bulk_resumes"] = ["", "", ""]
            st.session_state["bulk_names"]   = ["Candidate 1", "Candidate 2", "Candidate 3"]

        n_cands = st.number_input("Number of candidates", min_value=1, max_value=10,
                                   value=len(st.session_state["bulk_resumes"]), step=1, key="nc")

        while len(st.session_state["bulk_resumes"]) < n_cands:
            st.session_state["bulk_resumes"].append("")
            st.session_state["bulk_names"].append(f"Candidate {len(st.session_state['bulk_resumes'])}")
        st.session_state["bulk_resumes"] = st.session_state["bulk_resumes"][:n_cands]
        st.session_state["bulk_names"]   = st.session_state["bulk_names"][:n_cands]

        for i in range(n_cands):
            with st.expander(f"📄  {st.session_state['bulk_names'][i]}", expanded=(i < 2)):
                st.session_state["bulk_names"][i] = st.text_input(
                    "Name", value=st.session_state["bulk_names"][i],
                    key=f"bn_{i}", label_visibility="collapsed")
                st.session_state["bulk_resumes"][i] = st.text_area(
                    "Resume", value=st.session_state["bulk_resumes"][i],
                    height=100, key=f"br_{i}", label_visibility="collapsed",
                    placeholder="Paste resume text…")

    st.markdown("<br>", unsafe_allow_html=True)
    rank_btn = st.button("📊  Rank All Candidates", key="rank_btn")

    if rank_btn:
        valid = [(st.session_state["bulk_names"][i], st.session_state["bulk_resumes"][i])
                 for i in range(n_cands) if st.session_state["bulk_resumes"][i].strip()]

        if not valid or not bulk_jd.strip():
            st.warning("Please provide a job description and at least one resume.")
        else:
            with st.spinner(""):
                st.markdown('<div class="processing-bar"></div>', unsafe_allow_html=True)
                time.sleep(0.5)
                candidates = []
                for name, rtext in valid:
                    r = compute_match(rtext, bulk_jd)
                    p = parse_resume(rtext)
                    candidates.append({**r, "display_name": p["name"] or name, "file_name": name})
                candidates.sort(key=lambda x: x["score"], reverse=True)

            st.markdown('<div class="hl"></div>', unsafe_allow_html=True)
            st.markdown('<div class="panel-label" style="font-size:0.82rem;">🏆 &nbsp;Rankings</div>', unsafe_allow_html=True)

            res_col, chart_col = st.columns([1, 1], gap="large")

            with res_col:
                for i, c in enumerate(candidates):
                    col_h = score_color_hex(c["score"])
                    rb    = rank_badge_cls(i)
                    medal = rank_medal(i)
                    top_cls = "top" if i == 0 else ""
                    matched_tags = tags_html(c["matched"][:4], "green")
                    extra_tag = f'<span class="stag stag-gray">+{len(c["matched"])-4}</span>' if len(c["matched"]) > 4 else ""
                    pcls = prog_color(c["score"])
                    st.markdown(f"""
                    <div class="rank-card {top_cls}">
                      <div class="rank-badge {rb}">{medal}</div>
                      <div style="flex:1;min-width:0">
                        <div style="font-family:'Syne',sans-serif;font-weight:700;font-size:0.9rem;color:#F1F5F9;">
                          {c['display_name']}
                        </div>
                        <div style="margin-top:0.35rem">{matched_tags}{extra_tag}</div>
                        <div class="prog-outer" style="margin-top:0.5rem;">
                          <div class="prog-inner prog-{pcls}" style="width:{c['score']}%"></div>
                        </div>
                      </div>
                      <div style="text-align:right;flex-shrink:0">
                        <div class="rank-score-big" style="color:{col_h}">{c['score']}</div>
                        <div style="font-size:0.65rem;color:#475569;font-family:'Syne',sans-serif;">/ 100</div>
                      </div>
                    </div>
                    """, unsafe_allow_html=True)

            with chart_col:
                st.markdown('<div class="panel-label">Score Comparison</div>', unsafe_allow_html=True)
                df_chart = pd.DataFrame({"Score": [c["score"] for c in candidates]},
                                         index=[c["display_name"] for c in candidates])
                st.bar_chart(df_chart, height=260, color="#38BDF8")

                st.markdown('<div class="sec-lbl blue" style="margin-top:1rem;">JD Required Skills</div>', unsafe_allow_html=True)
                jd_skill_html = tags_html(candidates[0]["jd_skills"] if candidates else [], "gray")
                st.markdown(f'<div class="tag-cloud">{jd_skill_html}</div>', unsafe_allow_html=True)

            st.markdown('<div class="hl"></div>', unsafe_allow_html=True)
            st.markdown('<div class="panel-label">Detailed Results</div>', unsafe_allow_html=True)
            df = pd.DataFrame([{
                "Rank": i+1,
                "Candidate": c["display_name"],
                "Score": c["score"],
                "Skills Matched": len(c["matched"]),
                "Skills Missing": len(c["missing"]),
                "Cosine": c["cos_score"],
                "Matched Skills": ", ".join(c["matched"][:5]),
                "Missing Skills": ", ".join(c["missing"][:5]),
            } for i, c in enumerate(candidates)])
            st.dataframe(df, use_container_width=True, hide_index=True)
            csv = df.to_csv(index=False)
            st.download_button("⬇  Download CSV", data=csv,
                               file_name="resume_match_results.csv", mime="text/csv")

# ── FOOTER ─────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="footer">
  RESUME MATCH AI &nbsp;·&nbsp; NLP  &nbsp;·&nbsp; Made by Team Raza &nbsp;·&nbsp; SMIU BS -AI&MS Spring 26
</div>
""", unsafe_allow_html=True)