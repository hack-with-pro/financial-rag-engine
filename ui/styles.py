APP_STYLE = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

*, *::before, *::after { font-family: 'Inter', sans-serif !important; }

.stApp {
    background: linear-gradient(145deg, #0A0E1A 0%, #0F1629 40%, #111D35 100%) !important;
}

section[data-testid="stSidebar"] {
    background: rgba(17, 24, 39, 0.85) !important;
    backdrop-filter: blur(20px) saturate(1.8) !important;
    -webkit-backdrop-filter: blur(20px) saturate(1.8) !important;
    border-right: 1px solid rgba(108, 99, 255, 0.15) !important;
}

section[data-testid="stSidebar"] .stMarkdown p,
section[data-testid="stSidebar"] .stMarkdown li,
section[data-testid="stSidebar"] label,
section[data-testid="stSidebar"] span {
    color: #C5CAE9 !important;
}

section[data-testid="stSidebar"] h1,
section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] h3,
h1, h2, h3 {
    color: #E8EAED !important;
}

section[data-testid="stSidebar"] [data-testid="stFileUploader"] {
    border: 1.5px dashed rgba(108, 99, 255, 0.35) !important;
    border-radius: 12px !important;
    padding: 12px !important;
    transition: border-color 0.3s ease, background 0.3s ease !important;
}

section[data-testid="stSidebar"] [data-testid="stFileUploader"]:hover {
    border-color: rgba(108, 99, 255, 0.65) !important;
    background: rgba(108, 99, 255, 0.05) !important;
}

section[data-testid="stSidebar"] .stButton > button,
[data-testid="stChatInput"] button {
    background: linear-gradient(135deg, #6C63FF 0%, #5A52D5 100%) !important;
    color: #fff !important;
    border: none !important;
    border-radius: 10px !important;
    font-weight: 600 !important;
    transition: all 0.25s ease !important;
}

section[data-testid="stSidebar"] .stButton > button:hover,
[data-testid="stChatInput"] button:hover {
    transform: translateY(-1px) !important;
    box-shadow: 0 6px 20px rgba(108, 99, 255, 0.35) !important;
}

section[data-testid="stSidebar"] [data-testid="stSelectbox"] > div > div,
[data-testid="stChatInput"] textarea {
    background: rgba(17, 24, 50, 0.7) !important;
    border: 1.5px solid rgba(108, 99, 255, 0.2) !important;
    border-radius: 14px !important;
    color: #E5E7EB !important;
}

.hero-title {
    font-size: 2.4rem;
    font-weight: 800;
    background: linear-gradient(135deg, #6C63FF 0%, #A78BFA 50%, #818CF8 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    margin-bottom: 4px;
    letter-spacing: -0.5px;
}

.hero-caption {
    color: #7C85A6;
    font-size: 0.95rem;
    margin-bottom: 24px;
}

[data-testid="stChatMessage"] {
    background: rgba(17, 24, 50, 0.6) !important;
    backdrop-filter: blur(10px) !important;
    border: 1px solid rgba(108, 99, 255, 0.08) !important;
    border-radius: 16px !important;
    padding: 18px 22px !important;
    margin-bottom: 14px !important;
}

.streamlit-expanderHeader {
    background: rgba(17, 24, 50, 0.5) !important;
    border: 1px solid rgba(108, 99, 255, 0.12) !important;
    border-radius: 10px !important;
    color: #A5B4FC !important;
    font-weight: 500 !important;
}

.streamlit-expanderContent {
    background: rgba(10, 14, 26, 0.4) !important;
    border: 1px solid rgba(108, 99, 255, 0.08) !important;
    border-top: none !important;
    border-radius: 0 0 10px 10px !important;
}

.stMarkdown p, .stMarkdown li {
    color: #D1D5DB !important;
    line-height: 1.7 !important;
}

.ambient-glow {
    position: fixed;
    top: -50%;
    left: -20%;
    width: 60%;
    height: 100%;
    background: radial-gradient(ellipse, rgba(108, 99, 255, 0.04) 0%, transparent 70%);
    pointer-events: none;
    z-index: 0;
}

.stat-badge {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    background: rgba(108, 99, 255, 0.1);
    border: 1px solid rgba(108, 99, 255, 0.18);
    border-radius: 8px;
    padding: 6px 14px;
    font-size: 0.85rem;
    color: #A5B4FC;
    font-weight: 500;
    margin-bottom: 4px;
}

.sidebar-header {
    display: flex;
    align-items: center;
    gap: 10px;
    margin-bottom: 16px;
    padding-bottom: 12px;
    border-bottom: 1px solid rgba(108, 99, 255, 0.12);
}

.sidebar-header-icon {
    width: 36px;
    height: 36px;
    border-radius: 10px;
    background: linear-gradient(135deg, #6C63FF 0%, #818CF8 100%);
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 0.8rem;
    flex-shrink: 0;
    color: white;
    font-weight: 700;
}

.sidebar-header-text {
    font-size: 1.1rem;
    font-weight: 700;
    color: #E8EAED;
    letter-spacing: -0.2px;
}

.sidebar-header-sub {
    font-size: 0.72rem;
    color: #5A6080;
    margin-top: 1px;
}

.doc-item {
    background: rgba(108, 99, 255, 0.06);
    border: 1px solid rgba(108, 99, 255, 0.1);
    border-radius: 10px;
    padding: 10px 14px;
    margin-bottom: 8px;
}

.doc-item-title {
    font-weight: 600;
    color: #C5CAE9;
    font-size: 0.88rem;
    margin-bottom: 3px;
}

.doc-item-meta {
    font-size: 0.72rem;
    color: #5A6080;
}

.welcome-container {
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    padding: 60px 20px 40px;
    text-align: center;
}

.welcome-heading {
    font-size: 1.5rem;
    font-weight: 700;
    color: #E5E7EB;
    margin-bottom: 8px;
}

.welcome-sub {
    font-size: 0.95rem;
    color: #6B7280;
    max-width: 500px;
    margin-bottom: 36px;
    line-height: 1.6;
}

.feature-grid {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 16px;
    max-width: 680px;
    width: 100%;
}

.feature-card {
    background: rgba(17, 24, 50, 0.5);
    border: 1px solid rgba(108, 99, 255, 0.1);
    border-radius: 14px;
    padding: 22px 18px;
    text-align: center;
}

.feature-card-title {
    font-weight: 600;
    color: #C5CAE9;
    font-size: 0.85rem;
    margin-bottom: 4px;
}

.feature-card-desc {
    font-size: 0.73rem;
    color: #5A6080;
    line-height: 1.4;
}

#MainMenu { visibility: hidden; }
footer { visibility: hidden; }
</style>
<div class="ambient-glow"></div>
"""
