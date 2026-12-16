import streamlit as st
import numpy as np
from scipy.stats import norm
import plotly.graph_objects as go

# =====================================================================
# MONTE-CARLO LAB : pricing d'options par simulation
# =====================================================================
st.set_page_config(page_title="Monte-Carlo Lab", layout="wide", initial_sidebar_state="collapsed")

VERT, ROUGE, BLEU, GRIS, TEXTE, FOND_CARTE, BORD = "#00E676", "#FF4D6D", "#5AA9FF", "#7D8A9A", "#E8EEF5", "#10161E", "#1C2530"

st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;600;800&family=Inter:wght@400;500;600;800&family=Instrument+Serif:ital@0;1&display=swap');
html, body, [class*="css"], .stMarkdown, p, label {{ font-family: 'Inter', sans-serif; }}
.stApp {{ background: #090D12; }}
header[data-testid="stHeader"], [data-testid="stToolbar"], #MainMenu, footer, [data-testid="stSidebar"], [data-testid="collapsedControl"] {{ display: none !important; }}
.block-container {{ padding-top: 1.6rem; padding-bottom: 3rem; max-width: 1280px; }}

/* barre du haut */
.nav {{ display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 12px;
        border-bottom: 1px solid {BORD}; padding-bottom: 14px; margin-bottom: 22px; }}
.brand {{ font-family: 'JetBrains Mono', monospace; font-weight: 800; font-size: 1.35rem; color: {TEXTE}; letter-spacing: -0.02em; }}
.brand i {{ font-style: normal; color: {VERT}; }}
.sous-titre {{ font-size: .85rem; color: {GRIS}; margin-top: 2px; }}
.chips {{ display: flex; gap: 8px; flex-wrap: wrap; }}
.chip {{ font-family: 'JetBrains Mono', monospace; font-size: .82rem; color: #AEB9C6; border: 1px solid {BORD};
         border-radius: 999px; padding: 4px 12px; background: {FOND_CARTE}; }}
.chip b {{ color: {TEXTE}; font-weight: 600; }}
.live {{ display: inline-block; width: 8px; height: 8px; border-radius: 50%; background: {VERT}; margin-right: 6px;
         box-shadow: 0 0 10px {VERT}; }}

/* panneau de réglages */
[data-testid="stVerticalBlockBorderWrapper"] {{ background: {FOND_CARTE}; border: 1px solid {BORD} !important; border-radius: 16px; }}
.section {{ font-size: .78rem; color: {GRIS}; font-weight: 600; margin: 6px 0 -4px; }}
[data-testid="stWidgetLabel"] p {{ font-size: .9rem !important; color: #C5CFDA; }}
[data-testid="stSliderThumbValue"] {{ font-family: 'JetBrains Mono', monospace; color: {VERT} !important; }}

/* résultat principal */
.label {{ color: {GRIS}; font-size: .95rem; }}
.prix {{ font-family: 'JetBrains Mono', monospace; font-weight: 800; color: {TEXTE}; font-size: clamp(3.2rem, 7vw, 5.6rem);
         line-height: 1; letter-spacing: -0.04em; }}
.prix small {{ font-size: .32em; color: {GRIS}; font-weight: 600; letter-spacing: 0; margin-left: 10px; }}
.icbar {{ position: relative; height: 46px; margin: 18px 0 6px; }}
.icbar .axe {{ position: absolute; left: 0; right: 0; top: 22px; height: 1px; background: {BORD}; }}
.icbar .ic {{ position: absolute; top: 16px; height: 13px; border-radius: 3px; background: {VERT}; opacity: .9; }}
.icbar .bs {{ position: absolute; top: 6px; width: 3px; height: 33px; background: {ROUGE}; border-radius: 2px; }}
.icbar .t {{ position: absolute; top: 34px; font-family: 'JetBrains Mono', monospace; font-size: .72rem; color: {GRIS}; transform: translateX(-50%); white-space: nowrap; }}
.stats {{ display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); border-top: 1px solid {BORD}; border-bottom: 1px solid {BORD}; margin-top: 18px; }}
.stats div {{ padding: 14px 16px 14px 0; }}
.stats div + div {{ border-left: 1px solid {BORD}; padding-left: 16px; }}
.stats span {{ display: block; color: {GRIS}; font-size: .82rem; }}
.stats b {{ font-family: 'JetBrains Mono', monospace; font-size: 1.35rem; color: {TEXTE}; font-weight: 600; }}
.stats b.rouge {{ color: {ROUGE}; }} .stats b.vert {{ color: {VERT}; }}
.marche {{ margin-top: 16px; padding: 12px 16px; border-left: 3px solid {ROUGE}; background: {FOND_CARTE}; border-radius: 0 10px 10px 0;
           color: #C5CFDA; font-size: .92rem; }}
.marche b {{ color: {TEXTE}; }}

/* onglets */
.stTabs [data-baseweb="tab-list"] {{ gap: 26px; border-bottom: 1px solid {BORD}; }}
.stTabs [data-baseweb="tab"] {{ font-weight: 600; color: {GRIS}; padding: 10px 0; }}
.stTabs [aria-selected="true"] {{ color: {TEXTE} !important; }}
.stTabs [data-baseweb="tab-highlight"] {{ background: {VERT}; }}
.note {{ color: {GRIS}; font-size: .88rem; }}
.cartes {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 12px; margin: 8px 0 4px; }}
.carte {{ background: {FOND_CARTE}; border: 1px solid {BORD}; border-radius: 14px; padding: 16px 18px; }}
.carte span {{ color: {GRIS}; font-size: .85rem; display: block; }}
.carte b {{ font-family: 'JetBrains Mono', monospace; font-size: 1.7rem; color: {TEXTE}; display: block; margin-top: 4px; }}
.carte em {{ font-style: normal; font-family: 'JetBrains Mono', monospace; font-size: .82rem; color: {VERT}; }}
.carte.accent {{ border-color: {VERT}; }}
</style>
""", unsafe_allow_html=True)

CONFIG = {"displayModeBar": False}

ACTIONS = {
    "Apple (AAPL)": dict(code="AAPL", dev="$", S0=352.27, K=350.0, jours=100, sig=26.92, r=4.16, q=0.30,
                         note="Apple, Yahoo Finance, 9 décembre 2026. Taux : bons du Trésor américains."),
    "Attijariwafa Bank (ATW)": dict(code="ATW", dev="MAD", S0=537.00, K=540.0, jours=100, sig=13.66, r=2.75, q=0.00,
                         note="Attijariwafa Bank, Kaggle, cours du 29 août 2024. σ sur un an, r = taux directeur de Bank Al-Maghrib, aucun dividende avant l'échéance."),
}


def style(fig, h=400):
    fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", height=h,
                      margin=dict(l=8, r=8, t=36, b=8), font=dict(family="Inter", color="#AEB9C6", size=13),
                      legend=dict(orientation="h", y=1.1, x=0, bgcolor="rgba(0,0,0,0)"), hoverlabel=dict(font_family="JetBrains Mono"))
    fig.update_xaxes(showgrid=False, linecolor=BORD, zeroline=False)
    fig.update_yaxes(gridcolor="#151D27", zeroline=False)
    return fig


# =====================================================================
# PAGE D'ACCUEIL
# =====================================================================
def svg_trajectoires():
    g = np.random.default_rng(3)
    n, pas = 80, 140
    z = g.standard_normal((n, pas))
    chemins = np.exp(np.cumsum(-0.5 * 0.35**2 / pas + 0.35 / np.sqrt(pas) * z, axis=1))
    chemins = np.hstack([np.ones((n, 1)), chemins])
    lo, hi = np.quantile(chemins, 0.01), np.quantile(chemins, 0.995)
    W, H, XF = 1200, 440, 960
    yv = lambda v: H - (np.clip(v, lo, hi) - lo) / (hi - lo) * (H - 50) - 25
    xs = np.linspace(0, XF, pas + 1)
    K = 1.05
    traits = []
    for i in range(n):
        y = yv(chemins[i])
        pts = " ".join(f"{a:.1f},{b:.1f}" for a, b in zip(xs, y))
        haut = chemins[i, -1] > K
        traits.append(f'<polyline points="{pts}" fill="none" stroke="{VERT if haut else "#2E3A49"}" stroke-width="1.2" '
                      f'stroke-opacity="{0.6 if haut else 0.5}" class="tr" style="animation-delay:{(i % 16) * 0.1:.2f}s"/>')
    # histogramme des valeurs finales (beaucoup de tirages)
    fin = np.exp(-0.5 * 0.35**2 + 0.35 * g.standard_normal(60_000))
    bords = np.linspace(lo, hi, 38)
    cpt, _ = np.histogram(fin, bords)
    larg = 200 * cpt / cpt.max()
    barres = []
    for j in range(len(cpt)):
        y1, y2 = yv(bords[j + 1]), yv(bords[j])
        c = VERT if bords[j] >= K else "#3A4757"
        barres.append(f'<rect x="{XF + 14}" y="{y1 + 0.8:.1f}" width="{larg[j]:.1f}" height="{max(y2 - y1 - 1.6, 1):.1f}" '
                      f'fill="{c}" fill-opacity="{0.85 if bords[j] >= K else 0.6}" rx="1.5" class="bar" '
                      f'style="animation-delay:{2.2 + j * 0.025:.2f}s"/>')
    moy = chemins.mean(axis=0)
    pm = " ".join(f"{a:.1f},{b:.1f}" for a, b in zip(xs, yv(moy)))
    yk = yv(K)
    grille = "".join(f'<line x1="{x}" x2="{x}" y1="0" y2="{H}" stroke="#ffffff" stroke-opacity=".035"/>' for x in range(0, XF + 1, 80))
    return (f'<svg viewBox="0 0 {W} {H}" preserveAspectRatio="none" class="svgtr">' + grille + "".join(traits)
            + f'<line x1="{XF + 6}" x2="{XF + 6}" y1="10" y2="{H - 10}" stroke="#ffffff" stroke-opacity=".18"/>'
            + "".join(barres)
            + f'<line x1="0" x2="{W}" y1="{yk:.1f}" y2="{yk:.1f}" stroke="{ROUGE}" stroke-width="1.4" stroke-dasharray="6 6" opacity=".85"/>'
            + f'<text x="{W - 6}" y="{yk - 8:.1f}" text-anchor="end" fill="{ROUGE}" font-family="JetBrains Mono" font-size="13">K</text>'
            + f'<polyline points="{pm}" fill="none" stroke="#FFFFFF" stroke-width="2.4" class="tr moy"/></svg>')


def page_accueil():
    st.markdown(f"""
<style>
.block-container {{ max-width: 1180px; padding-top: 2.2rem; }}
@keyframes trace {{ from {{ stroke-dashoffset: 2600; }} to {{ stroke-dashoffset: 0; }} }}
@keyframes monte {{ from {{ opacity: 0; transform: translateY(18px); }} to {{ opacity: 1; transform: none; }} }}
@keyframes lueur {{ 0%,100% {{ opacity: .55; }} 50% {{ opacity: .9; }} }}
.acc-top {{ display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:10px;
           font-size:.8rem; letter-spacing:.14em; text-transform:uppercase; color:{GRIS}; }}
.acc-top b {{ font-family:'JetBrains Mono',monospace; color:{TEXTE}; letter-spacing:-.01em; font-size:1rem; text-transform:none; }}
.acc-top b i {{ font-style:normal; color:{VERT}; }}
.hero {{ position:relative; margin-top:28px; border:1px solid {BORD}; border-radius:28px; overflow:hidden;
         background: radial-gradient(1200px 500px at 85% -10%, rgba(0,230,118,.10), transparent 60%),
                     radial-gradient(800px 400px at -10% 110%, rgba(90,169,255,.08), transparent 60%), #0B1016; }}
.hero .svgtr {{ position:absolute; inset:auto 0 0 0; width:100%; height:58%; opacity:.9;
               -webkit-mask-image: linear-gradient(to top, #000 55%, transparent); mask-image: linear-gradient(to top, #000 55%, transparent); }}
.hero .tr {{ stroke-dasharray: 2600; stroke-dashoffset: 2600; animation: trace 3.2s cubic-bezier(.3,.7,.2,1) forwards; }}
.hero .moy {{ animation-delay: 1.6s; filter: drop-shadow(0 0 6px rgba(255,255,255,.6)); }}
.hero-txt {{ position:relative; padding:46px 64px 200px; animation: monte .9s ease both; }}
.kicker {{ display:inline-flex; align-items:center; gap:10px; font-size:.78rem; letter-spacing:.18em; text-transform:uppercase;
           color:{VERT}; border:1px solid rgba(0,230,118,.35); background:rgba(0,230,118,.06); padding:6px 14px; border-radius:999px; }}
.kicker::before {{ content:""; width:7px; height:7px; border-radius:50%; background:{VERT}; box-shadow:0 0 12px {VERT}; animation: lueur 2s infinite; }}
.titre {{ font-family:'Inter',sans-serif; font-weight:800; color:{TEXTE}; font-size:clamp(2.6rem, 4.6vw, 4.2rem);
          line-height:1.0; letter-spacing:-.045em; margin:26px 0 18px; }}
.titre span {{ font-family:'Instrument Serif', Georgia, serif; font-style:italic; font-weight:400; letter-spacing:-.02em;
              background: linear-gradient(90deg, {VERT}, #7CFFC4 55%, {BLEU}); -webkit-background-clip:text; background-clip:text; color:transparent; padding-right:.08em; }}
@keyframes pousse {{ from {{ transform: scaleX(0); }} to {{ transform: scaleX(1); }} }}
.hero .bar {{ transform-box: fill-box; transform-origin: left center; transform: scaleX(0); animation: pousse .6s ease-out forwards; }}
.hero::before {{ content:''; position:absolute; inset:0; pointer-events:none;
   background-image: linear-gradient(rgba(255,255,255,.03) 1px, transparent 1px); background-size: 100% 44px; }}
.ticket {{ position:absolute; top:40px; right:34px; width:268px; padding:20px 22px; border-radius:18px;
   background: rgba(16,22,30,.62); border:1px solid rgba(255,255,255,.09); backdrop-filter: blur(14px); -webkit-backdrop-filter: blur(14px);
   box-shadow: 0 30px 80px rgba(0,0,0,.45); animation: monte 1s .5s ease both; font-family:'JetBrains Mono',monospace; }}
.ticket .h {{ display:flex; justify-content:space-between; color:{GRIS}; font-size:.72rem; letter-spacing:.12em; text-transform:uppercase; }}
.ticket .h i {{ font-style:normal; color:{VERT}; }}
.ticket .p {{ color:{TEXTE}; font-size:2.3rem; font-weight:800; letter-spacing:-.04em; margin:10px 0 2px; }}
.ticket .p small {{ font-size:.9rem; color:{GRIS}; font-weight:600; letter-spacing:0; }}
.ticket .l {{ display:flex; justify-content:space-between; border-top:1px solid rgba(255,255,255,.07); padding-top:10px; margin-top:10px; font-size:.82rem; color:{GRIS}; }}
.ticket .l b {{ color:{TEXTE}; font-weight:600; }} .ticket .l b.r {{ color:{ROUGE}; }} .ticket .l b.v {{ color:{VERT}; }}
.hero-txt {{ padding-right: 330px !important; }}
@media (max-width: 1000px) {{ .ticket {{ display:none; }} .hero-txt {{ padding-right: 24px !important; }} }}
.accroche {{ color:#AEB9C6; font-size:1.12rem; line-height:1.6; max-width:560px; }}
.chiffres {{ display:grid; grid-template-columns:repeat(4, minmax(0,1fr)); margin-top:28px; border-top:1px solid {BORD}; border-bottom:1px solid {BORD};
             animation: monte .9s .25s ease both; }}
.chiffres div {{ padding:22px 0 22px 4px; }}
.chiffres div + div {{ border-left:1px solid {BORD}; padding-left:24px; }}
.chiffres b {{ display:block; font-family:'JetBrains Mono',monospace; font-size:1.9rem; color:{TEXTE}; letter-spacing:-.03em; }}
.chiffres span {{ color:{GRIS}; font-size:.88rem; }}
.credits {{ display:flex; justify-content:space-between; flex-wrap:wrap; gap:16px; margin-top:30px; color:{GRIS}; font-size:.9rem;
            animation: monte .9s .4s ease both; }}
.credits b {{ color:{TEXTE}; font-weight:600; }}
div[data-testid="stButton"] button[kind="primary"], button[data-testid="stBaseButton-primary"] {{
    background: {VERT} !important; color:#04130B !important; border:none !important; border-radius:999px !important;
    padding: 16px 26px !important; white-space: nowrap; font-weight:800 !important; font-size:1.05rem !important; letter-spacing:.01em;
    box-shadow: 0 10px 40px rgba(0,230,118,.35), 0 0 0 1px rgba(0,230,118,.5) inset; transition: transform .15s ease, box-shadow .15s ease; }}
div[data-testid="stButton"] button[kind="primary"]:hover, button[data-testid="stBaseButton-primary"]:hover {{
    transform: translateY(-2px); box-shadow: 0 16px 50px rgba(0,230,118,.5); }}
div[data-testid="stButton"] button[kind="primary"] p {{ font-weight:800 !important; font-size:1.05rem !important; }}
@media (max-width: 700px) {{
  .hero-txt {{ padding:36px 24px 220px; }}
  .chiffres {{ grid-template-columns:repeat(2, minmax(0,1fr)); }}
  .chiffres div:nth-child(3) {{ border-left:none; padding-left:4px; }}
}}
</style>
<div class="acc-top"><b>MONTE<i>·</i>CARLO LAB</b><span>ENSA Agadir · Finance et Ingénierie Décisionnelle</span></div>
<div class="hero">
  {svg_trajectoires()}
  <div class="ticket">
    <div class="h"><span>AAPL · Call · K 350</span><i>● live</i></div>
    <div class="p">22.65<small> ± 0.21 $</small></div>
    <div class="l"><span>Black-Scholes</span><b class="r">22.72 $</b></div>
    <div class="l"><span>Marché (Yahoo)</span><b>22.83 $</b></div>
    <div class="l"><span>Simulations</span><b>100 000</b></div>
    <div class="l"><span>BS dans l'IC 95 %</span><b class="v">oui</b></div>
  </div>
  <div class="hero-txt">
    <div class="kicker">Simulation stochastique</div>
    <div class="titre">Le prix d'une option,<br><span>par le hasard.</span></div>
    <div class="accroche">Un million de futurs possibles pour une action, simulés en une seconde.
    Leur moyenne donne le prix de l'option, son intervalle de confiance et la preuve
    qu'il rejoint la formule de Black-Scholes.</div>
  </div>
</div>
""", unsafe_allow_html=True)
    st.write("")
    c1, c2, c3 = st.columns([1, 1.25, 1])
    with c2:
        if st.button("Entrer dans l'application  →", type="primary", width="stretch"):
            st.session_state.entree = True
            st.rerun()
    st.markdown("""<div class="chiffres">
  <div><b>10⁶</b><span>trajectoires simulées</span></div>
  <div><b>2</b><span>actions : Apple et Attijariwafa</span></div>
  <div><b>× 3 000</b><span>gain de variance (option asiatique)</span></div>
  <div><b>5</b><span>analyses interactives</span></div>
</div>
<div class="credits">
  <span>Réalisé par <b>Rihab MOUNSIF</b></span>
  <span>Encadré par <b>Pr. B. EL ASRI</b></span>
  <span>Année universitaire <b>2026 – 2027</b></span>
</div>""", unsafe_allow_html=True)


if "entree" not in st.session_state:
    st.session_state.entree = False
if not st.session_state.entree:
    page_accueil()
    st.stop()

# =====================================================================
# MISE EN PAGE : réglages à gauche, résultat à droite
# =====================================================================
nav = st.empty()
gauche, droite = st.columns([1, 2.1], gap="large")

with gauche:
    with st.container(border=True):
        action = st.selectbox("Action", list(ACTIONS), label_visibility="collapsed")
        P = ACTIONS[action]
        dev, code = P["dev"], P["code"]
        type_option = st.radio("Type d'option", ["Call", "Put"], horizontal=True, label_visibility="collapsed")
        st.markdown('<p class="section">Contrat</p>', unsafe_allow_html=True)
        K = st.slider(f"Prix d'exercice K ({dev})", 50.0, 700.0, P["K"], 1.0, key=f"K_{code}")
        jours = st.slider("Maturité (jours)", 1, 730, P["jours"], key=f"j_{code}")
        st.markdown('<p class="section">Marché</p>', unsafe_allow_html=True)
        S0 = st.slider(f"Prix de l'action S₀ ({dev})", 50.0, 700.0, P["S0"], 0.01, key=f"S_{code}")
        sig_pct = st.slider("Volatilité σ (%)", 1.0, 100.0, P["sig"], 0.01, key=f"s_{code}")
        r_pct = st.slider("Taux sans risque r (%)", 0.0, 15.0, P["r"], 0.01, key=f"r_{code}")
        q_pct = st.slider("Dividende q (%)", 0.0, 10.0, P["q"], 0.01, key=f"q_{code}")
        st.markdown('<p class="section">Simulation</p>', unsafe_allow_html=True)
        N = st.select_slider("Nombre de simulations N", [1_000, 10_000, 100_000, 1_000_000], value=100_000,
                             format_func=lambda v: f"{v:,}".replace(",", " "))
        st.markdown(f'<p class="note">Valeurs de départ : {P["note"]}</p>', unsafe_allow_html=True)

sigma, r, q, T = sig_pct / 100, r_pct / 100, q_pct / 100, jours / 365
disc = np.exp(-r * T)


def gain(S):
    return np.maximum(S - K, 0) if type_option == "Call" else np.maximum(K - S, 0)


def S_final(z):
    return S0 * np.exp((r - q - 0.5 * sigma**2) * T + sigma * np.sqrt(T) * z)


# Monte-Carlo
rng = np.random.default_rng(42)
Z = rng.standard_normal(N)
ST = S_final(Z)
gains = gain(ST)
X = disc * gains
prix_mc = X.mean()
demi_ic = 1.96 * X.std(ddof=1) / np.sqrt(N)

# Black-Scholes avec dividendes
d1 = (np.log(S0 / K) + (r - q + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
d2 = d1 - sigma * np.sqrt(T)
if type_option == "Call":
    prix_bs = S0 * np.exp(-q * T) * norm.cdf(d1) - K * disc * norm.cdf(d2)
    p_ex = norm.cdf(d2)
else:
    prix_bs = K * disc * norm.cdf(-d2) - S0 * np.exp(-q * T) * norm.cdf(-d1)
    p_ex = norm.cdf(-d2)
dans_ic = abs(prix_mc - prix_bs) <= demi_ic

# Barre du haut
nav.markdown(f"""<div class="nav">
  <div><div class="brand">MONTE<i>·</i>CARLO LAB</div><div class="sous-titre">Pricing d'options européennes par simulation</div></div>
  <div class="chips"><span class="chip"><span class="live"></span>{code} <b>{S0:.2f} {dev}</b></span>
  <span class="chip">{type_option} · K <b>{K:.0f}</b></span><span class="chip">σ <b>{sig_pct:.2f} %</b></span>
  <span class="chip">T <b>{jours} j</b></span><span class="chip">N <b>{N:,}</b></span></div>
</div>""".replace(",", " "), unsafe_allow_html=True)

# Résultat principal
with droite:
    lo, hi = min(prix_mc - demi_ic, prix_bs), max(prix_mc + demi_ic, prix_bs)
    marge = (hi - lo) * 0.7 + 1e-9
    a, b = lo - marge, hi + marge
    pos = lambda v: f"{(v - a) / (b - a) * 100:.2f}%"
    st.markdown(f"""
<div class="label">Prix Monte-Carlo du {type_option.lower()}</div>
<div class="prix">{prix_mc:.2f}<small>± {demi_ic:.3f} {dev}</small></div>
<div class="icbar"><div class="axe"></div>
  <div class="ic" style="left:{pos(prix_mc - demi_ic)}; width:calc({pos(prix_mc + demi_ic)} - {pos(prix_mc - demi_ic)})"></div>
  <div class="bs" style="left:{pos(prix_bs)}"></div>
  <div class="t" style="left:{pos(prix_mc - demi_ic)}">{prix_mc - demi_ic:.2f}</div>
  <div class="t" style="left:{pos(prix_mc + demi_ic)}">{prix_mc + demi_ic:.2f}</div>
</div>
<div class="note">Barre verte : intervalle de confiance à 95 %. Trait rouge : prix exact de Black-Scholes.</div>
<div class="stats">
  <div><span>Black-Scholes</span><b class="rouge">{prix_bs:.3f} {dev}</b></div>
  <div><span>Écart MC − BS</span><b class="{'vert' if dans_ic else 'rouge'}">{prix_mc - prix_bs:+.3f} {dev}</b></div>
  <div><span>Probabilité d'exercice</span><b>{np.mean(gains > 0):.1%}</b> <span>théorie {p_ex:.1%}</span></div>
</div>""", unsafe_allow_html=True)

    if code == "AAPL" and abs(S0 - 352.27) < 1e-9 and K == 350 and jours == 100:
        marche = ("<b>Marché réel (Yahoo, 9 déc. 2026) : 22,83 $</b>, fourchette 22,45 – 23,20. "
                  "Le petit écart avec Monte-Carlo vient surtout de la volatilité utilisée : ici, la volatilité historique."
                  if type_option == "Call" else
                  "<b>Marché réel (Yahoo, 9 déc. 2026) : 16,48 $</b>, fourchette 16,25 – 16,70.")
        st.markdown(f'<div class="marche">{marche}</div>', unsafe_allow_html=True)
    elif code == "ATW":
        st.markdown('<div class="marche"><b>Pas de marché d\'options à la Bourse de Casablanca.</b> Aucun prix ne peut être lu : '
                    'la simulation est le seul moyen d\'obtenir un prix (théorique). Volatilité deux fois plus faible qu\'Apple, '
                    'donc option moins chère : environ 2,9 % du cours contre 6,4 % pour Apple.</div>', unsafe_allow_html=True)

    # Graphique de convergence sous le prix
    n = np.arange(1, N + 1)
    moy = np.cumsum(X) / n
    demi = 1.96 * np.sqrt(np.maximum(np.cumsum(X**2) / n - moy**2, 0) / n)
    idx = np.unique(np.logspace(1, np.log10(N), 300).astype(int)) - 1
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=n[idx], y=moy[idx] + demi[idx], line=dict(width=0), showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=n[idx], y=moy[idx] - demi[idx], fill="tonexty", line=dict(width=0),
                             fillcolor="rgba(0,230,118,0.10)", name="IC 95 %", hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=n[idx], y=moy[idx], name="Monte-Carlo", line=dict(width=2.2, color=VERT)))
    fig.add_hline(y=prix_bs, line_dash="dot", line_color=ROUGE, line_width=2,
                  annotation_text=f"Black-Scholes {prix_bs:.2f}", annotation_font_color=ROUGE)
    fig.update_xaxes(type="log", title="Nombre de simulations (échelle log)")
    fig.update_yaxes(title=f"Prix ({dev})")
    st.plotly_chart(style(fig, 330), width="stretch", config=CONFIG)

# =====================================================================
# ONGLETS D'ANALYSE
# =====================================================================
st.write("")
t1, t2, t3, t5, t6, t7, t4 = st.tabs(["Distribution et trajectoires", "Réduction de variance", "Option asiatique", "Sensibilités", "Lois de probabilité", "Mouvement brownien", "Méthode"])

with t1:
    g1, g2 = st.columns(2, gap="large")
    with g1:
        fig2 = go.Figure()
        S_aff = ST[:100_000]
        dedans = S_aff > K if type_option == "Call" else S_aff < K
        fig2.add_trace(go.Histogram(x=S_aff[~dedans], nbinsx=70, marker_color="#2A3646", name="Non exercée"))
        fig2.add_trace(go.Histogram(x=S_aff[dedans], nbinsx=70, marker_color=VERT, name="Exercée"))
        fig2.update_layout(barmode="overlay", bargap=0.04, title=dict(text="Prix final de l'action S_T", font=dict(color=TEXTE, size=16)))
        fig2.update_layout(legend=dict(x=1, xanchor="right", y=1.12))
        fig2.add_vline(x=K, line_color=ROUGE, line_width=2, annotation_text=f"K = {K:.0f}", annotation_font_color=ROUGE)
        fig2.update_xaxes(title=f"S_T ({dev})")
        st.plotly_chart(style(fig2, 380).update_layout(legend=dict(x=1, xanchor="right", y=1.12)), width="stretch", config=CONFIG)
    with g2:
        n_pas = max(jours, 2)
        dt = T / n_pas
        Zp = rng.standard_normal((40, n_pas))
        chemins = np.hstack([np.full((40, 1), S0), S0 * np.exp(np.cumsum((r - q - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * Zp, axis=1))])
        fig3 = go.Figure()
        for i in range(40):
            ok = gain(chemins[i, -1]) > 0
            fig3.add_trace(go.Scatter(y=chemins[i], mode="lines", showlegend=False, hoverinfo="skip",
                                      line=dict(width=1.1, color=VERT if ok else "#3A4757")))
        fig3.add_hline(y=K, line_dash="dot", line_color=ROUGE, line_width=2, annotation_text="K", annotation_font_color=ROUGE)
        fig3.update_layout(title=dict(text="Trajectoires risque-neutres", font=dict(color=TEXTE, size=16)))
        fig3.update_xaxes(title="Jours")
        fig3.update_yaxes(title=f"Prix ({dev})")
        st.plotly_chart(style(fig3, 380), width="stretch", config=CONFIG)
    st.markdown('<p class="note">En vert : scénarios où l\'option est exercée à l\'échéance.</p>', unsafe_allow_html=True)

with t2:
    v_brut = X.var(ddof=1)
    Zh = Z[: N // 2]
    Xa = 0.5 * disc * (gain(S_final(Zh)) + gain(S_final(-Zh)))
    v_anti = 2 * Xa.var(ddof=1)
    Y = disc * ST
    c = np.cov(X, Y)[0, 1] / Y.var(ddof=1)
    Xc = X - c * (Y - S0 * np.exp(-q * T))
    v_ctrl = Xc.var(ddof=1)
    noms = ["Monte-Carlo brut", "Antithétiques", "Variable de contrôle"]
    prix = [prix_mc, Xa.mean(), Xc.mean()]
    demis = [1.96 * np.sqrt(v / N) for v in (v_brut, v_anti, v_ctrl)]
    gv = [1, v_brut / v_anti, v_brut / v_ctrl]
    st.markdown('<div class="cartes">' + "".join(
        f'<div class="carte{" accent" if i == int(np.argmax(gv)) else ""}"><span>{nm}</span><b>{p:.3f} {dev}</b>'
        f'<em>± {d:.3f} · gain × {g:.1f}</em></div>' for i, (nm, p, d, g) in enumerate(zip(noms, prix, demis, gv))) + '</div>',
        unsafe_allow_html=True)
    fig4 = go.Figure()
    fig4.add_trace(go.Scatter(x=prix, y=noms, mode="markers", marker=dict(size=14, color=VERT),
                              error_x=dict(type="data", array=demis, color=VERT, thickness=4, width=0), showlegend=False))
    fig4.add_vline(x=prix_bs, line_dash="dot", line_color=ROUGE, line_width=2, annotation_text="Black-Scholes", annotation_font_color=ROUGE)
    fig4.update_xaxes(title=f"Prix ({dev}) et intervalle de confiance à 95 %")
    st.plotly_chart(style(fig4, 300), width="stretch", config=CONFIG)
    st.markdown('<p class="note">Même nombre de simulations, intervalle plus court. Essayez K = 250 : le gain de la variable de contrôle dépasse × 1 000.</p>',
                unsafe_allow_html=True)

with t3:
    M = min(N, 50_000)
    n_j = max(round(T * 252), 2)
    dt_a = T / n_j
    Za = np.random.default_rng(7).standard_normal((M, n_j))
    S_ch = S0 * np.exp(np.cumsum((r - q - 0.5 * sigma**2) * dt_a + sigma * np.sqrt(dt_a) * Za, axis=1))
    A = disc * gain(S_ch.mean(axis=1))
    G = disc * gain(np.exp(np.log(S_ch).mean(axis=1)))
    mu_G = np.log(S0) + (r - q - 0.5 * sigma**2) * dt_a * (n_j + 1) / 2
    s_G = sigma * np.sqrt(dt_a * (n_j + 1) * (2 * n_j + 1) / (6 * n_j))
    e1 = (mu_G - np.log(K) + s_G**2) / s_G
    e2 = e1 - s_G
    geo = disc * (np.exp(mu_G + s_G**2 / 2) * norm.cdf(e1) - K * norm.cdf(e2)) if type_option == "Call" \
        else disc * (K * norm.cdf(-e2) - np.exp(mu_G + s_G**2 / 2) * norm.cdf(-e1))
    cg = np.cov(A, G)[0, 1] / G.var(ddof=1)
    Ac = A - cg * (G - geo)
    st.markdown('<p class="note">Le gain dépend de la moyenne des cours quotidiens jusqu\'à l\'échéance : '
                'il n\'existe pas de formule exacte, seule la simulation donne le prix.</p>', unsafe_allow_html=True)
    st.markdown(f"""<div class="cartes">
<div class="carte"><span>Monte-Carlo brut</span><b>{A.mean():.3f} {dev}</b><em>± {1.96 * A.std(ddof=1) / np.sqrt(M):.3f}</em></div>
<div class="carte accent"><span>Avec variable de contrôle</span><b>{Ac.mean():.3f} {dev}</b><em>± {1.96 * Ac.std(ddof=1) / np.sqrt(M):.4f}</em></div>
<div class="carte"><span>Gain de variance</span><b>× {A.var(ddof=1) / Ac.var(ddof=1):.0f}</b><em>contrôle : asiatique géométrique</em></div>
<div class="carte"><span>Option européenne</span><b>{prix_bs:.3f} {dev}</b><em>Black-Scholes</em></div>
</div>""".replace("×  ", "× "), unsafe_allow_html=True)
    jours_axe = np.arange(n_j + 1)
    fig5 = go.Figure()
    fig5.add_trace(go.Scatter(x=jours_axe, y=np.concatenate([[S0], S_ch[0]]), name="Cours simulé", line=dict(color="#5B6B7E", width=1.6)))
    fig5.add_trace(go.Scatter(x=jours_axe, y=np.concatenate([[S0], np.cumsum(S_ch[0]) / np.arange(1, n_j + 1)]),
                              name="Moyenne des cours", line=dict(color=VERT, width=3)))
    fig5.add_hline(y=K, line_dash="dot", line_color=ROUGE, line_width=2, annotation_text="K", annotation_font_color=ROUGE)
    fig5.update_xaxes(title="Jours de bourse")
    fig5.update_yaxes(title=f"Prix ({dev})")
    st.plotly_chart(style(fig5, 340), width="stretch", config=CONFIG)

with t5:
    # ---------- 1. Prix en fonction de la volatilité ----------
    M = min(N, 100_000)
    Zs = Z[:M]
    sig_grille = np.linspace(0.05, 0.60, 12)

    def prix_bs_sigma(sg):
        a1 = (np.log(S0 / K) + (r - q + 0.5 * sg**2) * T) / (sg * np.sqrt(T))
        a2 = a1 - sg * np.sqrt(T)
        if type_option == "Call":
            return S0 * np.exp(-q * T) * norm.cdf(a1) - K * disc * norm.cdf(a2)
        return K * disc * norm.cdf(-a2) - S0 * np.exp(-q * T) * norm.cdf(-a1)

    def prix_mc_sigma(sg):
        STs = S0 * np.exp((r - q - 0.5 * sg**2) * T + sg * np.sqrt(T) * Zs)
        return (disc * gain(STs)).mean()

    sig_fin = np.linspace(0.02, 0.62, 120)
    fig6 = go.Figure()
    fig6.add_trace(go.Scatter(x=sig_fin * 100, y=[prix_bs_sigma(v) for v in sig_fin], name="Black-Scholes",
                              line=dict(color=ROUGE, width=2, dash="dot")))
    fig6.add_trace(go.Scatter(x=sig_grille * 100, y=[prix_mc_sigma(v) for v in sig_grille], name="Monte-Carlo",
                              mode="markers", marker=dict(size=10, color=VERT)))
    fig6.add_trace(go.Scatter(x=[sig_pct], y=[prix_mc], name="Paramètres actuels", mode="markers",
                              marker=dict(size=16, color=TEXTE, symbol="diamond")))
    fig6.update_layout(title=dict(text="Prix de l'option en fonction de la volatilité", font=dict(color=TEXTE, size=16)))
    fig6.update_xaxes(title="Volatilité σ (%)")
    fig6.update_yaxes(title=f"Prix ({dev})")
    st.plotly_chart(style(fig6, 360).update_layout(legend=dict(x=1, xanchor="right", y=1.12)), width="stretch", config=CONFIG)
    st.markdown('<p class="note">Plus l\'action est volatile, plus l\'option a de chances de finir loin dans la monnaie, '
                'donc plus elle coûte cher. C\'est pourquoi le call sur Attijariwafa (σ = 13,66 %) est moins cher que celui sur Apple (σ = 26,92 %).</p>',
                unsafe_allow_html=True)

    # ---------- 2. Parité call-put ----------
    call_mc = (disc * np.maximum(ST - K, 0)).mean()
    put_mc = (disc * np.maximum(K - ST, 0)).mean()
    parite = S0 * np.exp(-q * T) - K * disc
    D = disc * (ST - K)                      # C - P scénario par scénario
    ic_par = 1.96 * D.std(ddof=1) / np.sqrt(N)

    st.markdown(f"""<div class="cartes">
<div class="carte"><span>Parité : C − P (Monte-Carlo)</span><b>{call_mc - put_mc:.2f} <small style="font-size:.5em;color:#7D8A9A">± {ic_par:.2f}</small></b><em>théorie S₀e^(−qT) − Ke^(−rT) = {parite:.3f} ({"dans" if abs(call_mc - put_mc - parite) <= ic_par else "hors de"} l'IC)</em></div>
</div>""", unsafe_allow_html=True)
    st.markdown('<p class="note">Parité call-put : sans arbitrage, C − P = S₀e^(−qT) − Ke^(−rT). '
                'Avec les mêmes tirages, la différence simulée doit retrouver cette valeur : c\'est un test de cohérence des prix simulés.</p>',
                unsafe_allow_html=True)

with t6:
    st.markdown('<p class="note">On simule une loi à partir de nombres uniformes, puis on compare les fréquences simulées à la théorie.</p>', unsafe_allow_html=True)
    l1, l2 = st.columns([1, 1], gap="large")
    with l1:
        loi = st.selectbox("Loi", ["Binomiale B(20 ; 0,4)", "Poisson P(5)", "Géométrique G(0,25)", "Log-normale (μ = 0,05 ; σ = 0,20)"])
    with l2:
        n_loi = st.select_slider("Nombre de tirages N", options=[100, 1_000, 10_000, 100_000], value=10_000)
    gl = np.random.default_rng(42)
    U = gl.random(n_loi)
    if loi.startswith("Binomiale"):
        n_b, p_b = 20, 0.4
        Xl = (gl.random((n_loi, n_b)) <= p_b).sum(axis=1)
        k = np.arange(0, n_b + 1)
        from scipy.stats import binom
        pk = binom.pmf(k, n_b, p_b); m_th, v_th = n_b * p_b, n_b * p_b * (1 - p_b)
        methode = "Somme de 20 Bernoulli : on compte les U ≤ 0,4."
    elif loi.startswith("Poisson"):
        lam = 5.0
        k = np.arange(0, 21)
        from scipy.stats import poisson
        pk = poisson.pmf(k, lam)
        Xl = np.searchsorted(np.cumsum(pk), U)
        m_th, v_th = lam, lam
        methode = "Inversion discrète : on cumule P(0), P(1), … jusqu'à dépasser U."
    elif loi.startswith("Géométrique"):
        p_g = 0.25
        Xl = np.ceil(np.log(U) / np.log(1 - p_g)).astype(int)
        k = np.arange(1, 26)
        pk = (1 - p_g) ** (k - 1) * p_g; m_th, v_th = 1 / p_g, (1 - p_g) / p_g**2
        methode = "Inversion : X = ⌈ln U / ln(1 − p)⌉, un seul U par tirage."
    else:
        mu_l, s_l = 0.05, 0.20
        Xl = np.exp(mu_l + s_l * gl.standard_normal(n_loi))
        m_th, v_th = np.exp(mu_l + s_l**2 / 2), (np.exp(s_l**2) - 1) * np.exp(2 * mu_l + s_l**2)
        methode = "Invariance : X = exp(μ + σZ), avec Z normale (Box-Muller)."
    st.markdown('<div class="cartes">'
                f'<div class="carte"><span>Moyenne simulée</span><b>{Xl.mean():.4f}</b><em>théorie : {m_th:.4f}</em></div>'
                f'<div class="carte"><span>Variance simulée</span><b>{Xl.var():.4f}</b><em>théorie : {v_th:.4f}</em></div>'
                f'<div class="carte accent"><span>Méthode</span><em style="font-size:.95rem;color:{TEXTE}">{methode}</em></div>'
                '</div>', unsafe_allow_html=True)
    fig_l = go.Figure()
    if loi.startswith("Log"):
        fig_l.add_trace(go.Histogram(x=Xl, histnorm="probability density", nbinsx=60, marker_color="#2A3646", name="Simulation"))
        xs = np.linspace(Xl.min(), Xl.max(), 300)
        dens = np.exp(-(np.log(xs) - mu_l) ** 2 / (2 * s_l**2)) / (xs * s_l * np.sqrt(2 * np.pi))
        fig_l.add_trace(go.Scatter(x=xs, y=dens, mode="lines", line=dict(color=VERT, width=3), name="Densité théorique"))
        fig_l.update_xaxes(title="x")
    else:
        freq = np.array([(Xl == kk).mean() for kk in k])
        fig_l.add_trace(go.Bar(x=k, y=freq, marker_color="#2A3646", name="Fréquence simulée"))
        fig_l.add_trace(go.Scatter(x=k, y=pk, mode="markers", marker=dict(color=VERT, size=10), name="Probabilité théorique"))
        fig_l.update_xaxes(title="k")
    fig_l.update_layout(title=dict(text=loi, font=dict(color=TEXTE, size=16)), bargap=0.15)
    st.plotly_chart(style(fig_l, 380).update_layout(legend=dict(x=1, xanchor="right", y=1.12)), width="stretch", config=CONFIG)
    st.markdown('<p class="note">Augmentez N : les barres collent de plus en plus aux points verts (loi des grands nombres).</p>', unsafe_allow_html=True)

with t7:
    b1, b2 = st.columns(2, gap="large")
    with b1:
        n_traj = st.slider("Nombre de trajectoires", 5, 50, 15)
    with b2:
        s_obs = st.slider("Date d'observation s (pour la prévision)", 0.1, 0.9, 0.5, 0.1)
    gb = np.random.default_rng(42)
    n_pb = 500
    tb = np.linspace(0, 1, n_pb + 1)
    dB = np.sqrt(1 / n_pb) * gb.standard_normal((5_000, n_pb))
    Bb = np.hstack([np.zeros((5_000, 1)), np.cumsum(dB, axis=1)])
    var_t = Bb.var(axis=0)
    k_s = int(round(s_obs * n_pb))
    suites = Bb[0, k_s] + np.hstack([np.zeros((300, 1)), np.cumsum(np.sqrt(1 / n_pb) * gb.standard_normal((300, n_pb - k_s)), axis=1)])
    st.markdown('<div class="cartes">'
                f'<div class="carte"><span>Variance de B(1), 5 000 trajectoires</span><b>{var_t[-1]:.3f}</b><em>théorie : 1</em></div>'
                f'<div class="carte"><span>Valeur observée B(s)</span><b>{Bb[0, k_s]:.3f}</b><em>s = {s_obs:.1f}</em></div>'
                f'<div class="carte accent"><span>Moyenne des 300 suites en t = 1</span><b>{suites[:, -1].mean():.3f}</b><em>E[B(1) | B(s)] = B(s)</em></div>'
                '</div>', unsafe_allow_html=True)
    c1b, c2b = st.columns(2, gap="large")
    with c1b:
        fig_b = go.Figure()
        for i in range(n_traj):
            fig_b.add_trace(go.Scatter(x=tb, y=Bb[i], mode="lines", showlegend=False, hoverinfo="skip", line=dict(width=1.1, color="#3A4757")))
        fig_b.add_trace(go.Scatter(x=tb, y=1.96 * np.sqrt(tb), mode="lines", line=dict(color=VERT, dash="dot", width=2), name="± 1,96 √t", showlegend=False))
        fig_b.add_trace(go.Scatter(x=tb, y=-1.96 * np.sqrt(tb), mode="lines", line=dict(color=VERT, dash="dot", width=2), showlegend=False))
        fig_b.update_layout(title=dict(text="Trajectoires du mouvement brownien", font=dict(color=TEXTE, size=16)))
        fig_b.update_xaxes(title="t")
        st.plotly_chart(style(fig_b, 380), width="stretch", config=CONFIG)
    with c2b:
        fig_e = go.Figure()
        ts = tb[k_s:]
        for i in range(60):
            fig_e.add_trace(go.Scatter(x=ts, y=suites[i], mode="lines", showlegend=False, hoverinfo="skip", line=dict(width=0.8, color="#2A3646")))
        fig_e.add_trace(go.Scatter(x=tb[:k_s + 1], y=Bb[0, :k_s + 1], mode="lines", line=dict(color=TEXTE, width=2.5), name="Trajectoire observée"))
        fig_e.add_trace(go.Scatter(x=ts, y=suites.mean(axis=0), mode="lines", line=dict(color=VERT, width=3), name="Moyenne des suites"))
        fig_e.update_layout(title=dict(text="Meilleure prévision : E[B(t) | B(s)] = B(s)", font=dict(color=TEXTE, size=16)))
        fig_e.update_xaxes(title="t")
        st.plotly_chart(style(fig_e, 400).update_layout(legend=dict(x=0, y=-0.18, orientation="h")), width="stretch", config=CONFIG)
    st.markdown('<p class="note">À gauche : les trajectoires s\'écartent de plus en plus, car la variance de B(t) vaut t (pointillés verts : ± 1,96 √t, où se trouvent 95 % des valeurs). '
                'À droite : après la date s, la moyenne des suites possibles reste égale à la valeur observée B(s).</p>', unsafe_allow_html=True)

with t4:
    m1, m2 = st.columns(2, gap="large")
    with m1:
        st.markdown(r"""
**1. Simuler le prix final** sous la probabilité risque-neutre :

$$S_T = S_0 \exp\Big(\big(r - q - \tfrac{\sigma^2}{2}\big)T + \sigma\sqrt{T}\,Z\Big),\quad Z \sim \mathcal{N}(0,1)$$

**2. Calculer le gain actualisé** : $e^{-rT}(S_T-K)^+$ pour un call, $e^{-rT}(K-S_T)^+$ pour un put.
""")
    with m2:
        st.markdown(r"""
**3. Faire la moyenne** des $N$ gains. L'intervalle de confiance à 95 % vaut

$$\hat C_N \pm 1{,}96\,\frac{s_N}{\sqrt N}$$

**4. Comparer** au prix exact de Black-Scholes, puis au prix du marché.
""")

st.write("")
if st.button("← Retour à la page d'accueil"):
    st.session_state.entree = False
    st.rerun()
