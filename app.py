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
@import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;600;800&family=Inter:wght@400;500;600;800&display=swap');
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
                  "Avec σ = 27,07 % (volatilité implicite), Monte-Carlo retrouve ce prix."
                  if type_option == "Call" else
                  "<b>Marché réel (Yahoo, 9 déc. 2026) : 16,48 $</b>, fourchette 16,25 – 16,70. Volatilité implicite : 26,50 %.")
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
t1, t2, t3, t5, t4 = st.tabs(["Distribution et trajectoires", "Réduction de variance", "Option asiatique", "Sensibilités", "Méthode"])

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

    # ---------- 2. Les grecques (méthode trajectorielle) ----------
    exerce = gains > 0
    signe = 1 if type_option == "Call" else -1
    delta_mc = (signe * disc * exerce * ST / S0).mean()
    vega_mc = (signe * disc * exerce * ST * (np.log(ST / S0) - (r - q + 0.5 * sigma**2) * T) / sigma).mean()
    delta_bs = np.exp(-q * T) * (norm.cdf(d1) if type_option == "Call" else norm.cdf(d1) - 1)
    vega_bs = S0 * np.exp(-q * T) * norm.pdf(d1) * np.sqrt(T)

    # ---------- 3. Parité call-put ----------
    call_mc = (disc * np.maximum(ST - K, 0)).mean()
    put_mc = (disc * np.maximum(K - ST, 0)).mean()
    parite = S0 * np.exp(-q * T) - K * disc
    D = disc * (ST - K)                      # C - P scénario par scénario
    ic_par = 1.96 * D.std(ddof=1) / np.sqrt(N)

    st.markdown(f"""<div class="cartes">
<div class="carte"><span>Delta Δ = ∂prix / ∂S₀</span><b>{delta_mc:.4f}</b><em>Black-Scholes : {delta_bs:.4f}</em></div>
<div class="carte"><span>Vega = ∂prix / ∂σ</span><b>{vega_mc:.2f}</b><em>Black-Scholes : {vega_bs:.2f}</em></div>
<div class="carte"><span>Parité : C − P (Monte-Carlo)</span><b>{call_mc - put_mc:.2f} <small style="font-size:.5em;color:#7D8A9A">± {ic_par:.2f}</small></b><em>théorie S₀e^(−qT) − Ke^(−rT) = {parite:.3f} ({"dans" if abs(call_mc - put_mc - parite) <= ic_par else "hors de"} l'IC)</em></div>
</div>""", unsafe_allow_html=True)
    st.markdown(f'<p class="note">Delta : si S₀ monte de 1 {dev}, le prix de l\'option varie d\'environ {delta_bs:.2f} {dev}. '
                f'Vega : si σ monte d\'un point (1 %), le prix varie d\'environ {vega_bs / 100:.2f} {dev}. '
                'Les grecques Monte-Carlo sont calculées par la méthode trajectorielle, en dérivant le gain de chaque scénario.</p>',
                unsafe_allow_html=True)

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
    st.markdown('<p class="note">Projet « La méthode de Monte-Carlo » : chapitres 9 (pricing) et 10 (réduction de variance) du rapport.</p>',
                unsafe_allow_html=True)
