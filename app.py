import streamlit as st
import pandas as pd
import numpy as np
import os
import pickle
import subprocess
import sys
from pathlib import Path

# ══════════════════════════════════════════════════════════════════════════════
# AUTO-SETUP FOR STREAMLIT CLOUD
# Runs once on cold start — downloads data & trains model automatically
# ══════════════════════════════════════════════════════════════════════════════
DATA_PATH  = Path("data/ml-100k")
MODEL_PATH = Path("model/hybrid_model.pkl")

def run_setup():
    """Download data and train model if not present (for Streamlit Cloud)."""
    setup_done = True

    if not (DATA_PATH / "u.data").exists():
        setup_done = False
        with st.spinner("⬇️  First-time setup: Downloading MovieLens 100K dataset (~5 MB)..."):
            result = subprocess.run(
                [sys.executable, "download_data.py"],
                capture_output=True, text=True
            )
            if result.returncode != 0:
                st.error(f"Download failed:\n{result.stderr}")
                st.stop()

    if not MODEL_PATH.exists():
        setup_done = False
        with st.spinner("🧠  First-time setup: Training hybrid model (SVD + TF-IDF)... (~30 sec)"):
            result = subprocess.run(
                [sys.executable, "train.py"],
                capture_output=True, text=True
            )
            if result.returncode != 0:
                st.error(f"Training failed:\n{result.stderr}")
                st.stop()

    if not setup_done:
        st.success("✅ Setup complete! Reloading app...")
        st.rerun()

run_setup()

# ══════════════════════════════════════════════════════════════════════════════
# PAGE CONFIG
# ══════════════════════════════════════════════════════════════════════════════
st.set_page_config(
    page_title="CineHybrid Recommender",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main-header {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 50%, #0f3460 100%);
        padding: 2rem; border-radius: 12px; margin-bottom: 2rem;
        text-align: center; color: white;
    }
    .main-header h1 { font-size: 2.5rem; margin: 0; }
    .main-header p  { font-size: 1rem; opacity: 0.8; margin-top: 0.5rem; }
    .metric-card {
        background: #f8f9fa; border-radius: 10px;
        padding: 1rem; text-align: center; border-left: 4px solid #0f3460;
    }
    .rec-card {
        background: white; border-radius: 10px; padding: 1rem;
        border: 1px solid #e0e0e0; margin-bottom: 0.5rem;
        transition: box-shadow .2s;
    }
    .rec-card:hover { box-shadow: 0 4px 12px rgba(0,0,0,0.1); }
    .score-badge {
        display: inline-block; padding: 2px 10px;
        border-radius: 20px; font-size: 0.75rem; font-weight: bold;
    }
    .badge-hybrid { background:#e8f4f8; color:#0f3460; }
    .badge-cf     { background:#e8f8e8; color:#1a6b1a; }
    .badge-cb     { background:#f8f0e8; color:#8b4500; }
    .stButton>button { border-radius: 8px; font-weight: 600; }
    div[data-testid="stSidebarContent"] { background: #1a1a2e; }
    div[data-testid="stSidebarContent"] .stMarkdown p { color: #ccc; }
</style>
""", unsafe_allow_html=True)

# ── Data & Model Loaders ───────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        return None
    with open(MODEL_PATH, "rb") as f:
        return pickle.load(f)

@st.cache_data
def load_data():
    if not (DATA_PATH / "u.data").exists():
        return None, None, None
    cols   = ["user_id","movie_id","rating","timestamp"]
    ratings = pd.read_csv(DATA_PATH / "u.data", sep="\t", names=cols)
    mcols   = ["movie_id","title","release_date","video_date","url"] + [f"g{i}" for i in range(19)]
    movies  = pd.read_csv(DATA_PATH / "u.item", sep="|", names=mcols, encoding="latin-1")
    genre_names = ["unknown","Action","Adventure","Animation","Children's","Comedy",
                   "Crime","Documentary","Drama","Fantasy","Film-Noir","Horror",
                   "Musical","Mystery","Romance","Sci-Fi","Thriller","War","Western"]
    movies["genres"] = movies[[f"g{i}" for i in range(19)]].apply(
        lambda r: "|".join([genre_names[i] for i, v in enumerate(r) if v == 1]), axis=1
    )
    movies["year"] = movies["title"].str.extract(r'\((\d{4})\)').fillna("")
    return ratings, movies, genre_names

def get_recommendations(model, user_ratings: dict, movies_df, top_n=10):
    """Hybrid: weighted blend of CF (SVD) + Content-Based (cosine similarity)."""
    if model is None:
        return pd.DataFrame()

    cf_model  = model["cf_model"]
    cb_matrix = model["cb_matrix"]
    movie_ids = model["movie_ids"]
    cf_weight = model.get("cf_weight", 0.6)
    cb_weight = 1 - cf_weight

    rated_ids  = set(user_ratings.keys())
    candidate  = [mid for mid in movie_ids if mid not in rated_ids]
    mid_to_idx = {mid: i for i, mid in enumerate(movie_ids)}
    scores     = {}

    for cid in candidate:
        # CF score via SVD
        try:
            cf_score = cf_model.predict(9999, cid).est
        except Exception:
            cf_score = 3.0

        # CB score: avg similarity to user's highly-rated movies
        cb_score = 0.0
        if cid in mid_to_idx:
            cidx       = mid_to_idx[cid]
            sim_scores = []
            for rated_id, rating in user_ratings.items():
                if rated_id in mid_to_idx:
                    ridx = mid_to_idx[rated_id]
                    sim  = cb_matrix[cidx, ridx]
                    sim_scores.append(sim * (rating / 5.0))
            if sim_scores:
                cb_score = float(np.mean(sim_scores)) * 5.0

        hybrid = cf_weight * cf_score + cb_weight * cb_score
        scores[cid] = {"cf": round(cf_score, 2),
                       "cb": round(cb_score, 2),
                       "hybrid": round(hybrid, 2)}

    if not scores:
        return pd.DataFrame()

    result = (pd.DataFrame(scores).T
                .reset_index().rename(columns={"index": "movie_id"})
                .sort_values("hybrid", ascending=False)
                .head(top_n))
    result = result.merge(
        movies_df[["movie_id","title","genres","year"]], on="movie_id", how="left"
    )
    return result

# ── Load everything ────────────────────────────────────────────────────────────
model                          = load_model()
ratings_df, movies_df, genre_names = load_data()

# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🎬 CineHybrid")
    st.markdown("---")
    page = st.radio("Navigate",
        ["🏠 Home", "⭐ Rate & Recommend", "🔍 Search & Explore",
         "📊 Model Metrics", "🗺️ Similarity Maps"],
        label_visibility="collapsed"
    )
    st.markdown("---")
    if model:
        st.success("✅ Model loaded")
        trained_on = model.get("trained_on", "")
        if trained_on:
            st.caption(f"Trained: {trained_on[:10]}")
    else:
        st.warning("⚠️ Model not found.")
    if ratings_df is not None:
        st.info(f"📦 {len(ratings_df):,} ratings loaded")
    else:
        st.error("❌ Dataset missing.")

# ── Global Header ──────────────────────────────────────────────────────────────
st.markdown("""
<div class="main-header">
  <h1>🎬 CineHybrid Recommender</h1>
  <p>Hybrid AI · Collaborative Filtering + Content-Based · MovieLens 100K</p>
</div>
""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# PAGE: HOME
# ══════════════════════════════════════════════════════════════════════════════
if page == "🏠 Home":
    if ratings_df is not None:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("🎬 Movies",       f"{movies_df['movie_id'].nunique():,}")
        c2.metric("👥 Users",        f"{ratings_df['user_id'].nunique():,}")
        c3.metric("⭐ Ratings",      f"{len(ratings_df):,}")
        c4.metric("📊 Avg Rating",   f"{ratings_df['rating'].mean():.2f} / 5")

    st.markdown("### 🧠 How the Hybrid System Works")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("""
        #### 👥 Collaborative Filtering
        Uses **SVD matrix factorisation** to learn latent user/movie factors
        from the ratings matrix. Finds users with similar taste and recommends
        what they liked. Handles sparse data well.
        """)
    with col2:
        st.markdown("""
        #### 🎭 Content-Based Filtering
        Builds a **TF-IDF genre vector** for every movie and computes cosine
        similarity. Recommends movies whose genre profile closely matches
        the movies you rated highly.
        """)
    with col3:
        st.markdown("""
        #### 🔀 Hybrid Blending
        Combines both scores: **60% CF + 40% CB** by default. This solves the
        cold-start problem — if CF is uncertain, CB compensates using item
        features alone.
        """)

    st.markdown("### 🚀 Local Setup (if running on your machine)")
    st.code("""
# 1. Install dependencies
pip install -r requirements.txt

# 2. Download dataset
python download_data.py

# 3. Train the model
python train.py

# 4. Launch the app
streamlit run app.py
    """, language="bash")

    st.info("☁️ **Streamlit Cloud:** Data download and model training happen automatically on first load.")

# ══════════════════════════════════════════════════════════════════════════════
# PAGE: RATE & RECOMMEND
# ══════════════════════════════════════════════════════════════════════════════
elif page == "⭐ Rate & Recommend":
    st.markdown("## ⭐ Rate Movies & Get Recommendations")

    if movies_df is None:
        st.error("Dataset not found.")
        st.stop()

    if "user_ratings" not in st.session_state:
        st.session_state.user_ratings = {}

    col_left, col_right = st.columns([1, 1])

    with col_left:
        st.markdown("### 🎬 Rate Movies")
        genre_filter = st.multiselect(
            "Filter by genre", genre_names[1:], default=["Action","Drama","Comedy"]
        )
        if genre_filter:
            mask = movies_df["genres"].apply(
                lambda g: any(gf in g for gf in genre_filter))
            pool = movies_df[mask].sample(min(20, int(mask.sum())), random_state=42)
        else:
            pool = movies_df.sample(20, random_state=42)

        for _, row in pool.iterrows():
            mid = int(row["movie_id"])
            c1, c2 = st.columns([3, 2])
            with c1:
                st.write(f"**{row['title']}**")
                st.caption(str(row["genres"])[:40])
            with c2:
                val = st.session_state.user_ratings.get(mid, 0)
                r   = st.select_slider("", options=[0,1,2,3,4,5], value=val,
                                        key=f"rate_{mid}", label_visibility="collapsed")
                if r > 0:
                    st.session_state.user_ratings[mid] = r
                elif mid in st.session_state.user_ratings:
                    del st.session_state.user_ratings[mid]
            st.divider()

    with col_right:
        st.markdown("### 🎯 Your Recommendations")
        rated = st.session_state.user_ratings
        st.info(f"You have rated **{len(rated)}** movie(s).")

        if len(rated) < 2:
            st.warning("Rate at least **2 movies** to get recommendations.")
        elif model is None:
            st.error("Model not available.")
        else:
            top_n = st.slider("Number of recommendations", 5, 20, 10)
            cf_w  = st.slider("CF weight (vs Content-Based)", 0.0, 1.0, 0.6, 0.05)
            model["cf_weight"] = cf_w

            with st.spinner("Computing hybrid scores..."):
                recs = get_recommendations(model, rated, movies_df, top_n)

            if recs.empty:
                st.warning("No recommendations found.")
            else:
                for _, row in recs.iterrows():
                    hybrid_pct = int(row["hybrid"] / 5 * 100)
                    cf_pct     = int(row["cf"]     / 5 * 100)
                    cb_pct     = int(row["cb"]     / 5 * 100)
                    st.markdown(f"""
                    <div class="rec-card">
                      <b>{row['title']}</b>
                      <span style="color:#888;font-size:0.8rem"> · {str(row.get('genres',''))[:35]}</span><br>
                      <span class="score-badge badge-hybrid">🔀 Hybrid {hybrid_pct}%</span>&nbsp;
                      <span class="score-badge badge-cf">👥 CF {cf_pct}%</span>&nbsp;
                      <span class="score-badge badge-cb">🎭 CB {cb_pct}%</span>
                      <div style="background:#eee;border-radius:4px;height:6px;margin-top:6px">
                        <div style="background:#0f3460;width:{hybrid_pct}%;height:6px;border-radius:4px"></div>
                      </div>
                    </div>
                    """, unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# PAGE: SEARCH & EXPLORE
# ══════════════════════════════════════════════════════════════════════════════
elif page == "🔍 Search & Explore":
    st.markdown("## 🔍 Search & Explore Movies")

    if movies_df is None:
        st.error("Dataset not found.")
        st.stop()

    import plotly.express as px

    query = st.text_input("🔎 Search by title or genre", placeholder="e.g. Star Wars, Comedy...")
    col1, col2 = st.columns(2)
    with col1:
        genre_sel = st.multiselect("Filter by genre", genre_names[1:])
    with col2:
        sort_by = st.selectbox("Sort by", ["Title A-Z","Year (newest)","Avg Rating","# Ratings"])

    filtered = movies_df.copy()
    if query:
        filtered = filtered[
            filtered["title"].str.contains(query, case=False, na=False) |
            filtered["genres"].str.contains(query, case=False, na=False)
        ]
    if genre_sel:
        filtered = filtered[filtered["genres"].apply(
            lambda g: any(gs in g for gs in genre_sel))]

    if ratings_df is not None:
        stats    = ratings_df.groupby("movie_id").agg(
            avg_rating=("rating","mean"), num_ratings=("rating","count")
        ).reset_index()
        filtered = filtered.merge(stats, on="movie_id", how="left")
        filtered["avg_rating"]  = filtered["avg_rating"].fillna(0).round(2)
        filtered["num_ratings"] = filtered["num_ratings"].fillna(0).astype(int)

    if   sort_by == "Title A-Z":        filtered = filtered.sort_values("title")
    elif sort_by == "Year (newest)":    filtered = filtered.sort_values("year", ascending=False)
    elif sort_by == "Avg Rating"   and "avg_rating"  in filtered: filtered = filtered.sort_values("avg_rating",  ascending=False)
    elif sort_by == "# Ratings"    and "num_ratings" in filtered: filtered = filtered.sort_values("num_ratings", ascending=False)

    st.markdown(f"**{len(filtered):,} movies found**")
    disp_cols = ["title","genres","year"]
    if "avg_rating" in filtered.columns:
        disp_cols += ["avg_rating","num_ratings"]
    st.dataframe(
        filtered[disp_cols].head(100).rename(columns={
            "title":"Title","genres":"Genres","year":"Year",
            "avg_rating":"Avg ⭐","num_ratings":"# Ratings"
        }),
        use_container_width=True, height=500
    )

    st.markdown("### 📊 Genre Distribution")
    genre_counts = {}
    for g in movies_df["genres"]:
        for part in str(g).split("|"):
            if part and part != "unknown":
                genre_counts[part] = genre_counts.get(part, 0) + 1
    gdf = pd.DataFrame(list(genre_counts.items()), columns=["Genre","Count"]).sort_values("Count")
    fig = px.bar(gdf, x="Count", y="Genre", orientation="h",
                 color="Count", color_continuous_scale="Blues", title="Movies per Genre")
    fig.update_layout(height=500, showlegend=False)
    st.plotly_chart(fig, use_container_width=True)

# ══════════════════════════════════════════════════════════════════════════════
# PAGE: MODEL METRICS
# ══════════════════════════════════════════════════════════════════════════════
elif page == "📊 Model Metrics":
    st.markdown("## 📊 Model Accuracy & Evaluation")

    if model is None:
        st.error("No trained model found.")
        st.stop()

    import plotly.express as px
    import plotly.graph_objects as go

    metrics = model.get("metrics", {})
    cfg     = model.get("config", {})

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("RMSE (Test)",      f"{metrics.get('rmse', 0):.4f}")
    c2.metric("MAE (Test)",       f"{metrics.get('mae',  0):.4f}")
    c3.metric("Latent Factors",   cfg.get("n_factors", "—"))
    c4.metric("Movies Indexed",   len(model.get("movie_ids", [])))

    st.markdown("### 📈 Rating Distribution")
    if ratings_df is not None:
        dist = ratings_df["rating"].value_counts().sort_index().reset_index()
        dist.columns = ["Rating","Count"]
        fig = px.bar(dist, x="Rating", y="Count", color="Count",
                     color_continuous_scale="Blues", title="Distribution of Ratings (1–5)")
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("### 🎯 RMSE vs Latent Factors")
    if "factor_rmse" in metrics:
        fdf  = pd.DataFrame(metrics["factor_rmse"], columns=["Factors","RMSE"])
        fig2 = px.line(fdf, x="Factors", y="RMSE", markers=True,
                       title="RMSE as SVD Latent Factors Increase")
        st.plotly_chart(fig2, use_container_width=True)
    else:
        st.info("Run `python train.py --tune` locally then re-deploy for this chart.")

    st.markdown("### 🔁 Cross-Validation Summary")
    if "cv_results" in metrics:
        cvdf = pd.DataFrame(metrics["cv_results"])
        st.dataframe(cvdf.style.format("{:.4f}"), use_container_width=True)
    else:
        st.info("Run `python train.py --cv` locally then re-deploy for CV results.")

# ══════════════════════════════════════════════════════════════════════════════
# PAGE: SIMILARITY MAPS
# ══════════════════════════════════════════════════════════════════════════════
elif page == "🗺️ Similarity Maps":
    st.markdown("## 🗺️ Movie Similarity Visualizations")

    if model is None or movies_df is None:
        st.error("Model or data not available.")
        st.stop()

    import plotly.graph_objects as go

    tab1, tab2, tab3 = st.tabs(["🔥 Similarity Heatmap","🌐 Genre Co-occurrence","📉 User–Movie Matrix"])

    with tab1:
        st.markdown("### Top-N Movie Cosine Similarity Heatmap")
        n_movies  = st.slider("Number of movies to display", 10, 50, 20)
        cb_matrix = model["cb_matrix"]
        movie_ids = model["movie_ids"]
        top_ids   = movie_ids[:n_movies]
        top_idx   = [movie_ids.index(mid) for mid in top_ids]
        sub_mat   = cb_matrix[np.ix_(top_idx, top_idx)]
        id_title  = dict(zip(movies_df["movie_id"], movies_df["title"]))
        labels    = [id_title.get(mid, str(mid))[:25] for mid in top_ids]
        fig = go.Figure(data=go.Heatmap(
            z=sub_mat, x=labels, y=labels, colorscale="Blues", zmin=0, zmax=1,
            hovertemplate="<b>%{y}</b> ↔ <b>%{x}</b><br>Similarity: %{z:.3f}<extra></extra>"
        ))
        fig.update_layout(height=600, title="Content-Based Cosine Similarity", xaxis_tickangle=-45)
        st.plotly_chart(fig, use_container_width=True)

    with tab2:
        st.markdown("### Genre Co-occurrence Heatmap")
        genre_list = genre_names[1:]
        comat      = np.zeros((len(genre_list), len(genre_list)))
        for g in movies_df["genres"]:
            parts = [p for p in str(g).split("|") if p in genre_list]
            for i, a in enumerate(parts):
                for b in parts[i:]:
                    ia, ib = genre_list.index(a), genre_list.index(b)
                    comat[ia][ib] += 1
                    if ia != ib:
                        comat[ib][ia] += 1
        fig2 = go.Figure(data=go.Heatmap(
            z=comat, x=genre_list, y=genre_list, colorscale="Teal",
            hovertemplate="<b>%{y}</b> + <b>%{x}</b><br>Co-occurrences: %{z:.0f}<extra></extra>"
        ))
        fig2.update_layout(height=550, title="Genre Co-occurrence Matrix", xaxis_tickangle=-45)
        st.plotly_chart(fig2, use_container_width=True)

    with tab3:
        st.markdown("### User–Movie Ratings Sparsity (sample)")
        if ratings_df is not None:
            sample_users  = sorted(ratings_df["user_id"].unique())[:40]
            sample_movies = sorted(ratings_df["movie_id"].unique())[:60]
            pivot = (ratings_df[
                ratings_df["user_id"].isin(sample_users) &
                ratings_df["movie_id"].isin(sample_movies)
            ].pivot(index="user_id", columns="movie_id", values="rating").fillna(0))
            mid_title     = dict(zip(movies_df["movie_id"], movies_df["title"]))
            pivot.columns = [mid_title.get(c, str(c))[:18] for c in pivot.columns]
            fig3 = go.Figure(data=go.Heatmap(
                z=pivot.values, x=list(pivot.columns),
                y=[f"User {u}" for u in pivot.index],
                colorscale="YlOrRd", zmin=0, zmax=5,
                hovertemplate="<b>%{y}</b> → <b>%{x}</b><br>Rating: %{z}<extra></extra>"
            ))
            fig3.update_layout(height=600, title="User × Movie Ratings Matrix (sample)", xaxis_tickangle=-45)
            st.plotly_chart(fig3, use_container_width=True)
            sparsity = 1 - (ratings_df.shape[0] /
                            (ratings_df["user_id"].nunique() * ratings_df["movie_id"].nunique()))
            st.metric("Overall Matrix Sparsity", f"{sparsity:.1%}",
                      help="% of user-movie pairs with no rating")
