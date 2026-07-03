"""
Musical Blind Spot Detector — AI-Native MVP
Part 4 of the Graduation Project

Shows users the genres, moods, eras, and geographies their listening
has never explored — and recommends specific artists to fill each gap.

Why AI is essential: Traditional recommendation systems optimize for
engagement with familiar content. This tool uses language model reasoning
to map complex, multidimensional musical taste — something rule-based
systems fundamentally cannot do.
"""

import streamlit as st
import json
import anthropic
import plotly.graph_objects as go

# ─── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Your Musical Blind Spots",
    page_icon="🎵",
    layout="wide",
    initial_sidebar_state="collapsed"
)

st.markdown("""
<style>
    .hero {
        background: linear-gradient(135deg, #191414 0%, #1DB954 100%);
        color: white; padding: 2.5rem; border-radius: 14px; margin-bottom: 2rem;
        text-align: center;
    }
    .hero h1 { color: white; font-size: 2.2rem; margin: 0 0 0.5rem 0; }
    .hero p  { color: #b3ffcc; font-size: 1.1rem; margin: 0; }
    .blind-spot-card {
        border: 2px solid #ff6b6b; border-radius: 12px;
        padding: 1.2rem; margin: 0.6rem 0; background: #fff5f5;
    }
    .blind-spot-card h4 { color: #c0392b; margin: 0 0 0.4rem 0; }
    .rec-card {
        border-left: 4px solid #1DB954; border-radius: 0 10px 10px 0;
        padding: 1rem 1.2rem; margin: 0.5rem 0; background: #f8fff8;
    }
    .rec-card h5 { color: #1DB954; margin: 0 0 0.2rem 0; }
    .dimension-label { font-size: 0.8rem; color: #888; text-transform: uppercase; letter-spacing: 1px; }
    .tag {
        display: inline-block; background: #1DB954; color: white;
        padding: 2px 10px; border-radius: 20px; font-size: 0.75rem; margin: 2px;
    }
    .tag-missing {
        display: inline-block; background: #ff6b6b; color: white;
        padding: 2px 10px; border-radius: 20px; font-size: 0.75rem; margin: 2px;
    }
    .why-ai-box {
        background: #191414; color: #b3ffcc; padding: 1.2rem 1.5rem;
        border-radius: 10px; margin: 1rem 0;
    }
    .why-ai-box h4 { color: #1DB954; margin: 0 0 0.5rem 0; }
</style>
""", unsafe_allow_html=True)

# ─── Hero ─────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero">
    <h1>🎵 Your Musical Blind Spots</h1>
    <p>Discover the genres, moods, eras & cultures your Spotify bubble has never shown you</p>
</div>
""", unsafe_allow_html=True)

# ─── Why AI box ───────────────────────────────────────────────────────────────
with st.expander("🤖 Why traditional recommendation systems can't do this"):
    st.markdown("""
    <div class="why-ai-box">
    <h4>The fundamental problem with collaborative filtering</h4>
    <p>Spotify's algorithm asks: <em>"What do people similar to you listen to?"</em><br>
    This optimises for <strong>familiarity</strong>, not discovery. It can never show you what you're missing
    because it has no model of the gaps in your taste.</p>
    <br>
    <p>This tool asks a different question: <em>"What musical dimensions has this person never explored — and what would be the ideal on-ramp?"</em><br>
    That requires <strong>language-model reasoning</strong> about music: understanding that listening to
    Radiohead implies certain emotional and sonic territories, and inferring that the user has likely
    never heard Sigur Rós, Arca, or Floating Points — artists who share sonic DNA but live in adjacent,
    unexplored corners.</p>
    <br>
    <p>No amount of collaborative filtering can produce this. It requires semantic understanding of music
    as a multidimensional space — exactly what LLMs are built for.</p>
    </div>
    """, unsafe_allow_html=True)

# ─── API key ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("Configuration")
    api_key = st.text_input("Claude API Key", type="password", placeholder="sk-ant-api03-...")
    st.markdown("---")
    st.caption("Your key is never stored. It's used only for this session's analysis.")
    st.markdown("[Get a free API key →](https://console.anthropic.com)")

# ─── Input form ───────────────────────────────────────────────────────────────
st.subheader("Step 1 — Tell me what you already listen to")

col1, col2 = st.columns([2, 1])
with col1:
    artists_input = st.text_area(
        "Your favorite artists (one per line, 5–10 ideally)",
        placeholder="The Weeknd\nKendrick Lamar\nRadiohead\nTaylor Swift\nDrake\nArctic Monkeys",
        height=200
    )
with col2:
    context = st.text_area(
        "About you (optional but improves results)",
        placeholder="e.g. 24 years old, from Mumbai, mostly listen during commute and workouts. Recently got into film scores. Want to discover 70s/80s music.",
        height=200
    )
    intensity = st.select_slider(
        "How adventurous do you want to go?",
        options=["Gentle nudge", "Moderate leap", "Deep dive", "Completely alien"],
        value="Moderate leap"
    )

run_btn = st.button(
    "🔍 Reveal My Musical Blind Spots",
    type="primary",
    disabled=not (artists_input.strip() and api_key.strip()),
    use_container_width=True
)

if not api_key.strip():
    st.info("Add your Claude API key in the sidebar to analyze your blind spots.")
elif not artists_input.strip():
    st.info("Enter at least 3 favorite artists above.")

# ─── Analysis ─────────────────────────────────────────────────────────────────
def build_prompt(artists: list[str], context: str, intensity: str) -> str:
    artists_str = "\n".join(f"- {a}" for a in artists)
    return f"""You are a world-class musicologist and AI music discovery expert.

A user listens to these artists:
{artists_str}

User context: {context or "No additional context provided."}
Discovery intensity preference: {intensity}

Your task: Deeply analyze this user's musical taste and identify what they are NOT listening to.

Return ONLY valid JSON in this exact structure:
{{
  "taste_profile": {{
    "genres": ["genre1", "genre2", "genre3"],
    "moods": ["mood1", "mood2"],
    "eras": ["era1", "era2"],
    "geographies": ["region1", "region2"],
    "energy": "low/medium/high",
    "summary": "2-sentence description of this person's current musical world"
  }},
  "radar_data": {{
    "dimensions": ["Electronic", "Jazz/Soul", "World/Global", "Classical/Orchestral", "Experimental", "Hip-Hop/Rap", "Rock/Alt", "Pop"],
    "coverage_pct": [0-100 for each dimension based on current artists]
  }},
  "blind_spots": [
    {{
      "dimension": "Dimension name",
      "why_missing": "Why this is absent from their taste",
      "why_they_might_love_it": "What bridges their current taste to this new territory",
      "on_ramp_artists": [
        {{"name": "Artist name", "reason": "Specific reason this artist is the perfect bridge", "start_with": "Album or song title to start with"}}
      ]
    }}
  ],
  "single_best_rec": {{
    "artist": "The #1 artist they should listen to next",
    "track": "The best first track to play",
    "reason": "Why this is the perfect blind spot to fix first"
  }}
}}

For blind_spots: return exactly 3, ordered from least to most adventurous based on intensity "{intensity}".
For on_ramp_artists: return exactly 2 per blind spot.
Be specific, opinionated, and confident. Name real artists and real tracks."""

def run_analysis(artists, context, intensity, key):
    client = anthropic.Anthropic(api_key=key)
    prompt = build_prompt(artists, context, intensity)
    msg = client.messages.create(
        model="claude-opus-4-5",
        max_tokens=2000,
        messages=[{"role": "user", "content": prompt}]
    )
    raw = msg.content[0].text.strip()
    # Clean potential markdown code blocks
    if raw.startswith("```"):
        raw = raw.split("```")[1]
        if raw.startswith("json"):
            raw = raw[4:]
    return json.loads(raw.strip())

# ─── Results ──────────────────────────────────────────────────────────────────
if run_btn:
    artists = [a.strip() for a in artists_input.strip().splitlines() if a.strip()]

    if len(artists) < 3:
        st.warning("Please enter at least 3 artists for a meaningful analysis.")
        st.stop()

    with st.spinner("Mapping your musical universe and finding the gaps..."):
        try:
            data = run_analysis(artists, context, intensity, api_key)
        except json.JSONDecodeError as e:
            st.error("Analysis returned unexpected format. Try again.")
            st.stop()
        except anthropic.AuthenticationError:
            st.error("Invalid API key. Check your Claude API key in the sidebar.")
            st.stop()
        except Exception as e:
            st.error(f"Analysis failed: {e}")
            st.stop()

    # ── Taste profile summary ──────────────────────────────────────────────────
    st.markdown("---")
    st.subheader("Step 2 — Your current musical world")

    tp = data.get("taste_profile", {})
    col1, col2 = st.columns([3, 2])
    with col1:
        st.markdown(f"*{tp.get('summary', '')}*")
        st.markdown("<div class='dimension-label'>Genres you're in</div>", unsafe_allow_html=True)
        for g in tp.get("genres", []):
            st.markdown(f'<span class="tag">{g}</span>', unsafe_allow_html=True)
        st.markdown("")
        st.markdown("<div class='dimension-label'>Eras & Moods</div>", unsafe_allow_html=True)
        for x in tp.get("eras", []) + tp.get("moods", []):
            st.markdown(f'<span class="tag">{x}</span>', unsafe_allow_html=True)
    with col2:
        rd = data.get("radar_data", {})
        dims = rd.get("dimensions", [])
        vals = rd.get("coverage_pct", [])
        if dims and vals:
            fig = go.Figure(go.Scatterpolar(
                r=vals + [vals[0]],
                theta=dims + [dims[0]],
                fill="toself",
                fillcolor="rgba(29,185,84,0.25)",
                line=dict(color="#1DB954", width=2),
                name="Your coverage"
            ))
            fig.update_layout(
                polar=dict(
                    radialaxis=dict(visible=True, range=[0, 100], tickfont=dict(size=9)),
                    angularaxis=dict(tickfont=dict(size=10))
                ),
                showlegend=False,
                margin=dict(l=40, r=40, t=40, b=40),
                height=300,
                paper_bgcolor="rgba(0,0,0,0)"
            )
            st.plotly_chart(fig, use_container_width=True)

    # ── Blind spots ────────────────────────────────────────────────────────────
    st.markdown("---")
    st.subheader("Step 3 — Your musical blind spots")

    blind_spots = data.get("blind_spots", [])
    labels = ["🟡 Closest to your taste", "🟠 One step further", "🔴 Furthest leap"]

    for i, spot in enumerate(blind_spots):
        label = labels[i] if i < len(labels) else ""
        st.markdown(f"""
        <div class="blind-spot-card">
            <h4>{spot.get('dimension', 'Unknown')} &nbsp; <small style="font-weight:normal; color:#888">{label}</small></h4>
            <p><b>Why it's absent:</b> {spot.get('why_missing', '')}</p>
            <p><b>Why you might love it:</b> {spot.get('why_they_might_love_it', '')}</p>
        </div>
        """, unsafe_allow_html=True)

        for rec in spot.get("on_ramp_artists", []):
            st.markdown(f"""
            <div class="rec-card">
                <h5>▶ {rec.get('name', '')}</h5>
                <p style="margin:0.2rem 0">{rec.get('reason', '')}</p>
                <small style="color:#1DB954"><b>Start with:</b> {rec.get('start_with', '')}</small>
            </div>
            """, unsafe_allow_html=True)

    # ── Top recommendation ─────────────────────────────────────────────────────
    if "single_best_rec" in data:
        st.markdown("---")
        st.subheader("⭐ Your #1 Discovery This Week")
        best = data["single_best_rec"]
        col1, col2 = st.columns([1, 2])
        with col1:
            st.metric("Artist", best.get("artist", ""))
            st.metric("First track", best.get("track", ""))
        with col2:
            st.markdown(f"""
            <div class="rec-card" style="height:90%; display:flex; align-items:center;">
                <p style="margin:0; font-size:1rem">{best.get('reason', '')}</p>
            </div>
            """, unsafe_allow_html=True)

        # Spotify search link
        artist_query = best.get("artist", "").replace(" ", "+")
        track_query  = best.get("track", "").replace(" ", "+")
        spotify_url  = f"https://open.spotify.com/search/{artist_query}%20{track_query}"
        st.markdown(f"[▶ Open in Spotify →]({spotify_url})", unsafe_allow_html=True)

    # ── Insight callout ────────────────────────────────────────────────────────
    st.markdown("---")
    st.success(
        "💡 **What makes this different from Discover Weekly:** "
        "Spotify's algorithm surfaces music *like* what you've heard. "
        "This tool surfaces music you've *never* heard — with a clear reasoning chain "
        "for why it's the right bridge from your current taste. "
        "That's the difference between pattern matching and genuine discovery."
    )
