import datetime
import re

from fpdf import FPDF
import streamlit as st

from main import run_trip_planner
from tools import SerperAPIError


st.set_page_config(
    page_title="VoyageAI — Multi-Agent Trip Planner",
    page_icon="✈️",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
.stApp {
    background: linear-gradient(180deg, #f8fbff 0%, #f1f5f9 100%);
}
.hero-card {
    background: linear-gradient(135deg, #0f172a 0%, #1e3a8a 60%, #0284c7 100%);
    color: #ffffff;
    padding: 2.5rem 2rem;
    border-radius: 16px;
    margin-bottom: 1.5rem;
    box-shadow: 0 10px 25px rgba(15, 23, 42, 0.12);
}
.hero-card h1 {
    color: #ffffff;
    font-size: 2.35rem;
    margin-bottom: 0.5rem;
}
.hero-card p {
    color: #e0f2fe;
    font-size: 1.1rem;
    margin-bottom: 0;
}
.feature-card {
    background: #ffffff;
    border: 1px solid #e2e8f0;
    border-radius: 12px;
    padding: 1.25rem;
    height: 100%;
    box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
}
.feature-card h4 {
    color: #1e3a8a;
    margin-top: 0.25rem;
    margin-bottom: 0.4rem;
}
.feature-card p {
    color: #475569;
    font-size: 0.92rem;
    margin-bottom: 0;
}
.section-badge {
    display: inline-block;
    background: #e0f2fe;
    color: #0369a1;
    font-weight: 600;
    font-size: 0.8rem;
    padding: 0.2rem 0.65rem;
    border-radius: 999px;
    margin-bottom: 0.5rem;
}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

if "page" not in st.session_state:
    st.session_state.page = "Home"
if "trip_report" not in st.session_state:
    st.session_state.trip_report = ""
if "trip_details" not in st.session_state:
    st.session_state.trip_details = None
if "generation_metrics" not in st.session_state:
    st.session_state.generation_metrics = None
if "is_generating" not in st.session_state:
    st.session_state.is_generating = False


def reset_trip():
    st.session_state.trip_report = ""
    st.session_state.trip_details = None
    st.session_state.generation_metrics = None
    st.session_state.is_generating = False
    st.session_state.page = "Plan a Trip"


def _pdf_safe_text(text: str) -> str:
    """Normalize text for FPDF core fonts while preserving readable symbols."""
    replacements = {
        "→": "->",
        "—": "-",
        "–": "-",
        "•": "-",
        "₹": "INR ",
        "€": "EUR ",
        "£": "GBP ",
        "¥": "JPY ",
        "’": "'",
        "‘": "'",
        "“": '"',
        "”": '"',
    }
    for src, dst in replacements.items():
        text = text.replace(src, dst)
    return text.encode("latin-1", "replace").decode("latin-1")


@st.cache_data(show_spinner=False, max_entries=4)
def generate_pdf_bytes(report_md: str, trip: dict | None) -> bytes:
    """Convert the Markdown itinerary into a clean PDF document."""
    pdf = FPDF()
    pdf.set_margins(15, 15, 15)
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()

    usable_width = pdf.epw

    pdf.set_font("Helvetica", "B", 16)
    title = f"AI Travel Itinerary: {trip['destination']}" if trip else "AI Travel Itinerary"
    pdf.set_x(pdf.l_margin)
    pdf.multi_cell(
        usable_width,
        9,
        _pdf_safe_text(title),
        new_x="LMARGIN",
        new_y="NEXT",
        wrapmode="CHAR",
    )

    if trip:
        pdf.set_font("Helvetica", "", 10)
        subtitle = (
            f"{trip['origin']} -> {trip['destination']} | "
            f"{trip['start_date']} to {trip['end_date']} ({trip['days']} days) | "
            f"{trip['travelers']} travelers | Budget: {trip['currency']} {trip['budget']:,.0f}"
        )
        pdf.set_x(pdf.l_margin)
        pdf.multi_cell(
            usable_width,
            6,
            _pdf_safe_text(subtitle),
            new_x="LMARGIN",
            new_y="NEXT",
            wrapmode="CHAR",
        )
        pdf.ln(4)

    for raw_line in report_md.splitlines():
        line = raw_line.strip()
        if not line:
            pdf.ln(3)
            continue

        clean = re.sub(r"[*_`]", "", line)
        safe_text = _pdf_safe_text(clean)

        pdf.set_x(pdf.l_margin)
        if line.startswith("## "):
            pdf.ln(3)
            pdf.set_font("Helvetica", "B", 13)
            pdf.multi_cell(
                usable_width,
                7,
                safe_text.lstrip("# "),
                new_x="LMARGIN",
                new_y="NEXT",
                wrapmode="CHAR",
            )
        elif line.startswith("### "):
            pdf.ln(2)
            pdf.set_font("Helvetica", "B", 11)
            pdf.multi_cell(
                usable_width,
                6,
                safe_text.lstrip("# "),
                new_x="LMARGIN",
                new_y="NEXT",
                wrapmode="CHAR",
            )
        else:
            pdf.set_font("Helvetica", "", 10)
            pdf.multi_cell(
                usable_width,
                5.5,
                safe_text,
                new_x="LMARGIN",
                new_y="NEXT",
                wrapmode="CHAR",
            )

    return bytes(pdf.output())


def parse_itinerary_sections(report_md: str) -> list[tuple[str, str]]:
    """Split Markdown report by '## ' headings into (title, body) pairs."""
    parts = re.split(r"(?m)^##\s+", report_md.strip())
    sections: list[tuple[str, str]] = []
    for part in parts:
        part = part.strip()
        if not part:
            continue
        lines = part.splitlines()
        heading = lines[0].strip()
        body = "\n".join(lines[1:]).strip()
        sections.append((heading, body))
    return sections


# Sidebar Navigation
with st.sidebar:
    st.markdown("## ✈️ VoyageAI")
    st.caption("Multi-Agent Local AI Trip Planner")
    st.divider()

    nav_options = ["Home", "Plan a Trip", "Itinerary Results"]
    current_idx = nav_options.index(st.session_state.page) if st.session_state.page in nav_options else 0
    selected_page = st.radio("Navigation", nav_options, index=current_idx)
    if selected_page != st.session_state.page:
        st.session_state.page = selected_page
        st.rerun()

    st.divider()
    if st.button("🔄 Reset / New Trip", use_container_width=True):
        reset_trip()
        st.rerun()


# =========================================================
# PAGE 1: LANDING PAGE
# =========================================================
if st.session_state.page == "Home":
    st.markdown(
        """
        <div class="hero-card">
            <span class="section-badge">4-Agent Travel Intelligence</span>
            <h1>✈️ VoyageAI Trip Planner</h1>
            <p>
                Plan personalized, budget-aware, day-by-day travel itineraries
                powered by four specialized AI research agents running locally.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col_cta, _ = st.columns([1, 2])
    with col_cta:
        if st.button("🚀 Plan My Trip", type="primary", use_container_width=True):
            st.session_state.page = "Plan a Trip"
            st.rerun()

    st.markdown("### How Our 4 AI Agents Work Together")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(
            """
            <div class="feature-card">
                <h4>🌍 Destination Researcher</h4>
                <p>Analyzes weather, seasonal advisories, local transit, and packing needs.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            """
            <div class="feature-card">
                <h4>🏨 Transport & Stays</h4>
                <p>Finds realistic flights/trains and 3 budget-aligned accommodation options.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            """
            <div class="feature-card">
                <h4>🍜 Experiences & Food</h4>
                <p>Curates neighborhood-grouped attractions, hidden gems, and local dining.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c4:
        st.markdown(
            """
            <div class="feature-card">
                <h4>📋 Lead Itinerary Planner</h4>
                <p>Builds your complete day-wise schedule and transparent budget breakdown.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )


# =========================================================
# PAGE 2: TRIP PLANNING FORM
# =========================================================
elif st.session_state.page == "Plan a Trip":
    st.markdown("## 🗺️ Plan Your Trip")
    st.caption("Fill in your travel details below and let our 4 AI agents research and build your itinerary.")

    with st.form("trip_planner_form"):
        col1, col2 = st.columns(2)

        with col1:
            origin = st.text_input("Starting location", placeholder="e.g., Mumbai")
            destination = st.text_input("Destination or preferred region", placeholder="e.g., Kyoto, Japan")
            travelers = st.number_input("Number of travelers", min_value=1, max_value=20, value=2, step=1)
            currency = st.selectbox("Currency", ["INR", "USD", "EUR", "GBP", "JPY", "AUD", "CAD"])
            budget = st.number_input(
                f"Total group budget ({currency})",
                min_value=0.0,
                value=100000.0 if currency == "INR" else 2000.0,
                step=100.0,
            )

        with col2:
            today = datetime.date.today()
            start_date = st.date_input(
                "Travel start date",
                value=today + datetime.timedelta(days=30),
                min_value=today,
            )
            end_date = st.date_input(
                "Travel end date",
                value=today + datetime.timedelta(days=34),
                min_value=today,
            )
            style = st.selectbox("Travel preferences (Style)", ["Balanced", "Budget", "Luxury"])
            accommodation_pref = st.selectbox(
                "Accommodation preferences",
                ["Boutique Hotel", "Mid-range Hotel", "Hostel / Budget Stay", "Resort", "Vacation Rental / Airbnb"],
            )
            food_pref = st.selectbox(
                "Food preferences",
                ["Local & Street Food", "Vegetarian / Vegan", "Fine Dining", "Cafes & Casual", "Halal / Kosher Friendly"],
            )

        activities = st.multiselect(
            "Preferred activities & interests",
            ["Culture", "Food", "History", "Nature", "Adventure", "Shopping", "Photography", "Nightlife", "Museums"],
            default=["Culture", "Food", "History"],
        )

        submitted = st.form_submit_button(
            "✨ Generate My Trip",
            use_container_width=True,
            type="primary",
            disabled=st.session_state.is_generating,
        )

    if submitted:
        origin = origin.strip()
        destination = destination.strip()
        days = (end_date - start_date).days + 1

        if not origin:
            st.error("Please enter a starting location.")
        elif not destination:
            st.error("Please enter a destination or preferred region.")
        elif end_date < start_date:
            st.error("Travel end date must be on or after the start date.")
        elif days > 30:
            st.error("Please choose a trip duration of 30 days or fewer.")
        elif budget <= 0:
            st.error("Please enter a budget greater than zero.")
        else:
            interests_text = ", ".join(activities) if activities else "General sightseeing"
            trip = {
                "origin": origin,
                "destination": destination,
                "start_date": start_date.isoformat(),
                "end_date": end_date.isoformat(),
                "days": int(days),
                "budget": float(budget),
                "currency": currency,
                "travelers": int(travelers),
                "interests": interests_text,
                "activities": interests_text,
                "style": style,
                "accommodation_pref": accommodation_pref,
                "food_pref": food_pref,
            }

            # Identical request already generated: reuse it instead of re-running
            # four LLM agents (e.g. a double click or a resubmit of the same form).
            if (
                st.session_state.trip_report
                and st.session_state.trip_details == trip
            ):
                st.session_state.page = "Itinerary Results"
                st.rerun()

            progress_bar = st.progress(0, text="Initializing travel planning agents...")
            status_box = st.empty()

            def update_progress(completed: int, agent_name: str, message: str):
                percent = min(completed / 4, 1.0)
                progress_bar.progress(percent, text=f"Stage {min(completed + 1, 4)}/4: {message}")
                status_box.info(f"🤖 **{agent_name}** — {message}")

            try:
                st.session_state.is_generating = True
                with st.spinner("Agents are researching and building your itinerary..."):
                    report, metrics = run_trip_planner(trip, progress_callback=update_progress)

                st.session_state.trip_report = str(report).strip()
                st.session_state.trip_details = trip
                st.session_state.generation_metrics = metrics
                progress_bar.progress(1.0, text="Trip plan completed!")
                status_box.success("Your personalized itinerary is ready!")
                st.session_state.page = "Itinerary Results"
                st.rerun()

            except SerperAPIError as exc:
                st.error(f"Web search failed: {exc}")
                st.info("Check your internet connection, Serper API key in `.env`, and usage limits.")
            except Exception as exc:
                error_message = str(exc).strip() or exc.__class__.__name__
                st.error(f"Unable to generate your trip plan: {error_message}")
                st.info("Confirm Ollama is running locally and `llama3.2:3b` is available.")
            finally:
                # Always release the flag, even if Streamlit interrupts this run
                # (otherwise the Generate button could stay disabled forever).
                st.session_state.is_generating = False


# =========================================================
# PAGE 3: ITINERARY RESULTS PAGE
# =========================================================
elif st.session_state.page == "Itinerary Results":
    if not st.session_state.trip_report:
        st.info("No itinerary generated yet. Plan a trip to view your results here.")
        if st.button("✈️ Go to Trip Planner", type="primary"):
            st.session_state.page = "Plan a Trip"
            st.rerun()
    else:
        trip = st.session_state.trip_details
        st.markdown("## 🧳 Your Personalized Travel Itinerary")

        if trip:
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Destination", trip["destination"])
            c2.metric("Duration", f"{trip['days']} Days")
            c3.metric("Travelers", trip["travelers"])
            c4.metric("Total Budget", f"{trip['currency']} {trip['budget']:,.0f}")
            st.caption(
                f"Route: {trip['origin']} → {trip['destination']} | "
                f"Dates: {trip['start_date']} to {trip['end_date']} | "
                f"Style: {trip['style']} | Stay: {trip.get('accommodation_pref', 'Any')}"
            )

        metrics = st.session_state.get("generation_metrics")
        if metrics:
            st.info(
                f"⏱️ Generated in **{metrics['total_seconds']}s** | "
                f"LLM calls: **{metrics.get('llm_calls', 'N/A')}** | "
                f"Serper API calls: **{metrics.get('serper_calls', 'N/A')}** "
                f"(cache hits: **{metrics.get('serper_cache_hits', 0)}**)"
            )

        st.divider()

        sections = parse_itinerary_sections(st.session_state.trip_report)
        section_icons = {
            "Trip Overview": "📌",
            "Destination Highlights": "🌟",
            "Day-wise Itinerary": "📅",
            "Transportation Details": "🚆",
            "Accommodation Recommendations": "🏨",
            "Local Experiences and Activities": "🎭",
            "Food Recommendations": "🍽️",
            "Estimated Budget Breakdown": "💰",
            "Important Travel Tips": "💡",
        }

        if len(sections) >= 2:
            for idx, (heading, body) in enumerate(sections):
                icon = section_icons.get(heading, "📍")
                with st.expander(f"{icon} {heading}", expanded=(idx < 3)):
                    st.markdown(body)
        else:
            st.markdown(st.session_state.trip_report)

        st.divider()
        st.markdown("### 📥 Export Your Itinerary")
        dl_col1, dl_col2 = st.columns(2)
        with dl_col1:
            try:
                pdf_bytes = generate_pdf_bytes(st.session_state.trip_report, trip)
                st.download_button(
                    label="📄 Download as PDF",
                    data=pdf_bytes,
                    file_name="AI_Travel_Itinerary.pdf",
                    mime="application/pdf",
                    use_container_width=True,
                    type="primary",
                )
            except Exception as exc:
                st.error(f"PDF export unavailable: {exc}")
        with dl_col2:
            st.download_button(
                label="📝 Download as Markdown",
                data=st.session_state.trip_report,
                file_name="AI_Travel_Itinerary.md",
                mime="text/markdown",
                use_container_width=True,
            )
