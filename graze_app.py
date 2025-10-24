# graze_app.py
# Run with: streamlit run graze_app.py

import base64
import io
import json
import os
import uuid
from dataclasses import dataclass, asdict
from datetime import datetime
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from PIL import Image

# ---------------------------- App Config ----------------------------
st.set_page_config(
    page_title="Graze — Charcuterie Ratings",
    page_icon="🧀",
    layout="wide",
    initial_sidebar_state="expanded",
)

PRIMARY_CATEGORIES = ["Cheese", "Meat", "Accoutrement"]
FLAVOR_KEYS = [
    ("salt", "Salt"),
    ("sweet", "Sweet"),
    ("umami", "Umami"),
    ("funk", "Funk"),
    ("cream", "Cream"),
    ("smoke", "Smoke"),
    ("tang", "Tang"),
]

DB_FILENAME = "graze_db.json"

# ---------------------------- Data Model ----------------------------
@dataclass
class Review:
    review_id: str
    rating: float
    flavor: Dict[str, float]
    notes: str
    serve: str
    created_at: str  # ISO timestamp

@dataclass
class Item:
    item_id: str
    name: str
    brand: str
    origin: str
    category: str  # Cheese | Meat | Accoutrement
    milk: str      # cow, goat, sheep, mixed, N/A
    style: str     # brie, cheddar, salami, prosciutto, etc.
    image_b64: Optional[str]  # base64 image string
    created_at: str
    reviews: List[Review]

# ---------------------------- Storage ----------------------------
def db_path() -> str:
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), DB_FILENAME)

def load_db() -> Dict[str, dict]:
    path = db_path()
    if not os.path.exists(path):
        seed = seed_db()
        save_db(seed)
        return seed
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def save_db(data: Dict[str, dict]) -> None:
    with open(db_path(), "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)

def seed_db() -> Dict[str, dict]:
    # a few starters so the UI isn't empty
    examples = [
        Item(
            item_id=str(uuid.uuid4()),
            name="Manchego",
            brand="La Tradición",
            origin="Spain",
            category="Cheese",
            milk="Sheep",
            style="Firm",
            image_b64=None,
            created_at=datetime.utcnow().isoformat(),
            reviews=[
                Review(
                    review_id=str(uuid.uuid4()),
                    rating=4.5,
                    flavor={"salt": 3, "sweet": 1, "umami": 3, "funk": 1, "cream": 2, "smoke": 0, "tang": 2},
                    notes="Nutty, slightly tangy. Great with quince paste.",
                    serve="Room temp, thin slices",
                    created_at=datetime.utcnow().isoformat(),
                )
            ],
        ),
        Item(
            item_id=str(uuid.uuid4()),
            name="Prosciutto di Parma",
            brand="Levoni",
            origin="Italy",
            category="Meat",
            milk="N/A",
            style="Cured Ham",
            image_b64=None,
            created_at=datetime.utcnow().isoformat(),
            reviews=[
                Review(
                    review_id=str(uuid.uuid4()),
                    rating=4.7,
                    flavor={"salt": 4, "sweet": 1, "umami": 4, "funk": 0, "cream": 0, "smoke": 0, "tang": 1},
                    notes="Melt-in-mouth, balanced salt.",
                    serve="Paper-thin with melon",
                    created_at=datetime.utcnow().isoformat(),
                )
            ],
        ),
        Item(
            item_id=str(uuid.uuid4()),
            name="Triple-Crème Brie",
            brand="Saint-Avon",
            origin="France",
            category="Cheese",
            milk="Cow",
            style="Soft-Ripened",
            image_b64=None,
            created_at=datetime.utcnow().isoformat(),
            reviews=[],
        ),
    ]
    return {it.item_id: asdict(it) for it in examples}

# ---------------------------- Utilities ----------------------------
def img_to_b64(image: Image.Image) -> str:
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")

def b64_to_img(b64: str) -> Image.Image:
    return Image.open(io.BytesIO(base64.b64decode(b64)))

def avg_rating(item: dict) -> float:
    revs = item.get("reviews", [])
    if not revs: return 0.0
    return float(np.mean([r["rating"] for r in revs]))

def avg_flavors(item: dict) -> Dict[str, float]:
    revs = item.get("reviews", [])
    if not revs: return {k: 0.0 for k, _ in FLAVOR_KEYS}
    sums = {k: 0.0 for k, _ in FLAVOR_KEYS}
    for r in revs:
        for k, _ in FLAVOR_KEYS:
            sums[k] += float(r["flavor"].get(k, 0.0))
    return {k: sums[k]/len(revs) for k, _ in FLAVOR_KEYS}

def star_row(value: float) -> str:
    val = max(0, min(5, value))
    full = int(round(val))
    empty = 5 - full
    return f"{'★'*full}{'☆'*empty}  {val:.1f}"

def add_item(db: Dict[str, dict], **kwargs) -> str:
    it = Item(
        item_id=str(uuid.uuid4()),
        name=kwargs["name"].strip(),
        brand=kwargs.get("brand","").strip(),
        origin=kwargs.get("origin","").strip(),
        category=kwargs["category"],
        milk=kwargs.get("milk","N/A"),
        style=kwargs.get("style",""),
        image_b64=kwargs.get("image_b64"),
        created_at=datetime.utcnow().isoformat(),
        reviews=[],
    )
    db[it.item_id] = asdict(it)
    return it.item_id

def add_review(item: dict, rating: float, flavor: Dict[str, float], notes: str, serve: str):
    item["reviews"].append(asdict(Review(
        review_id=str(uuid.uuid4()),
        rating=rating,
        flavor=flavor,
        notes=notes.strip(),
        serve=serve.strip(),
        created_at=datetime.utcnow().isoformat(),
    )))

# Very lightweight “pairing brain”
def pairing_suggestions(item: dict) -> List[str]:
    f = avg_flavors(item)
    cat = item["category"]
    ideas = []
    if cat == "Cheese":
        if f["cream"] >= 3:
            ideas += ["Sparkling wine", "Crisp apple slices", "Prosciutto"]
        if f["funk"] >= 2:
            ideas += ["Honey drizzle", "Fig jam", "Walnuts"]
        if f["tang"] >= 2:
            ideas += ["Cured meats", "Olives", "Sourdough"]
        if f["umami"] >= 3:
            ideas += ["Smoked almonds", "Salami", "Pickled onions"]
        ideas = ideas or ["Crackers", "Grapes", "Mild salami"]
    elif cat == "Meat":
        if f["salt"] >= 3:
            ideas += ["Fresh mozzarella", "Unsalted butter crackers", "Sweet chutney"]
        if f["smoke"] >= 2:
            ideas += ["Sharp cheddar", "Cornichons", "Brown mustard"]
        if f["umami"] >= 3:
            ideas += ["Aged gouda", "Roasted peppers", "Olive tapenade"]
        ideas = ideas or ["Brie", "Dijon", "Ciabatta"]
    else:  # Accoutrement
        if f["sweet"] >= 2:
            ideas += ["Salty prosciutto", "Blue cheese", "Aged parmesan"]
        if f["tang"] >= 2:
            ideas += ["Creamy brie", "Mortadella", "Herbed crackers"]
        ideas = ideas or ["Manchego", "Soppressata", "Seeded crackers"]
    # De-duplicate, keep order
    seen = set()
    out = []
    for x in ideas:
        if x not in seen:
            seen.add(x); out.append(x)
    return out

# ---------------------------- Sidebar ----------------------------
with st.sidebar:
    st.title("🧀 Graze")
    st.caption("Vivino-style ratings for charcuterie.")
    st.markdown("---")
    st.subheader("Filters")
    q = st.text_input("Search name/brand/style/notes")
    sel_cat = st.multiselect("Category", PRIMARY_CATEGORIES, default=PRIMARY_CATEGORIES)
    sel_milk = st.multiselect("Milk (for cheese)", ["Cow","Goat","Sheep","Buffalo","Mixed","N/A"], default=["Cow","Goat","Sheep","Buffalo","Mixed","N/A"])
    min_rating = st.slider("Min avg rating", 0.0, 5.0, 0.0, 0.5)
    st.markdown("---")
    st.caption("Data saved to `graze_db.json` locally.")

# ---------------------------- Load DB ----------------------------
if "db" not in st.session_state:
    st.session_state.db = load_db()

db = st.session_state.db

# Convert to a flat DataFrame for discovery tab
def db_to_df(db: Dict[str, dict]) -> pd.DataFrame:
    rows = []
    for item_id, it in db.items():
        rows.append({
            "item_id": item_id,
            "Name": it["name"],
            "Brand": it["brand"],
            "Origin": it["origin"],
            "Category": it["category"],
            "Milk": it["milk"],
            "Style": it["style"],
            "Avg Rating": avg_rating(it),
            "Reviews": len(it["reviews"]),
            **{lbl: avg_flavors(it)[key] for key, lbl in FLAVOR_KEYS},
        })
    df = pd.DataFrame(rows).sort_values(["Avg Rating","Reviews","Name"], ascending=[False,False,True])
    return df

# ---------------------------- Main Layout ----------------------------
tabs = st.tabs(["🔎 Discover", "➕ Add Item", "⭐ Rate & Review", "🆚 Compare", "📊 Insights"])

# ---------------------------- Discover ----------------------------
with tabs[0]:
    st.subheader("Discover")
    df = db_to_df(db)

    # Apply filters
    mask = df["Category"].isin(sel_cat) & df["Milk"].isin(sel_milk) & (df["Avg Rating"] >= min_rating)
    if q:
        qlow = q.lower()
        # search in multiple fields plus notes text inside reviews
        def has_q(row):
            it = db[row["item_id"]]
            blob = " ".join([
                row["Name"], row["Brand"], row["Origin"], row["Style"],
                " ".join([r.get("notes","") for r in it["reviews"]])
            ]).lower()
            return qlow in blob
        mask = mask & df.apply(has_q, axis=1)

    view = df[mask]
    st.dataframe(view.drop(columns=["item_id"]), use_container_width=True, height=420)

    # Quick card grid
    st.markdown("#### Cards")
    cols = st.columns(3)
    for i, (_, row) in enumerate(view.head(9).iterrows()):
        with cols[i % 3]:
            it = db[row["item_id"]]
            st.container(border=True)
            with st.container(border=True):
                if it.get("image_b64"):
                    st.image(b64_to_img(it["image_b64"]), use_container_width=True)
                st.markdown(f"**{it['name']}**")
                st.caption(f"{it['brand']} • {it['origin']} • {it['category']} • {it['style'] or '—'}")
                st.write(star_row(row["Avg Rating"]))
                if it["reviews"]:
                    st.caption(f"Latest note: _{it['reviews'][-1]['notes'][:120]}_")

# ---------------------------- Add Item ----------------------------
with tabs[1]:
    st.subheader("Add Item")
    with st.form("add_item_form", clear_on_submit=True):
        c1, c2, c3 = st.columns(3)
        name = c1.text_input("Name*", placeholder="e.g., Aged Gouda")
        brand = c2.text_input("Brand", placeholder="e.g., Beemster")
        origin = c3.text_input("Origin", placeholder="e.g., Netherlands")

        c4, c5, c6 = st.columns(3)
        category = c4.selectbox("Category*", PRIMARY_CATEGORIES, index=0)
        milk = c5.selectbox("Milk", ["Cow","Goat","Sheep","Buffalo","Mixed","N/A"], index=0 if category=="Cheese" else 5)
        style = c6.text_input("Style", placeholder="e.g., Soft-ripened, Salami, Prosciutto")

        img_file = st.file_uploader("Upload an image (optional)", type=["png","jpg","jpeg","webp"])
        submit = st.form_submit_button("Add Item", use_container_width=True)
        if submit:
            if not name.strip():
                st.error("Name is required.")
            else:
                b64 = None
                if img_file:
                    image = Image.open(img_file).convert("RGB")
                    image.thumbnail((1024,1024))
                    b64 = img_to_b64(image)
                item_id = add_item(db,
                                   name=name, brand=brand, origin=origin,
                                   category=category, milk=milk, style=style,
                                   image_b64=b64)
                save_db(db)
                st.success(f"Added **{name}**!")
                st.experimental_rerun()

# ---------------------------- Rate & Review ----------------------------
with tabs[2]:
    st.subheader("Rate & Review")
    # Item picker
    all_items = sorted([(it["name"], item_id) for item_id, it in db.items()], key=lambda x: x[0].lower())
    if not all_items:
        st.info("No items yet. Add one first!")
    else:
        sel = st.selectbox("Select an item", options=all_items, format_func=lambda x: x[0])
        if sel:
            item_id = sel[1]
            item = db[item_id]
            cimg, cmeta = st.columns([1,2])
            with cimg:
                if item.get("image_b64"):
                    st.image(b64_to_img(item["image_b64"]), use_container_width=True)
                else:
                    st.write("No image")
            with cmeta:
                st.markdown(f"### {item['name']}")
                st.caption(f"{item['brand']} • {item['origin']} • {item['category']} • {item['style'] or '—'} • Milk: {item['milk']}")
                st.write("Average", star_row(avg_rating(item)))

            st.markdown("#### Your Review")
            with st.form("review_form", clear_on_submit=True):
                rating = st.slider("Star rating", 0.0, 5.0, 4.0, 0.5)
                cols = st.columns(len(FLAVOR_KEYS))
                flavor = {}
                for i, (key, lbl) in enumerate(FLAVOR_KEYS):
                    flavor[key] = cols[i].slider(lbl, 0.0, 5.0, 2.0, 0.5)
                notes = st.text_area("Tasting notes", placeholder="aromas, texture, finish …")
                serve = st.text_input("Serving suggestion", placeholder="e.g., with fig jam and walnuts")
                ok = st.form_submit_button("Save Review", use_container_width=True)
                if ok:
                    add_review(item, rating, flavor, notes, serve)
                    save_db(db)
                    st.success("Review added!")
                    st.experimental_rerun()

            # Flavor radar
            st.markdown("#### Flavor profile (avg)")
            av = avg_flavors(item)
            fig = plt.figure(figsize=(4,4))
            labels = [lbl for _, lbl in FLAVOR_KEYS]
            values = [av[k] for k, _ in FLAVOR_KEYS]
            values += values[:1]  # loop
            angles = np.linspace(0, 2*np.pi, len(labels), endpoint=False).tolist()
            angles += angles[:1]
            ax = plt.subplot(111, polar=True)
            ax.plot(angles, values, linewidth=2)
            ax.fill(angles, values, alpha=0.1)
            ax.set_thetagrids(np.degrees(angles[:-1]), labels)
            ax.set_ylim(0,5)
            ax.set_title(item["name"])
            st.pyplot(fig, use_container_width=False)

            # Pairing ideas
            st.markdown("#### Pairing ideas")
            st.write(", ".join(pairing_suggestions(item)) or "—")

            # Recent reviews
            st.markdown("#### Recent reviews")
            if not item["reviews"]:
                st.caption("No reviews yet.")
            else:
                for r in reversed(item["reviews"][-5:]):
                    st.container(border=True)
                    with st.container(border=True):
                        st.write(star_row(r["rating"]), " · ", datetime.fromisoformat(r["created_at"]).strftime("%b %d, %Y"))
                        st.caption("Flavor: " + ", ".join([f"{lbl} {r['flavor'].get(k,0)}" for k,lbl in FLAVOR_KEYS]))
                        if r["notes"]:
                            st.write(f"“{r['notes']}”")
                        if r["serve"]:
                            st.caption(f"Serve: {r['serve']}")

# ---------------------------- Compare ----------------------------
with tabs[3]:
    st.subheader("Compare")
    # Pick 2–3 items
    options = sorted([(it["name"], item_id) for item_id, it in db.items()], key=lambda x: x[0].lower())
    choice = st.multiselect("Choose items to compare (2–3)", options=options, max_selections=3)
    choice_ids = [c[1] for c in choice]
    if len(choice_ids) < 2:
        st.info("Pick at least two items.")
    else:
        cols = st.columns(len(choice_ids))
        for i, cid in enumerate(choice_ids):
            it = db[cid]
            with cols[i]:
                if it.get("image_b64"):
                    st.image(b64_to_img(it["image_b64"]), use_container_width=True)
                st.markdown(f"**{it['name']}**")
                st.caption(f"{it['brand']} • {it['origin']} • {it['category']} • {it['style'] or '—'}")
                st.write(star_row(avg_rating(it)))

        # Radar overlay
        st.markdown("#### Flavor radar overlay")
        fig = plt.figure(figsize=(5,5))
        labels = [lbl for _, lbl in FLAVOR_KEYS]
        angles = np.linspace(0, 2*np.pi, len(labels), endpoint=False).tolist()
        angles += angles[:1]
        ax = plt.subplot(111, polar=True)
        for cid in choice_ids:
            it = db[cid]
            av = avg_flavors(it)
            values = [av[k] for k,_ in FLAVOR_KEYS]
            values += values[:1]
            ax.plot(angles, values, linewidth=2, label=it["name"])
            ax.fill(angles, values, alpha=0.08)
        ax.set_thetagrids(np.degrees(angles[:-1]), labels)
        ax.set_ylim(0,5)
        ax.legend(loc="upper right", bbox_to_anchor=(1.2, 1.1))
        st.pyplot(fig)

        # Bar: avg ratings
        st.markdown("#### Average ratings")
        fig2 = plt.figure(figsize=(5,3))
        names = [db[cid]["name"] for cid in choice_ids]
        ratings = [avg_rating(db[cid]) for cid in choice_ids]
        plt.bar(names, ratings)
        plt.ylim(0,5)
        plt.ylabel("Stars")
        plt.xticks(rotation=15, ha="right")
        st.pyplot(fig2)

# ---------------------------- Insights ----------------------------
with tabs[4]:
    st.subheader("Insights")
    df = db_to_df(db)
    c1, c2, c3 = st.columns(3)
    with c1:
        st.metric("Total items", len(df))
    with c2:
        total_reviews = int(df["Reviews"].sum())
        st.metric("Total reviews", total_reviews)
    with c3:
        top = df["Avg Rating"].max() if len(df) else 0
        st.metric("Highest avg", f"{top:.2f}")

    st.markdown("#### Top rated (min 2 reviews)")
    top_df = df[df["Reviews"]>=2].sort_values(["Avg Rating","Reviews"], ascending=[False,False]).head(10)
    if top_df.empty:
        st.caption("Not enough reviews yet.")
    else:
        st.dataframe(top_df[["Name","Brand","Category","Style","Avg Rating","Reviews"]], use_container_width=True, height=300)

    st.markdown("#### Flavor heatmap (averages)")
    if df.empty:
        st.caption("No data yet.")
    else:
        heat = df.set_index("Name")[[lbl for _, lbl in FLAVOR_KEYS]].sort_index()
        fig3, ax3 = plt.subplots(figsize=(max(6, len(heat)/2.5), 0.4*len(heat)+2))
        im = ax3.imshow(heat.values, aspect="auto")
        ax3.set_yticks(range(len(heat.index)))
        ax3.set_yticklabels(heat.index)
        ax3.set_xticks(range(len(heat.columns)))
        ax3.set_xticklabels(heat.columns, rotation=0)
        ax3.set_title("Average Flavor Intensity (0–5)")
        fig3.colorbar(im, ax=ax3, fraction=0.02, pad=0.02)
        st.pyplot(fig3)

# ---------------------------- Footer ----------------------------
st.markdown("---")
st.caption("Built with ❤️ in Streamlit. Data stays local in `graze_db.json`.")
