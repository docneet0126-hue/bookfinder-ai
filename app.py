import re
import hashlib
from typing import Dict, List

import fitz
import numpy as np
import streamlit as st
from sentence_transformers import SentenceTransformer

st.set_page_config(
    page_title="BookFinder AI",
    page_icon="📚",
    layout="centered",
    initial_sidebar_state="collapsed",
)

st.markdown("""
<style>
.block-container {max-width: 900px; padding-top: 1.1rem; padding-bottom: 4rem;}
h1 {font-size: clamp(1.8rem, 5vw, 2.5rem) !important;}
div[data-testid="stFileUploader"] {border-radius: 14px;}
.stButton button {min-height: 2.8rem; border-radius: 12px; width: 100%;}
div[data-testid="stExpander"] {border-radius: 12px;}
.small-note {color: #777; font-size: .85rem;}
</style>
""", unsafe_allow_html=True)

st.title("📚 BookFinder AI")
st.caption("Find words, phrases and related concepts across your PDF textbooks.")

@st.cache_resource(show_spinner=False)
def load_embedding_model():
    return SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

@st.cache_data(show_spinner="Reading your PDF textbooks...")
def extract_pdf(pdf_bytes: bytes):
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    pages = []
    for index, page in enumerate(doc):
        text = page.get_text("text") or ""
        text = re.sub(r"[ \t]+", " ", text)
        text = re.sub(r"\n{3,}", "\n\n", text).strip()
        pages.append(text)
    return pages

def make_chunks(book_name: str, pages: List[str], chunk_words=170, overlap=35):
    chunks = []
    for page_index, text in enumerate(pages):
        words = text.split()
        if not words:
            continue
        start = 0
        while start < len(words):
            end = min(start + chunk_words, len(words))
            chunks.append({
                "book": book_name,
                "page": page_index + 1,
                "text": " ".join(words[start:end])
            })
            if end >= len(words):
                break
            start = end - overlap
    return chunks

def exact_find(library: Dict[str, List[str]], query: str):
    q = query.casefold().strip()
    results = []
    if not q:
        return results
    for book, pages in library.items():
        for page_index, text in enumerate(pages):
            lower = text.casefold()
            pos = 0
            count = 0
            snippets = []
            while True:
                found = lower.find(q, pos)
                if found == -1:
                    break
                count += 1
                left = max(0, found - 210)
                right = min(len(text), found + len(q) + 210)
                snippets.append(text[left:right].replace("\n", " "))
                pos = found + max(1, len(q))
            if count:
                results.append({
                    "book": book, "page": page_index + 1,
                    "count": count, "snippets": snippets
                })
    return results

def semantic_find(chunks, query, model, top_k):
    if not chunks:
        return []
    texts = [c["text"] for c in chunks]
    vectors = model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
    q_vector = model.encode([query], normalize_embeddings=True, show_progress_bar=False)[0]
    scores = np.dot(vectors, q_vector)
    indices = np.argsort(scores)[::-1][:top_k]
    return [
        {**chunks[int(i)], "score": float(scores[int(i)])}
        for i in indices
    ]

if "library" not in st.session_state:
    st.session_state.library = {}
if "bookmarks" not in st.session_state:
    st.session_state.bookmarks = []

with st.expander("➕ Add or replace textbooks", expanded=True):
    uploads = st.file_uploader(
        "Choose one or more PDF textbooks",
        type=["pdf"],
        accept_multiple_files=True,
        help="You can select several PDFs at once."
    )
    if st.button("Add selected books", disabled=not uploads):
        added = 0
        for uploaded in uploads:
            raw = uploaded.getvalue()
            digest = hashlib.sha256(raw).hexdigest()
            cache_key = f"{uploaded.name}:{digest}"
            if cache_key not in st.session_state.library:
                pages = extract_pdf(raw)
                st.session_state.library[cache_key] = {
                    "name": uploaded.name,
                    "pages": pages,
                    "digest": digest
                }
                added += 1
        st.success(f"Added {added} new textbook(s).")

if st.session_state.library:
    st.subheader("Your current library")
    for key, book in st.session_state.library.items():
        page_count = len(book["pages"])
        readable = sum(bool(p.strip()) for p in book["pages"])
        st.write(f"📘 **{book['name']}** · {page_count} PDF pages · {readable} text pages")
    if st.button("Clear all books"):
        st.session_state.library = {}
        st.rerun()

    st.divider()
    st.subheader("Search your textbooks")
    query = st.text_input(
        "Enter a word, phrase or concept",
        placeholder="e.g. pathogenesis of disseminated intravascular coagulation"
    )
    mode = st.radio(
        "Search type",
        ["Both", "Exact words / phrase", "Meaning (semantic)"],
        horizontal=True
    )
    top_k = st.slider("Number of meaning-based results", 3, 20, 8)

    if st.button("🔎 Search textbooks", type="primary", disabled=not query.strip()):
        library_pages = {v["name"]: v["pages"] for v in st.session_state.library.values()}
        readable_pages = sum(bool(p.strip()) for pages in library_pages.values() for p in pages)
        if readable_pages == 0:
            st.error("No selectable text was found. This may be a scanned PDF; run OCR first (see setup guide).")
        else:
            exact_results = []
            semantic_results = []
            if mode in ("Both", "Exact words / phrase"):
                with st.spinner("Finding exact matches..."):
                    exact_results = exact_find(library_pages, query)
            if mode in ("Both", "Meaning (semantic)"):
                all_chunks = []
                for book_name, pages in library_pages.items():
                    all_chunks.extend(make_chunks(book_name, pages))
                with st.spinner("Loading the semantic model and ranking passages..."):
                    try:
                        model = load_embedding_model()
                        semantic_results = semantic_find(all_chunks, query, model, top_k)
                    except Exception as exc:
                        st.error(f"Semantic search could not start: {exc}")
                        st.info("The first run downloads the model. Check your internet connection and retry.")

            tabs = []
            if mode in ("Both", "Exact words / phrase"):
                tabs.append(f"Exact matches ({sum(x['count'] for x in exact_results)})")
            if mode in ("Both", "Meaning (semantic)"):
                tabs.append(f"Related passages ({len(semantic_results)})")
            result_tabs = st.tabs(tabs)
            tab_no = 0

            if mode in ("Both", "Exact words / phrase"):
                with result_tabs[tab_no]:
                    if not exact_results:
                        st.info("No exact matches. Try a shorter phrase or use meaning-based search.")
                    for item in exact_results:
                        with st.expander(f"{item['book']} · PDF page {item['page']} · {item['count']} match(es)"):
                            for snippet in item["snippets"][:8]:
                                st.write("…" + snippet + "…")
                            if st.button("Bookmark this page", key=f"bm_exact_{item['book']}_{item['page']}"):
                                entry = {"book": item["book"], "page": item["page"], "text": item["snippets"][0]}
                                if entry not in st.session_state.bookmarks:
                                    st.session_state.bookmarks.append(entry)
                                st.toast("Page bookmarked")
                    st.caption("Page numbers refer to PDF pages, which may differ from printed textbook page numbers.")
                tab_no += 1

            if mode in ("Both", "Meaning (semantic)"):
                with result_tabs[tab_no]:
                    if not semantic_results:
                        st.info("No passages available for semantic search.")
                    for rank, item in enumerate(semantic_results, 1):
                        with st.expander(f"{rank}. {item['book']} · PDF page {item['page']} · relevance {item['score']:.3f}"):
                            st.write(item["text"])
                            if st.button("Bookmark this passage", key=f"bm_sem_{rank}_{item['book']}_{item['page']}"):
                                entry = {"book": item["book"], "page": item["page"], "text": item["text"]}
                                if entry not in st.session_state.bookmarks:
                                    st.session_state.bookmarks.append(entry)
                                st.toast("Passage bookmarked")

            st.divider()
            st.subheader("Use the retrieved passages with an AI assistant")
            st.caption("This version prepares source-grounded excerpts for an AI assistant. It does not invent an AI answer or require a paid API.")
            source_items = semantic_results[:6] if semantic_results else []
            if not source_items:
                for item in exact_results[:6]:
                    if item["snippets"]:
                        source_items.append({"book": item["book"], "page": item["page"], "text": item["snippets"][0]})
            if source_items:
                prompt = "Answer the question using only these textbook excerpts. Cite the book and PDF page for each claim. If the excerpts are insufficient, say so.\n\nQuestion: " + query + "\n\n"
                for item in source_items:
                    prompt += f"[{item['book']}, PDF page {item['page']}]\n{item['text']}\n\n"
                st.text_area("Copy these excerpts and prompt into your preferred AI assistant", value=prompt, height=240)
                st.caption("For a fully integrated generated explanation, a hosted language-model service would be needed; free hosting does not guarantee unlimited AI inference.")

    if st.session_state.bookmarks:
        st.divider()
        st.subheader(f"🔖 Saved passages ({len(st.session_state.bookmarks)})")
        for i, item in enumerate(st.session_state.bookmarks):
            with st.expander(f"{item['book']} · PDF page {item['page']}"):
                st.write(item["text"])
                if st.button("Remove bookmark", key=f"remove_{i}"):
                    st.session_state.bookmarks.pop(i)
                    st.rerun()
        export = "\n\n".join(
            f"{x['book']} — PDF page {x['page']}\n{x['text']}"
            for x in st.session_state.bookmarks
        )
        st.download_button("Download saved passages (.txt)", export, file_name="bookfinder_bookmarks.txt")
else:
    st.info("Add one or more PDFs above to begin.")
    st.markdown("""
    **Search options**
    - Exact search finds literal words and phrases.
    - Meaning search finds related passages even when your wording differs.
    - Bookmarks let you collect useful passages for revision.
    """)

st.divider()
st.caption("Privacy: PDFs are processed by the server hosting this app. Use only material you are entitled to upload. On a public cloud host, do not upload confidential documents.")
