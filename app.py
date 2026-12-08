import streamlit as st
import fitz, re, hashlib, hmac, json, os
import numpy as np
from datetime import datetime, timezone, timedelta
from sentence_transformers import SentenceTransformer
from supabase import create_client
import bcrypt
import google.generativeai as genai
from PIL import Image
import pytesseract
import io

st.set_page_config(page_title="BookFinder AI", page_icon="📚", layout="centered")
st.markdown("""<style>.block-container{max-width:900px;padding-top:1rem;padding-bottom:4rem}
h1{font-size:clamp(1.8rem,5vw,2.5rem)!important}.stButton button{min-height:2.7rem;border-radius:12px;width:100%}</style>""", unsafe_allow_html=True)
st.title("📚 BookFinder AI")
st.caption("Textbook search · AI study tools · Host-managed Q&A")

def config_value(section, key, default=""):
    try: return st.secrets[section][key]
    except Exception: return default

@st.cache_resource
def db_client():
    url=config_value("supabase","url")
    key=config_value("supabase","service_role_key")
    if not url or not key: return None
    return create_client(url,key)

def db():
    c=db_client()
    if c is None: st.error("Database not configured. Add Supabase credentials in Streamlit → Settings → Secrets."); st.stop()
    return c

def ai_ready():
    key=config_value("ai","gemini_api_key")
    if key:
        genai.configure(api_key=key)
        return True
    return False

def generate(prompt):
    if not ai_ready(): return "AI is not configured. Add a free-tier Gemini API key in Streamlit Secrets."
    try:
        model_name=config_value("ai","model","gemini-2.5-flash")
        response=genai.GenerativeModel(model_name).generate_content(prompt)
        return response.text or "No answer generated."
    except Exception as e:
        return f"AI unavailable or free-tier limit reached: {e}"

def now_utc(): return datetime.now(timezone.utc)
def parse_dt(s):
    if not s: return None
    return datetime.fromisoformat(s.replace("Z","+00:00"))

def signup(email,name,password,host_code=""):
    c=db()
    email=email.strip().lower()
    if not re.fullmatch(r"[^\s@]+@[^\s@]+\.[^\s@]+",email): return False,"Enter a valid email address."
    if not name.strip(): return False,"Enter your name."
    if len(password)<8 or len(password.encode("utf-8"))>72: return False,"Password must be 8–72 bytes long."
    if c.table("bf_users").select("id").eq("email",email).execute().data: return False,"Email already registered."
    configured_host=config_value("host","email","").strip().lower()
    role="student"
    if configured_host and email==configured_host:
        expected_code=config_value("host","registration_code","")
        if not expected_code: return False,"Host registration is not configured. Add host.registration_code in Streamlit Secrets."
        if not host_code or not hmac.compare_digest(host_code, expected_code):
            return False,"Host registration code is incorrect."
        role="host"
    hashed=bcrypt.hashpw(password.encode(),bcrypt.gensalt()).decode()
    c.table("bf_users").insert({"email":email,"display_name":name.strip(),"password_hash":hashed,"role":role}).execute()
    return True,"Account created. Please sign in."

def login(email,password):
    rows=db().table("bf_users").select("*").eq("email",email.strip().lower()).limit(1).execute().data
    if not rows:
        return None
    try:
        if not bcrypt.checkpw(password.encode(),rows[0]["password_hash"].encode()): return None
    except (ValueError, TypeError):
        return None
    row=rows[0]
    # Never grant host access solely because a user typed the configured host email.
    if row.get("role") == "host" and row.get("email") != config_value("host","email","").strip().lower():
        row["role"]="student"
    return row

if "user" not in st.session_state: st.session_state.user=None
if not st.session_state.user:
    tabs=st.tabs(["Sign in","Create student/host account"])
    with tabs[0]:
        with st.form("login"):
            email=st.text_input("Email")
            pw=st.text_input("Password",type="password")
            ok=st.form_submit_button("Sign in",type="primary")
        if ok:
            user=login(email,pw)
            if user: st.session_state.user=user; st.rerun()
            else: st.error("Email or password incorrect.")
    with tabs[1]:
        with st.form("signup"):
            name=st.text_input("Your name (required)")
            email2=st.text_input("Email address")
            pw2=st.text_input("Password (8–72 bytes)",type="password")
            is_host_email=email2.strip().lower()==config_value("host","email","").strip().lower() and bool(config_value("host","email",""))
            host_code=st.text_input("Host registration code",type="password",help="Required only for the configured host email.") if is_host_email else ""
            ok2=st.form_submit_button("Register")
        if ok2:
            success,msg=signup(email2,name,pw2,host_code)
            (st.success if success else st.error)(msg)
    st.stop()

user=st.session_state.user
with st.sidebar:
    st.write(f"Signed in: **{user['display_name']}**")
    st.caption("Host account" if user["role"]=="host" else "Student account")
    if st.button("Sign out"): st.session_state.user=None; st.rerun()
    st.divider()
    if user["role"]=="host": st.info("Host: manage questions, answer, verify, and set AI fallback.")

@st.cache_resource(show_spinner=False)
def embedding_model(): return SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
@st.cache_data(show_spinner="Extracting PDF text…")
def extract_pdf(raw):
    doc=fitz.open(stream=raw,filetype="pdf")
    return [re.sub(r"\\n{3,}","\\n\\n",re.sub(r"[ \\t]+"," ",p.get_text("text") or "")).strip() for p in doc]
def extract_pdf_ocr(raw):
    doc=fitz.open(stream=raw,filetype="pdf")
    pages=[]
    for p in doc:
        text=p.get_text("text") or ""
        if len(text.strip())<30:
            pix=p.get_pixmap(matrix=fitz.Matrix(2,2),alpha=False)
            text=pytesseract.image_to_string(Image.open(io.BytesIO(pix.tobytes("png"))))
        pages.append(text.strip())
    return pages
def chunks(book,pages):
    out=[]
    for i,txt in enumerate(pages):
        words=txt.split()
        for start in range(0,len(words),135):
            part=words[max(0,start-25):start+135]
            if part: out.append({"book":book,"page":i+1,"text":" ".join(part)})
    return out
def exact_search(pages,query):
    found=[]
    for book,txts in pages.items():
        for i,txt in enumerate(txts):
            n=txt.casefold().count(query.casefold())
            if n: found.append({"book":book,"page":i+1,"count":n,"text":txt[:3500]})
    return found
def semantic_search(items,q,k):
    if not items: return []
    try:
        model=embedding_model()
        vectors=model.encode([x["text"] for x in items],normalize_embeddings=True)
        qv=model.encode([q],normalize_embeddings=True)[0]
        scores=np.dot(vectors,qv)
    except Exception:
        # Lightweight lexical fallback if model download or RAM is unavailable.
        terms=set(re.findall(r"\w+",q.casefold()))
        scores=np.array([len(terms & set(re.findall(r"\w+",x["text"].casefold()))) / max(1,len(terms)) for x in items])
    return [{**items[int(i)],"score":float(scores[int(i)])} for i in np.argsort(scores)[::-1][:k]]
def context_for(question,lib):
    passages=[]
    for title,pages in lib.items(): passages += chunks(title,pages)
    if not passages: return ""
    try: selected=semantic_search(passages,question,5)
    except Exception: selected=passages[:5]
    return "\\n\\n".join(f"[{p['book']} · PDF page {p['page']}]\\n{p['text']}" for p in selected)

# Study dashboard and features
c=db()
my_questions=c.table("bf_questions").select("*").eq("student_id",user["id"]).execute().data if user["role"]=="student" else []
all_questions=c.table("bf_questions").select("*").execute().data
if user["role"]=="student":
    st.subheader("📊 My study dashboard")
    a,b,d=st.columns(3)
    a.metric("Questions submitted",len(my_questions))
    b.metric("Answered",sum(q["status"]=="answered" for q in my_questions))
    d.metric("Pending",sum(q["status"]=="pending" for q in my_questions))
    with st.expander("My recent questions"):
        for q in sorted(my_questions,key=lambda x:x["created_at"],reverse=True)[:10]:
            st.write(f"**{q['question']}** · {q['status']}")
            if q.get("answer"): st.write(q["answer"])

pages={}
with st.expander("📂 Add PDF textbooks (includes OCR for scans)",expanded=True):
    uploads=st.file_uploader("Upload PDF(s)",type=["pdf"],accept_multiple_files=True)
    use_ocr=st.checkbox("Run OCR on pages with little/no selectable text",value=True)
    if st.button("Load PDFs",disabled=not uploads):
        for f in uploads:
            raw=f.getvalue()
            text_pages=extract_pdf_ocr(raw) if use_ocr else extract_pdf(raw)
            pages[f.name]=text_pages
        st.session_state["bf_pages"]=pages
        st.success(f"Loaded {len(pages)} PDF(s) for this session.")
if "bf_pages" in st.session_state: pages=st.session_state["bf_pages"]

if pages:
    with st.expander("🔎 Search textbook passages",expanded=True):
        query=st.text_input("Search word, phrase, or concept")
        search_type=st.radio("Search method",["Exact phrase","Semantic meaning","Both"],horizontal=True)
        k=st.slider("Semantic result count",3,12,5)
        if st.button("Search",disabled=not query.strip()):
            exact=exact_search(pages,query) if search_type in ("Exact phrase","Both") else []
            semantic=[]
            if search_type in ("Semantic meaning","Both"):
                all_chunks=[]
                for title,txts in pages.items(): all_chunks+=chunks(title,txts)
                if all_chunks:
                    with st.spinner("Ranking passages…"): semantic=semantic_search(all_chunks,query,k)
            if exact:
                st.markdown("**Exact matches**")
                for e in exact: st.write(f"{e['book']} · PDF page {e['page']} · {e['count']} hit(s)"); st.write(e["text"][:1000])
            if semantic:
                st.markdown("**Meaning-based passages**")
                for i,e in enumerate(semantic):
                    with st.expander(f"{i+1}. {e['book']} · PDF page {e['page']} · {e['score']:.2f}"):
                        st.write(e["text"])
            context="\\n\\n".join(f"[{x['book']}, page {x['page']}] {x['text']}" for x in (semantic or exact)[:5])
            if context:
                st.subheader("✨ AI explanation (grounded in retrieved textbook text)")
                if st.button("Explain this topic"):
                    st.write(generate("Explain clearly for a student, using ONLY these excerpts. Cite book and PDF page. Say when excerpts do not contain the answer.\\nQuestion: "+query+"\\n\\n"+context))
                with st.expander("Generate study cards / MCQs"):
                    mode=st.selectbox("Choose study material",["Flashcards","Multiple-choice questions"])
                    count=st.slider("Number of items",3,10,5,key="itemcount")
                    if st.button("Generate study material"):
                        prompt=("Using ONLY textbook excerpts, create "+str(count)+" "+mode+". Output clean Markdown, with answers and brief explanations. For MCQs use 4 options and clearly mark correct answer. Cite PDF page.\\n\\n"+context)
                        st.markdown(generate(prompt))

    st.subheader("🖍️ PDF highlights and notes")
    selected=st.selectbox("Book",list(pages.keys()))
    page_num=st.number_input("PDF page number",min_value=1,max_value=len(pages[selected]),value=1)
    exact_text=st.text_input("Text to highlight (must appear exactly on page)")
    note=st.text_area("Note for this highlight")
    if st.button("Create annotated PDF"):
        try:
            source=next(f.getvalue() for f in uploads if f.name==selected) if uploads else None
            if source is None: st.error("For annotation, re-upload the selected PDF in the uploader above.")
            else:
                doc=fitz.open(stream=source,filetype="pdf"); page=doc[int(page_num)-1]
                if exact_text.strip():
                    rects=page.search_for(exact_text)
                    if not rects: st.warning("Text not found on page. OCR text cannot be highlighted as selectable PDF text.")
                    else:
                        annot=page.add_highlight_annot(rects); annot.set_info(content=note); annot.update()
                output=doc.tobytes(); st.download_button("Download annotated PDF",output,file_name="bookfinder_annotated.pdf")
        except Exception as e: st.error(f"Annotation failed: {e}")

    st.subheader("📝 Save textbook notes to your account")
    with st.form("save_note"):
        note_book=st.selectbox("Textbook for note",list(pages.keys()),key="note_book")
        note_page=st.number_input("Page",min_value=1,max_value=len(pages[note_book]),value=1,key="note_page")
        note_quote=st.text_input("Highlighted passage (optional)",key="note_quote")
        note_body=st.text_area("Your note",key="note_body")
        save_note=st.form_submit_button("Save note")
    if save_note:
        if not note_body.strip(): st.warning("Write a note before saving.")
        else:
            c.table("bf_notes").insert({"user_id":user["id"],"book_name":note_book,"page_number":int(note_page),"highlighted_text":note_quote.strip(),"note":note_body.strip()}).execute()
            st.success("Note saved to your account.")

with st.expander("📚 My saved notes (available across sessions)"):
    saved_notes=c.table("bf_notes").select("*").eq("user_id",user["id"]).order("created_at",desc=True).limit(50).execute().data
    if not saved_notes: st.caption("No saved notes yet.")
    for saved in saved_notes:
        st.markdown(f"**{saved['book_name']} · page {saved['page_number']}**")
        if saved.get("highlighted_text"): st.caption(saved["highlighted_text"])
        st.write(saved["note"])
        if st.button("Delete note",key=f"note_del_{saved['id']}"):
            c.table("bf_notes").delete().eq("id",saved["id"]).eq("user_id",user["id"]).execute(); st.rerun()

st.divider()
st.subheader("🙋 Ask the host")
timeout= int(config_value("host","timeout_minutes","15"))
try:
    persisted_settings=c.table("bf_settings").select("*").eq("id","global").limit(1).execute().data
    if persisted_settings:
        timeout=int(persisted_settings[0].get("timeout_minutes",timeout))
        fallback_default=bool(persisted_settings[0].get("ai_fallback",True))
    else: fallback_default=True
except Exception: fallback_default=True
if user["role"]=="student":
    with st.form("askhost"):
        qtext=st.text_area("Your question (your registered name is attached privately)",max_chars=1200)
        submitted=st.form_submit_button("Submit question",type="primary")
    if submitted and qtext.strip():
        c.table("bf_questions").insert({"student_id":user["id"],"student_name":user["display_name"],"question":qtext.strip(),"status":"pending","created_at":now_utc().isoformat(),"timeout_minutes":timeout}).execute()
        st.success("Question submitted. Host gets priority; AI fallback may answer after the timeout.")
else:
    st.subheader("🛠️ Host control panel")
    with st.form("hostsettings"):
        mins=st.selectbox("AI fallback timeout",["5","15","30","60"],index=1)
        fallback=st.checkbox("Allow AI fallback after timeout",value=fallback_default)
        save=st.form_submit_button("Save host settings")
    if save:
        c.table("bf_settings").upsert({"id":"global","timeout_minutes":int(mins),"ai_fallback":fallback}).execute()
        st.session_state["host_timeout"]=int(mins); st.session_state["host_fallback"]=fallback; st.success("Saved host settings for new questions.")
        st.rerun()
    mins=int(st.session_state.get("host_timeout",timeout))
    fallback=bool(st.session_state.get("host_fallback",fallback_default))
    for q in sorted(all_questions,key=lambda x:(x["status"]!="pending",x["created_at"])):
        with st.expander(f"{q['student_name']} · {q['status']} · {q['question'][:90]}"):
            st.write(q["question"])
            if q.get("answer"): st.write("Current answer:",q["answer"])
            answer=st.text_area("Host answer / edit",value=q.get("answer") or "",key=f"answer_{q['id']}")
            col1,col2,col3=st.columns(3)
            if col1.button("Save answer",key=f"save_{q['id']}"):
                c.table("bf_questions").update({"answer":answer,"status":"answered","answered_by":"host","answered_at":now_utc().isoformat(),"verified":False}).eq("id",q["id"]).execute(); st.rerun()
            if col2.button("Verify answer",key=f"verify_{q['id']}"):
                c.table("bf_questions").update({"verified":True}).eq("id",q["id"]).execute(); st.rerun()
            if col3.button("Delete question",key=f"del_{q['id']}"):
                c.table("bf_questions").delete().eq("id",q["id"]).execute(); st.rerun()
            created=parse_dt(q["created_at"])
            due=created+timedelta(minutes=int(q.get("timeout_minutes") or mins))
            if q["status"]=="pending" and now_utc()>=due and fallback:
                if st.button("Run AI fallback now",key=f"fallback_{q['id']}"):
                    libtext=context_for(q["question"],pages)
                    aianswer=generate("Answer student question using only retrieved textbook passages. Cite page numbers and acknowledge uncertainty.\\nQuestion: "+q["question"]+"\\n\\n"+libtext)
                    c.table("bf_questions").update({"answer":aianswer,"status":"answered","answered_by":"AI","answered_at":now_utc().isoformat(),"verified":False}).eq("id",q["id"]).execute(); st.rerun()

st.caption("Privacy: students' names are visible to the host, not displayed in public question lists. Uploaded PDFs are session-only. AI and free service quotas may change.")
