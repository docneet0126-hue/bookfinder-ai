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
import pandas as pd

st.set_page_config(page_title="BookFinder AI", page_icon="📚", layout="centered")
st.markdown("""<style>.block-container{max-width:900px;padding-top:1rem;padding-bottom:4rem}
h1{font-size:clamp(1.8rem,5vw,2.5rem)!important}.stButton button{min-height:2.7rem;border-radius:12px;width:100%}
[data-testid="stToolbar"],[data-testid="stAppDeployButton"],[data-testid="stMainMenu"],#MainMenu,footer{display:none!important}</style>""", unsafe_allow_html=True)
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
            host_code=st.text_input("Host registration code (leave blank if you are a student)",type="password",help="Only needed when registering the host email configured in Secrets.")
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
def extract_pdf(raw):
    doc=fitz.open(stream=raw,filetype="pdf")
    return [re.sub(r"\n{3,}","\n\n",re.sub(r"[ \t]+"," ",p.get_text("text") or "")).strip() for p in doc]
def preprocess_ocr_image(image):
    """Prepare a page image for OCR without requiring OpenCV."""
    from PIL import ImageOps, ImageEnhance, ImageFilter
    image=ImageOps.grayscale(image)
    image=ImageOps.autocontrast(image, cutoff=1)
    image=ImageEnhance.Sharpness(image).enhance(1.4)
    image=image.filter(ImageFilter.MedianFilter(size=3))
    # Adaptive-like global threshold works well for clean textbook scans.
    image=image.point(lambda px: 255 if px > 175 else 0)
    return image

def ocr_page_data(page, dpi=240):
    """Return OCR text and word boxes in PDF page coordinates, plus confidence."""
    pix=page.get_pixmap(dpi=dpi,alpha=False)
    image=Image.open(io.BytesIO(pix.tobytes("png")))
    prepared=preprocess_ocr_image(image)
    config="--oem 3 --psm 6"
    data=pytesseract.image_to_data(prepared,config=config,output_type=pytesseract.Output.DICT)
    words=[]; text_parts=[]; confidences=[]
    sx=page.rect.width/max(1,pix.width); sy=page.rect.height/max(1,pix.height)
    for i,word in enumerate(data.get("text",[])):
        word=(word or "").strip()
        try: conf=float(data["conf"][i])
        except (ValueError,TypeError,KeyError): conf=-1
        if word and conf>=0:
            x,y,w,h=(int(data[k][i]) for k in ("left","top","width","height"))
            words.append({"text":word,"confidence":conf,
                "rect":[x*sx,y*sy,(x+w)*sx,(y+h)*sy]})
            text_parts.append(word); confidences.append(conf)
    text=" ".join(text_parts).strip()
    avg_conf=sum(confidences)/len(confidences) if confidences else 0
    # Retry sparse or low-confidence output using Tesseract's sparse-text mode.
    if len(text)<30 or avg_conf<38:
        retry=pytesseract.image_to_data(prepared,config="--oem 3 --psm 11",
            output_type=pytesseract.Output.DICT)
        retry_words=[]; retry_text=[]; retry_conf=[]
        for i,word in enumerate(retry.get("text",[])):
            word=(word or "").strip()
            try: conf=float(retry["conf"][i])
            except (ValueError,TypeError,KeyError): conf=-1
            if word and conf>=0:
                x,y,w,h=(int(retry[k][i]) for k in ("left","top","width","height"))
                retry_words.append({"text":word,"confidence":conf,
                    "rect":[x*sx,y*sy,(x+w)*sx,(y+h)*sy]})
                retry_text.append(word); retry_conf.append(conf)
        retry_joined=" ".join(retry_text).strip()
        retry_avg=sum(retry_conf)/len(retry_conf) if retry_conf else 0
        if len(retry_joined)>len(text) or retry_avg>avg_conf:
            text,words,avg_conf=retry_joined,retry_words,retry_avg
    return {"text":text,"words":words,"confidence":round(avg_conf,1)}

def extract_pdf_ocr(raw):
    doc=fitz.open(stream=raw,filetype="pdf")
    pages=[]
    for p in doc:
        text=(p.get_text("text") or "").strip()
        if len(text)<30:
            result=ocr_page_data(p)
            text=result["text"]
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
@st.cache_data(show_spinner=False,max_entries=24,ttl=3600)
def cached_passage_vectors(texts):
    return embedding_model().encode(list(texts),normalize_embeddings=True)

def semantic_search(items,q,k):
    if not items: return []
    try:
        vectors=cached_passage_vectors(tuple(x["text"] for x in items))
        qv=embedding_model().encode([q],normalize_embeddings=True)[0]
        scores=np.dot(vectors,qv)
    except Exception:
        terms=set(re.findall(r"\\w+",q.casefold()))
        scores=np.array([len(terms & set(re.findall(r"\\w+",x["text"].casefold()))) / max(1,len(terms)) for x in items])
    return [{**items[int(i)],"score":float(scores[int(i)])} for i in np.argsort(scores)[::-1][:k]]

def context_for(question,lib):
    passages=[]
    for title,pages in lib.items(): passages += chunks(title,pages)
    if not passages: return ""
    try: selected=semantic_search(passages,question,5)
    except Exception: selected=passages[:5]
    return "\n\n".join(f"[{p['book']} · PDF page {p['page']}]\n{p['text']}" for p in selected)



@st.cache_data(show_spinner="Retrieving passages from the shared PDF library…",max_entries=12,ttl=1800)
def shared_library_context(question, document_rows):
    passages=[]
    for row in document_rows:
        try:
            extracted=get_pages(row["storage_path"],True)
            passages.extend(chunks(row["title"],extracted))
        except Exception:
            continue
    if not passages: return ""
    q=question.casefold().strip()
    exact=[p for p in passages if q and q in p["text"].casefold()]
    try: ranked=semantic_search(passages,question,7)
    except Exception: ranked=passages[:7]
    selected=[]; seen=set()
    for p in exact[:4]+ranked:
        key=(p["book"],p["page"],p["text"])
        if key not in seen:
            seen.add(key); selected.append(p)
        if len(selected)>=8: break
    return "\\n\\n".join(f"[{p['book']} · PDF page {p['page']}]\\n{p['text']}" for p in selected)

# ---------- Shared PDF library (Supabase Storage) ----------
BUCKET="bookfinder-pdfs"

def list_docs():
    return db().table("bf_documents").select("*").order("created_at",desc=True).execute().data

@st.cache_data(show_spinner="Downloading PDF…",max_entries=2,ttl=1800)
def fetch_pdf(path):
    return db_client().storage.from_(BUCKET).download(path)

@st.cache_data(show_spinner="Reading PDF text (OCR can take a while)…",max_entries=6)
def get_pages(path,use_ocr):
    raw=fetch_pdf(path)
    return extract_pdf_ocr(raw) if use_ocr else extract_pdf(raw)

@st.cache_data(show_spinner=False,max_entries=40,ttl=1800)
def render_page(path,page_no,dpi=110):
    doc=fitz.open(stream=fetch_pdf(path),filetype="pdf")
    return doc[page_no-1].get_pixmap(dpi=dpi).tobytes("png")

MAX_PDF_BYTES=50*1024*1024
MAX_PDF_PAGES=1500

def share_pdf(f,user):
    raw=f.getvalue()
    if not raw or len(raw)>MAX_PDF_BYTES:
        raise ValueError("PDF must be non-empty and no larger than 50 MB.")
    try: doc=fitz.open(stream=raw,filetype="pdf")
    except Exception as e: raise ValueError("The uploaded file is not a valid PDF.") from e
    n=len(doc)
    if n<1 or n>MAX_PDF_PAGES:
        raise ValueError(f"PDF must contain 1–{MAX_PDF_PAGES} pages.")
    digest=hashlib.sha256(raw).hexdigest()
    if db().table("bf_documents").select("id").eq("file_hash",digest).limit(1).execute().data: return False
    path=digest+".pdf"; storage=db().storage.from_(BUCKET)
    storage.upload(path,raw,{"content-type":"application/pdf","upsert":"true"})
    try:
        db().table("bf_documents").insert({"title":f.name,"file_hash":digest,"storage_path":path,"uploaded_by":user["id"],"uploader_name":user["display_name"],"page_count":n}).execute()
    except Exception:
        try: storage.remove([path])
        except Exception: pass
        raise
    return True

def delete_doc(d):
    db().storage.from_(BUCKET).remove([d["storage_path"]])
    db().table("bf_documents").delete().eq("id",d["id"]).execute()
    fetch_pdf.clear(); get_pages.clear(); render_page.clear()
    try: shared_library_context.clear()
    except Exception: pass

# ---------- Flashcards ----------
def clean(v):
    if v is None or (isinstance(v,float) and pd.isna(v)): return ""
    return str(v).strip()

def make_cards(text,count,book_names,default_book):
    raw=generate("Create exactly "+str(count)+" study flashcards using ONLY the textbook excerpts below. "
        "Return ONLY a JSON array with no markdown fences and no commentary. Each item must be an object: "
        '{"front": "a question or term", "back": "a concise, accurate answer", "book": "book name from the excerpt tag", "page": PDF page number as an integer}. '
        "Do not invent facts that are not in the excerpts.\n\n"+text)
    s,e=raw.find("["),raw.rfind("]")
    if s==-1 or e<=s: raise ValueError(raw[:300])
    cards=[]
    for item in json.loads(raw[s:e+1]):
        front,back=clean(item.get("front")),clean(item.get("back"))
        if not front or not back: continue
        book=clean(item.get("book"))
        try: page=int(item.get("page"))
        except (TypeError,ValueError): page=None
        cards.append({"keep":True,"front":front,"back":back,"book":book if book in book_names else default_book,"page":page if page and page>=1 else None})
    if not cards: raise ValueError("No usable flashcards were returned. Try again.")
    return cards

# Study dashboard and features
c=db()
my_questions=c.table("bf_questions").select("*").eq("student_id",user["id"]).execute().data if user["role"]=="student" else []
all_questions=c.table("bf_questions").select("*").execute().data
if user["role"]=="student":
    st.subheader("📊 My study dashboard")
    try: fc_total=c.table("bf_flashcards").select("id",count="exact").eq("user_id",user["id"]).limit(1).execute().count or 0
    except Exception: fc_total=0
    a,b,d,e=st.columns(4)
    a.metric("Questions submitted",len(my_questions))
    b.metric("Answered",sum(q["status"]=="answered" for q in my_questions))
    d.metric("Pending",sum(q["status"]=="pending" for q in my_questions))
    e.metric("Flashcards saved",fc_total)
    try:
        mastered_total=c.table("bf_flashcards").select("id",count="exact").eq("user_id",user["id"]).eq("mastered",True).limit(1).execute().count or 0
        st.caption(f"Mastered flashcards: {mastered_total} / {fc_total}")
    except Exception: st.caption("Apply the flashcard progress migration to enable mastered-card tracking.")
    with st.expander("My recent questions"):
        for q in sorted(my_questions,key=lambda x:x["created_at"],reverse=True)[:10]:
            st.write(f"**{q['question']}** · {q['status']}")
            if q.get("answer"): st.write(q["answer"])

pages={}
with st.expander("📂 Shared PDF library (visible to host and students)",expanded=True):
    st.caption("PDFs uploaded here are stored on the server and can be opened by every signed-in user. Do not upload confidential material or books you are not allowed to share.")
    uploads=st.file_uploader("Upload PDF(s) to the shared library",type=["pdf"],accept_multiple_files=True)
    if st.button("Upload to shared library",disabled=not uploads):
        added=0
        for f in uploads:
            try: added+=int(share_pdf(f,user))
            except Exception as e: st.error(f"{f.name}: upload failed — {e}")
        st.success(f"Added {added} new PDF(s). Files already in the library are skipped.")
    docs=list_docs()
    docmap={d["id"]:d for d in docs}
    if not docs: st.info("The library is empty. Upload a PDF to begin.")
    else:
        st.session_state["sel_docs"]=[i for i in st.session_state.get("sel_docs",[]) if i in docmap]
        st.multiselect("Choose PDFs to search and study",list(docmap),key="sel_docs",
            format_func=lambda i:f"{docmap[i]['title']} · {docmap[i]['page_count']} pp · added by {docmap[i]['uploader_name']}")
        use_ocr=st.checkbox("Run OCR on pages with little/no selectable text (slower)",value=True)
        if st.button("Load selected PDFs",disabled=not st.session_state["sel_docs"]):
            loaded,mapping={},{}
            for i in st.session_state["sel_docs"]:
                d=docmap[i]
                name=d["title"] if d["title"] not in loaded else f"{d['title']} ({i[:4]})"
                loaded[name]=get_pages(d["storage_path"],use_ocr); mapping[name]=d
            st.session_state["bf_pages"]=loaded; st.session_state["bf_docmap"]=mapping
            st.success(f"Loaded {len(loaded)} PDF(s) for searching, flashcards and AI answers.")
if "bf_pages" in st.session_state: pages=st.session_state["bf_pages"]

if docs:
    with st.expander("📖 Read a PDF (with in-reader search and highlights)",expanded=False):
        if st.session_state.get("view_doc") not in docmap: st.session_state.pop("view_doc",None)
        vd=st.selectbox("PDF",list(docmap),format_func=lambda i:docmap[i]["title"],key="view_doc")
        vtotal=max(1,int(docmap[vd]["page_count"] or 1))
        reader_query=st.text_input("Find a word or phrase in this PDF",key="reader_query")
        if reader_query.strip() and st.button("Find in PDF",key="reader_find"):
            hits=[]; raw=fetch_pdf(docmap[vd]["storage_path"]); rdoc=fitz.open(stream=raw,filetype="pdf")
            target=[x.casefold() for x in re.findall(r"\\w+",reader_query)]
            for page_idx,page in enumerate(rdoc):
                rects=page.search_for(reader_query.strip()); method="Text"
                if not rects:
                    try:
                        words=ocr_page_data(page,dpi=200)["words"]; tokens=[w["text"].casefold() for w in words]
                        for start in range(max(0,len(tokens)-len(target)+1)):
                            if target and tokens[start:start+len(target)]==target:
                                subset=words[start:start+len(target)]
                                rects.append(fitz.Rect(min(w["rect"][0] for w in subset),min(w["rect"][1] for w in subset),
                                    max(w["rect"][2] for w in subset),max(w["rect"][3] for w in subset)))
                        method="OCR"
                    except Exception: rects=[]
                if rects: hits.append({"page":page_idx+1,"count":len(rects),"method":method})
            st.session_state["reader_hits"]=hits; st.session_state["reader_hit_doc"]=vd
            st.session_state["reader_hit_query"]=reader_query.strip(); st.session_state["reader_hit_index"]=0
        hits=st.session_state.get("reader_hits",[]) if st.session_state.get("reader_hit_doc")==vd and st.session_state.get("reader_hit_query")==reader_query.strip() else []
        if reader_query.strip() and hits:
            st.caption(f"{sum(h['count'] for h in hits)} match(es) on {len(hits)} page(s).")
            idx=st.selectbox("Jump to search result",range(len(hits)),format_func=lambda i:f"Page {hits[i]['page']} · {hits[i]['count']} hit(s) · {hits[i]['method']}",key="reader_result_select")
            vp=int(hits[idx]["page"])
        else:
            vp=int(st.number_input("PDF page",min_value=1,max_value=vtotal,value=1,key="view_page"))
        try:
            raw=fetch_pdf(docmap[vd]["storage_path"]); viewdoc=fitz.open(stream=raw,filetype="pdf"); page=viewdoc[vp-1]
            query=reader_query.strip() if hits else ""; rects=page.search_for(query) if query else []
            if query and not rects:
                try:
                    words=ocr_page_data(page,dpi=200)["words"]; target=[x.casefold() for x in re.findall(r"\\w+",query)]
                    tokens=[w["text"].casefold() for w in words]
                    for start in range(max(0,len(tokens)-len(target)+1)):
                        if target and tokens[start:start+len(target)]==target:
                            subset=words[start:start+len(target)]
                            rects.append(fitz.Rect(min(w["rect"][0] for w in subset),min(w["rect"][1] for w in subset),
                                max(w["rect"][2] for w in subset),max(w["rect"][3] for w in subset)))
                except Exception: pass
            for rect in rects:
                annot=page.add_highlight_annot(rect); annot.update()
            st.image(page.get_pixmap(dpi=110,alpha=False).tobytes("png"))
        except Exception as e: st.error(f"Could not display this page: {e}")
        try: st.download_button("Download original PDF",fetch_pdf(docmap[vd]["storage_path"]),file_name=docmap[vd]["title"],mime="application/pdf",key="dl_original")
        except Exception: pass
    removable=[d for d in docs if user["role"]=="host" or d["uploaded_by"]==user["id"]]
    if removable:
        with st.expander("🗑️ Remove PDFs from the library"):
            st.caption("Hosts can remove any PDF; students can remove only their own uploads.")
            for d in removable:
                if st.button(f"Delete “{d['title']}”",key=f"deldoc_{d['id']}"): delete_doc(d); st.rerun()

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
            top=(semantic or exact)[:5]
            st.session_state["bf_search"]={"query":query,"exact":exact,"semantic":semantic,
                "context":"\n\n".join(f"[{x['book']}, page {x['page']}] {x['text']}" for x in top),
                "sources":[(x["book"],x["page"]) for x in top]}
            st.session_state.pop("bf_explain",None); st.session_state.pop("bf_mcq",None)
        res=st.session_state.get("bf_search")
        if res:
            if not res["exact"] and not res["semantic"]: st.info("No matches found for that search.")
            if res["exact"]:
                st.markdown("**Exact matches**")
                for e in res["exact"]: st.write(f"{e['book']} · PDF page {e['page']} · {e['count']} hit(s)"); st.write(e["text"][:1000])
            if res["semantic"]:
                st.markdown("**Meaning-based passages**")
                for i,e in enumerate(res["semantic"]):
                    with st.expander(f"{i+1}. {e['book']} · PDF page {e['page']} · {e['score']:.2f}"):
                        st.write(e["text"])
            if res["context"]:
                st.subheader("✨ AI explanation (grounded in retrieved textbook text)")
                if st.button("Explain this topic"):
                    with st.spinner("Asking Gemini…"):
                        st.session_state["bf_explain"]=generate("Explain clearly for a student, using ONLY these excerpts. Cite book and PDF page. Say when excerpts do not contain the answer.\nQuestion: "+res["query"]+"\n\n"+res["context"])
                if st.session_state.get("bf_explain"): st.write(st.session_state["bf_explain"])
                with st.expander("Generate multiple-choice questions"):
                    count=st.slider("Number of questions",3,10,5,key="mcq_count")
                    if st.button("Generate MCQs"):
                        with st.spinner("Asking Gemini…"):
                            st.session_state["bf_mcq"]=generate("Using ONLY these textbook excerpts, create "+str(count)+" multiple-choice questions. Output clean Markdown with 4 options each, clearly mark the correct answer, add a brief explanation and cite the PDF page.\n\n"+res["context"])
                    if st.session_state.get("bf_mcq"): st.markdown(st.session_state["bf_mcq"])
                st.caption("To save flashcards from these results, use the Flashcards section below.")

    st.subheader("🃏 Flashcards")
    with st.expander("Generate flashcards",expanded=True):
        if st.session_state.get("fc_msg"): st.success(st.session_state.pop("fc_msg"))
        fc_src=st.radio("Create cards from",["Pages of a book","Latest search results"],horizontal=True,key="fc_src")
        fc_text,fc_book="",""
        if fc_src=="Pages of a book":
            fc_book=st.selectbox("Book",list(pages.keys()),key="fc_book")
            total=len(pages[fc_book])
            col_a,col_b=st.columns(2)
            p1=int(col_a.number_input("From page",min_value=1,max_value=total,value=1,key="fc_p1"))
            p2=int(col_b.number_input("To page",min_value=1,max_value=total,value=min(total,3),key="fc_p2"))
            if p2<p1: st.warning("'To page' must be the same as or after 'From page'.")
            else: fc_text="\n\n".join(f"[{fc_book}, PDF page {i}]\n{pages[fc_book][i-1]}" for i in range(p1,p2+1))
            if p2>=p1 and not fc_text.strip(): st.warning("These pages have no readable text. Enable OCR when loading the PDF.")
        else:
            last=st.session_state.get("bf_search")
            if not last or not last["context"]: st.info("Run a search first, then come back here.")
            else: fc_text=last["context"]; fc_book=last["sources"][0][0]
        n_cards=st.slider("Number of flashcards",3,15,6,key="fc_n")
        if st.button("Generate flashcards",disabled=not fc_text.strip()):
            try:
                with st.spinner("Generating flashcards…"):
                    st.session_state["fc_draft"]=make_cards(fc_text[:12000],n_cards,list(pages.keys()),fc_book)
                st.session_state["fc_gen"]=st.session_state.get("fc_gen",0)+1
            except Exception as e: st.error(f"Could not generate flashcards: {e}")
        draft=st.session_state.get("fc_draft")
        if draft:
            st.caption("Review the cards, edit any text, untick cards you do not want, then save.")
            edited=st.data_editor(pd.DataFrame(draft)[["keep","front","back","book","page"]],key=f"fc_editor_{st.session_state.get('fc_gen',0)}",hide_index=True,
                column_config={"keep":st.column_config.CheckboxColumn("Keep"),"page":st.column_config.NumberColumn("Page",format="%d")})
            if st.button("💾 Save selected flashcards"):
                rows=[]
                for _,r in edited.iterrows():
                    front,back=clean(r["front"]),clean(r["back"])
                    if bool(r["keep"]) and front and back:
                        pg=r["page"]
                        rows.append({"user_id":user["id"],"book_name":clean(r["book"]) or "General",
                            "page_number":int(pg) if pd.notna(pg) and int(pg)>=1 else None,"front":front,"back":back})
                if not rows: st.warning("No cards are ticked.")
                else:
                    try:
                        c.table("bf_flashcards").insert(rows).execute()
                        st.session_state.pop("fc_draft",None)
                        st.session_state["fc_msg"]=f"Saved {len(rows)} flashcard(s) to your account."
                        st.rerun()
                    except Exception as e: st.error(f"Could not save flashcards: {e}")

    st.subheader("🖍️ PDF highlights and notes")
    selected=st.selectbox("Book",list(pages.keys()))
    page_num=st.number_input("PDF page number",min_value=1,max_value=len(pages[selected]),value=1)
    exact_text=st.text_input("Text to highlight (must appear exactly on page)")
    note=st.text_area("Note for this highlight")
    if st.button("Create annotated PDF"):
        try:
            source=fetch_pdf(st.session_state["bf_docmap"][selected]["storage_path"])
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

with st.expander("🃏 My saved flashcards (available across sessions)"):
    try: cards=c.table("bf_flashcards").select("*").eq("user_id",user["id"]).order("created_at",desc=True).limit(500).execute().data
    except Exception as e: cards=[]; st.error(f"Could not load flashcards: {e}")
    if not cards: st.caption("No saved flashcards yet.")
    else:
        flt=st.selectbox("Filter by book",["All books"]+sorted({x["book_name"] for x in cards}),key="fc_filter")
        shown=[x for x in cards if flt=="All books" or x["book_name"]==flt]
        view=st.radio("View",["Study mode","List"],horizontal=True,key="fc_view")
        if view=="List":
            for x in shown:
                st.markdown(f"**{x['front']}**"); st.write(x["back"])
                st.caption(f"{x['book_name']}"+(f" · PDF page {x['page_number']}" if x.get("page_number") else ""))
                mastered=bool(x.get("mastered",False))
                toggled=st.checkbox("Mastered",value=mastered,key=f"fc_master_{x['id']}")
                if toggled!=mastered:
                    c.table("bf_flashcards").update({"mastered":toggled,"mastered_at":now_utc().isoformat() if toggled else None}).eq("id",x["id"]).eq("user_id",user["id"]).execute(); st.rerun()
                with st.expander("Edit card"):
                    ef=st.text_input("Front",value=x["front"],key=f"fc_edit_front_{x['id']}")
                    eb=st.text_area("Back",value=x["back"],key=f"fc_edit_back_{x['id']}")
                    ebook=st.text_input("Book",value=x["book_name"],key=f"fc_edit_book_{x['id']}")
                    epage=st.number_input("Page (0 means unspecified)",min_value=0,max_value=100000,value=int(x.get("page_number") or 0),key=f"fc_edit_page_{x['id']}")
                    if st.button("Save changes",key=f"fc_edit_save_{x['id']}"):
                        if ef.strip() and eb.strip():
                            c.table("bf_flashcards").update({"front":ef.strip(),"back":eb.strip(),"book_name":ebook.strip() or "General","page_number":int(epage) if epage>0 else None}).eq("id",x["id"]).eq("user_id",user["id"]).execute(); st.success("Card updated."); st.rerun()
                        else: st.warning("Front and back cannot be empty.")
                if st.button("Delete card",key=f"fcdel_{x['id']}"):
                    c.table("bf_flashcards").delete().eq("id",x["id"]).eq("user_id",user["id"]).execute(); st.rerun()
                st.divider()
        else:
            i=st.session_state.get("fc_i",0)%len(shown)
            x=shown[i]
            st.markdown(f"**Card {i+1} of {len(shown)}**")
            st.caption("Mastered" if x.get("mastered",False) else "Not mastered yet")
            st.info(x["front"])
            if st.session_state.get("fc_show"):
                st.success(x["back"])
                st.caption(f"{x['book_name']}"+(f" · PDF page {x['page_number']}" if x.get("page_number") else ""))
            b1,b2,b3=st.columns(3)
            if b1.button("Previous",key="fc_prev"): st.session_state["fc_i"]=i-1; st.session_state["fc_show"]=False; st.rerun()
            if b2.button("Show answer",key="fc_reveal"): st.session_state["fc_show"]=True; st.rerun()
            if b3.button("Next",key="fc_next"): st.session_state["fc_i"]=i+1; st.session_state["fc_show"]=False; st.rerun()
            if st.button("Mark mastered" if not x.get("mastered",False) else "Mark not mastered",key=f"fc_study_master_{x['id']}"):
                new_status=not bool(x.get("mastered",False))
                c.table("bf_flashcards").update({"mastered":new_status,"mastered_at":now_utc().isoformat() if new_status else None}).eq("id",x["id"]).eq("user_id",user["id"]).execute(); st.rerun()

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
                    try: libtext=shared_library_context(q["question"],tuple(list_docs()))
                    except Exception as retrieval_error:
                        libtext=""
                        st.warning(f"Shared library retrieval had an issue: {retrieval_error}")
                    aianswer=generate("Answer student question using ONLY retrieved passages from the shared textbook library. Cite book title and PDF page number. If retrieval is empty or unsupported, say so clearly.\nQuestion: "+q["question"]+"\n\n"+(libtext or "No relevant passages could be retrieved from the shared library."))
                    c.table("bf_questions").update({"answer":aianswer,"status":"answered","answered_by":"AI","answered_at":now_utc().isoformat(),"verified":False}).eq("id",q["id"]).execute(); st.rerun()

st.caption("Privacy: student names are visible to the host. Shared PDFs are stored in the private Supabase bucket and available to signed-in BookFinder AI users. Upload only material you are authorized to share. AI and free service quotas may change.")
