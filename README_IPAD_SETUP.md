# BookFinder AI Upgrade — iPad deployment guide

This is a **separate upgraded project folder**. It does not change your existing live Streamlit app until you replace the repository files.

## Included features
- Student registration/sign-in and host account protected by a configured registration code
- Host-priority queue (pending questions shown first), answer editing, verification, and deletion
- Optional AI fallback button after configured question timeout
- AI textbook explanations, flashcards, and MCQs via Gemini
- OCR for scanned PDF pages using Tesseract
- Exact phrase search and semantic search (with a lightweight lexical fallback if embeddings fail to load)
- PDF highlight annotation download
- Account-persistent textbook notes (Supabase `bf_notes` table) with view/delete controls
- Student dashboard metrics
- RLS enabled and direct anon/authenticated table permissions revoked; server uses service-role key only

## Before setup
- Keep your Supabase service-role key and Gemini API key private. Never paste them into GitHub, chat, or client-side code.
- Use a unique, long host registration code. Anyone who has the code and access to the configured host email can complete host registration; this code is a registration gate, **not email verification**.
- This project uses a custom bcrypt account table, not Supabase Auth email verification. It is suitable as a small educational starter, not a production identity system.

## iPad setup sequence
1. Create/open your Supabase project at https://supabase.com and go to SQL Editor.
2. Copy all of `supabase_schema.sql` into a New query and press Run. The SQL is idempotent for the included tables and adds `bf_notes` if absent. It enables RLS and revokes direct access from `anon` and `authenticated`; the server-side `service_role` key bypasses RLS.
3. In Supabase Project Settings → API, copy Project URL and the **service_role** key. Keep them secret.
4. Create a Gemini API key at https://aistudio.google.com/apikey. Do not enable billing unless you intentionally choose to.
5. In Streamlit Community Cloud, open the separate upgraded app → Settings → Secrets. Paste the template below, replacing each placeholder. Set `registration_code` to a long random value you save securely:

```toml
[supabase]
url = "YOUR_SUPABASE_PROJECT_URL"
service_role_key = "YOUR_SUPABASE_SERVICE_ROLE_KEY"

[ai]
gemini_api_key = "YOUR_GEMINI_API_KEY"
model = "gemini-2.5-flash"

[host]
email = "HOST_EMAIL_ADDRESS"
registration_code = "YOUR_LONG_RANDOM_HOST_REGISTRATION_CODE"
timeout_minutes = "15"
```

6. In GitHub, use a **separate repository** for this upgrade or a separate branch first. Upload/replace `app.py`, `requirements.txt`, and `packages.txt`; also include `supabase_schema.sql`, `README.md`, and this guide. Do not overwrite the existing deployed app until you've tested the upgraded one.
7. Register the configured host email in the app and enter the host registration code in the registration form. Register other users as students. Host privilege is assigned only on host registration and then stored in the database.
8. Test with a student account: submit a question. Sign in as host to answer, verify, or delete it. Test saving a note and signing out/in to confirm it persists.

## Limitations
- The app checks the timeout when the host opens/refreshes the queue; it has no background scheduler. The host sees a **Run AI fallback now** action after timeout.
- AI fallback requires relevant PDFs to be loaded in the host's active session. Uploaded PDFs are session-only and are not shared between student/host sessions. If no textbook passages are available, fallback returns a clear message rather than guessing.
- PDF annotations are downloadable files; annotation itself isn't stored in the app database. OCR text from scans can be searched, but OCR text is not embedded into the PDF layer for selectable-text highlighting.
- Saved notes persist in Supabase. Notes are linked to the user account and can be deleted from the app.
- The embedding model can require significant memory on a free Streamlit instance. A lightweight lexical ranking fallback is used if loading/encoding with the model fails.
- Gemini and Supabase free-tier availability and quotas can change. AI output should be checked against the textbook.
