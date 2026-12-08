-- BookFinder AI upgrade schema
-- Run in Supabase Dashboard -> SQL Editor -> New query.
-- The Streamlit server uses the service_role key (kept only in Streamlit Secrets).

create table if not exists public.bf_users (
 id uuid primary key default gen_random_uuid(),
 email text unique not null,
 display_name text not null,
 password_hash text not null,
 role text not null default 'student' check (role in ('student','host')),
 created_at timestamptz not null default now()
);

create table if not exists public.bf_questions (
 id uuid primary key default gen_random_uuid(),
 student_id uuid not null references public.bf_users(id) on delete cascade,
 student_name text not null,
 question text not null,
 answer text,
 status text not null default 'pending' check (status in ('pending','answered')),
 answered_by text,
 verified boolean not null default false,
 created_at timestamptz not null default now(),
 answered_at timestamptz,
 timeout_minutes integer not null default 15 check (timeout_minutes in (5,15,30,60))
);

create table if not exists public.bf_settings (
 id text primary key default 'global',
 timeout_minutes integer not null default 15 check (timeout_minutes in (5,15,30,60)),
 ai_fallback boolean not null default true,
 updated_at timestamptz not null default now()
);

-- Personal notes are private to each registered account at the application layer.
create table if not exists public.bf_notes (
 id uuid primary key default gen_random_uuid(),
 user_id uuid not null references public.bf_users(id) on delete cascade,
 book_name text not null,
 page_number integer not null check (page_number >= 1),
 highlighted_text text not null default '',
 note text not null,
 created_at timestamptz not null default now()
);

create index if not exists bf_questions_student_created_idx
 on public.bf_questions(student_id, created_at desc);
create index if not exists bf_questions_status_created_idx
 on public.bf_questions(status, created_at);
create index if not exists bf_notes_user_created_idx
 on public.bf_notes(user_id, created_at desc);

-- Defense in depth: enable RLS and deny direct anon/authenticated table access.
-- Server-side service_role access bypasses RLS. NEVER put this key in browser code or GitHub.
alter table public.bf_users enable row level security;
alter table public.bf_questions enable row level security;
alter table public.bf_settings enable row level security;
alter table public.bf_notes enable row level security;

revoke all on table public.bf_users from anon, authenticated;
revoke all on table public.bf_questions from anon, authenticated;
revoke all on table public.bf_settings from anon, authenticated;
revoke all on table public.bf_notes from anon, authenticated;
grant all on table public.bf_users to service_role;
grant all on table public.bf_questions to service_role;
grant all on table public.bf_settings to service_role;
grant all on table public.bf_notes to service_role;

-- Default settings row is optional; app uses defaults if it is absent.
insert into public.bf_settings (id, timeout_minutes, ai_fallback)
values ('global', 15, true)
on conflict (id) do nothing;
