# masters-project

SJSU Masters project: a two-sided hiring platform for companies and students or job seekers.

## Structure

- `backend/`: Django API with a PyMongo connection layer (no Django ORM, no SQL database).
- `frontend/`: React + Vite portal for candidates, employers and administrators.
- `services/matching_worker/`: ranks open jobs for a candidate and candidates for a job (frozen MiniLM
  or the distilled ModernBERT cross-encoder); see its README.
- `services/screening_worker/` and `services/screening_bundle/`: the candidate-side screening runs
  shown on the CareerMatch page, live and from a frozen run bundle.
- `services/screening/`: the screening service. It reads resumes and job postings, links skills to
  ESCO, runs the term-resolution and skill-inference agents and scores each application by
  requirement coverage. Its API endpoints and portal pages stay off until `SCREENING_ENABLED` is
  true; see its README and RUNBOOK.
- `experiments/` and `autoresearch/`: research prototypes, ranking distillation, evaluation
  protocols and results.
- `qa/`: black-box acceptance scripts for matching and screening.
- `deploy/`: systemd units, nginx configuration and deploy scripts. `docs/`: backend design notes
  and specs. `meetings/`: meeting notes.

## Documentation

- [`meetings/`](meetings/README.md): weekly advisor and team meeting notes, one note per meeting, indexed by date.
- [`docs/backend/`](docs/backend/): the API implementation plan, the matching and screening contracts, and the backend
  specifications.
- [`services/screening/README.md`](services/screening/README.md) and
  [`services/screening/RUNBOOK.md`](services/screening/RUNBOOK.md): how the screening service works, how to run it
  locally, and what to do for every alarm.
- [`services/matching_worker/README.md`](services/matching_worker/README.md) and
  [`services/screening_worker/README.md`](services/screening_worker/README.md): the matching and candidate-side
  screening workers.
- [`qa/matching/README.md`](qa/matching/README.md) and [`qa/screening/README.md`](qa/screening/README.md):
  black-box acceptance runs.

## Local setup

1. Copy `.env.example` to `.env` (the defaults are safe for local development:
   `DJANGO_DEBUG=true`, `CAREERS_DEV_AUTH=true`).
2. Start MongoDB 8.0 (a single-node replica set with Atlas Search): `docker compose up -d mongo`.
3. Install backend dependencies:
   `pip install -r requirements.txt -r requirements-dev.txt`.
4. Create the MongoDB indexes: `cd backend && python manage.py ensure_indexes`.
5. Run the tests: `cd backend && pytest`.
6. Start the API: `cd backend && python manage.py runserver`.
7. Sign-in uses the careers Clerk **development** instance (never the production one):
   - `frontend/.env.local`: `VITE_CLERK_PUBLISHABLE_KEY=pk_test_…` (git-ignored).
   - `.env`: `CLERK_ISSUER=https://<dev-instance>.clerk.accounts.dev` (its Frontend API URL).
8. In another terminal, run `cd frontend && npm install && npm run dev`, then sign up at
   <http://localhost:5173/sign-up>. API calls go to `/api`, which Vite proxies to port 8000.
9. To run the screening flow end to end (API, screening worker, a stand-in language model and the
   portal, with demonstration data), follow "Run the portal locally" in `services/screening/README.md`.

## Production deployment

GitHub Actions deploys both halves to the EC2 host behind one nginx, so the API is served from
the site's own origin (`https://careers.myacademic.org/api/`):

- `deploy-frontend.yml` builds the React app on every push to `main` that touches `frontend/`
  and copies it to `/var/www/careers.myacademic.org`.
- `deploy-backend.yml` runs after `backend-ci` passes on `main` (or by hand from the Actions
  tab). It writes the production `.env` from the settings below, checks the new code against
  it (`manage.py check --deploy`, `ensure_indexes`), then swaps it into `/opt/careers/app` and
  restarts the `careers-api` systemd service (gunicorn on `127.0.0.1:8000`). Uploaded resumes
  live in `/opt/careers/data/resumes`, outside the code, so redeploys never touch them. Once the
  API is healthy it also enables the `careers-jobs-sync` timer (see
  [Jobs from company career sites](#jobs-from-company-career-sites)).

Both workflows fail with a clear message when a setting is missing, a Clerk **development**
key or instance is used, or `CLERK_ISSUER` has a trailing slash.

### GitHub settings (Settings → Secrets and variables → Actions)

| Name | Kind | Value |
|---|---|---|
| `EC2_SSH_KEY`, `KNOWN_HOSTS`, `EC2_USER`, `EC2_HOST` | secret | Already used by the frontend deploy. |
| `DJANGO_SECRET_KEY` | secret | ≥ 50 chars: `python3 -c 'import secrets; print(secrets.token_urlsafe(50))'` |
| `MONGODB_URI` | secret | Production MongoDB connection string. |
| `CAREERS_HOST` | variable | `careers.myacademic.org` (bare hostname). |
| `CLERK_ISSUER` | variable | Production instance's Frontend API URL, e.g. `https://clerk.careers.myacademic.org`, with no trailing slash. |
| `VITE_CLERK_PUBLISHABLE_KEY` | variable | Production instance's `pk_live_…` key (public; it ships in the bundle). |
| `CLERK_AUTHORIZED_PARTIES` | variable, optional | Defaults to `https://$CAREERS_HOST`. Comma-separate extra origins (e.g. `www.`). |
| `VITE_API_URL` | variable, optional | Defaults to `https://$CAREERS_HOST/api`. |
| `MONGODB_DATABASE`, `RESUME_STORAGE`, `RESUME_S3_BUCKET`, `RESUME_S3_REGION` | variable, optional | Default `career_portal` and `local` storage. |
| `EXTERNAL_JOBS_ENABLED` | variable, optional | `true` (default) or `false`: show and sync jobs from company career sites. |

### One-time server setup

1. Install Python 3.12 on the host: `sudo dnf install -y python3.12`.
2. Paste `deploy/backend/nginx-careers-api.conf` into the HTTPS `server` block for the site,
   then `sudo nginx -t && sudo systemctl reload nginx`.
3. Run **Deploy backend** once from the Actions tab (later deploys run automatically).
4. After the admin has signed in once: `cd /opt/careers/app/backend && sudo -u careers
   /opt/careers/venv/bin/python manage.py set_admin <email>`.

### Clerk production instance

The development instance (`*.clerk.accounts.dev`, `pk_test_…`) is for local use only. In the
Clerk dashboard, create the careers app's **production** instance on `careers.myacademic.org`,
add the DNS records it lists, add the `email` session-token claim again (see
[Clerk dashboard setup](#clerk-dashboard-setup-one-time-handover)), and set up your own OAuth
credentials for any social logins. Users do not carry over from development.

## API

- Base path: `/api/v1/`. The legacy health check stays at `/api/health/`.
- OpenAPI schema: `GET /api/v1/schema/`. Interactive docs (Swagger UI):
  <http://localhost:8000/api/v1/docs/>.
- Errors always use one shape: `{"error": {"code", "message", "details"}}`.
- Lists use `?limit=` (default 20, max 100) and `?offset=`, returning
  `{"items": [...], "total": n, "limit": l, "offset": o}`.

### Authentication

Careers uses [Clerk](https://clerk.com) for real sign-in. The API verifies Clerk session
tokens locally (RS256 against Clerk's JWKS) and never calls Clerk per request beyond
fetching and caching signing keys. The `Principal` interface (`user_id`, `email`, `role`) is
unchanged from spec 01, so feature endpoints are unaffected.

Careers uses a **Clerk application created for careers alone**; it does not share a Clerk
instance, user pool or session with MyAcademic. Sign-in only finds or creates the careers
`users` record; it never reads or writes MyAcademic.

#### Settings (environment variables)

| Variable | Meaning |
|---|---|
| `CLERK_ISSUER` | The Clerk instance's Frontend API URL (e.g. `https://your-app.clerk.accounts.dev`). |
| `CLERK_JWKS_URL` | JWKS endpoint. Leave blank to default to `<issuer>/.well-known/jwks.json`. |
| `CLERK_AUTHORIZED_PARTIES` | Comma-separated portal origins allowed in the token's `azp` claim (e.g. `http://localhost:5173`). |

#### Clerk dashboard setup (one-time handover)

1. Create a **new Clerk application for careers only**; do not reuse any MyAcademic Clerk
   instance, user pool or session.
2. Add a **custom session-token claim** named `email`, mapped to the user's primary email.
   Clerk does not include email in the session token by default, and the API reads the email
   from this claim (spec 04, Requirement 4.4).
3. Add every portal origin to `CLERK_AUTHORIZED_PARTIES` (the values Clerk puts in `azp`).
4. Copy the Frontend API URL into `CLERK_ISSUER`.

Claim names and verification steps were confirmed against Clerk's manual JWT verification
guide: <https://clerk.com/docs/guides/sessions/manual-jwt-verification>.

#### Choosing a role

A user signs in with no role (`role: null`). They pick one once:

```bash
curl -X POST http://localhost:8000/api/v1/me/role \
  -H "Authorization: Bearer <clerk-session-jwt>" \
  -H "Content-Type: application/json" \
  -d '{"role": "candidate"}'   # or "employer"
```

A second attempt returns 409 `role_already_set`. A user with no role who calls an endpoint
that needs one gets 403 `role_required`. Only `python manage.py set_admin <email>` grants the
`admin` role; it cannot be chosen through the API.

#### Frontend sign-in flow

The React portal signs users in with Clerk's components from `@clerk/react` at `/login` and
`/sign-up` (sign-in, sign-up, sign-out and password reset are all Clerk's; the API has no
login endpoints). Call the API through `useApi()` in `frontend/src/api.js`: it calls Clerk's
`getToken()` before **every** request and sends `Authorization: Bearer <token>`. Session
tokens are short-lived, so never cache one. After a user's first sign-in, `RoleGate.jsx` asks
them to choose candidate or employer (`POST /api/v1/me/role`) before showing the portal.

### Development authentication

For local runs and tests only. While `CAREERS_DEV_AUTH=true` (never in production; a startup
system check forbids it with `DEBUG=false`), the `DevBearerAuthentication` class is appended
*after* Clerk. Send a bearer token shaped `dev:<email>:<role>`, where role is `candidate`,
`employer` or `admin`:

```bash
curl -H "Authorization: Bearer dev:jordan@example.com:candidate" \
  http://localhost:8000/api/v1/me
```

The user is created on first use. A token that reuses an email with a different role is
rejected (the stored role never changes).

### Jobs API

```bash
# Create a company (employer)
curl -X POST http://localhost:8000/api/v1/companies \
  -H "Authorization: Bearer dev:boss@acme.com:employer" \
  -H "Content-Type: application/json" \
  -d '{"name": "Acme", "location": "San Jose, CA"}'

# Create a job (draft)
curl -X POST http://localhost:8000/api/v1/jobs \
  -H "Authorization: Bearer dev:boss@acme.com:employer" \
  -H "Content-Type: application/json" \
  -d '{"title":"Backend Intern","description":"'"$(printf 'x%.0s' {1..60})"'","location":"San Jose","work_mode":"hybrid","employment_type":"internship","openings":2,"skills":[{"name":"Python","required":true}]}'

# Publish it
curl -X POST http://localhost:8000/api/v1/jobs/<id>/publish \
  -H "Authorization: Bearer dev:boss@acme.com:employer"

# Browse open jobs (no auth required)
curl "http://localhost:8000/api/v1/jobs?q=python&work_mode=hybrid"
```

Job field mapping for the frontend: `company.name → company`, `employment_type → type`.
There is no `salary` field in the API.

### Jobs from company career sites

Until employers post their own jobs, the Jobs page also lists current US openings from the
public job boards of the companies in `backend/api/external_job_boards.json`. These boards
(Greenhouse, Lever and Ashby) publish their listings for anyone to read, with no key. The
listings live in their own `external_jobs` collection and are shown in a separate section;
candidates apply on the company's site, so applications, matching and screening only ever see
jobs posted here.

```bash
# Sync every board in the list (about 20 s; the server runs this every 6 hours)
python manage.py sync_external_jobs

# Check one board before adding it: prints the US listings kept and the locations dropped
python manage.py sync_external_jobs --dry-run --board greenhouse:stripe

# Browse the listings (no auth required; q, work_mode, employment_type, location, limit, offset)
curl "http://localhost:8000/api/v1/external-jobs?q=intern&work_mode=remote"
```

- **Adding a company:** add `{"source": "greenhouse" | "lever" | "ashby", "board": "<board
  name from the company's job board URL>", "company": "<display name>"}` to the list. Add
  `"us_only": true` for a board whose locations name no country but are all in the US.
- **What is stored:** title, company, location, work mode, job type, the posting's link and its
  date, for at most the 200 newest US listings per board. No descriptions are copied.
- **Freshness:** a listing that leaves its board is closed on the next sync, and one not seen
  for 48 hours (for example after its company is removed from the list) stops showing. Closed
  listings are deleted 30 days later.
- **Turning it off:** set the `EXTERNAL_JOBS_ENABLED` repository variable to `false` and run
  **Deploy backend**. The endpoint then returns an empty list, the Jobs page hides the section
  and the timer's runs do nothing.

### Profiles and resumes API

```bash
# Create or replace my profile (candidate). Body is the shared profile contract (camelCase).
curl -X PUT http://localhost:8000/api/v1/profiles/me \
  -H "Authorization: Bearer dev:jordan@example.com:candidate" \
  -H "Content-Type: application/json" \
  -d '{"personal":{"fullName":"Jordan Lee"},"career":{"skills":["Python"]},"jobPreferences":{"targetRoles":["SWE"],"employmentTypes":["full_time"],"workModes":["remote"]}}'

# Upload a resume (multipart)
curl -X POST http://localhost:8000/api/v1/resumes \
  -H "Authorization: Bearer dev:jordan@example.com:candidate" \
  -F file=@resume.pdf

# Export my profile in the shared contract shape
curl http://localhost:8000/api/v1/profiles/me/shared \
  -H "Authorization: Bearer dev:jordan@example.com:candidate"
```

The MongoDB integration uses PyMongo directly. See `docs/backend/IMPLEMENTATION_PLAN.md`
and `docs/backend/specs/` for the full backend plan.
