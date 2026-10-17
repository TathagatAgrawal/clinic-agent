# web: middleware, CSRF, templates and error pages

Files: `web/middleware.py`, `csrf.py`, `ratelimit.py`, `templating.py`, `errors.py`, `health.py`, `pages.py`, `templates/`, `static/`.

## In plain English

This is the layer between the browser and the rest of the code. It makes sure every request gets a reference number, that forms cannot be submitted by other websites on a patient's behalf, that pages carry safety headers and are never stored in a browser cache, that overly eager visitors are slowed down, and that when something goes wrong the person sees a calm, useful page (with a reference number to quote) instead of a stack trace. It also turns the page templates into HTML in the clinic's time zone.

None of the business rules are here; this module is purely about serving pages safely and consistently.

## Request middleware

Three middleware layers wrap every request (outermost first):

```mermaid
flowchart LR
    A["Request"] --> B["security_headers_middleware"]
    B --> C["csrf_cookie_middleware"]
    C --> D["request_context_middleware"]
    D --> E["verify_csrf dependency, then the route"]
```

- **Request context** (`middleware.py`): takes `X-Request-ID` from the incoming request (truncated to 64 characters) or makes a new id, stores it on `request.state`, binds it into the logging context so every log line and audit event for the request carries it, logs one `http.request` line with method, path, status and duration, and returns the id in the response header.
- **CSRF cookie** (`csrf.py`): gives every browser a random `clinic_csrf` cookie if it has none.
- **Security headers** (`apply_security_headers`): `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: same-origin`, a restrictive `Permissions-Policy`, a strict `Content-Security-Policy` (scripts, styles and images only from the site itself, forms only to the site, no framing), `Cache-Control: no-store` on HTML pages (they can contain health information), and `Strict-Transport-Security` in production. Because of the content security policy, templates contain no inline scripts or styles.

## CSRF protection

A "cross-site request forgery" is another website tricking a signed-in person's browser into submitting a form to this site. The defence is to require, on every request that changes something, a token that only this site's own pages know.

```mermaid
sequenceDiagram
    participant B as Browser
    participant S as Server
    B->>S: GET /login
    S-->>B: page, Set-Cookie clinic_csrf=random, hidden field csrf_token=HMAC(secret, cookie)
    B->>S: POST /login with cookie and csrf_token
    S->>S: recompute HMAC(secret, cookie) and compare
    alt equal
        S-->>B: continue to the route
    else missing, wrong, or cookie just created
        S-->>B: 403 "reload the page and try again"
    end
```

- The token is `HMAC-SHA256(SESSION_SECRET, cookie value)`, so another site can neither read the cookie nor compute a matching token, and it works before sign-in (login and registration are protected too).
- `verify_csrf` is a dependency on the whole application. Safe methods (GET, HEAD, OPTIONS) pass; anything else needs the `csrf_token` form field or the `X-CSRF-Token` header (for scripted calls).
- Tokens are inserted automatically: `render()` runs `inject_csrf` over every page and adds the hidden field after each `<form ... method="post">` tag. A new form therefore cannot forget it, and a test asserts that every rendered POST form carries one.

## Rate limiting (`ratelimit.py`)

`RateLimiter.check(key, limit, window_seconds)` keeps timestamps per key in memory and raises `RateLimited(retry_after)` once a key has `limit` events inside the window. It is used for login (per IP and per email) and registration (per IP) by [auth](auth.md). State is per process, which is adequate for one clinic; several workers would each keep their own counts. Behind a reverse proxy, run uvicorn with `--proxy-headers` so the client address is the real one.

## Rendering pages (`templating.py`)

`render(request, template, status_code=200, **context)`:

1. adds standard context: the signed-in actor, the clinic name, the unread-notice count, the "no reminders yet" note, the emergency number and the request id,
2. renders the Jinja template (HTML auto-escaping is on, so a patient typing `<script>` sees it as text everywhere, including on staff pages; nothing uses `|safe`),
3. injects the CSRF fields, and
4. returns an `HTMLResponse`.

Template filters: `localdt` ("Wed 21 Oct 2026, 09:00 IST"), `localtime`, `localday` and `status_label`, all converting from UTC to the clinic time zone. The page set is one template per screen plus `base.html` (navigation depends on the role), `_prefs.html` (shared form controls) and `_appointment_rows.html`. Styling is a single mobile-first `static/app.css`; `static/htmx.min.js` is vendored and loaded, but the pages currently use ordinary forms.

## Error handling (`errors.py`)

```mermaid
flowchart TD
    A["Exception in a request"] --> B{"Which kind?"}
    B -- "LoginRequired" --> C["303 to /login?next=..."]
    B -- "Forbidden" --> D["403 page"]
    B -- "BookingError" --> E["404 not found, 403 not authorised, 400 policy, 409 conflict"]
    B -- "CsrfFailed" --> F["403 'reload and try again'"]
    B -- "RateLimited" --> G["429 with Retry-After"]
    B -- "OperationalError" --> H["503 'we are busy'"]
    B -- "HTTP errors (404, 405...)" --> I["error page with the status"]
    B -- "anything else" --> J["500 generic page, details only in the logs"]
    D --> K["error.html"]
    E --> K
    F --> K
    G --> K
    H --> K
    I --> K
    J --> K
```

Every error page uses `error.html`, shows a friendly message and, when known, `Reference: <request id>` for the clinic to find the log lines and audit events. Unexpected errors never show internals. The generic 500 handler also applies the security headers (it runs outside the middleware).

## Small pieces

- `health.py`: `GET /healthz` runs `SELECT 1` and returns `{"status": "ok", "db": "ok"}` or a 503.
- `pages.py`: `GET /` sends patients to a welcome page and staff to their dashboard.
- `static/`: `app.css` and the vendored `htmx.min.js` (the app sets `htmx-config` so HTMX adds no inline styles, which the content security policy forbids).

## Tests

`test_security.py`: CSRF token required and present in every POST form, rate limits and 429, headers and hidden API docs, session handling, escaping of hostile text on patient and staff pages, generic 500 and 503 pages with a request id. `test_authorization.py`: every route against every role. `tests/helpers.py` supplies a browser-like test client that fetches the CSRF cookie and sends the token header.
