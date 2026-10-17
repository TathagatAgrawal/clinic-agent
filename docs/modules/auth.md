# auth: accounts, sessions and roles

Files: `auth/actor.py`, `auth/passwords.py`, `auth/sessions.py`, `auth/service.py`, `auth/deps.py`, `auth/routes.py`.

## In plain English

This module answers two questions on every request: **who is this?** and **are they allowed to do this?** Patients create their own accounts; staff accounts are created by an administrator at the command line. People sign in with an email and password, and the site remembers them with a cookie that points at a record on the server (the cookie itself holds no information about the person). Patients stay signed in for up to 8 hours of inactivity, staff for 30 minutes, and nobody for more than 24 hours in total.

Three roles exist: **patient** (can only ever see their own records), **staff** (reception) and **admin** (can do everything staff can). Repeated wrong passwords lock an account for 15 minutes, and a flood of login attempts from one place is slowed down.

## The identity every service receives

`Actor` is a small immutable record: `user_id`, `role`, `email` and, for patients, `patient_id`. Besides real users there are two special actors: `Actor.system()` for command-line and background work, and `Actor.anonymous()` for events with no signed-in user, such as a failed login. Services take an `Actor` explicitly; they never look at the web request. `actor.is_patient` and `actor.is_staff` (true for staff and admin) are the only role checks services need.

## Signing in

```mermaid
sequenceDiagram
    actor U as Visitor
    participant R as auth routes
    participant L as rate limiter
    participant S as auth service
    participant SS as sessions
    participant DB as PostgreSQL

    U->>R: POST /login with email and password
    R->>L: check 20 per IP per 10 min, 10 per email per 15 min
    alt too many attempts
        L-->>U: 429 with Retry-After
    else allowed
        R->>S: authenticate
        S->>DB: find user by email
        S->>S: verify password (dummy hash if unknown, so timing is the same)
        alt wrong password or unknown email or inactive
            S->>DB: count the failure, lock 15 min after 5 in a row, audit
            S-->>U: generic "Incorrect email or password"
        else correct and not locked
            S->>DB: reset counters, record last login, audit
            R->>SS: delete the presented session, create a new one
            SS->>DB: store SHA-256 of a new random token
            R-->>U: redirect with the session cookie
        end
    end
```

Details worth knowing:

- **Passwords** are hashed with Argon2id (`passwords.py`), re-hashed at login if the parameters are outdated. The policy requires at least 10 characters, rejects a short list of common passwords, and rejects a password equal to the email. For an unknown email the code still verifies against a fixed dummy hash, so a response's timing does not reveal whether an account exists.
- **Lockout** (`authenticate`): five consecutive failures set `locked_until` fifteen minutes ahead and reset the counter. While locked, even the correct password is refused (the hash is still checked first). A success clears everything. Deactivated accounts cannot sign in.
- **Rate limits** are applied in the route before any account lookup: 20 login attempts per client IP per 10 minutes, 10 per email per 15 minutes, and 10 registrations per IP per hour. They use the in-process limiter described in [web](web.md).
- **Session rotation**: logging in always deletes the session id the browser presented and issues a new one, so a session id can never be fixed in advance.
- **Redirect safety**: the optional `next` address after login is only honoured if it is a relative path (`safe_next`), which blocks open redirects.

## Sessions (`sessions.py`)

The cookie `clinic_session` holds 32 random bytes (URL-safe base64). Only its SHA-256 is stored in the `session` table, so a leaked database does not leak usable cookies. The cookie is `HttpOnly`, `SameSite=Lax`, and `Secure` in production.

`resolve_session(db, token)` is called on every request:

```mermaid
flowchart TD
    A["Cookie token"] --> B{"Row found by hash?"}
    B -- "no" --> N["Not signed in"]
    B -- "yes" --> C{"Account active, session younger than 24h, idle less than the role limit?"}
    C -- "no" --> D["Delete the session row, not signed in"]
    C -- "yes" --> E["Touch last_seen_at"]
    E --> F["Return an Actor (with patient_id for patients)"]
```

Idle limits are 8 hours for patients and 30 minutes for staff and admin; the absolute lifetime is 24 hours for everyone.

## Protecting routes (`deps.py`)

Routes declare what they need through typed dependencies, and the framework does the checking before the route body runs:

```mermaid
flowchart LR
    A["get_optional_actor"] --> B["require_login"]
    B --> C["PatientActor: role is patient"]
    B --> D["StaffActor: role is staff or admin"]
    B --> E["AdminActor: role is admin"]
    B --> F["AnyActor: any signed-in user"]
```

`get_optional_actor` resolves the cookie, stores the actor on `request.state` (so templates can show the navigation), and for patients also counts unread notices for the header badge. `LoginRequired` is turned into a redirect to `/login?next=...` and `Forbidden` into a 403 page, by handlers in [web](web.md). Object-level checks (a patient asking for someone else's appointment) are done in the services, which answer "not found" rather than "forbidden", so other people's record ids cannot be probed.

## Account creation (`service.py`)

- `register_patient` validates the email format, name, phone (at least 7 digits), date of birth (not in the future, not over 120 years ago) and password, refuses duplicate emails, and creates the `user_account` and `patient` rows plus an audit event.
- `create_staff_user` (used by the CLI) does the same for `staff` or `admin` without a patient row.
- `normalize_email` lowercases and trims; the email column is case-insensitive in the database.

## Configuration

Session lifetimes and lockout limits are constants at the top of `sessions.py` and `service.py`; rate limits are literals in `routes.py`. The cookie's `Secure` flag follows `ENVIRONMENT`.

## Known gaps in v1

No multi-factor authentication for staff, and no email or phone verification at registration (staff verify identity at check-in).

## Tests

`test_auth_smoke.py` covers register, sign in and role gating. `test_security.py` covers lockout and unlock, rate limiting, session idle and absolute expiry, rotation at login and logout. `test_authorization.py` checks every route against anonymous, patient and staff users and verifies that patients cannot reach each other's records.
