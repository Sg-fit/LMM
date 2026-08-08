"""Sign in with Hugging Face (OAuth 2.0 + PKCE-less authorization code flow).

Why HF OAuth rather than email + password:

  * **You never touch a password.** No hashing, no reset flow, no breach to
    worry about — and if your workshop involves under-18s, "we store no
    credentials and no email addresses" is a materially better position to be
    in than the alternative.
  * On Spaces it is nearly free to set up: add `hf_oauth: true` to the Space
    README's YAML header and the platform injects the client id and secret as
    environment variables. No developer console, no callback registration.

Anonymous users still get history. A random id is minted in the session cookie
on first visit, and `store.adopt()` migrates that history onto the real account
if and when they sign in. Requiring a login before anyone can try the app would
lose most of your workshop audience in the first ten seconds.

Local development: with no OAuth env vars present, `/auth/login` returns a clear
message instead of erroring, and everything else works anonymously.
"""

from __future__ import annotations

import os
import secrets
import urllib.parse
import uuid

import httpx
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import RedirectResponse

# Injected automatically by Spaces when `hf_oauth: true` is set.
CLIENT_ID = os.environ.get("OAUTH_CLIENT_ID")
CLIENT_SECRET = os.environ.get("OAUTH_CLIENT_SECRET")
OPENID_PROVIDER = os.environ.get("OPENID_PROVIDER_URL", "https://huggingface.co")
SCOPES = os.environ.get("OAUTH_SCOPES", "openid profile")
# Spaces sets SPACE_HOST; locally we fall back to the request's own base URL.
SPACE_HOST = os.environ.get("SPACE_HOST")

router = APIRouter(prefix="/auth", tags=["auth"])


def oauth_configured() -> bool:
    return bool(CLIENT_ID and CLIENT_SECRET)


def _redirect_uri(request: Request) -> str:
    if SPACE_HOST:
        return f"https://{SPACE_HOST}/auth/callback"
    return str(request.base_url).rstrip("/") + "/auth/callback"


def current_user(request: Request) -> dict:
    """Always returns someone.

    A signed-in user, or a stable anonymous identity stored in the session
    cookie. Endpoints never have to branch on "is anyone logged in".
    """
    user = request.session.get("user")
    if user:
        return user
    anon = request.session.get("anon_id")
    if not anon:
        anon = "anon_" + uuid.uuid4().hex[:16]
        request.session["anon_id"] = anon
    return {"id": anon, "name": None, "anonymous": True}


@router.get("/me")
def me(request: Request):
    u = current_user(request)
    return {**u, "oauth_available": oauth_configured()}


@router.get("/login")
def login(request: Request):
    if not oauth_configured():
        raise HTTPException(
            501,
            "Sign-in is not configured. On Hugging Face Spaces, add "
            "`hf_oauth: true` to the Space README header. Running locally, "
            "history still works anonymously.",
        )
    state = secrets.token_urlsafe(24)
    request.session["oauth_state"] = state
    params = {
        "client_id": CLIENT_ID,
        "redirect_uri": _redirect_uri(request),
        "response_type": "code",
        "scope": SCOPES,
        "state": state,
    }
    return RedirectResponse(
        f"{OPENID_PROVIDER}/oauth/authorize?" + urllib.parse.urlencode(params)
    )


@router.get("/callback")
async def callback(request: Request, code: str = "", state: str = ""):
    # Reject a mismatched state — this is the CSRF guard, not a formality.
    if not state or state != request.session.get("oauth_state"):
        raise HTTPException(400, "invalid OAuth state; start sign-in again")
    request.session.pop("oauth_state", None)
    if not code:
        raise HTTPException(400, "no authorization code returned")

    async with httpx.AsyncClient(timeout=20) as client:
        tok = await client.post(
            f"{OPENID_PROVIDER}/oauth/token",
            data={
                "client_id": CLIENT_ID,
                "client_secret": CLIENT_SECRET,
                "grant_type": "authorization_code",
                "code": code,
                "redirect_uri": _redirect_uri(request),
            },
            headers={"Accept": "application/json"},
        )
        if tok.status_code != 200:
            raise HTTPException(400, f"token exchange failed: {tok.text[:200]}")
        access = tok.json().get("access_token")

        info = await client.get(
            f"{OPENID_PROVIDER}/oauth/userinfo",
            headers={"Authorization": f"Bearer {access}"},
        )
        if info.status_code != 200:
            raise HTTPException(400, "could not read your profile from Hugging Face")
        profile = info.json()

    user = {
        "id": "hf_" + str(profile.get("sub") or profile.get("preferred_username")),
        "name": profile.get("preferred_username") or profile.get("name"),
        "avatar": profile.get("picture"),
        "anonymous": False,
    }

    # Carry anonymous work over to the new account.
    from api import store

    anon = request.session.get("anon_id")
    if anon:
        moved = store.adopt(anon, user["id"], user["name"])
        moved_styles = store.adopt_styles(anon, user["id"])
        request.session.pop("anon_id", None)
        print(f"adopted {moved} generations and {moved_styles} styles "
              f"for {user['name']}")

    request.session["user"] = user
    return RedirectResponse("/")


@router.get("/logout")
def logout(request: Request):
    request.session.clear()
    return RedirectResponse("/")
