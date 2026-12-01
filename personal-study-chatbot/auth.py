"""Streamlit local/OIDC authentication with server-side session state."""

from datetime import datetime, timezone
import time
from typing import Any

import streamlit as st

from access_control import Identity, current_identity, upsert_identity
from config import AUTH_MODE
from local_auth import (
    AuthenticationError,
    PasswordPolicyError,
    RegistrationError,
    authenticate_local,
    register_local_account,
)


LOCAL_SESSION_KEY = "_study_local_identity"
LOCAL_SESSION_MAX_AGE_SECONDS = 8 * 60 * 60
LOCAL_SESSION_IDLE_SECONDS = 30 * 60


def _claims() -> dict[str, Any]:
    user = st.user
    if not user or not getattr(user, "is_logged_in", False):
        return {}
    return dict(user.to_dict())


def _clear_app_session() -> None:
    for key in list(st.session_state):
        if key.startswith("v2_") or key == LOCAL_SESSION_KEY:
            st.session_state.pop(key, None)


def logout(identity: Identity) -> None:
    """Clear local state; delegate OIDC cookie cleanup to Streamlit."""
    _clear_app_session()
    if identity.auth_method == "oidc":
        st.logout()
    else:
        st.rerun()


def set_local_session(identity: Identity) -> None:
    now = time.time()
    st.session_state[LOCAL_SESSION_KEY] = {
        "identity": identity,
        "issued_at": now,
        "last_seen": now,
    }


def _local_identity() -> Identity | None:
    session = st.session_state.get(LOCAL_SESSION_KEY)
    if not isinstance(session, dict):
        return None
    identity = session.get("identity")
    if not isinstance(identity, Identity) or identity.auth_method != "local":
        return None
    now = time.time()
    if (
        now - float(session.get("issued_at", 0)) > LOCAL_SESSION_MAX_AGE_SECONDS
        or now - float(session.get("last_seen", 0)) > LOCAL_SESSION_IDLE_SECONDS
    ):
        st.session_state.pop(LOCAL_SESSION_KEY, None)
        return None
    refreshed = current_identity(identity)
    if (
        refreshed is None
        or refreshed.credential_version != identity.credential_version
    ):
        st.session_state.pop(LOCAL_SESSION_KEY, None)
        return None
    session["identity"] = refreshed
    session["last_seen"] = now
    st.session_state[LOCAL_SESSION_KEY] = session
    return refreshed


def _oidc_identity() -> Identity | None:
    claims = _claims()
    if not claims:
        return None
    expiry = claims.get("exp")
    try:
        expired = int(expiry) <= int(
            datetime.now(timezone.utc).timestamp()
        )
    except (TypeError, ValueError):
        expired = True
    if expired:
        st.warning("Phiên đăng nhập đã hết hạn. Vui lòng đăng nhập lại.")
        st.logout()
        st.stop()
    return upsert_identity(claims)


def _render_local_login() -> None:
    st.subheader("Đăng nhập bằng email")
    with st.form("local-login", clear_on_submit=True):
        email = st.text_input("Email")
        password = st.text_input("Mật khẩu", type="password")
        submitted = st.form_submit_button("Đăng nhập", type="primary")
    if submitted:
        try:
            identity = authenticate_local(email, password)
        except AuthenticationError as error:
            st.error(str(error))
        else:
            set_local_session(identity)
            st.rerun()


def _render_registration() -> None:
    st.subheader("Tạo tài khoản")
    with st.form("local-registration", clear_on_submit=True):
        name = st.text_input("Tên hiển thị")
        email = st.text_input("Email", key="registration-email")
        password = st.text_input(
            "Mật khẩu (ít nhất 12 ký tự)",
            type="password",
            key="registration-password",
        )
        confirmation = st.text_input(
            "Nhập lại mật khẩu",
            type="password",
            key="registration-confirmation",
        )
        submitted = st.form_submit_button("Đăng ký")
    if submitted:
        if password != confirmation:
            st.error("Mật khẩu nhập lại không khớp.")
            return
        try:
            identity = register_local_account(email, password, name)
        except (RegistrationError, PasswordPolicyError) as error:
            st.error(str(error))
        else:
            set_local_session(identity)
            st.success("Đã tạo tài khoản.")
            st.rerun()


def require_identity() -> Identity:
    if AUTH_MODE in {"local", "both"}:
        local = _local_identity()
        if local:
            return local
    if AUTH_MODE in {"oidc", "both"}:
        oidc = _oidc_identity()
        if oidc:
            return oidc

    st.title("Study Chatbot")
    st.info("Vui lòng đăng nhập để tiếp tục.")
    if AUTH_MODE in {"local", "both"}:
        login_tab, registration_tab = st.tabs(["Đăng nhập", "Đăng ký"])
        with login_tab:
            _render_local_login()
        with registration_tab:
            _render_registration()
        st.caption(
            "Phiên đăng nhập cục bộ chỉ tồn tại trong phiên trình duyệt hiện tại; "
            "tải lại trang hoặc đóng kết nối có thể yêu cầu đăng nhập lại."
        )
    if AUTH_MODE in {"oidc", "both"}:
        if st.button("Đăng nhập qua OIDC"):
            st.login()
    st.stop()
