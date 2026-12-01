"""Study Chatbot 2.0 Streamlit entrypoint (kept separate during migration)."""

import streamlit as st
import uuid

from admin_service import (
    create_group,
    list_feedback,
    list_groups,
    list_users,
    queue_catalog_item,
    queue_upload,
    reset_local_password,
    set_user_access,
)
from auth import logout, require_identity, set_local_session
from access_control import allowed_document_ids
from catalog import (
    get_source_chunks,
    list_catalog_items,
    list_sops,
    list_sources,
    replace_document_groups,
    search_faq,
)
from config import (
    CHAT_MODEL,
    DEFAULT_TOP_K,
    UPLOAD_FOLDER,
    ensure_v2_vector_target,
)
from db import migrate
from local_auth import (
    AuthenticationError,
    PasswordPolicyError,
    RegistrationError,
    change_password,
    update_profile,
)
from orchestration_v2 import answer_v2


POLICY = """Bạn là trợ lý tài liệu nội bộ. Chỉ trả lời từ nguồn được cung cấp,
không tự tạo quy định hoặc số liệu và phải nói rõ khi thiếu căn cứ."""


def assistant_message_is_accessible(message, identity) -> bool:
    """Recheck source access before an assistant message is displayed or reused."""

    document_ids = set(message.get("document_ids", []))
    document_ids.update(
        citation["document_id"]
        for citation in message.get("citations", [])
        if citation.get("document_id")
    )
    return document_ids.issubset(allowed_document_ids(identity))


def render_citations(citations) -> None:
    """Render the citations stored with one assistant message."""

    if not citations:
        return
    with st.expander("Nguồn"):
        for item in citations:
            st.write(f"{item['source']} — trang {item.get('page') or '-'}")
            st.text(item["content"][:700])


@st.cache_resource
def ensure_schema() -> bool:
    """Run idempotent migrations once per Streamlit app process."""

    ensure_v2_vector_target()
    migrate()
    return True


st.set_page_config(page_title="Study Chatbot 2.0", page_icon="📚")
ensure_schema()
identity = require_identity()
message_owner_id = st.session_state.get("v2_message_owner_id")
has_unowned_messages = (
    message_owner_id is None
    and bool(st.session_state.get("v2_messages"))
)
if has_unowned_messages or (
    message_owner_id is not None
    and message_owner_id != identity.user_id
):
    st.session_state.v2_messages = []
    st.session_state.pop("v2_last_result", None)
st.session_state.v2_message_owner_id = identity.user_id
if "v2_messages" not in st.session_state:
    st.session_state.v2_messages = []
st.sidebar.write(f"Đăng nhập: {identity.name}")
if st.sidebar.button("Đăng xuất"):
    logout(identity)
if identity.auth_method == "local":
    with st.sidebar.expander("Tài khoản"):
        with st.form("profile-name"):
            profile_name = st.text_input("Tên hiển thị", value=identity.name)
            if st.form_submit_button("Lưu tên"):
                try:
                    identity = update_profile(identity, profile_name)
                except RegistrationError as error:
                    st.error(str(error))
                else:
                    set_local_session(identity)
                    st.success("Đã cập nhật tên hiển thị.")
                    st.rerun()
        with st.form("profile-password", clear_on_submit=True):
            current_password = st.text_input("Mật khẩu hiện tại", type="password")
            new_password = st.text_input("Mật khẩu mới", type="password")
            confirm_password = st.text_input("Nhập lại mật khẩu mới", type="password")
            if st.form_submit_button("Đổi mật khẩu"):
                if new_password != confirm_password:
                    st.error("Mật khẩu nhập lại không khớp.")
                else:
                    try:
                        change_password(identity, current_password, new_password)
                    except (AuthenticationError, PasswordPolicyError) as error:
                        st.error(str(error))
                    else:
                        st.success("Đã đổi mật khẩu. Vui lòng đăng nhập lại.")
                        logout(identity)

tab_names = ["Chat", "FAQ", "SOP", "Nguồn"]
if identity.is_admin:
    tab_names.append("Quản trị")
tabs = st.tabs(tab_names)
chat_tab, faq_tab, sop_tab, source_tab = tabs[:4]
admin_tab = tabs[4] if len(tabs) == 5 else None
with chat_tab:
    st.title("📚 Study Chatbot 2.0")
    visible_messages = []
    for message in st.session_state.v2_messages:
        with st.chat_message(message["role"]):
            if (
                message["role"] == "assistant"
                and not assistant_message_is_accessible(message, identity)
            ):
                st.warning("Nội dung cũ đã được ẩn vì quyền nguồn đã thay đổi.")
            else:
                st.markdown(message["content"])
                if message["role"] == "assistant":
                    if message.get("route"):
                        st.caption(f"Luồng: {message['route']}")
                    render_citations(message.get("citations", []))
                visible_messages.append(message)
    question = st.bottom.chat_input("Hỏi về tài liệu nội bộ")
    if question:
        history = [
            {"role": item["role"], "content": item["content"]}
            for item in visible_messages[-6:]
        ]
        st.session_state.v2_messages.append(
            {"role": "user", "content": question}
        )
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            with st.spinner("Đang tìm và kiểm tra căn cứ…"):
                answer, citations, route = answer_v2(
                    question, identity, CHAT_MODEL, DEFAULT_TOP_K, POLICY, history
                )
        st.session_state.v2_messages.append(
            {
                "role": "assistant",
                "content": answer,
                "citations": citations,
                "document_ids": list(
                    {
                        item["document_id"]
                        for item in citations
                        if item.get("document_id")
                    }
                ),
                "route": route,
            }
        )
        st.rerun()
with faq_tab:
    faq_query = st.text_input("Tìm FAQ")
    if faq_query:
        for row in search_faq(faq_query, identity):
            st.subheader(row["question"])
            st.caption("Mở Chat để nhận câu trả lời có căn cứ từ tài liệu.")
with sop_tab:
    for row in list_sops(identity):
        st.write(row["title"])
with source_tab:
    sources = list_sources(identity)
    source_map = {
        f"{row['title']} — v{row['version_no']} [{row['id'][:8]}]": row
        for row in sources
    }
    selected_source = st.selectbox("Chọn nguồn", [""] + list(source_map))
    if selected_source:
        row = source_map[selected_source]
        st.caption(f"SHA-256: {row['content_hash']}")
        for chunk in get_source_chunks(identity, row["id"]):
            st.markdown(f"**Trang {chunk['page'] or '-'} · đoạn {chunk['ordinal'] + 1}**")
            st.text(chunk["content"])
if admin_tab is not None:
    with admin_tab:
        st.header("Quản trị")
        groups = list_groups(identity)
        group_options = {
            f"{row['name']} [{row['slug']}]": row["id"]
            for row in groups
        }
        with st.expander("Nhóm"):
            with st.form("create-group"):
                slug = st.text_input("Mã nhóm")
                group_name = st.text_input("Tên nhóm")
                if st.form_submit_button("Lưu nhóm"):
                    create_group(identity, slug, group_name)
                    st.rerun()
        with st.expander("Người dùng"):
            for user in list_users(identity):
                with st.form(f"user-{user['id']}"):
                    st.write(user["email"])
                    selected = st.multiselect(
                        "Nhóm", list(group_options),
                        default=[name for name, group_id in group_options.items()
                                 if group_id in user["group_ids"]],
                    )
                    is_admin = st.checkbox("Admin", value=user["is_admin"])
                    new_local_password = st.text_input(
                        "Đặt lại mật khẩu cục bộ (để trống nếu không đổi)",
                        type="password",
                        disabled=not user["has_local_password"],
                    )
                    update_submitted = st.form_submit_button("Cập nhật quyền")
                    reset_submitted = st.form_submit_button(
                        "Đặt lại mật khẩu",
                        disabled=not user["has_local_password"],
                    )
                    if update_submitted:
                        set_user_access(
                            identity, user["id"],
                            [group_options[name] for name in selected], is_admin,
                        )
                        st.rerun()
                    if reset_submitted:
                        try:
                            reset_local_password(
                                identity, user["id"], new_local_password
                            )
                        except (ValueError, PasswordPolicyError) as error:
                            st.error(str(error))
                        else:
                            st.success("Đã đặt lại mật khẩu cục bộ.")
        with st.expander("Tải tài liệu"):
            upload = st.file_uploader("PDF, DOCX hoặc TXT", type=["pdf", "docx", "txt"])
            managed_sources = {
                f"{row['title']} [{row['id'][:8]}]": row
                for row in list_sources(identity)
                if row["source_key"].startswith("upload:")
            }
            replace_name = st.selectbox(
                "Tài liệu cần thay thế",
                ["Tạo tài liệu mới"] + list(managed_sources),
            )
            upload_groups = st.multiselect("Nhóm được xem", list(group_options), key="upload-groups")
            if st.button("Đưa vào hàng đợi", disabled=upload is None):
                UPLOAD_FOLDER.mkdir(parents=True, exist_ok=True)
                suffix = "." + upload.name.rsplit(".", 1)[-1].lower()
                path = UPLOAD_FOLDER / f"{uuid.uuid4()}{suffix}"
                logical_source_key = (
                    f"upload:{uuid.uuid4()}"
                    if replace_name == "Tạo tài liệu mới"
                    else managed_sources[replace_name]["source_key"]
                )
                path.write_bytes(upload.getvalue())
                queued = queue_upload(
                    identity, path,
                    [group_options[name] for name in upload_groups],
                    upload.name,
                    logical_source_key,
                )
                if queued:
                    st.success("Đã đưa tài liệu vào hàng đợi.")
                else:
                    path.unlink(missing_ok=True)
                    st.warning("Tài liệu này đang có job xử lý. Hãy thử lại sau.")
        with st.expander("Quyền truy cập nguồn"):
            source_options = {
                f"{row['title']} · v{row['version_no']} [{row['id'][:8]}]": row
                for row in list_sources(identity)
            }
            selected_source_label = (
                st.selectbox("Nguồn", list(source_options), key="acl-source")
                if source_options
                else None
            )
            if selected_source_label:
                selected_source = source_options[selected_source_label]
                source_group_names = st.multiselect(
                    "Nhóm được phép truy cập",
                    list(group_options),
                    default=[
                        name for name, group_id in group_options.items()
                        if group_id in selected_source["group_ids"]
                    ],
                    key=f"acl-groups-{selected_source['id']}",
                )
                if st.button("Lưu quyền nguồn", key="save-source-acl"):
                    replace_document_groups(
                        identity,
                        selected_source["id"],
                        [group_options[name] for name in source_group_names],
                    )
                    st.success("Đã cập nhật quyền nguồn.")
                    st.rerun()
        with st.expander("FAQ / SOP"):
            with st.form("catalog-item"):
                kind = st.selectbox("Loại", ["faq", "sop"])
                existing_items = list_catalog_items(identity, kind)
                item_map = {f"{row['id']}: {row['title']}": row for row in existing_items}
                selected_item = st.selectbox("Tạo mới hoặc sửa", ["Tạo mới"] + list(item_map))
                current_item = item_map.get(selected_item)
                title = st.text_input(
                    "Câu hỏi / tiêu đề",
                    value=current_item["title"] if current_item else "",
                )
                body = st.text_area(
                    "Nội dung",
                    value=current_item["body"] if current_item else "",
                )
                item_groups = st.multiselect(
                    "Nhóm được xem",
                    list(group_options),
                    default=[
                        name for name, group_id in group_options.items()
                        if current_item and group_id in current_item["group_ids"]
                    ],
                )
                if st.form_submit_button("Đưa vào hàng đợi"):
                    queued = queue_catalog_item(
                        identity, kind, title, body,
                        [group_options[name] for name in item_groups],
                        current_item["id"] if current_item else None,
                    )
                    if queued:
                        st.success("Đã đưa nội dung vào hàng đợi.")
                    else:
                        st.warning("Nội dung này đang có job xử lý. Hãy thử lại sau.")
        with st.expander("Phản hồi"):
            for row in list_feedback(identity):
                st.write(f"{row['rating']} — {row['email'] or 'ẩn danh'}")
                st.caption(row["question"])
