"""Explicit one-time admin bootstrap for an existing account."""

import argparse

from db import connection, migrate
from local_auth import normalize_email


def grant_admin(subject: str) -> None:
    migrate()
    with connection() as conn, conn.transaction():
        row = conn.execute(
            """UPDATE app_user SET is_admin=TRUE WHERE oidc_subject=%s
               RETURNING email""",
            (subject,),
        ).fetchone()
        if not row:
            raise SystemExit(
                "Không tìm thấy OIDC subject. Hãy đăng nhập ứng dụng một lần trước."
            )
    print(f"Đã cấp admin cho {row['email']} ({subject}).")


def grant_admin_by_email(email: str, confirmed_verified_owner: bool = False) -> None:
    if not confirmed_verified_owner:
        raise SystemExit(
            "Từ chối cấp admin: hãy xác minh chủ sở hữu email ngoài ứng dụng "
            "và truyền --confirm-verified-owner."
        )
    normalized = normalize_email(email)
    migrate()
    with connection() as conn, conn.transaction():
        row = conn.execute(
            """UPDATE app_user SET is_admin=TRUE
               WHERE lower(btrim(email))=%s RETURNING email""",
            (normalized,),
        ).fetchone()
        if not row:
            raise SystemExit(
                "Không tìm thấy email. Hãy đăng ký hoặc đăng nhập ứng dụng trước."
            )
    print(f"Đã cấp admin cho {row['email']}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    selector = parser.add_mutually_exclusive_group(required=True)
    selector.add_argument("--email", help="Email tài khoản chính xác")
    selector.add_argument("--subject", help="OIDC sub chính xác (tương thích cũ)")
    parser.add_argument(
        "--confirm-verified-owner",
        action="store_true",
        help="Xác nhận đã kiểm tra chủ sở hữu email ngoài ứng dụng",
    )
    args = parser.parse_args()
    if args.email:
        grant_admin_by_email(args.email, args.confirm_verified_owner)
    else:
        grant_admin(args.subject)
