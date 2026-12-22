
import sqlite3
import sys
import uuid
from getpass import getpass

from pydantic import EmailStr, TypeAdapter, ValidationError

from app.auth.security import hash_password
from app.auth.store import sqlite_user_store


def main():
    print("\nEnterprise AI Platform - Initial Administrator Setup")
    print("-" * 52)

    try:
        email_input = input("Administrator email: ").strip()
        email = str(TypeAdapter(EmailStr).validate_python(email_input))
    except ValidationError:
        print("ERROR: Enter a valid email address.")
        return 1

    password = getpass("Create administrator password: ")
    confirmation = getpass("Confirm administrator password: ")

    if password != confirmation:
        print("ERROR: Passwords do not match.")
        return 1

    if len(password) < 12:
        print("ERROR: Password must contain at least 12 characters.")
        return 1

    try:
        password_hash = hash_password(password)
    except ValueError as exc:
        print(f"ERROR: {exc}")
        return 1

    database_path = sqlite_user_store.database_path
    user_id = str(uuid.uuid4())

    try:
        with sqlite3.connect(database_path, timeout=10) as connection:
            connection.execute("PRAGMA foreign_keys = ON")
            connection.execute("BEGIN IMMEDIATE")

            admin_count = connection.execute(
                "SELECT COUNT(*) FROM users WHERE role = 'admin'"
            ).fetchone()[0]

            if admin_count:
                print(
                    "ERROR: An administrator already exists. "
                    "Bootstrap is not permitted."
                )
                return 1

            connection.execute(
                """
                INSERT INTO users (
                    user_id,
                    email,
                    password_hash,
                    role,
                    is_active
                )
                VALUES (?, ?, ?, 'admin', 1)
                """,
                (user_id, email, password_hash),
            )

        print("\nSUCCESS: Initial administrator created.")
        print("Administrator email:", email)
        print("Role: admin")
        print("Account status: active")
        print("Password: securely hashed and stored")

        return 0

    except sqlite3.IntegrityError:
        print("ERROR: This email or user ID already exists.")
        return 1

    except sqlite3.Error as exc:
        print("ERROR: Database operation failed.")
        print("Details:", str(exc))
        return 1


if __name__ == "__main__":
    sys.exit(main())
