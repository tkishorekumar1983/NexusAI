
import sys
from getpass import getpass

from fastapi.testclient import TestClient
from app.main import app


def main():
    email = input("Administrator email: ").strip()
    password = getpass("Administrator password: ")

    with TestClient(app) as client:
        login = client.post(
            "/auth/login",
            json={"email": email, "password": password},
        )

        print("Login status:", login.status_code)

        if login.status_code != 200:
            print("FAIL: Login unsuccessful.")
            return 1

        token = login.json()["access_token"]
        print("PASS: JWT access token issued.")

        headers = {"Authorization": f"Bearer {token}"}

        profile = client.get("/auth/me", headers=headers)
        print("Profile status:", profile.status_code)

        if profile.status_code == 200:
            print("Authenticated role:", profile.json()["role"])

        metrics = client.get("/metrics", headers=headers)
        print("Metrics status:", metrics.status_code)

        wrong = client.post(
            "/auth/login",
            json={
                "email": email,
                "password": "DefinitelyWrongPassword123!",
            },
        )

        print("Incorrect password status:", wrong.status_code)

        passed = (
            profile.status_code == 200
            and profile.json()["role"] == "admin"
            and metrics.status_code == 200
            and wrong.status_code == 401
        )

        if passed:
            print("\nALL ADMINISTRATOR AUTHENTICATION CHECKS PASSED.")
            return 0

        print("\nCHECK REQUIRED: One or more checks failed.")
        return 1


if __name__ == "__main__":
    sys.exit(main())
