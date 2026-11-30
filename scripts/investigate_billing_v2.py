import os
import sys
import json
import httpx
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pipeline.utils import get_adaption_client

def check_billing():
    client = get_adaption_client()
    headers = {"Authorization": f"Bearer {client.api_key}"}

    print("=== CHECKING EXPERIMENT OBJECT AFTER DELAY ===")
    exp = client.autoscientist.get("5aad89f0-16df-4f95-b5ca-4d72f24dbc15")
    exp_dict = exp.to_dict() if hasattr(exp, "to_dict") else dict(exp)
    for k, v in exp_dict.items():
        print(f"  {k}: {v}")

    print("\n=== RAW HTTP RESPONSE FOR EXPERIMENT ===")
    r = httpx.get("https://api.prod.adaptionlabs.ai/api/v1/autoscientist/5aad89f0-16df-4f95-b5ca-4d72f24dbc15", headers=headers)
    print(r.status_code, json.dumps(r.json(), indent=2))

    print("\n=== PROBING BILLING / USAGE / INVOICE / USER ENDPOINTS ===")
    endpoints = [
        "/api/v1/billing",
        "/api/v1/invoices",
        "/api/v1/charges",
        "/api/v1/usage",
        "/api/v1/user",
        "/api/v1/users/me",
        "/api/v1/me",
        "/api/v1/organization",
        "/api/v1/organizations",
        "/api/v1/subscription",
        "/api/v1/credits",
        "/api/v1/wallet",
        "/api/v1/account",
        "/api/v1/autoscientist/5aad89f0-16df-4f95-b5ca-4d72f24dbc15/cost",
        "/api/v1/autoscientist/5aad89f0-16df-4f95-b5ca-4d72f24dbc15/metrics",
    ]
    for ep in endpoints:
        resp = httpx.get(f"https://api.prod.adaptionlabs.ai{ep}", headers=headers)
        if resp.status_code != 404:
            print(f"[{resp.status_code}] {ep}: {resp.text[:300]}")
        else:
            print(f"[404] {ep}")

if __name__ == "__main__":
    check_billing()
