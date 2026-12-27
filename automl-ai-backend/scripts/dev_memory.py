"""
Runs the API with a database held in memory, for trying the app or running the browser tests without MongoDB.
Everything is lost when it stops. Never used in production.

    python -m scripts.dev_memory --port 8010 --origin http://localhost:5199
"""
import argparse
import os

import mongomock
import pymongo
import uvicorn


def main() -> None:
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--port", type=int, default=8010)
    args.add_argument("--origin", default="http://localhost:5173", help="the frontend allowed by CORS")
    options = args.parse_args()
    # Set before the app is imported, so a .env file cannot point this at a real database or provider.
    os.environ.update(MONGODB_URI="mongodb://localhost:1/memory", FRONTEND_URLS=options.origin,
                      PRODUCTION_FRONTEND_URL="", GROQ_API_KEY="")
    for name in ("RATE_LIMIT_UPLOAD_PER_SESSION", "RATE_LIMIT_UPLOAD_PER_IP",
                 "RATE_LIMIT_OTHER_PER_SESSION", "RATE_LIMIT_OTHER_PER_IP"):
        os.environ.setdefault(name, "10000")
    pymongo.MongoClient = mongomock.MongoClient
    uvicorn.run("app.main:app", host="127.0.0.1", port=options.port, log_level="warning")


if __name__ == "__main__":
    main()
