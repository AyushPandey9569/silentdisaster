"""Compatibility entrypoint.

The dashboard and Dockerfile use api.py as the real backend. Keeping this file
lets older commands like `python fastAPI.py` still run the same integrated app.
"""

import uvicorn

from api import app


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8080, reload=True)
